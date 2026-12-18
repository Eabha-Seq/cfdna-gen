"""Empirical QC and biological realism sanity checks for NIPT Bench v1."""

from __future__ import annotations

from collections import Counter
import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np

from bench.nipt_v1.call_rule import AUTOSOMES


def _mean_phred(qual: str) -> float:
    if not qual:
        return 0.0
    arr = np.frombuffer(qual.encode("ascii"), dtype=np.uint8) - 33
    return float(arr.mean())


def compute_fastq_qc(
    r1_path: str | Path,
    r2_path: str | Path | None = None,
    *,
    max_reads: int = 20_000,
) -> dict[str, Any]:
    """Sample up to ``max_reads`` records from R1 (and R2) for GC, length, and Phred Q."""
    r1 = Path(r1_path)
    r2 = Path(r2_path) if r2_path is not None else None

    def _scan(path: Path) -> dict[str, Any]:
        opener = gzip.open if path.name.endswith(".gz") else open
        n = 0
        lengths: set[int] = set()
        gc_vals: list[float] = []
        q_vals: list[float] = []
        with opener(path, "rt", encoding="ascii", errors="replace") as handle:
            while n < max_reads:
                hdr = handle.readline()
                if not hdr:
                    break
                seq = handle.readline().strip()
                handle.readline()
                qual = handle.readline().strip()
                if not seq:
                    break
                n += 1
                lengths.add(len(seq))
                upper = seq.upper()
                atgc = upper.count("A") + upper.count("T") + upper.count("G") + upper.count("C")
                if atgc > 0:
                    gc_vals.append((upper.count("G") + upper.count("C")) / atgc)
                q_vals.append(_mean_phred(qual))
        gc_arr = np.asarray(gc_vals, dtype=np.float64)
        q_arr = np.asarray(q_vals, dtype=np.float64)
        return {
            "n_sampled": n,
            "read_lengths": sorted(lengths),
            "mean_gc": float(gc_arr.mean()) if gc_arr.size else None,
            "sd_gc": float(gc_arr.std(ddof=1)) if gc_arr.size > 1 else None,
            "mean_q": float(q_arr.mean()) if q_arr.size else None,
        }

    r1_stats = _scan(r1)
    r2_stats = _scan(r2) if (r2 is not None and r2.is_file()) else None
    return {
        "r1": r1_stats,
        "r2": r2_stats,
        "mean_gc": r1_stats["mean_gc"],
        "mean_q_r1": r1_stats["mean_q"],
        "mean_q_r2": r2_stats["mean_q"] if r2_stats else None,
        "read_lengths_r1": r1_stats["read_lengths"],
        "read_lengths_r2": r2_stats["read_lengths"] if r2_stats else None,
    }


_MAX_HIST_BP = 1024


def _length_stats_from_hist(hist: np.ndarray) -> dict[str, Any]:
    total = int(hist.sum())
    if total == 0:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "mode_peak_bp": None,
            "p10": None,
            "p90": None,
            "frac_lt_150bp": None,
        }
    vals = np.arange(hist.size, dtype=np.float64)
    mean = float(np.dot(vals, hist) / total)
    if total > 1:
        var = float(np.dot((vals - mean) ** 2, hist) / (total - 1))
        sd = math.sqrt(max(0.0, var))
    else:
        sd = 0.0
    cdf = np.cumsum(hist)
    p10 = float(np.searchsorted(cdf, 0.10 * total))
    median = float(np.searchsorted(cdf, 0.50 * total))
    p90 = float(np.searchsorted(cdf, 0.90 * total))
    mode_bp = int(np.argmax(hist))
    lt_150 = int(hist[:150].sum()) / float(total)
    return {
        "n": total,
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "median": round(median, 1),
        "mode_peak_bp": mode_bp,
        "p10": round(p10, 1),
        "p90": round(p90, 1),
        "frac_lt_150bp": round(lt_150, 4),
    }


def compute_truth_qc(
    truth_path: str | Path,
    *,
    bin_size: int = 1_000_000,
    genome: Any | None = None,
) -> dict[str, Any]:
    """Compute fragment length, fetal shortening, coverage uniformity, and GC bias from truth sidecar."""
    p = Path(truth_path)
    if not p.is_file():
        return {"available": False}

    opener = gzip.open if p.name.endswith(".gz") else open
    all_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    mat_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    fet_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    chrom_counts: Counter[str] = Counter()
    bin_counts: Counter[tuple[str, int]] = Counter()
    auto_set = set(AUTOSOMES)
    max_bp = _MAX_HIST_BP - 1

    with opener(p, "rt", encoding="ascii", errors="replace") as handle:
        header = handle.readline()
        if not header:
            return {"available": False}
        for line in handle:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            chrom = parts[1]
            if chrom.startswith("chr"):
                chrom = chrom[3:]
            pos0 = int(parts[2])
            length = int(parts[3])
            idx_len = length if 0 <= length <= max_bp else max_bp
            all_hist[idx_len] += 1
            if parts[5].strip().lower() == "fetal":
                fet_hist[idx_len] += 1
            else:
                mat_hist[idx_len] += 1

            chrom_counts[chrom] += 1
            if chrom in auto_set:
                bin_counts[(chrom, pos0 // bin_size)] += 1

    overall_len = _length_stats_from_hist(all_hist)
    mat_len = _length_stats_from_hist(mat_hist)
    fet_len = _length_stats_from_hist(fet_hist)

    total_n = int(all_hist.sum())
    n_mat = int(mat_hist.sum())
    n_fet = int(fet_hist.sum())

    shortening_mean_bp = (
        round(mat_len["mean"] - fet_len["mean"], 2)
        if (mat_len["mean"] is not None and fet_len["mean"] is not None)
        else None
    )
    shortening_mode_bp = (
        int(mat_len["mode_peak_bp"] - fet_len["mode_peak_bp"])
        if (mat_len["mode_peak_bp"] is not None and fet_len["mode_peak_bp"] is not None)
        else None
    )

    total_auto = sum(chrom_counts.get(c, 0) for c in AUTOSOMES)
    auto_fractions = {
        c: (chrom_counts.get(c, 0) / total_auto if total_auto > 0 else 0.0)
        for c in AUTOSOMES
    }

    active_vals = np.asarray(list(bin_counts.values()), dtype=np.float64)
    if active_vals.size > 1:
        bin_mean = float(active_vals.mean())
        bin_sd = float(active_vals.std(ddof=1))
        bin_med = float(np.median(active_vals))
        q25, q75 = np.percentile(active_vals, [25, 75])
        cov_uniformity = {
            "bin_size_bp": int(bin_size),
            "n_active_autosomal_bins": int(active_vals.size),
            "mean_reads_per_bin": round(bin_mean, 2),
            "sd_reads_per_bin": round(bin_sd, 2),
            "cv": round(bin_sd / bin_mean, 4) if bin_mean > 0 else None,
            "iqr_over_median": round(float(q75 - q25) / bin_med, 4) if bin_med > 0 else None,
        }
    else:
        cov_uniformity = {
            "bin_size_bp": int(bin_size),
            "n_active_autosomal_bins": int(active_vals.size),
            "mean_reads_per_bin": float(active_vals[0]) if active_vals.size == 1 else 0.0,
            "sd_reads_per_bin": None,
            "cv": None,
            "iqr_over_median": None,
        }

    gc_profile: list[dict[str, Any]] = []
    if genome is not None and active_vals.size > 0:
        gc_profile = _compute_bin_gc_profile(bin_counts, genome, bin_size=bin_size)

    realised_ff = (n_fet / total_n) if total_n > 0 else 0.0

    return {
        "available": True,
        "n_fragments": total_n,
        "n_maternal": n_mat,
        "n_fetal": n_fet,
        "realised_fetal_fraction": round(realised_ff, 6),
        "fragment_length": {
            "overall": overall_len,
            "maternal": mat_len,
            "fetal": fet_len,
            "fetal_shortening_mean_bp": shortening_mean_bp,
            "fetal_shortening_mode_bp": shortening_mode_bp,
        },
        "coverage_uniformity": cov_uniformity,
        "autosome_counts": {c: int(chrom_counts.get(c, 0)) for c in AUTOSOMES},
        "autosome_fractions": {c: round(v, 6) for c, v in auto_fractions.items()},
        "gc_bias_profile": gc_profile,
    }


def _compute_bin_gc_profile(
    bin_counts: Counter[tuple[str, int]],
    genome: Any,
    *,
    bin_size: int = 1_000_000,
) -> list[dict[str, Any]]:
    """Compute relative coverage across GC% bins using PackedGenome (A=0,C=1,G=2,T=3,N=4)."""
    name_to_idx = {str(n).removeprefix("chr"): idx for idx, n in enumerate(genome.names)}
    offsets = genome.offsets
    lengths = genome.lengths
    seq = getattr(genome, "codes", None)
    if seq is None:
        seq = getattr(genome, "seq", None)
    if seq is None:
        return []

    bin_gc: list[float] = []
    bin_cov: list[float] = []

    for (chrom, bidx), count in bin_counts.items():
        cidx = name_to_idx.get(chrom)
        if cidx is None:
            continue
        start = bidx * bin_size
        end = min(int(lengths[cidx]), start + bin_size)
        if end <= start:
            continue
        g_start = int(offsets[cidx]) + start
        g_end = int(offsets[cidx]) + end
        window = seq[g_start:g_end]
        valid = int(np.count_nonzero(window < 4))
        if valid < 1000:
            continue
        gc = int(np.count_nonzero((window == 1) | (window == 2))) / float(valid)
        bin_gc.append(gc)
        bin_cov.append(float(count) / (valid / float(bin_size)))

    if not bin_gc:
        return []

    gc_arr = np.asarray(bin_gc, dtype=np.float64)
    cov_arr = np.asarray(bin_cov, dtype=np.float64)
    med_cov = float(np.median(cov_arr))
    if med_cov <= 0 or not math.isfinite(med_cov):
        return []
    rel_cov = cov_arr / med_cov

    edges = [(0.30, 0.36), (0.36, 0.40), (0.40, 0.44), (0.44, 0.48), (0.48, 0.55), (0.55, 0.70)]
    rows: list[dict[str, Any]] = []
    for lo, hi in edges:
        mask = (gc_arr >= lo) & (gc_arr < hi)
        if not np.any(mask):
            continue
        rows.append(
            {
                "gc_range": f"{int(lo * 100)}-{int(hi * 100)}%",
                "n_bins": int(np.count_nonzero(mask)),
                "mean_gc": round(float(gc_arr[mask].mean()), 4),
                "mean_relative_coverage": round(float(rel_cov[mask].mean()), 4),
            }
        )
    return rows


def compute_sample_qc(
    r1_path: str | Path,
    r2_path: str | Path | None,
    truth_path: str | Path | None = None,
    *,
    bin_size: int = 1_000_000,
    genome: Any | None = None,
    max_fastq_reads: int = 20_000,
) -> dict[str, Any]:
    """Combined FASTQ + truth-sidecar QC dictionary for one generated sample."""
    fq = compute_fastq_qc(r1_path, r2_path, max_reads=max_fastq_reads)
    truth = (
        compute_truth_qc(truth_path, bin_size=bin_size, genome=genome)
        if truth_path is not None
        else {"available": False}
    )
    return {
        "fastq": fq,
        "truth": truth,
    }

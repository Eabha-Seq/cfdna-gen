"""Empirical biological & technical QC checks for Transplant Bench v1."""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np

from cfdna_gen.core.capture import CaptureConfig, TargetedCaptureSampler
from cfdna_gen.core.genome import PackedGenome
from cfdna_gen.domains.transplant.panel import SNPPanel

_MAX_HIST_BP = 1024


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
    """Sample up to ``max_reads`` records from R1/R2 for GC%, length, and Phred Q."""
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
            "mean_gc": round(float(gc_arr.mean()), 4) if gc_arr.size else None,
            "sd_gc": round(float(gc_arr.std(ddof=1)), 4) if gc_arr.size > 1 else None,
            "mean_q": round(float(q_arr.mean()), 2) if q_arr.size else None,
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
    genome: PackedGenome | None = None,
    panel: SNPPanel | None = None,
    eval_pad_bp: int = 100,
) -> dict[str, Any]:
    """Compute recipient/donor fragment length shortening, realized dd-cfDNA, and capture QC."""
    p = Path(truth_path)
    if not p.is_file():
        return {"available": False}

    opener = gzip.open if p.name.endswith(".gz") else open
    all_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    rec_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    don_hist = np.zeros(_MAX_HIST_BP, dtype=np.int64)
    max_bp = _MAX_HIST_BP - 1

    collect_capture = genome is not None and panel is not None
    gpos_list: list[int] = []
    len_list: list[int] = []
    chrom_offsets = (
        {name: int(genome.offsets[i]) for i, name in enumerate(genome.names)}
        if genome is not None
        else {}
    )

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
            if parts[5].strip().lower() == "donor":
                don_hist[idx_len] += 1
            else:
                rec_hist[idx_len] += 1

            if collect_capture:
                off = chrom_offsets.get(chrom)
                if off is not None:
                    gpos_list.append(off + pos0)
                    len_list.append(length)

    overall_len = _length_stats_from_hist(all_hist)
    rec_len = _length_stats_from_hist(rec_hist)
    don_len = _length_stats_from_hist(don_hist)

    total_n = int(all_hist.sum())
    n_rec = int(rec_hist.sum())
    n_don = int(don_hist.sum())

    shortening_mean_bp = (
        round(rec_len["mean"] - don_len["mean"], 2)
        if (rec_len["mean"] is not None and don_len["mean"] is not None)
        else None
    )
    shortening_mode_bp = (
        int(rec_len["mode_peak_bp"] - don_len["mode_peak_bp"])
        if (rec_len["mode_peak_bp"] is not None and don_len["mode_peak_bp"] is not None)
        else None
    )

    capture_metrics: dict[str, Any] = {}
    if collect_capture and genome is not None and panel is not None and gpos_list:
        sampler = TargetedCaptureSampler.from_snp_sites(
            chroms=panel.chroms,
            pos0s=panel.pos0,
            names=panel.snp_ids,
            config=CaptureConfig(eval_pad_bp=eval_pad_bp),
            seed=0,
        )
        capture_metrics = sampler.compute_capture_metrics(
            genome,
            np.asarray(gpos_list, dtype=np.int64),
            np.asarray(len_list, dtype=np.int64),
            eval_pad_bp=eval_pad_bp,
        )

    realized_dd = (n_don / total_n) if total_n > 0 else 0.0
    return {
        "available": True,
        "n_fragments": total_n,
        "n_recipient": n_rec,
        "n_donor": n_don,
        "realized_dd_cfdna_fraction": round(realized_dd, 6),
        "fragment_length": {
            "overall": overall_len,
            "recipient": rec_len,
            "donor": don_len,
            "donor_shortening_mean_bp": shortening_mean_bp,
            "donor_shortening_mode_bp": shortening_mode_bp,
        },
        "capture": capture_metrics,
    }


def compute_sample_qc(
    r1_path: str | Path,
    r2_path: str | Path | None,
    truth_path: str | Path | None = None,
    *,
    genome: PackedGenome | None = None,
    panel: SNPPanel | None = None,
    max_fastq_reads: int = 20_000,
    eval_pad_bp: int = 100,
) -> dict[str, Any]:
    """Combined FASTQ + truth-sidecar QC dictionary for one transplant sample."""
    fq = compute_fastq_qc(r1_path, r2_path, max_reads=max_fastq_reads)
    truth = (
        compute_truth_qc(truth_path, genome=genome, panel=panel, eval_pad_bp=eval_pad_bp)
        if truth_path is not None
        else {"available": False}
    )
    return {
        "fastq": fq,
        "truth": truth,
    }


__all__ = [
    "compute_fastq_qc",
    "compute_sample_qc",
    "compute_truth_qc",
]

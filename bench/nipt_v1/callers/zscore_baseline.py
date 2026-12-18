"""Transparent reference chromosomal Z-score & bin-counting baseline caller.

Caller 1 for NIPT Bench v1 (``CALLER_NAME = "zscore_baseline"``).
Strictly label-blind: consumes only ``CallerInput`` records (``sample_id``,
``role``, and blinded FASTQ/BAM/NPZ paths) and never inspects truth sidecars,
metadata JSONs, or sample labels.

Mathematical pipeline
---------------------
1. Obtain per-sample autosomal bin counts ``counts[i, c, b]`` for chromosomes
   ``c in 1..22`` and fixed bins of width ``bin_size`` (default 100,000 bp),
   via one of three backends:
   - ``"wx_npz"``: WisecondorX ``.npz`` bin arrays (keys ``"1".."22"``).
   - ``"bam"``: primary mapped autosomal reads (``MAPQ >= 1``, unmapped,
     secondary, QC-fail, duplicate, and supplementary flags filtered) via
     ``samtools view`` (with ``samtools idxstats`` fallback).
   - ``"fastq_kmer"``: pure-Python/NumPy blind 21-mer seed mapper (``step=25`` bp
     reference index, scanning forward & reverse-complement 21-mers across
     seed windows anchored at ``[10, 40, 70, 100]`` until a unique hit is found).
2. Mask assembly-gap / zero-coverage bins where the median bin count across
   ``role == "reference_panel"`` samples is zero (or bin GC is non-finite).
3. Optional per-sample GC-bin quantile normalization when ``gc_correct=True`` and
   per-bin GC fractions are available: active autosomal bins are stratified into
   up to 20 equal-count GC quantiles, and each sample's active bin counts are
   divided by that sample's median relative coverage within each GC quantile.
   Gracefully falls back to raw active-bin counts when GC is unavailable.
4. Per-sample autosomal chromosome representation:
   ``r[i, c] = sum(active_bins[i, c]) / sum(active_bins[i, 1..22])``.
5. Reference panel statistics computed strictly over ``role == "reference_panel"``:
   ``mean_c``, ``sd_c`` (``ddof=1``, guarded against zero), and robust
   ``mad_sd_c = 1.4826 * median(|r[:, c] - median_c|)``.
6. Test sample Z-scores:
   ``Z[i, c] = (r[i, c] - mean_c) / sd_c`` (and ``robust_z`` recorded in
   ``details``).
7. Apply the pre-registered call rule ``bench.nipt_v1.call_rule.decide_call`` with
   ``EUPLOID_Z_MAX = 3.0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from bench.nipt_v1 import WX_BINSIZE
from bench.nipt_v1.call_rule import (
    AUTOSOMES,
    CALL_RULE_ID,
    EUPLOID_Z_MAX,
    decide_call,
    reported_target_z,
)
from bench.nipt_v1.callers.base import CallerInput, build_blinded_inputs
from bench.nipt_v1.schema import (
    CallerPrediction,
    CallerRunOutput,
    Manifest,
    save_caller_output,
)

CALLER_NAME = "zscore_baseline"
CALLER_VERSION = "1.0.0"

DEFAULT_BIN_SIZE = WX_BINSIZE
KMER_SIZE = 21
KMER_STEP = 25
DEFAULT_SEED_OFFSETS: tuple[int, ...] = (10, 40, 70, 100)
VALID_INPUT_MODES = frozenset({"auto", "wx_npz", "bam", "fastq_kmer"})

# ASCII -> 2-bit base code lookup table (A=0, C=1, G=2, T=3, N/other=4)
_ASCII_TO_CODE = np.full(256, 4, dtype=np.uint8)
for _ch, _code in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
    _ASCII_TO_CODE[ord(_ch)] = _code


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_chrom(name: str) -> str:
    s = str(name).strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    return s


def _normalize_sample_bins(
    sample_bins: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for raw_k, arr in sample_bins.items():
        chrom = _norm_chrom(raw_k)
        if chrom in AUTOSOMES:
            out[chrom] = np.asarray(arr, dtype=np.float64).ravel()
    return out


def _coerce_sample_collection(
    samples: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[dict[str, np.ndarray]]]:
    if isinstance(samples, Mapping):
        ids = [str(k) for k in samples.keys()]
        vecs = [_normalize_sample_bins(v) for v in samples.values()]
        return ids, vecs
    vecs = [_normalize_sample_bins(item) for item in samples]
    ids = [str(i) for i in range(len(vecs))]
    return ids, vecs


def _align_chrom_lengths(
    panel_vecs: list[dict[str, np.ndarray]],
    test_vecs: list[dict[str, np.ndarray]],
    bin_gc: Mapping[str, Any] | None,
) -> tuple[dict[str, int], dict[str, np.ndarray] | None]:
    n_bins: dict[str, int] = {}
    for chrom in AUTOSOMES:
        lens = [len(v[chrom]) for v in panel_vecs if chrom in v]
        lens.extend(len(v[chrom]) for v in test_vecs if chrom in v)
        n_bins[chrom] = max(lens) if lens else 0

    norm_gc: dict[str, np.ndarray] | None = None
    if bin_gc is not None:
        raw_gc = {
            _norm_chrom(k): np.asarray(v, dtype=np.float64).ravel()
            for k, v in bin_gc.items()
            if _norm_chrom(k) in AUTOSOMES
        }
        norm_gc = {}
        for chrom in AUTOSOMES:
            nb = n_bins[chrom]
            if nb == 0:
                norm_gc[chrom] = np.empty(0, dtype=np.float64)
                continue
            arr = raw_gc.get(chrom)
            if arr is None:
                norm_gc[chrom] = np.full(nb, np.nan, dtype=np.float64)
            elif len(arr) >= nb:
                norm_gc[chrom] = arr[:nb]
            else:
                padded = np.full(nb, np.nan, dtype=np.float64)
                padded[: len(arr)] = arr
                norm_gc[chrom] = padded

    return n_bins, norm_gc


def _pad_or_slice(arr: np.ndarray | None, length: int) -> np.ndarray:
    if length == 0:
        return np.empty(0, dtype=np.float64)
    if arr is None or arr.size == 0:
        return np.zeros(length, dtype=np.float64)
    if arr.size == length:
        return arr.astype(np.float64, copy=False)
    if arr.size > length:
        return arr[:length].astype(np.float64, copy=False)
    out = np.zeros(length, dtype=np.float64)
    out[: arr.size] = arr
    return out


def compute_zscores_from_bin_counts(
    panel_bin_counts: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    test_bin_counts: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    bin_gc: Mapping[str, Any] | None = None,
    gc_correct: bool = True,
) -> dict[str, Any]:
    """Compute reference-panel chromosomal Z-scores from autosomal bin counts."""
    _, panel_vecs = _coerce_sample_collection(panel_bin_counts)
    test_ids, test_vecs = _coerce_sample_collection(test_bin_counts)
    if not panel_vecs:
        raise ValueError("Reference panel cannot be empty.")

    n_bins, norm_gc = _align_chrom_lengths(panel_vecs, test_vecs, bin_gc)

    panel_mats: dict[str, np.ndarray] = {}
    panel_meds: dict[str, np.ndarray] = {}
    pos_med_chunks: list[np.ndarray] = []
    for chrom in AUTOSOMES:
        nb = n_bins[chrom]
        if nb == 0:
            panel_mats[chrom] = np.zeros((len(panel_vecs), 0), dtype=np.float64)
            panel_meds[chrom] = np.zeros(0, dtype=np.float64)
            continue
        mat = np.vstack([_pad_or_slice(v.get(chrom), nb) for v in panel_vecs])
        panel_mats[chrom] = mat
        med = np.median(mat, axis=0)
        panel_meds[chrom] = med
        pos = med[med > 0.0]
        if pos.size > 0:
            pos_med_chunks.append(pos)

    min_bin_median = 0.0
    if pos_med_chunks:
        all_pos_meds = np.concatenate(pos_med_chunks)
        p75_med = float(np.percentile(all_pos_meds, 75))
        if p75_med >= 5.0:
            min_bin_median = 0.20 * p75_med

    active_masks: dict[str, np.ndarray] = {}
    for chrom in AUTOSOMES:
        nb = n_bins[chrom]
        if nb == 0:
            active_masks[chrom] = np.zeros(0, dtype=bool)
            continue
        mat = panel_mats[chrom]
        med = panel_meds[chrom]
        mask = med > min_bin_median if min_bin_median > 0.0 else (med > 0.0)
        if norm_gc is not None:
            gc_finite = np.isfinite(norm_gc[chrom])
            mask &= gc_finite
        if not np.any(mask):
            fallback = med > 0.0
            if not np.any(fallback):
                fallback = np.mean(mat, axis=0) > 0.0
            if norm_gc is not None:
                fallback &= np.isfinite(norm_gc[chrom])
            if np.any(fallback):
                mask = fallback
            elif norm_gc is not None:
                mask = np.isfinite(norm_gc[chrom])
            else:
                mask = np.ones(nb, dtype=bool)
        active_masks[chrom] = mask

    active_slices: list[tuple[str, int, int]] = []
    gc_chunks: list[np.ndarray] = []
    cursor = 0
    for chrom in AUTOSOMES:
        mask = active_masks[chrom]
        cnt = int(np.sum(mask))
        active_slices.append((chrom, cursor, cursor + cnt))
        cursor += cnt
        if norm_gc is not None and cnt > 0:
            gc_chunks.append(norm_gc[chrom][mask])
    active_total = cursor

    gc_groups: np.ndarray | None = None
    n_gc_bins = 0
    gc_applied = False
    if gc_correct and norm_gc is not None and active_total >= 100:
        gc_vec = np.concatenate(gc_chunks)
        if np.all(np.isfinite(gc_vec)) and float(np.std(gc_vec)) >= 0.015:
            n_gc_bins = min(20, active_total // 50)
            if n_gc_bins >= 2:
                edges = np.quantile(gc_vec, np.linspace(0.0, 1.0, n_gc_bins + 1))
                inner = edges[1:-1]
                gc_groups = np.searchsorted(inner, gc_vec, side="right")
                gc_applied = True

    def _extract_active_vector(sample_dict: dict[str, np.ndarray]) -> np.ndarray:
        if active_total == 0:
            return np.empty(0, dtype=np.float64)
        parts = [
            _pad_or_slice(sample_dict.get(chrom), n_bins[chrom])[active_masks[chrom]]
            for chrom in AUTOSOMES
        ]
        y = np.concatenate(parts)
        if gc_applied and gc_groups is not None:
            pos = y[y > 0.0]
            scale = float(np.median(pos)) if pos.size > 0 else float(np.mean(y))
            if scale > 0.0 and math.isfinite(scale):
                rel = y / scale
                y_corr = y.copy()
                for g in range(n_gc_bins):
                    sel = gc_groups == g
                    if not np.any(sel):
                        continue
                    med_g = float(np.median(rel[sel]))
                    if math.isfinite(med_g) and med_g > 0.1:
                        factor = min(5.0, max(0.2, med_g))
                        y_corr[sel] = y[sel] / factor
                return y_corr
        return y

    def _chrom_sums_and_ratios(y: np.ndarray) -> tuple[dict[str, float], dict[str, float], float]:
        sums: dict[str, float] = {}
        total = 0.0
        for chrom, start, end in active_slices:
            val = float(np.sum(y[start:end])) if end > start else 0.0
            sums[chrom] = val
            total += val
        ratios: dict[str, float] = {}
        for chrom in AUTOSOMES:
            ratios[chrom] = (sums[chrom] / total) if total > 0.0 else float("nan")
        return sums, ratios, total

    panel_ratios: dict[str, list[float]] = {c: [] for c in AUTOSOMES}
    for pv in panel_vecs:
        y = _extract_active_vector(pv)
        _, ratios, _ = _chrom_sums_and_ratios(y)
        for chrom in AUTOSOMES:
            panel_ratios[chrom].append(ratios[chrom])

    panel_stats: dict[str, dict[str, Any]] = {}
    for chrom in AUTOSOMES:
        arr = np.asarray(panel_ratios[chrom], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        n_active = int(np.sum(active_masks[chrom]))
        if finite.size == 0:
            panel_stats[chrom] = {
                "mean": float("nan"),
                "sd": float("nan"),
                "median": float("nan"),
                "mad_sd": float("nan"),
                "n_active_bins": n_active,
                "n_total_bins": n_bins[chrom],
            }
            continue
        mean_c = float(np.mean(finite))
        sd_c = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        median_c = float(np.median(finite))
        mad_sd_c = float(1.4826 * np.median(np.abs(finite - median_c)))
        panel_stats[chrom] = {
            "mean": mean_c,
            "sd": sd_c,
            "median": median_c,
            "mad_sd": mad_sd_c,
            "n_active_bins": n_active,
            "n_total_bins": n_bins[chrom],
        }

    results: list[dict[str, Any]] = []
    for sample_id, tv in zip(test_ids, test_vecs):
        y = _extract_active_vector(tv)
        chrom_sums, ratios, total_reads = _chrom_sums_and_ratios(y)
        zscores: dict[str, float] = {}
        robust_z: dict[str, float | None] = {}
        for chrom in AUTOSOMES:
            st = panel_stats[chrom]
            r_val = ratios[chrom]
            sd_c = st["sd"]
            mean_c = st["mean"]
            if (
                math.isfinite(r_val)
                and math.isfinite(mean_c)
                and math.isfinite(sd_c)
                and sd_c > 1e-12
            ):
                zscores[chrom] = (r_val - mean_c) / sd_c
            else:
                zscores[chrom] = float("nan")

            mad_sd_c = st["mad_sd"]
            med_c = st["median"]
            if (
                math.isfinite(r_val)
                and math.isfinite(med_c)
                and math.isfinite(mad_sd_c)
                and mad_sd_c > 1e-12
            ):
                robust_z[chrom] = (r_val - med_c) / mad_sd_c
            else:
                robust_z[chrom] = None

        results.append(
            {
                "sample_id": sample_id,
                "zscores": zscores,
                "robust_z": robust_z,
                "chrom_ratios": ratios,
                "total_active_reads": total_reads,
                "chrom_active_reads": chrom_sums,
                "gc_corrected": gc_applied,
            }
        )

    return {
        "panel_stats": panel_stats,
        "active_bins_total": active_total,
        "gc_corrected": gc_applied,
        "n_gc_bins": n_gc_bins if gc_applied else 0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Backend A: WisecondorX .npz bin counts
# ---------------------------------------------------------------------------


def _load_wx_npz_bins(npz_path: Path) -> dict[str, np.ndarray]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"WisecondorX NPZ not found: {npz_path}")
    counts: dict[str, np.ndarray] = {}
    with np.load(npz_path, encoding="latin1", allow_pickle=True) as archive:
        keys = set(archive.files)
        if "sample" in keys:
            raw_sample = archive["sample"]
            sample_dict = raw_sample.item() if hasattr(raw_sample, "item") else raw_sample
            if isinstance(sample_dict, Mapping):
                for raw_k, arr in sample_dict.items():
                    chrom = _norm_chrom(str(raw_k))
                    if chrom in AUTOSOMES and arr is not None:
                        counts[chrom] = np.asarray(arr, dtype=np.float64).ravel()
                if len(counts) == len(AUTOSOMES):
                    return counts
        for chrom in AUTOSOMES:
            if chrom in keys:
                counts[chrom] = np.asarray(archive[chrom], dtype=np.float64).ravel()
            elif f"chr{chrom}" in keys:
                counts[chrom] = np.asarray(archive[f"chr{chrom}"], dtype=np.float64).ravel()
            else:
                raise KeyError(f"Chromosome {chrom!r} missing from WisecondorX NPZ: {npz_path}")
    return counts


# ---------------------------------------------------------------------------
# Backend B: BAM counting via samtools view (with samtools idxstats fallback)
# ---------------------------------------------------------------------------


def _bam_contig_lengths(bam_path: Path) -> tuple[dict[str, int], dict[str, int]]:
    proc = subprocess.run(
        ["samtools", "idxstats", str(bam_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    lengths: dict[str, int] = {}
    mapped_counts: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 4:
            continue
        chrom = _norm_chrom(parts[0])
        if chrom not in AUTOSOMES:
            continue
        try:
            length = int(parts[1])
            mapped = int(parts[2])
        except ValueError:
            continue
        lengths[chrom] = length
        mapped_counts[chrom] = mapped
    return lengths, mapped_counts


def _bin_bam_samtools(bam_path: Path, bin_size: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if not bam_path.is_file():
        raise FileNotFoundError(f"BAM not found: {bam_path}")
    lengths, idx_mapped = _bam_contig_lengths(bam_path)
    bins: dict[str, np.ndarray] = {}
    for chrom in AUTOSOMES:
        length = lengths.get(chrom, 0)
        n_bins = max(1, (length + bin_size - 1) // bin_size) if length > 0 else 0
        bins[chrom] = np.zeros(n_bins, dtype=np.float64)

    total_reads = 0
    mapped_reads = 0
    proc = subprocess.Popen(
        ["samtools", "view", "-F", "3844", "-q", "1", str(bam_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            total_reads += 1
            parts = line.split("\t", 4)
            if len(parts) < 4:
                continue
            chrom = _norm_chrom(parts[2])
            if chrom not in bins or bins[chrom].size == 0:
                continue
            try:
                pos1 = int(parts[3])
            except ValueError:
                continue
            if pos1 <= 0:
                continue
            b_idx = (pos1 - 1) // bin_size
            if b_idx < bins[chrom].size:
                bins[chrom][b_idx] += 1.0
                mapped_reads += 1
    finally:
        proc.stdout.close()
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()

    if rc != 0:
        if idx_mapped and sum(idx_mapped.values()) > 0:
            fallback_bins = {
                chrom: np.array([float(idx_mapped.get(chrom, 0))], dtype=np.float64)
                for chrom in AUTOSOMES
            }
            tot = int(sum(idx_mapped.values()))
            return fallback_bins, {"mapped_reads": tot, "total_reads": tot, "used_idxstats_fallback": 1}
        raise RuntimeError(f"samtools view failed on {bam_path}: {stderr_text.strip()}")

    if mapped_reads == 0 and sum(idx_mapped.values()) > 0:
        fallback_bins = {
            chrom: np.array([float(idx_mapped.get(chrom, 0))], dtype=np.float64)
            for chrom in AUTOSOMES
        }
        tot = int(sum(idx_mapped.values()))
        return fallback_bins, {"mapped_reads": tot, "total_reads": tot, "used_idxstats_fallback": 1}

    return bins, {"mapped_reads": mapped_reads, "total_reads": total_reads, "used_idxstats_fallback": 0}


# ---------------------------------------------------------------------------
# Backend C: Pure-Python/NumPy blind FASTQ seed-k-mer mapper
# ---------------------------------------------------------------------------


@dataclass
class _SimpleGenome:
    """Minimal PackedGenome-compatible fallback for standalone FASTA loading."""

    codes: np.ndarray
    names: list[str]
    lengths: np.ndarray
    offsets: np.ndarray
    ends: np.ndarray
    source: str

    def __post_init__(self) -> None:
        self._name_to_idx: dict[str, int] = {}
        for idx, name in enumerate(self.names):
            norm = _norm_chrom(name)
            self._name_to_idx[norm] = idx
            self._name_to_idx[name] = idx
            self._name_to_idx[f"chr{norm}"] = idx

    @property
    def n_contigs(self) -> int:
        return len(self.names)

    def has_contig(self, chrom: str) -> bool:
        return chrom in self._name_to_idx or _norm_chrom(chrom) in self._name_to_idx

    def contig_index(self, chrom: str) -> int:
        if chrom in self._name_to_idx:
            return self._name_to_idx[chrom]
        return self._name_to_idx[_norm_chrom(chrom)]

    def contig_offset(self, chrom: str) -> int:
        return int(self.offsets[self.contig_index(chrom)])

    def contig_length(self, chrom: str) -> int:
        return int(self.lengths[self.contig_index(chrom)])

    def locate(self, gpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gpos_arr = np.asarray(gpos, dtype=np.int64)
        cidx = np.searchsorted(self.ends, gpos_arr, side="right")
        cidx = np.clip(cidx, 0, self.n_contigs - 1)
        local = gpos_arr - self.offsets[cidx]
        return cidx, local


def _load_fasta_simple(fasta_path: Path) -> _SimpleGenome:
    opener = gzip.open if fasta_path.name.endswith(".gz") else open
    names: list[str] = []
    chunks: list[np.ndarray] = []
    cur_name: str | None = None
    cur_parts: list[bytes] = []

    def _flush() -> None:
        if cur_name is None:
            return
        raw = b"".join(cur_parts)
        arr = _ASCII_TO_CODE[np.frombuffer(raw, dtype=np.uint8)]
        names.append(_norm_chrom(cur_name))
        chunks.append(arr)

    with opener(fasta_path, "rb") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line[0] == 62:  # '>'
                _flush()
                cur_name = line[1:].split()[0].decode("ascii", errors="replace")
                cur_parts = []
            else:
                cur_parts.append(line)
    _flush()

    lengths = np.array([len(c) for c in chunks], dtype=np.int64)
    offsets = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        offsets[1:] = np.cumsum(lengths[:-1])
    ends = offsets + lengths
    codes = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
    return _SimpleGenome(
        codes=codes,
        names=names,
        lengths=lengths,
        offsets=offsets,
        ends=ends,
        source=str(fasta_path),
    )


def _resolve_genome(
    manifest: Manifest,
    work_root: Path,
    genome: Any | None,
    reference_fasta: str | Path | None,
) -> Any:
    if genome is not None:
        return genome

    if reference_fasta is not None:
        ref_p = Path(reference_fasta)
        if not ref_p.is_absolute() and not ref_p.exists():
            candidate = work_root / ref_p
            if candidate.exists():
                ref_p = candidate
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference FASTA not found: {reference_fasta}")
        try:
            from cfdna_gen.core.genome import PackedGenome

            return PackedGenome.open(ref_p)
        except Exception:
            return _load_fasta_simple(ref_p)

    use_synthetic = bool(manifest.generator.get("synthetic_genome", False))
    ref_from_manifest = manifest.generator.get("reference_genome") or manifest.generator.get("reference_path")
    if not use_synthetic and ref_from_manifest:
        ref_p = Path(str(ref_from_manifest))
        if not ref_p.is_file():
            ref_p = work_root / ref_p
        if ref_p.is_file():
            try:
                from cfdna_gen.core.genome import PackedGenome

                return PackedGenome.open(ref_p)
            except Exception:
                return _load_fasta_simple(ref_p)

    from cfdna_gen.domains.nipt import make_v26_generator

    return make_v26_generator(synthetic=True, backend="cpu", seed=0).engine.genome


def _compute_genome_bin_gc(genome: Any, bin_size: int) -> dict[str, np.ndarray]:
    """Compute per-bin GC fraction across autosomes ``1..22``."""
    bin_gc: dict[str, np.ndarray] = {}
    chunk_bins = 512
    for chrom in AUTOSOMES:
        if not genome.has_contig(chrom):
            bin_gc[chrom] = np.empty(0, dtype=np.float64)
            continue
        off = int(genome.contig_offset(chrom))
        length = int(genome.contig_length(chrom))
        n_bins = (length + bin_size - 1) // bin_size
        gc_arr = np.full(n_bins, np.nan, dtype=np.float64)
        for b_start in range(0, n_bins, chunk_bins):
            b_end = min(n_bins, b_start + chunk_bins)
            for b_idx in range(b_start, b_end):
                s = off + b_idx * bin_size
                e = off + min(length, (b_idx + 1) * bin_size)
                seg = genome.codes[s:e]
                valid = int(np.count_nonzero(seg < 4))
                if valid > 0:
                    gc_cnt = int(np.count_nonzero((seg == 1) | (seg == 2)))
                    gc_arr[b_idx] = gc_cnt / valid
        bin_gc[chrom] = gc_arr
    return bin_gc


@dataclass
class _KmerIndex:
    """Sorted unique 21-mer index over reference genome at fixed stride."""

    keys: np.ndarray
    gpos: np.ndarray
    genome: Any
    kmer_size: int
    step: int


def _build_kmer_index(
    genome: Any,
    *,
    kmer_size: int = KMER_SIZE,
    step: int = KMER_STEP,
) -> _KmerIndex:
    key_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []
    codes = genome.codes
    for cidx in range(genome.n_contigs):
        off = int(genome.offsets[cidx])
        length = int(genome.lengths[cidx])
        if length < kmer_size:
            continue
        rel_pos = np.arange(0, length - kmer_size + 1, step, dtype=np.int64)
        g_pos = off + rel_pos
        valid = np.ones(g_pos.size, dtype=bool)
        kmers = np.zeros(g_pos.size, dtype=np.uint64)
        for k in range(kmer_size):
            bases = codes[g_pos + k]
            valid &= bases < 4
            kmers = (kmers << 2) | bases.astype(np.uint64)
        if np.any(valid):
            key_chunks.append(kmers[valid])
            pos_chunks.append(g_pos[valid].astype(np.uint64))

    if not key_chunks:
        return _KmerIndex(
            keys=np.empty(0, dtype=np.uint64),
            gpos=np.empty(0, dtype=np.uint64),
            genome=genome,
            kmer_size=kmer_size,
            step=step,
        )

    all_keys = np.concatenate(key_chunks)
    all_pos = np.concatenate(pos_chunks)
    order = np.argsort(all_keys, kind="mergesort")
    all_keys = all_keys[order]
    all_pos = all_pos[order]

    n = all_keys.size
    if n > 1:
        unique = np.ones(n, dtype=bool)
        dup = all_keys[1:] == all_keys[:-1]
        unique[1:] &= ~dup
        unique[:-1] &= ~dup
        all_keys = all_keys[unique]
        all_pos = all_pos[unique]

    return _KmerIndex(
        keys=all_keys,
        gpos=all_pos,
        genome=genome,
        kmer_size=kmer_size,
        step=step,
    )


def _encode_seq_batch(seqs: list[bytes]) -> np.ndarray:
    n = len(seqs)
    if n == 0:
        return np.empty((0, 0), dtype=np.uint8)
    first_len = len(seqs[0])
    if all(len(s) == first_len for s in seqs):
        buf = b"".join(seqs)
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, first_len)
        return _ASCII_TO_CODE[raw]
    max_len = max(len(s) for s in seqs)
    out = np.full((n, max_len), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        arr = np.frombuffer(s, dtype=np.uint8)
        out[i, : arr.size] = _ASCII_TO_CODE[arr]
    return out


def _map_batch_kmers(
    mat: np.ndarray,
    index: _KmerIndex,
    seed_offsets: Sequence[int],
) -> tuple[np.ndarray, int]:
    """Return global genome positions (>=0) for uniquely mapped reads in ``mat``."""
    n_reads, seq_len = mat.shape
    mapped_gpos = np.full(n_reads, -1, dtype=np.int64)
    if n_reads == 0 or seq_len < index.kmer_size or index.keys.size == 0:
        return mapped_gpos, 0

    keys = index.keys
    n_keys = keys.size
    gpos = index.gpos
    ksize = index.kmer_size
    step = index.step
    max_off = seq_len - ksize

    offsets_to_try: list[int] = []
    seen: set[int] = set()
    for anchor in seed_offsets:
        if anchor > max_off:
            continue
        for o in range(anchor, min(anchor + step, max_off + 1)):
            if o not in seen:
                seen.add(o)
                offsets_to_try.append(o)
    if not offsets_to_try:
        offsets_to_try = list(range(0, max_off + 1))

    rem = np.arange(n_reads, dtype=np.int64)
    for o in offsets_to_try:
        if rem.size == 0:
            break
        sub = mat[rem, o : o + ksize]
        valid = np.all(sub < 4, axis=1)
        if not np.any(valid):
            continue
        v_rem = rem[valid]
        v_sub = sub[valid]

        fwd_k = np.zeros(v_rem.size, dtype=np.uint64)
        rev_k = np.zeros(v_rem.size, dtype=np.uint64)
        for k in range(ksize):
            fwd_k = (fwd_k << 2) | v_sub[:, k].astype(np.uint64)
            rev_k = (rev_k << 2) | (3 - v_sub[:, ksize - 1 - k]).astype(np.uint64)

        idx_f = np.searchsorted(keys, fwd_k)
        idx_f_clip = np.minimum(idx_f, n_keys - 1)
        hit_f = (idx_f < n_keys) & (keys[idx_f_clip] == fwd_k)

        idx_r = np.searchsorted(keys, rev_k)
        idx_r_clip = np.minimum(idx_r, n_keys - 1)
        hit_r = (idx_r < n_keys) & (keys[idx_r_clip] == rev_k)

        uniq_hit = hit_f ^ hit_r
        if np.any(uniq_hit):
            hit_rows = v_rem[uniq_hit]
            chosen_idx = np.where(hit_f[uniq_hit], idx_f_clip[uniq_hit], idx_r_clip[uniq_hit])
            mapped_gpos[hit_rows] = gpos[chosen_idx].astype(np.int64)
            rem = rem[mapped_gpos[rem] < 0]

    return mapped_gpos, int(np.count_nonzero(mapped_gpos >= 0))


def _bin_fastq_kmer(
    r1_path: Path,
    index: _KmerIndex,
    *,
    bin_size: int,
    seed_offsets: Sequence[int] = DEFAULT_SEED_OFFSETS,
    max_reads: int | None = None,
    batch_size: int = 50_000,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if not r1_path.is_file():
        raise FileNotFoundError(f"FASTQ R1 not found: {r1_path}")

    genome = index.genome
    bins: dict[str, np.ndarray] = {}
    cidx_to_chrom: dict[int, str] = {}
    for chrom in AUTOSOMES:
        if genome.has_contig(chrom):
            cidx = int(genome.contig_index(chrom))
            length = int(genome.contig_length(chrom))
            n_bins = max(1, (length + bin_size - 1) // bin_size)
            bins[chrom] = np.zeros(n_bins, dtype=np.float64)
            cidx_to_chrom[cidx] = chrom
        else:
            bins[chrom] = np.empty(0, dtype=np.float64)

    opener = gzip.open if r1_path.name.endswith(".gz") else open
    total_reads = 0
    mapped_any = 0
    mapped_autosomal = 0

    def _flush(seqs: list[bytes]) -> None:
        nonlocal mapped_any, mapped_autosomal
        if not seqs:
            return
        mat = _encode_seq_batch(seqs)
        gpos, n_hit = _map_batch_kmers(mat, index, seed_offsets)
        mapped_any += n_hit
        hits = gpos[gpos >= 0]
        if hits.size == 0:
            return
        cidxs, locals_bp = genome.locate(hits)
        for cidx_val in np.unique(cidxs):
            chrom = cidx_to_chrom.get(int(cidx_val))
            if chrom is None or bins[chrom].size == 0:
                continue
            sel = cidxs == cidx_val
            b_idx = np.clip(locals_bp[sel] // bin_size, 0, bins[chrom].size - 1)
            np.add.at(bins[chrom], b_idx, 1.0)
            mapped_autosomal += int(b_idx.size)

    batch: list[bytes] = []
    with opener(r1_path, "rb") as handle:
        while max_reads is None or total_reads < max_reads:
            hdr = handle.readline()
            if not hdr:
                break
            seq = handle.readline().strip()
            plus = handle.readline()
            qual = handle.readline()
            if not (seq and plus and qual):
                break
            total_reads += 1
            batch.append(seq)
            if len(batch) >= batch_size:
                _flush(batch)
                batch = []
        _flush(batch)

    return bins, {
        "total_reads": total_reads,
        "mapped_reads": mapped_any,
        "mapped_autosomal_reads": mapped_autosomal,
    }


def _select_input_mode(
    inputs: Sequence[CallerInput],
    requested: str,
) -> str:
    if requested not in VALID_INPUT_MODES:
        raise ValueError(
            f"Unknown input_mode {requested!r}; expected one of {sorted(VALID_INPUT_MODES)}"
        )
    if requested != "auto":
        return requested

    if inputs and all(ci.wx_npz_path is not None and ci.wx_npz_path.is_file() for ci in inputs):
        return "wx_npz"
    if (
        inputs
        and shutil.which("samtools") is not None
        and all(ci.bam_path is not None and ci.bam_path.is_file() for ci in inputs)
    ):
        return "bam"
    if inputs and all(ci.r1_path is not None and ci.r1_path.is_file() for ci in inputs):
        return "fastq_kmer"

    raise FileNotFoundError(
        "Could not auto-select a complete input backend (wx_npz, bam+samtools, or fastq_kmer) "
        "for all manifest samples."
    )


def run_zscore_baseline(
    manifest: Manifest,
    *,
    work_root: str | Path,
    output_path: str | Path | None = None,
    bin_size: int = DEFAULT_BIN_SIZE,
    gc_correct: bool = True,
    input_mode: str = "auto",
    genome: Any | None = None,
    reference_fasta: str | Path | None = None,
    max_reads_per_sample: int | None = None,
) -> CallerRunOutput:
    """Run the strictly label-blind reference Z-score & bin-counting baseline."""
    root = Path(work_root)
    blinded_inputs = build_blinded_inputs(manifest, root)
    panel_inputs = [ci for ci in blinded_inputs if ci.role == "reference_panel"]
    test_inputs = [ci for ci in blinded_inputs if ci.role == "test"]
    if not panel_inputs:
        raise ValueError("Manifest contains no role == 'reference_panel' samples.")

    backend = _select_input_mode(blinded_inputs, input_mode)

    resolved_genome: Any | None = None
    kmer_index: _KmerIndex | None = None
    bin_gc: dict[str, np.ndarray] | None = None

    if backend == "fastq_kmer":
        resolved_genome = _resolve_genome(manifest, root, genome, reference_fasta)
        kmer_index = _build_kmer_index(resolved_genome, kmer_size=KMER_SIZE, step=KMER_STEP)
        if gc_correct:
            bin_gc = _compute_genome_bin_gc(resolved_genome, bin_size)
    elif gc_correct and (genome is not None or reference_fasta is not None):
        resolved_genome = _resolve_genome(manifest, root, genome, reference_fasta)
        bin_gc = _compute_genome_bin_gc(resolved_genome, bin_size)

    panel_counts: dict[str, dict[str, np.ndarray]] = {}
    test_counts: dict[str, dict[str, np.ndarray]] = {}
    sample_timings: dict[str, float] = {}
    sample_read_stats: dict[str, dict[str, int]] = {}

    def _bin_one(ci: CallerInput) -> dict[str, np.ndarray]:
        t0 = time.perf_counter()
        if backend == "wx_npz":
            if ci.wx_npz_path is None:
                raise FileNotFoundError(f"wx_npz_path missing for {ci.sample_id}")
            counts = _load_wx_npz_bins(ci.wx_npz_path)
            rstats: dict[str, int] = {}
        elif backend == "bam":
            if ci.bam_path is None:
                raise FileNotFoundError(f"bam_path missing for {ci.sample_id}")
            counts, rstats = _bin_bam_samtools(ci.bam_path, bin_size)
        elif backend == "fastq_kmer":
            if ci.r1_path is None:
                raise FileNotFoundError(f"r1_path missing for {ci.sample_id}")
            assert kmer_index is not None
            counts, rstats = _bin_fastq_kmer(
                ci.r1_path,
                kmer_index,
                bin_size=bin_size,
                seed_offsets=DEFAULT_SEED_OFFSETS,
                max_reads=max_reads_per_sample,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        sample_timings[ci.sample_id] = time.perf_counter() - t0
        sample_read_stats[ci.sample_id] = rstats
        return counts

    for ci in panel_inputs:
        panel_counts[ci.sample_id] = _bin_one(ci)
    for ci in test_inputs:
        test_counts[ci.sample_id] = _bin_one(ci)

    t_score0 = time.perf_counter()
    computed = compute_zscores_from_bin_counts(
        panel_counts,
        test_counts,
        bin_gc=bin_gc,
        gc_correct=gc_correct,
    )
    score_per_sample = (time.perf_counter() - t_score0) / max(1, len(test_inputs))

    predictions: list[CallerPrediction] = []
    for item in computed["results"]:
        sid = str(item["sample_id"])
        zscores = item["zscores"]
        call, top_chrom, top_z = decide_call(zscores, euploid_z_max=EUPLOID_Z_MAX)
        clean_z = {
            c: float(zscores[c])
            for c in AUTOSOMES
            if c in zscores and math.isfinite(float(zscores[c]))
        }
        details: dict[str, Any] = {
            "robust_z": item["robust_z"],
            "chrom_ratios": item["chrom_ratios"],
            "total_active_reads": item["total_active_reads"],
            "chrom_active_reads": item["chrom_active_reads"],
            "gc_corrected": item["gc_corrected"],
        }
        if sample_read_stats.get(sid):
            details["read_mapping"] = sample_read_stats[sid]

        predictions.append(
            CallerPrediction(
                sample_id=sid,
                caller=CALLER_NAME,
                call=call,
                zscores=clean_z,
                target_z=reported_target_z(zscores),
                top_chrom=top_chrom,
                top_z=top_z,
                input_source=backend,
                runtime_seconds=round(sample_timings.get(sid, 0.0) + score_per_sample, 4),
                details=details,
            )
        )

    params: dict[str, Any] = {
        "bin_size": int(bin_size),
        "gc_correct_requested": bool(gc_correct),
        "gc_correct_applied": bool(computed["gc_corrected"]),
        "n_gc_bins": int(computed["n_gc_bins"]),
        "input_mode_requested": input_mode,
        "input_backend": backend,
        "max_reads_per_sample": max_reads_per_sample,
        "euploid_z_max": EUPLOID_Z_MAX,
        "active_bins_total": int(computed["active_bins_total"]),
        "panel_stats": computed["panel_stats"],
        "math_summary": (
            "Drop bins with zero reference-panel median (or non-finite GC); "
            "optional 20-quantile per-sample GC normalization; autosomal representation "
            "r[i,c] = active_reads[i,c] / sum(active_reads[i,1..22]); "
            "Z[i,c] = (r[i,c] - mean_panel[c]) / sd_panel[c] (ddof=1)."
        ),
    }
    if backend == "fastq_kmer":
        params["kmer_size"] = KMER_SIZE
        params["kmer_step"] = KMER_STEP
        params["seed_offsets"] = list(DEFAULT_SEED_OFFSETS)
        params["n_unique_index_kmers"] = int(kmer_index.keys.size) if kmer_index else 0

    output = CallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="completed",
        call_rule=CALL_RULE_ID,
        input_source=backend,
        reference_panel_ids=[ci.sample_id for ci in panel_inputs],
        parameters=params,
        generated_at_utc=_utc_now(),
        predictions=predictions,
    )
    if output_path is not None:
        save_caller_output(output, output_path)
    return output

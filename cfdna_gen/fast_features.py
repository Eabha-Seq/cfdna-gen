"""
FASTQ-level fast 862-feature extractor (dev-only, no alignment required).

Computes the exact same 862-dim cfDNA fragmentomics feature vector as the BAM
extractor (`step6_promote_v25.py` L284-444) directly from rendered FASTQ reads
(plus optional truth sidecar for strand stratification and coordinate-order
striding matching coordinate-sorted BAMs).

Blocks in the 862-dim vector:
  - `end4`:      [0:256]   (256) 5' 4-mer end motifs
  - `posbase`:   [256:456] (200) 50 x 4 positional base composition
  - `gc_hist`:   [456:507] (51)  GC count histogram over first 50 bp
  - `kmer4`:     [507:763] (256) internal sliding 4-mers over first 50 bp
  - `end_dinuc`: [763:859] (96)  6 x 16 cleavage-boundary dinucleotides (0..6)
  - `misc`:      [859:862] (3)   hp>=8, hp>=12, dup32
  - `full862`:   [0:862]   (862) full feature vector
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .calibrate import compute_feature_vector
from .genome import _ASCII_TO_CODE

FEATURE_BLOCK_SLICES: Dict[str, Tuple[int, int]] = {
    "end4": (0, 256),
    "posbase": (256, 456),
    "gc_hist": (456, 507),
    "kmer4": (507, 763),
    "end_dinuc": (763, 859),
    "misc": (859, 862),
    "full862": (0, 862),
}


def _open_maybe_gz_rb(path: Path):
    return gzip.open(path, "rb") if path.name.endswith(".gz") else open(path, "rb")


def read_truth_sidecar(
    truth_path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read `(chrom_id_int32, pos0_int64, is_plus_bool)` from a v2 truth sidecar.

    Handles both uncompressed `.truth.tsv` and multi-member `.truth.tsv.gz`.
    """
    p = Path(truth_path)
    chrom_map: Dict[str, int] = {}
    chrom_ids = []
    pos0_list = []
    strand_list = []
    with _open_maybe_gz_rb(p) as fh:
        for raw in fh:
            if not raw or raw.startswith(b"read_id\t"):
                continue
            parts = raw.rstrip(b"\r\n").split(b"\t")
            if len(parts) < 5:
                continue
            c = parts[1].decode("ascii")
            cid = chrom_map.get(c)
            if cid is None:
                cid = len(chrom_map)
                chrom_map[c] = cid
            chrom_ids.append(cid)
            pos0_list.append(int(parts[2]))
            strand_list.append(parts[4] == b"+")
    return (
        np.asarray(chrom_ids, dtype=np.int32),
        np.asarray(pos0_list, dtype=np.int64),
        np.asarray(strand_list, dtype=bool),
    )


def read_fastq_prefix_codes(
    fastq_path: Union[str, Path],
    k: int = 50,
    max_reads: Optional[int] = None,
    stride: int = 1,
) -> Tuple[np.ndarray, int]:
    """Read first `k` bases of every `stride`-th read in a FASTQ(.gz) into `[M, k]` uint8 codes.

    FASTQ reads are already in sequenced 5'->3' orientation, matching the BAM
    extractor after it reverse-complements reverse-mapped alignments back to
    original read orientation.

    Returns `(codes_uint8[M, k], total_reads_seen)`.
    """
    p = Path(fastq_path)
    chunks = []
    buf = []
    total_reads = 0
    kept = 0
    step = max(1, int(stride))
    cap = None if max_reads is None else int(max_reads)

    with _open_maybe_gz_rb(p) as fh:
        while True:
            h = fh.readline()
            if not h:
                break
            seq = fh.readline()
            fh.readline()
            fh.readline()
            if not seq:
                break
            idx = total_reads
            total_reads += 1
            if (idx % step) != 0:
                continue
            if cap is not None and kept >= cap:
                continue
            seq_s = seq.rstrip(b"\r\n")
            if len(seq_s) < k:
                continue
            buf.append(seq_s[:k])
            kept += 1
            if len(buf) >= 100_000:
                raw_block = np.frombuffer(b"".join(buf), dtype=np.uint8).reshape(len(buf), k)
                chunks.append(_ASCII_TO_CODE[raw_block])
                buf.clear()

    if buf:
        raw_block = np.frombuffer(b"".join(buf), dtype=np.uint8).reshape(len(buf), k)
        chunks.append(_ASCII_TO_CODE[raw_block])
        buf.clear()

    if not chunks:
        return np.empty((0, k), dtype=np.uint8), total_reads
    return np.vstack(chunks), total_reads


def extract_features_from_rendered(
    r1_codes: np.ndarray,
    *,
    strand: Optional[np.ndarray] = None,
    chrom_ids: Optional[np.ndarray] = None,
    pos0: Optional[np.ndarray] = None,
    max_reads: int = 500_000,
    k: int = 50,
    sort_by_coord: bool = True,
    compute_strand_split: bool = False,
) -> Dict[str, Any]:
    """Compute the 862-dim feature vector from rendered `[N, >=k]` uint8 R1 codes.

    Parameters
    ----------
    r1_codes:
        `[N, L]` uint8 array (`A=0, C=1, G=2, T=3, N=4`) in sequenced 5'->3'
        orientation (exact FASTQ orientation; matches BAM extractor after RC
        of reverse-mapped reads).
    strand:
        Optional `[N]` bool array (`True` = `+`, `False` = `-`) from truth.
        Used for strand diagnostics (`compute_strand_split=True`) and strand
        balance verification.
    chrom_ids, pos0:
        Optional `[N]` integer coordinate arrays from truth. When
        `sort_by_coord=True` and both are provided, reads are ordered by
        `(chrom_id, pos0)` prior to striding (`stride = max(1, N // 510_000)`),
        reproducing coordinate-sorted BAM striding semantics (important for
        `dup32`, feature index 861).
    max_reads:
        Maximum N-free reads fed into `compute_feature_vector` (default 500,000,
        matching `step6_promote_v25.py`).
    k:
        Prefix length (default 50).
    """
    arr = np.asarray(r1_codes, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] < k:
        raise ValueError(f"Expected 2D array with >= {k} cols, got shape {arr.shape}")
    n_total = int(arr.shape[0])
    if n_total == 0:
        raise ValueError("Empty r1_codes array")

    order: Optional[np.ndarray] = None
    if sort_by_coord and chrom_ids is not None and pos0 is not None:
        c_arr = np.asarray(chrom_ids, dtype=np.int64)
        p_arr = np.asarray(pos0, dtype=np.int64)
        if len(c_arr) != n_total or len(p_arr) != n_total:
            raise ValueError(
                f"Coordinate length mismatch: r1={n_total}, chrom_ids={len(c_arr)}, pos0={len(p_arr)}"
            )
        # Lexicographic sort key: (chrom_id, pos0)
        key = (c_arr << np.int64(32)) | np.clip(p_arr, 0, (1 << 32) - 1)
        order = np.argsort(key, kind="mergesort")

    # Ceil stride guarantees full-span coverage across 100% of reads (no tail truncation).
    stride_500k = max(1, (n_total + max_reads - 1) // max_reads)
    if order is not None:
        sel = order[::stride_500k]
    else:
        sel = np.arange(0, n_total, stride_500k, dtype=np.int64)

    sub = arr[sel, :k]
    valid = (sub < 4).all(axis=1)
    sub_v = sub[valid]
    if len(sub_v) > max_reads:
        sub_v = sub_v[:max_reads]
        sel_v = sel[valid][:max_reads]
    else:
        sel_v = sel[valid]

    feat862 = compute_feature_vector(sub_v, k=k)
    idx_200 = np.linspace(0, len(sub_v) - 1, min(200_000, len(sub_v)), dtype=np.int64)
    dup32_200k = float(compute_feature_vector(sub_v[idx_200], k=k)[861])

    out: Dict[str, Any] = {
        "n_total": n_total,
        "n_used_500k": int(len(sub_v)),
        "stride_500k": int(stride_500k),
        "feat862": feat862,
        "dup32_500k": float(feat862[861]),
        "dup32_200k_gw": dup32_200k,
    }
    if strand is not None:
        st_arr = np.asarray(strand, dtype=bool)
        if len(st_arr) != n_total:
            raise ValueError(f"Strand length mismatch: r1={n_total}, strand={len(st_arr)}")
        st_sub = st_arr[sel_v]
        out["plus_strand_frac"] = float(st_sub.mean()) if len(st_sub) > 0 else float("nan")
        if compute_strand_split and st_sub.any() and (~st_sub).any():
            out["feat862_plus"] = compute_feature_vector(sub_v[st_sub], k=k)
            out["feat862_minus"] = compute_feature_vector(sub_v[~st_sub], k=k)
    return out


def extract_features_from_fastq(
    r1_fastq_path: Union[str, Path],
    truth_path: Optional[Union[str, Path]] = None,
    *,
    max_reads: int = 500_000,
    k: int = 50,
    sort_by_coord: bool = True,
    compute_strand_split: bool = False,
) -> Dict[str, Any]:
    """Compute the 862-dim feature vector directly from FASTQ(.gz) + optional truth sidecar.

    Zero alignment required. When `truth_path` is supplied and `sort_by_coord=True`,
    striding follows coordinate order `(chrom, pos0)` matching coordinate-sorted BAMs.
    """
    r1_codes, n_total = read_fastq_prefix_codes(r1_fastq_path, k=k, max_reads=None, stride=1)
    if n_total == 0 or len(r1_codes) == 0:
        raise ValueError(f"No readable sequences found in {r1_fastq_path}")

    chrom_ids: Optional[np.ndarray] = None
    pos0: Optional[np.ndarray] = None
    strand: Optional[np.ndarray] = None
    if truth_path is not None:
        chrom_ids, pos0, strand = read_truth_sidecar(truth_path)
        if len(strand) != len(r1_codes):
            raise ValueError(
                f"FASTQ read count ({len(r1_codes)}) != truth row count ({len(strand)})"
            )

    return extract_features_from_rendered(
        r1_codes,
        strand=strand,
        chrom_ids=chrom_ids,
        pos0=pos0,
        max_reads=max_reads,
        k=k,
        sort_by_coord=sort_by_coord,
        compute_strand_split=compute_strand_split,
    )

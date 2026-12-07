"""
M1 exact 6-mer 5'-end context calibration and proposal matching.

Builds the proposal 6-mer distribution by running the engine's own dosage +
read-centric SE (or PE) proposal — guaranteeing the exact same base measure as
generation (no uniform random windows, no fixed +166 offset) — and fits the
4,096-entry 6-mer acceptance table as the exact `P_real(6mer) / P_proposal(6mer)`
density ratio.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .engine import FastCfDNAEngine, _ExactDosageSampler
from .genome import COMPLEMENT_LUT, _ASCII_TO_CODE
from .hooks import ConditionHooks

N_END6 = 4096


def encode_end6(b6: np.ndarray) -> np.ndarray:
    """Encode N-free `[N, 6]` uint8 base array (`A=0, C=1, G=2, T=3`) into `0..4095`."""
    arr = np.asarray(b6, dtype=np.int32)
    return (
        (arr[:, 0] << 10)
        | (arr[:, 1] << 8)
        | (arr[:, 2] << 6)
        | (arr[:, 3] << 4)
        | (arr[:, 4] << 2)
        | arr[:, 5]
    )


def extract_sequences_end6_counts(r1_codes: np.ndarray, k_valid: int = 50) -> np.ndarray:
    """Count 5' 6-mers (`0..5`) over N-free `[N, >=k_valid]` sequenced-orientation reads."""
    arr = np.asarray(r1_codes, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] < max(6, k_valid):
        raise ValueError(f"Expected 2D array with >= {max(6, k_valid)} cols, got shape {arr.shape}")
    valid = (arr[:, :k_valid] < 4).all(axis=1)
    if not valid.any():
        return np.zeros(N_END6, dtype=np.int64)
    k6 = encode_end6(arr[valid, :6])
    return np.bincount(k6, minlength=N_END6).astype(np.int64)


def _extract_one_bam_end6(args: Tuple[str, Optional[int], int]) -> np.ndarray:
    import pysam

    bam_path, max_reads_per_bam, k_valid = args
    counts = np.zeros(N_END6, dtype=np.int64)
    with pysam.AlignmentFile(bam_path, "rb", threads=2) as af:
        stride = 1
        if max_reads_per_bam is not None and max_reads_per_bam > 0:
            total_approx = max(1, int(af.mapped + af.unmapped))
            stride = max(1, (total_approx + max_reads_per_bam - 1) // max_reads_per_bam)

        buf = []
        tot = 0
        kept = 0
        for r in af.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                continue
            idx = tot
            tot += 1
            if stride > 1 and (idx % stride) != 0:
                continue
            if max_reads_per_bam is not None and kept >= max_reads_per_bam:
                break
            s = r.query_sequence
            if s is None or len(s) < k_valid:
                continue
            arr = _ASCII_TO_CODE[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
            if (not r.is_unmapped) and r.is_reverse:
                arr = COMPLEMENT_LUT[arr[::-1]]
            if not (arr[:k_valid] < 4).all():
                continue
            buf.append(arr[:6])
            kept += 1
            if len(buf) >= 200_000:
                counts += np.bincount(encode_end6(np.vstack(buf)), minlength=N_END6)
                buf.clear()
        if buf:
            counts += np.bincount(encode_end6(np.vstack(buf)), minlength=N_END6)
            buf.clear()
    return counts


def extract_bam_end6_counts(
    bam_paths: Sequence[Union[str, Path]],
    *,
    max_reads_per_bam: Optional[int] = None,
    k_valid: int = 50,
    workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequenced 5' 6-mer (`0..5`) counts across calibration BAM files.

    Uses the exact same primary-read orientation (reverse-complementing mapped
    reverse reads back to sequenced 5'->3' FASTQ orientation) and N-free
    first-`k_valid` validity mask as `compute_feature_vector`.

    Returns `(per_bam_counts[S, 4096], pooled_counts[4096])`.
    """
    paths = [str(Path(p)) for p in bam_paths]
    if not paths:
        raise ValueError("bam_paths must be non-empty")
    tasks = [(p, max_reads_per_bam, int(k_valid)) for p in paths]
    n_w = min(max(1, int(workers)), len(tasks))
    if n_w == 1:
        rows = [_extract_one_bam_end6(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            rows = list(ex.map(_extract_one_bam_end6, tasks))
    per_bam = np.vstack(rows).astype(np.int64)
    return per_bam, per_bam.sum(axis=0).astype(np.int64)


def build_proposal_end6_counts(
    engine: FastCfDNAEngine,
    *,
    hooks: Optional[ConditionHooks] = None,
    n_proposals: int = 10_000_000,
    seed: int = 42,
    enable_latents: bool = False,
    chunk_size: int = 500_000,
    k_valid: int = 50,
) -> np.ndarray:
    """Build the 6-mer proposal count table by running `engine`'s own dosage proposal.

    Matches the exact base measure of `FastCfDNAEngine._plan_contributor_np`:
    same `_ExactDosageSampler` (bin weights, contig margins, female chrY floor,
    contributor mix), read-centric SE sampling (no fixed +166 offset, no uniform
    windows), and exact N-free `k_valid`-bp validity mask.
    """
    if hooks is None:
        hooks = ConditionHooks.euploid()
    hooks.validate()
    contribs = engine._prepare_maternal_carriers(hooks)
    counts = engine._allocate_counts(int(n_proposals), contribs)

    rng = np.random.default_rng(seed)
    p = engine.profile
    bin_scales = p.sample_bin_scales(rng, enable_latents=enable_latents)
    dosages = [
        _ExactDosageSampler(
            engine.genome, c, p, female_chry_floor=p.female_chry_floor, bin_scale_by_contig=bin_scales
        )
        for c in contribs
    ]

    genome = engine.genome.codes
    total_len = engine.genome.total_length
    read_centric_se = not bool(p.paired)
    pos_idx_k = np.arange(int(k_valid), dtype=np.int64)[None, :]
    prop_counts = np.zeros(N_END6, dtype=np.int64)

    for idx, (c, cnt, dosage) in enumerate(zip(contribs, counts, dosages)):
        if cnt <= 0:
            continue
        c_rng = np.random.default_rng(seed + idx * 7919)
        lv, lcdf = engine._length_cdf(c.length_profile)
        done = 0
        while done < cnt:
            m = min(int(chunk_size), cnt - done)
            done += m
            pos = dosage.propose_np(m, c_rng)
            st = c_rng.integers(0, 2, size=m, dtype=np.uint8).astype(bool)
            if read_centric_se:
                p5 = pos
            else:
                fl = lv[np.minimum(np.searchsorted(lcdf, c_rng.random(m)), len(lv) - 1)].astype(np.int64)
                p5 = np.where(st, pos, np.clip(pos + fl - 1, 0, total_len - 1))
            step = np.where(st, 1, -1)
            idx_k = np.clip(p5[:, None] + step[:, None] * pos_idx_k, 0, total_len - 1)
            raw = genome[idx_k]
            x = np.where(st[:, None], raw, COMPLEMENT_LUT[raw])
            ok = (x < 4).all(axis=1)
            if ok.any():
                prop_counts += np.bincount(encode_end6(x[ok, :6]), minlength=N_END6)

    return prop_counts


def fit_end6_table(
    real_counts: np.ndarray,
    proposal_counts: np.ndarray,
    *,
    pseudocount: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit exact 6-mer acceptance weights `w[k] = P_real(k) / P_proposal(k)`.

    Zeroes out any 6-mer absent from the proposal (`proposal_counts == 0`) so
    unreachable contexts never inflate `max(w)`.
    """
    rc = np.asarray(real_counts, dtype=np.float64)
    pc = np.asarray(proposal_counts, dtype=np.float64)
    if rc.shape != (N_END6,) or pc.shape != (N_END6,):
        raise ValueError(f"Expected (4096,) arrays, got real={rc.shape}, proposal={pc.shape}")
    if np.any(rc < 0) or np.any(pc < 0):
        raise ValueError("Counts must be non-negative")
    if float(rc.sum()) <= 0.0 or float(pc.sum()) <= 0.0:
        raise ValueError("real_counts and proposal_counts must have positive total counts")

    alpha = float(pseudocount)
    present = pc > 0.0
    n_present = int(present.sum())
    if n_present == 0:
        raise ValueError("No 6-mer contexts present in proposal")

    p_real = np.zeros(N_END6, dtype=np.float64)
    p_prop = np.zeros(N_END6, dtype=np.float64)
    p_real[present] = (rc[present] + alpha) / (float(rc[present].sum()) + n_present * alpha)
    p_prop[present] = (pc[present] + alpha) / (float(pc[present].sum()) + n_present * alpha)

    weights = np.zeros(N_END6, dtype=np.float64)
    weights[present] = p_real[present] / p_prop[present]
    w_max = float(weights.max())
    if w_max <= 0.0:
        raise ValueError("Fitted 6-mer weight table has max <= 0")

    expected_acc = float(np.sum(p_prop[present] * weights[present]) / w_max)
    diag: Dict[str, Any] = {
        "n_contexts_total": N_END6,
        "n_contexts_present": n_present,
        "pseudocount": alpha,
        "real_total": int(rc.sum()),
        "proposal_total": int(pc.sum()),
        "real_min_present": int(rc[present].min()),
        "real_median_present": float(np.median(rc[present])),
        "proposal_min_present": int(pc[present].min()),
        "proposal_median_present": float(np.median(pc[present])),
        "w_min_present": round(float(weights[present].min()), 6),
        "w_median_present": round(float(np.median(weights[present])), 6),
        "w_max": round(w_max, 6),
        "expected_exact_accept_rate": round(expected_acc, 6),
    }
    return weights, diag

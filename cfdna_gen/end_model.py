"""
M1/M2 exact 6-mer/7-mer 5'-end context and GC x CpG composition calibration.

Builds proposal distributions by running the engine's own dosage + read-centric
SE (or PE) proposal — and, when pools are active, exact pool proposals for
`repeat_pool`, `low_mapq_pool`, `unmapped`, and `pileup_starts` — guaranteeing
the exact same base measure as generation (no uniform random windows, no fixed
+166 offset).

Fits exact acceptance tables:
  - M1: 6-mer (`4,096`, bases `0..5`) `P_real / P_proposal`
  - M2.0: 7-mer (`16,384`, bases `0..6`) `P_real / P_proposal`
  - M2.1/M2.2: joint `(end7 x GC x CpG)` mixture-aware IPF producing a single
    combined weight `W(x) = w_end7[k7(x)] * w_comp[gb(x), cb(x)]` and a single
    exact combinatorial upper bound `W_max_true` (zero quantile capping).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .engine import FastCfDNAEngine, _ExactDosageSampler, _rand_human_dinuc_np
from .genome import COMPLEMENT_LUT, _ASCII_TO_CODE
from .hooks import ConditionHooks

N_END6 = 4096
N_END7 = 16384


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


def encode_end7(b7: np.ndarray) -> np.ndarray:
    """Encode N-free `[N, 7]` uint8 base array (`A=0, C=1, G=2, T=3`) into `0..16383`."""
    arr = np.asarray(b7, dtype=np.int32)
    return (
        (arr[:, 0] << 12)
        | (arr[:, 1] << 10)
        | (arr[:, 2] << 8)
        | (arr[:, 3] << 6)
        | (arr[:, 4] << 4)
        | (arr[:, 5] << 2)
        | arr[:, 6]
    )


def compute_comp_bin_index(
    x50: np.ndarray,
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned `(gc_bin, cpg_bin, flat_idx)` over the first 50 bp `[N, >=50]`."""
    arr = np.asarray(x50, dtype=np.uint8)[:, :50]
    gc = ((arr == 1) | (arr == 2)).sum(axis=1, dtype=np.int32)
    cpg = ((arr[:, :-1] == 1) & (arr[:, 1:] == 2)).sum(axis=1, dtype=np.int32)
    gb = np.clip(gc, int(gc_min), int(gc_max)) - int(gc_min)
    cb = np.minimum(cpg, int(cpg_max))
    n_cpg = int(cpg_max) + 1
    return gb, cb, gb * n_cpg + cb


def compute_exact_combined_max(
    w_end: Optional[np.ndarray],
    w_comp: Optional[np.ndarray],
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
) -> Tuple[Optional[np.ndarray], float]:
    """Compute exact combinatorial upper bound `W_max_true` over ALL 4^50 ACGT 50-mers.

    Returns `(m_comp_by_end, w_max_true)` where:
      - When both `w_end` (size 4096 or 16384) and `w_comp` (shape `(n_gc, n_cpg)`)
        are provided: `m_comp_by_end[k]` is the exact maximum of `w_comp[gb, cb]`
        over all `(gb, cb)` combinatorially compatible with prefix `k` of length
        `k_end in {6, 7}`, and `w_max_true = max_k (w_end[k] * m_comp_by_end[k])`.
      - Guarantees `w_end[k(x)] * w_comp[gb(x), cb(x)] <= w_max_true` for EVERY
        possible 50-bp ACGT string with zero quantile clipping.
    """
    has_end = w_end is not None and len(w_end) > 0
    has_comp = w_comp is not None and np.asarray(w_comp).size > 0
    if not has_end and not has_comp:
        return None, 0.0

    if has_end:
        we = np.asarray(w_end, dtype=np.float64)
        n_end = len(we)
        if n_end == N_END7:
            k_end = 7
        elif n_end == N_END6:
            k_end = 6
        else:
            raise ValueError(f"w_end must have length 4096 or 16384, got {n_end}")
        if not np.all(np.isfinite(we)) or np.any(we < 0.0):
            raise ValueError("w_end must be finite and non-negative")
    else:
        we = None
        n_end = 0
        k_end = 0

    if not has_comp:
        assert we is not None
        w_max = float(we.max())
        if w_max <= 0.0:
            raise ValueError("w_end must have max > 0")
        return np.ones(n_end, dtype=np.float64), w_max

    wc = np.asarray(w_comp, dtype=np.float64)
    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    if wc.shape != (n_gc, n_cpg):
        raise ValueError(f"w_comp must have shape {(n_gc, n_cpg)}, got {wc.shape}")
    if not np.all(np.isfinite(wc)) or np.any(wc < 0.0):
        raise ValueError("w_comp must be finite and non-negative")

    if not has_end:
        w_max = float(wc.max())
        if w_max <= 0.0:
            raise ValueError("w_comp must have max > 0")
        return None, w_max

    assert we is not None
    # Exact GC count and CpG count inside the prefix of length k_end
    ks = np.arange(n_end, dtype=np.int32)
    b_cols = [(ks >> (2 * (k_end - 1 - pos))) & 3 for pos in range(k_end)]
    k_gc = np.zeros(n_end, dtype=np.int32)
    for bc in b_cols:
        k_gc += ((bc == 1) | (bc == 2)).astype(np.int32)
    k_cpg = np.zeros(n_end, dtype=np.int32)
    for pos in range(k_end - 1):
        k_cpg += ((b_cols[pos] == 1) & (b_cols[pos + 1] == 2)).astype(np.int32)

    rem_bp = 50 - k_end
    m_comp = np.zeros(n_end, dtype=np.float64)
    for g_k in range(k_end + 1):
        g_lo_b = min(n_gc - 1, max(0, g_k - int(gc_min)))
        g_hi_b = max(0, min(n_gc - 1, g_k + rem_bp - int(gc_min)))
        for c_k in range(k_end // 2 + 1):
            c_lo_b = min(c_k, int(cpg_max))
            mask = (k_gc == g_k) & (k_cpg == c_k)
            if mask.any():
                m_comp[mask] = float(wc[g_lo_b : g_hi_b + 1, c_lo_b:].max())

    w_max_true = float((we * m_comp).max())
    if w_max_true <= 0.0:
        raise ValueError("Combined (w_end * w_comp) table has zero maximum weight")
    return m_comp, w_max_true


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


def extract_sequences_end7_counts(r1_codes: np.ndarray, k_valid: int = 50) -> np.ndarray:
    """Count 5' 7-mers (`0..6`) over N-free `[N, >=k_valid]` sequenced-orientation reads."""
    arr = np.asarray(r1_codes, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] < max(7, k_valid):
        raise ValueError(f"Expected 2D array with >= {max(7, k_valid)} cols, got shape {arr.shape}")
    valid = (arr[:, :k_valid] < 4).all(axis=1)
    if not valid.any():
        return np.zeros(N_END7, dtype=np.int64)
    k7 = encode_end7(arr[valid, :7])
    return np.bincount(k7, minlength=N_END7).astype(np.int64)


def extract_sequences_end7_comp_joint(
    r1_codes: np.ndarray,
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    k_valid: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract joint `(16384, n_comp)`, marginal `end7 (16384,)`, and `comp (n_gc, n_cpg)` counts."""
    arr = np.asarray(r1_codes, dtype=np.uint8)
    k_need = max(50, int(k_valid))
    if arr.ndim != 2 or arr.shape[1] < k_need:
        raise ValueError(f"Expected 2D array with >= {k_need} cols, got shape {arr.shape}")
    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    n_comp = n_gc * n_cpg
    valid = (arr[:, :k_valid] < 4).all(axis=1)
    if not valid.any():
        return (
            np.zeros((N_END7, n_comp), dtype=np.int64),
            np.zeros(N_END7, dtype=np.int64),
            np.zeros((n_gc, n_cpg), dtype=np.int64),
        )
    sub = arr[valid, :50]
    k7 = encode_end7(sub[:, :7]).astype(np.int64)
    _, _, cb = compute_comp_bin_index(sub, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    joint_idx = k7 * n_comp + cb.astype(np.int64)
    joint = np.bincount(joint_idx, minlength=N_END7 * n_comp).reshape(N_END7, n_comp).astype(np.int64)
    return joint, joint.sum(axis=1), joint.sum(axis=0).reshape(n_gc, n_cpg)


def _extract_one_bam_endk(args: Tuple[str, Optional[int], int, int]) -> np.ndarray:
    import pysam

    bam_path, max_reads_per_bam, k_valid, k_end = args
    n_bins = N_END7 if k_end == 7 else N_END6
    enc_fn = encode_end7 if k_end == 7 else encode_end6
    counts = np.zeros(n_bins, dtype=np.int64)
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
            buf.append(arr[:k_end])
            kept += 1
            if len(buf) >= 200_000:
                counts += np.bincount(enc_fn(np.vstack(buf)), minlength=n_bins)
                buf.clear()
        if buf:
            counts += np.bincount(enc_fn(np.vstack(buf)), minlength=n_bins)
            buf.clear()
    return counts


def extract_bam_end6_counts(
    bam_paths: Sequence[Union[str, Path]],
    *,
    max_reads_per_bam: Optional[int] = None,
    k_valid: int = 50,
    workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequenced 5' 6-mer (`0..5`) counts across calibration BAM files."""
    paths = [str(Path(p)) for p in bam_paths]
    if not paths:
        raise ValueError("bam_paths must be non-empty")
    tasks = [(p, max_reads_per_bam, int(k_valid), 6) for p in paths]
    n_w = min(max(1, int(workers)), len(tasks))
    if n_w == 1:
        rows = [_extract_one_bam_endk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            rows = list(ex.map(_extract_one_bam_endk, tasks))
    per_bam = np.vstack(rows).astype(np.int64)
    return per_bam, per_bam.sum(axis=0).astype(np.int64)


def extract_bam_end7_counts(
    bam_paths: Sequence[Union[str, Path]],
    *,
    max_reads_per_bam: Optional[int] = None,
    k_valid: int = 50,
    workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequenced 5' 7-mer (`0..6`) counts across calibration BAM files."""
    paths = [str(Path(p)) for p in bam_paths]
    if not paths:
        raise ValueError("bam_paths must be non-empty")
    tasks = [(p, max_reads_per_bam, int(k_valid), 7) for p in paths]
    n_w = min(max(1, int(workers)), len(tasks))
    if n_w == 1:
        rows = [_extract_one_bam_endk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            rows = list(ex.map(_extract_one_bam_endk, tasks))
    per_bam = np.vstack(rows).astype(np.int64)
    return per_bam, per_bam.sum(axis=0).astype(np.int64)


def _iter_engine_proposal_chunks(
    engine: FastCfDNAEngine,
    *,
    hooks: Optional[ConditionHooks],
    n_proposals: int,
    seed: int,
    enable_latents: bool,
    chunk_size: int,
    k_valid: int,
):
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
    k_ext = max(50, int(k_valid))
    pos_idx_k = np.arange(k_ext, dtype=np.int64)[None, :]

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
            ok = (x[:, :k_valid] < 4).all(axis=1)
            if ok.any():
                yield x[ok]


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
    """Build 6-mer proposal count table by running `engine`'s own dosage proposal."""
    prop_counts = np.zeros(N_END6, dtype=np.int64)
    for x in _iter_engine_proposal_chunks(
        engine,
        hooks=hooks,
        n_proposals=n_proposals,
        seed=seed,
        enable_latents=enable_latents,
        chunk_size=chunk_size,
        k_valid=k_valid,
    ):
        prop_counts += np.bincount(encode_end6(x[:, :6]), minlength=N_END6)
    return prop_counts


def build_proposal_end7_counts(
    engine: FastCfDNAEngine,
    *,
    hooks: Optional[ConditionHooks] = None,
    n_proposals: int = 10_000_000,
    seed: int = 42,
    enable_latents: bool = False,
    chunk_size: int = 500_000,
    k_valid: int = 50,
) -> np.ndarray:
    """Build 7-mer (`0..6`) proposal count table by running `engine`'s own dosage proposal."""
    prop_counts = np.zeros(N_END7, dtype=np.int64)
    for x in _iter_engine_proposal_chunks(
        engine,
        hooks=hooks,
        n_proposals=n_proposals,
        seed=seed,
        enable_latents=enable_latents,
        chunk_size=chunk_size,
        k_valid=k_valid,
    ):
        prop_counts += np.bincount(encode_end7(x[:, :7]), minlength=N_END7)
    return prop_counts


def build_proposal_end7_comp_joint(
    engine: FastCfDNAEngine,
    *,
    hooks: Optional[ConditionHooks] = None,
    n_proposals: int = 10_000_000,
    seed: int = 42,
    enable_latents: bool = False,
    chunk_size: int = 500_000,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    k_valid: int = 50,
) -> np.ndarray:
    """Build exact `(16384, n_comp)` empirical joint proposal counts from `engine`'s own proposal."""
    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    n_comp = n_gc * n_cpg
    joint = np.zeros((N_END7, n_comp), dtype=np.int64)
    for x in _iter_engine_proposal_chunks(
        engine,
        hooks=hooks,
        n_proposals=n_proposals,
        seed=seed,
        enable_latents=enable_latents,
        chunk_size=chunk_size,
        k_valid=k_valid,
    ):
        k7 = encode_end7(x[:, :7]).astype(np.int64)
        _, _, cb = compute_comp_bin_index(x, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
        joint += np.bincount(k7 * n_comp + cb.astype(np.int64), minlength=N_END7 * n_comp).reshape(N_END7, n_comp)
    return joint


def build_pool_end7_comp_joint(
    engine: FastCfDNAEngine,
    pool_name: str,
    *,
    n_proposals: int = 2_000_000,
    seed: int = 42,
    chunk_size: int = 500_000,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    k_valid: int = 50,
) -> np.ndarray:
    """Build exact `(16384, n_comp)` proposal matrix for a pool source.

    Supported `pool_name`:
      - `"repeat_pool"`: `profile.repeat_pool` (with `repeat_pool_weights` and `satellite_divergence_rate`)
      - `"low_mapq_pool"`: `profile.low_mapq_pool` (with `low_mapq_weights`)
      - `"unmapped"`: `_rand_human_dinuc_np` Markov-1 background
      - `"pileup"`: exact enumeration of all `2 * len(pileup_starts)` directed reads (float64 weighted)
    """
    from .engine import _TI_LUT_NP, _TV1_LUT_NP, _TV2_LUT_NP

    p = engine.profile
    rl = int(p.read_length)
    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    n_comp = n_gc * n_cpg

    if pool_name == "pileup":
        ps = np.asarray(getattr(p, "pileup_starts", np.zeros(0, dtype=np.int64)), dtype=np.int64)
        if len(ps) == 0:
            return np.zeros((N_END7, n_comp), dtype=np.float64)
        pw_raw = getattr(p, "pileup_weights", None)
        if pw_raw is not None and len(pw_raw) == len(ps) and float(np.sum(pw_raw)) > 0.0:
            pw = np.asarray(pw_raw, dtype=np.float64)
            pw = pw / pw.sum()
        else:
            pw = np.full(len(ps), 1.0 / len(ps), dtype=np.float64)
        total_len = engine.genome.total_length
        st_p = np.concatenate([np.ones(len(ps), dtype=bool), np.zeros(len(ps), dtype=bool)])
        p5_p = np.concatenate([ps, np.clip(ps + rl - 1, 0, total_len - 1)])
        step = np.where(st_p, 1, -1)
        idx = np.clip(p5_p[:, None] + step[:, None] * np.arange(50, dtype=np.int64)[None, :], 0, total_len - 1)
        raw = engine.genome.codes[idx]
        x = np.where(st_p[:, None], raw, COMPLEMENT_LUT[raw])
        w_base = np.concatenate([0.5 * pw, 0.5 * pw])
        ok = (x[:, :k_valid] < 4).all(axis=1)
        joint_f = np.zeros((N_END7, n_comp), dtype=np.float64)
        if ok.any():
            k7 = encode_end7(x[ok, :7]).astype(np.int64)
            _, _, cb = compute_comp_bin_index(x[ok], gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
            joint_f = np.bincount(
                k7 * n_comp + cb.astype(np.int64), weights=w_base[ok], minlength=N_END7 * n_comp
            ).reshape(N_END7, n_comp)
        return joint_f

    rng = np.random.default_rng(seed)
    joint = np.zeros((N_END7, n_comp), dtype=np.int64)
    if pool_name == "unmapped":
        done = 0
        while done < n_proposals:
            m = min(int(chunk_size), int(n_proposals) - done)
            done += m
            x = _rand_human_dinuc_np(m, max(50, k_valid), rng)
            k7 = encode_end7(x[:, :7]).astype(np.int64)
            _, _, cb = compute_comp_bin_index(x, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
            joint += np.bincount(k7 * n_comp + cb.astype(np.int64), minlength=N_END7 * n_comp).reshape(N_END7, n_comp)
        return joint

    if pool_name == "repeat_pool":
        pool = getattr(p, "repeat_pool", None)
        weights = getattr(p, "repeat_pool_weights", None)
        sat_div = float(getattr(p, "satellite_divergence_rate", 0.0))
    elif pool_name == "low_mapq_pool":
        pool = getattr(p, "low_mapq_pool", None)
        weights = getattr(p, "low_mapq_weights", None)
        sat_div = 0.0
    else:
        raise ValueError(f"Unknown pool_name={pool_name!r}")

    if pool is None or getattr(pool, "ndim", 0) != 2 or pool.shape[0] <= 0 or pool.shape[1] < rl:
        return joint

    n_rep, l_rep = pool.shape
    if weights is not None and len(weights) == n_rep and float(np.sum(weights)) > 0.0:
        cdf_r = np.cumsum(np.asarray(weights, dtype=np.float64))
        cdf_r /= cdf_r[-1]
    else:
        cdf_r = None
    max_off = max(1, l_rep - rl + 1)
    r50 = np.arange(50, dtype=np.int64)[None, :]

    done = 0
    while done < n_proposals:
        m = min(int(chunk_size), int(n_proposals) - done)
        done += m
        if cdf_r is not None:
            p_idx = np.clip(np.searchsorted(cdf_r, rng.random(m), side="right"), 0, n_rep - 1)
        else:
            p_idx = rng.integers(0, n_rep, size=m)
        st_r = rng.random(m) < 0.5
        off_r = rng.integers(0, max_off, size=m, dtype=np.int64)
        left = pool[p_idx[:, None], off_r[:, None] + r50]
        right = COMPLEMENT_LUT[pool[p_idx[:, None], (off_r + rl - 1)[:, None] - r50]]
        x = np.where(st_r[:, None], left, right)
        if sat_div > 0.0:
            dm = (rng.random((m, 50)) < sat_div) & (x < 4)
            if dm.any():
                di, dj = np.nonzero(dm)
                ud = rng.random(len(di), dtype=np.float32)
                rb = x[di, dj]
                x[di, dj] = np.where(
                    ud < 0.67, _TI_LUT_NP[rb], np.where(ud < 0.835, _TV1_LUT_NP[rb], _TV2_LUT_NP[rb])
                )
        ok = (x[:, :k_valid] < 4).all(axis=1)
        if ok.any():
            xs = x[ok]
            k7 = encode_end7(xs[:, :7]).astype(np.int64)
            _, _, cb = compute_comp_bin_index(xs, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
            joint += np.bincount(k7 * n_comp + cb.astype(np.int64), minlength=N_END7 * n_comp).reshape(N_END7, n_comp)
    return joint


def _fit_endk_table(
    real_counts: np.ndarray,
    proposal_counts: np.ndarray,
    n_expected: int,
    *,
    pseudocount: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rc = np.asarray(real_counts, dtype=np.float64)
    pc = np.asarray(proposal_counts, dtype=np.float64)
    if rc.shape != (n_expected,) or pc.shape != (n_expected,):
        raise ValueError(f"Expected ({n_expected},) arrays, got real={rc.shape}, proposal={pc.shape}")
    if np.any(rc < 0) or np.any(pc < 0):
        raise ValueError("Counts must be non-negative")
    if float(rc.sum()) <= 0.0 or float(pc.sum()) <= 0.0:
        raise ValueError("real_counts and proposal_counts must have positive total counts")

    alpha = float(pseudocount)
    present = pc > 0.0
    n_present = int(present.sum())
    if n_present == 0:
        raise ValueError("No k-mer contexts present in proposal")

    p_real = np.zeros(n_expected, dtype=np.float64)
    p_prop = np.zeros(n_expected, dtype=np.float64)
    p_real[present] = (rc[present] + alpha) / (float(rc[present].sum()) + n_present * alpha)
    p_prop[present] = (pc[present] + alpha) / (float(pc[present].sum()) + n_present * alpha)

    weights = np.zeros(n_expected, dtype=np.float64)
    weights[present] = p_real[present] / p_prop[present]
    w_max = float(weights.max())
    if w_max <= 0.0:
        raise ValueError("Fitted k-mer weight table has max <= 0")

    expected_acc = float(np.sum(p_prop[present] * weights[present]) / w_max)
    diag: Dict[str, Any] = {
        "n_contexts_total": n_expected,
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


def fit_end6_table(
    real_counts: np.ndarray,
    proposal_counts: np.ndarray,
    *,
    pseudocount: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit exact 6-mer acceptance weights `w[k] = P_real(k) / P_proposal(k)`."""
    return _fit_endk_table(real_counts, proposal_counts, N_END6, pseudocount=pseudocount)


def fit_end7_table(
    real_counts: np.ndarray,
    proposal_counts: np.ndarray,
    *,
    pseudocount: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit exact 7-mer (`0..6`) acceptance weights `w[k] = P_real(k) / P_proposal(k)`."""
    return _fit_endk_table(real_counts, proposal_counts, N_END7, pseudocount=pseudocount)


def fit_joint_end7_comp_table(
    real_end7_counts: np.ndarray,
    real_comp_counts: np.ndarray,
    proposal_joints_by_source: Union[np.ndarray, Mapping[str, np.ndarray]],
    source_rates: Optional[Mapping[str, float]] = None,
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    pseudocount: float = 0.5,
    n_iters: int = 40,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit exact joint `(w_end7[16384], w_comp[n_gc, n_cpg])` via mixture-aware IPF.

    Given empirical `(16384, n_comp)` proposal joint matrices `Q_s` for each source
    (e.g. `{"genomic": Q_gen, "repeat_pool": Q_rep, "low_mapq_pool": Q_lmq, ...}`)
    with emitted mixture rates `r_s` summing to 1, solves for `(w_end7, w_comp)`
    such that when every source independently applies exact acceptance
    `W(x) / W_max_true` with `W(x) = w_end7[k7(x)] * w_comp[gb(x), cb(x)]`, the
    emitted full-FASTQ mixture `sum_s r_s (Q_s * W) / Z_s(W)` matches BOTH the
    real 7-mer marginal AND the real `(GC x CpG)` marginal simultaneously.
    """
    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    n_comp = n_gc * n_cpg

    re = np.asarray(real_end7_counts, dtype=np.float64)
    rc = np.asarray(real_comp_counts, dtype=np.float64).reshape(-1)
    if re.shape != (N_END7,):
        raise ValueError(f"real_end7_counts must have shape ({N_END7},), got {re.shape}")
    if rc.shape != (n_comp,):
        raise ValueError(f"real_comp_counts must have {n_comp} entries (shape {(n_gc, n_cpg)}), got {real_comp_counts.shape}")

    if isinstance(proposal_joints_by_source, np.ndarray):
        src_mats: Dict[str, np.ndarray] = {"genomic": np.asarray(proposal_joints_by_source, dtype=np.float64)}
        rates = {"genomic": 1.0}
    else:
        src_mats = {k: np.asarray(v, dtype=np.float64) for k, v in proposal_joints_by_source.items()}
        if source_rates is None:
            rates = {k: 1.0 / len(src_mats) for k in src_mats}
        else:
            rates = {k: float(source_rates.get(k, 0.0)) for k in src_mats}

    # Keep active sources with positive rate and positive proposal mass
    active_sources: list[Tuple[str, float, np.ndarray]] = []
    for sname, mat in src_mats.items():
        if mat.shape != (N_END7, n_comp):
            raise ValueError(f"Proposal joint {sname!r} must have shape {(N_END7, n_comp)}, got {mat.shape}")
        r_s = float(rates.get(sname, 0.0))
        tot_s = float(mat.sum())
        if r_s > 0.0 and tot_s > 0.0:
            active_sources.append((sname, r_s, mat / tot_s))
    if not active_sources:
        raise ValueError("No active proposal sources with positive rate and counts")
    r_sum = sum(r for _, r, _ in active_sources)
    active_sources = [(nm, r / r_sum, q) for nm, r, q in active_sources]

    # Identify contexts present across the proposal mixture
    q_mix0 = np.zeros((N_END7, n_comp), dtype=np.float64)
    for _, r_s, q_s in active_sources:
        q_mix0 += r_s * q_s
    pres_e = q_mix0.sum(axis=1) > 0.0
    pres_c = q_mix0.sum(axis=0) > 0.0
    n_pres_e = int(pres_e.sum())
    n_pres_c = int(pres_c.sum())
    if n_pres_e == 0 or n_pres_c == 0:
        raise ValueError("Empty proposal support")

    alpha = float(pseudocount)
    pe = np.zeros(N_END7, dtype=np.float64)
    pe[pres_e] = (re[pres_e] + alpha) / (float(re[pres_e].sum()) + n_pres_e * alpha)
    pc = np.zeros(n_comp, dtype=np.float64)
    pc[pres_c] = (rc[pres_c] + alpha) / (float(rc[pres_c].sum()) + n_pres_c * alpha)

    we = np.where(pres_e, 1.0, 0.0)
    wc = np.where(pres_c, 1.0, 0.0)

    use_gpu = isinstance(device, str) and device.startswith("cuda")
    if use_gpu:
        import torch

        dev = torch.device(device)
        with torch.inference_mode():
            q_stack = torch.stack(
                [torch.from_numpy(np.ascontiguousarray(q_s, dtype=np.float64)).to(dev) for _, _, q_s in active_sources],
                dim=0,
            )  # [S, 16384, n_comp]
            r_vec = torch.tensor([r_s for _, r_s, _ in active_sources], dtype=torch.float64, device=dev)
            pe_t = torch.from_numpy(pe).to(dev)
            pc_t = torch.from_numpy(pc).to(dev)
            pres_e_t = torch.from_numpy(pres_e).to(dev)
            pres_c_t = torch.from_numpy(pres_c).to(dev)
            we_t = torch.from_numpy(we).to(dev)
            wc_t = torch.from_numpy(wc).to(dev)
            eps_t = torch.tensor(1e-30, dtype=torch.float64, device=dev)

            for _ in range(int(n_iters)):
                q_wc = torch.matmul(q_stack, wc_t)  # [S, 16384]
                z_s = torch.matmul(q_wc, we_t)      # [S]
                scale_s = torch.where(z_s > 0.0, r_vec / torch.maximum(z_s, eps_t), torch.zeros_like(z_s))
                me_t = we_t * torch.matmul(scale_s, q_wc)
                me_sum = me_t.sum()
                if float(me_sum.item()) > 0.0:
                    me_t = me_t / me_sum
                we_t = torch.where(pres_e_t & (me_t > 0.0), we_t * (pe_t / torch.maximum(me_t, eps_t)), torch.zeros_like(we_t))

                we_q = torch.einsum("e,sec->sc", we_t, q_stack)  # [S, n_comp]
                z_s = torch.matmul(we_q, wc_t)                   # [S]
                scale_s = torch.where(z_s > 0.0, r_vec / torch.maximum(z_s, eps_t), torch.zeros_like(z_s))
                mc_t = wc_t * torch.matmul(scale_s, we_q)
                mc_sum = mc_t.sum()
                if float(mc_sum.item()) > 0.0:
                    mc_t = mc_t / mc_sum
                wc_t = torch.where(pres_c_t & (mc_t > 0.0), wc_t * (pc_t / torch.maximum(mc_t, eps_t)), torch.zeros_like(wc_t))

            we = we_t.cpu().numpy()
            wc = wc_t.cpu().numpy()

    def _effective_q() -> Tuple[np.ndarray, Dict[str, float]]:
        q_eff = np.zeros((N_END7, n_comp), dtype=np.float64)
        zs: Dict[str, float] = {}
        for nm, r_s, q_s in active_sources:
            z_s = float(we @ (q_s @ wc))
            zs[nm] = z_s
            if z_s > 0.0:
                q_eff += (r_s / z_s) * q_s
        return q_eff, zs

    if not use_gpu:
        for _ in range(int(n_iters)):
            q_eff, _ = _effective_q()
            me = we * (q_eff @ wc)
            me_sum = float(me.sum())
            if me_sum > 0.0:
                me /= me_sum
            we = np.where(pres_e & (me > 0.0), we * (pe / np.maximum(me, 1e-30)), 0.0)

            q_eff, _ = _effective_q()
            mc = wc * (we @ q_eff)
            mc_sum = float(mc.sum())
            if mc_sum > 0.0:
                mc /= mc_sum
            wc = np.where(pres_c & (mc > 0.0), wc * (pc / np.maximum(mc, 1e-30)), 0.0)

    # Canonical gauge normalization: mean(w_end7 on present) = 1, mean(w_comp on present) = 1
    we_scale = float(we[pres_e].mean())
    wc_scale = float(wc[pres_c].mean())
    if we_scale > 0.0:
        we /= we_scale
    if wc_scale > 0.0:
        wc /= wc_scale

    wc_2d = wc.reshape(n_gc, n_cpg)
    _, w_max_true = compute_exact_combined_max(we, wc_2d, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)

    # Final convergence & per-source acceptance diagnostics
    q_eff, zs = _effective_q()
    me = we * (q_eff @ wc)
    me /= max(float(me.sum()), 1e-30)
    mc = wc * (we @ q_eff)
    mc /= max(float(mc.sum()), 1e-30)
    per_source_acc = {nm: round(float(z_s / w_max_true), 6) for nm, z_s in zs.items()}
    mix_acc = sum(r_s * (zs[nm] / w_max_true) for nm, r_s, _ in active_sources)

    diag: Dict[str, Any] = {
        "n_end7_present": n_pres_e,
        "n_end7_total": N_END7,
        "n_comp_present": n_pres_c,
        "n_comp_total": n_comp,
        "gc_min": int(gc_min),
        "gc_max": int(gc_max),
        "cpg_max": int(cpg_max),
        "pseudocount": alpha,
        "n_iters": int(n_iters),
        "w_end7_min_present": round(float(we[pres_e].min()), 6),
        "w_end7_max": round(float(we.max()), 6),
        "w_comp_min_present": round(float(wc[pres_c].min()), 6),
        "w_comp_max": round(float(wc.max()), 6),
        "w_max_true": round(float(w_max_true), 6),
        "expected_exact_accept_rate_by_source": per_source_acc,
        "expected_exact_accept_rate_mixture": round(float(mix_acc), 6),
        "ipf_end7_l1_err": float(np.abs(me - pe).sum()),
        "ipf_comp_l1_err": float(np.abs(mc - pc).sum()),
        "source_rates": {nm: round(r_s, 6) for nm, r_s, _ in active_sources},
    }
    return we, wc_2d, diag

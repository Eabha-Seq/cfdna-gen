"""
FastCfDNAEngine: v2.6 cell-free DNA fragmentomics engine.

Unified mathematical model with two execution backends:
  - CUDA GPU (PyTorch)
  - Multi-Core CPU (NumPy)

This engine does not call the autoregressive transformer. It draws fragment
proposals from the packed reference genome and keeps or rejects them against
the fragmentomics profile weights.

Algorithmic pillars:
  1. 2-Stage Cascaded Exact Rejection Sampling:
       Stage 1: 4-byte end4 LUT (DNASE1L3/DFFB cut-site filter)
       Stage 2: Full-read 50bp nucleosome energy (end_dinuc + 0..49 posbase with
                10.4 bp histone rotational wrapping + full GC + internal kmer4 + homopolymers)
     Mathematically exact relative to those weights (zero approximation bias).
  2. Exact Base-Pair Piecewise Dosage across N plasma contributors (Mother, Fetus,
     Mosaic, Oncology ctDNA, Vanished Twin) + PAR1/PAR2 + aligner-survival calibration +
     female chrY cross-mapping floor.
  3. Procedural Zero-Patient-Data Diploid/Triploid/UPD Haplotypes (O(1) deterministic
     coordinate hash -> shared R1/R2 alleles, Ti/Tv ~2.1, Mendelian inheritance).
  4. Coupled Sequencer Physics (AR(1) correlated R1/R2 Phred Q + strictly Q-coupled
     substitution errors + Illumina GGC context boost + TruSeq/MGI adapter read-through
     + 2-color poly-G + physical PCR duplicates + neutral zero-leakage FASTQ headers).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .cuda_hygiene import release_cuda_cache
from .fastq_writer import compress_gzip_member
from .genome import CODE_TO_ASCII, COMPLEMENT_LUT, GRCH38_PAR_REGIONS, PackedGenome, normalize_contig_name
from .haplotypes import (
    _TI_LUT_NP,
    _TV1_LUT_NP,
    _TV2_LUT_NP,
    SampleHaplotypeTable,
    apply_condition_alterations_np,
    apply_copy_snps_window_np,
    apply_copy_snps_window_torch,
    apply_procedural_haplotypes_np,
    apply_procedural_haplotypes_torch,
)
from .hooks import ConditionHooks, ContributorSpec, FocusRegion, PointMutation, RegionalDosage
from .profile import FragmentomicsProfile

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False


# CpG-depleted human Markov-1 dinucleotide model:
# Exact stationary [0.295, 0.205, 0.205, 0.295] (41.0% GC), RC-symmetric, CpG=0.0100 (O/E=0.238)
_HUMAN_DINUC_JOINT = np.array(
    [
        [0.0990, 0.0505, 0.0700, 0.0755],  # A (sum=0.295)
        [0.0725, 0.0525, 0.0100, 0.0700],  # C (sum=0.205)
        [0.0590, 0.0430, 0.0525, 0.0505],  # G (sum=0.205)
        [0.0645, 0.0590, 0.0725, 0.0990],  # T (sum=0.295)
    ],
    dtype=np.float64,
)
_HUMAN_PI = _HUMAN_DINUC_JOINT.sum(axis=1)
_HUMAN_PI_CDF_NP = np.array([0.295, 0.500, 0.705, 1.000], dtype=np.float32)
_HUMAN_COND_CDF_NP = np.cumsum(_HUMAN_DINUC_JOINT / _HUMAN_PI[:, None], axis=1).astype(np.float32)
_HUMAN_COND_CDF_NP[:, -1] = 1.0
_T_EXACT_NP = np.diff(np.concatenate([np.zeros((4, 1)), _HUMAN_COND_CDF_NP.astype(np.float64)], axis=1), axis=1)
_K4_IDX_NP = np.arange(256, dtype=np.int64)
_B0_4_NP = (_K4_IDX_NP >> 6) & 3
_B1_4_NP = (_K4_IDX_NP >> 4) & 3
_B2_4_NP = (_K4_IDX_NP >> 2) & 3
_B3_4_NP = _K4_IDX_NP & 3
_P4_NP = (
    _T_EXACT_NP[:, _B0_4_NP]
    * _T_EXACT_NP[_B0_4_NP, _B1_4_NP][None, :]
    * _T_EXACT_NP[_B1_4_NP, _B2_4_NP][None, :]
    * _T_EXACT_NP[_B2_4_NP, _B3_4_NP][None, :]
)
_HUMAN_COND4_CDF_NP = np.cumsum(_P4_NP, axis=1).astype(np.float64)
_HUMAN_COND4_CDF_NP[:, -1] = 1.0


def _rand_human_dinuc_np(n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    """Generate `[n_rows, n_cols]` uint8 bases from the CpG-depleted human Markov-1 model."""
    if n_rows <= 0 or n_cols <= 0:
        return np.empty((n_rows, n_cols), dtype=np.uint8)
    out = np.empty((n_rows, n_cols), dtype=np.uint8)
    u = rng.random((n_rows, n_cols), dtype=np.float32)
    u0 = u[:, 0]
    out[:, 0] = (
        (u0 >= _HUMAN_PI_CDF_NP[0]).astype(np.uint8)
        + (u0 >= _HUMAN_PI_CDF_NP[1]).astype(np.uint8)
        + (u0 >= _HUMAN_PI_CDF_NP[2]).astype(np.uint8)
    )
    for j in range(1, n_cols):
        cdf = _HUMAN_COND_CDF_NP[out[:, j - 1]]
        uj = u[:, j]
        out[:, j] = (
            (uj >= cdf[:, 0]).astype(np.uint8)
            + (uj >= cdf[:, 1]).astype(np.uint8)
            + (uj >= cdf[:, 2]).astype(np.uint8)
        )
    return out


def _rand_human_dinuc_continue_np(prev_base: np.ndarray, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    """Continue human Markov-1 chain for `n_cols` bases conditioned on `prev_base` `[N]`."""
    n_rows = len(prev_base)
    if n_rows <= 0 or n_cols <= 0:
        return np.empty((n_rows, n_cols), dtype=np.uint8)
    out = np.empty((n_rows, n_cols), dtype=np.uint8)
    u = rng.random((n_rows, n_cols), dtype=np.float32)
    cur = prev_base
    for j in range(n_cols):
        cdf = _HUMAN_COND_CDF_NP[cur]
        uj = u[:, j]
        cur = (
            (uj >= cdf[:, 0]).astype(np.uint8)
            + (uj >= cdf[:, 1]).astype(np.uint8)
            + (uj >= cdf[:, 2]).astype(np.uint8)
        )
        out[:, j] = cur
    return out


def _rand_human_dinuc_gpu(n_rows: int, n_cols: int, device, gen, cond_cdf_t=None, cond4_cdf_t=None):
    """Generate `[n_rows, n_cols]` uint8 bases on GPU from the CpG-depleted human Markov-1 model."""
    if n_rows <= 0 or n_cols <= 0:
        return torch.empty((n_rows, n_cols), device=device, dtype=torch.uint8)
    if cond4_cdf_t is None and cond_cdf_t is None and n_cols > 4:
        cond4_cdf_t = torch.from_numpy(_HUMAN_COND4_CDF_NP).to(device=device)
    if cond_cdf_t is None:
        cond_cdf_t = torch.from_numpy(_HUMAN_COND_CDF_NP).to(device=device)
    out = torch.empty((n_rows, n_cols), device=device, dtype=torch.uint8)
    u0 = torch.rand((n_rows,), device=device, generator=gen)
    out[:, 0] = (u0 >= 0.295).to(torch.uint8) + (u0 >= 0.500).to(torch.uint8) + (u0 >= 0.705).to(torch.uint8)
    if n_cols > 1:
        out[:, 1:] = _rand_human_dinuc_continue_gpu(
            out[:, 0], n_cols - 1, device, gen, cond_cdf_t=cond_cdf_t, cond4_cdf_t=cond4_cdf_t
        )
    return out


def _rand_human_dinuc_continue_gpu(prev_base, n_cols: int, device, gen, cond_cdf_t=None, cond4_cdf_t=None):
    """Continue human Markov-1 chain on GPU for `n_cols` bases from `prev_base` `[N]`."""
    n_rows = int(prev_base.numel())
    if n_rows <= 0 or n_cols <= 0:
        return torch.empty((n_rows, n_cols), device=device, dtype=torch.uint8)
    if cond4_cdf_t is None and cond_cdf_t is None and n_cols >= 4:
        cond4_cdf_t = torch.from_numpy(_HUMAN_COND4_CDF_NP).to(device=device)
    out = torch.empty((n_rows, n_cols), device=device, dtype=torch.uint8)
    cur = prev_base
    col = 0
    if cond4_cdf_t is not None and n_cols >= 4:
        n_steps4 = n_cols // 4
        u4 = torch.rand((n_steps4, n_rows, 1), device=device, generator=gen, dtype=torch.float64)
        for s in range(n_steps4):
            k4 = torch.searchsorted(cond4_cdf_t[cur.long()], u4[s], right=True).squeeze(1).clamp(max=255)
            out[:, col] = ((k4 >> 6) & 3).to(torch.uint8)
            out[:, col + 1] = ((k4 >> 4) & 3).to(torch.uint8)
            out[:, col + 2] = ((k4 >> 2) & 3).to(torch.uint8)
            cur = (k4 & 3).to(torch.uint8)
            out[:, col + 3] = cur
            col += 4
    rem = n_cols - col
    if rem > 0:
        if cond_cdf_t is None:
            cond_cdf_t = torch.from_numpy(_HUMAN_COND_CDF_NP).to(device=device)
        u = torch.rand((n_rows, rem), device=device, generator=gen)
        for j in range(rem):
            cdf = cond_cdf_t[cur.long()]
            uj = u[:, j]
            cur = (
                (uj >= cdf[:, 0]).to(torch.uint8)
                + (uj >= cdf[:, 1]).to(torch.uint8)
                + (uj >= cdf[:, 2]).to(torch.uint8)
            )
            out[:, col + j] = cur
    return out


@dataclass
class _ExactAcceptanceSpec:
    """Unified exact acceptance specification: single combined weight `w_end * w_comp * exp(flank) * cgi`."""

    k_end: int  # 0 (none), 6 (4096), or 7 (16384)
    w_end: Optional[np.ndarray]  # effective non-negative (4096,) or (16384,) float64
    w_end_base: Optional[np.ndarray]  # base non-negative (4096,) or (16384,) without shift/delta_t
    r_end4_lut: Optional[np.ndarray]  # (256,) residual exp(shift)/max(exp(shift)) in (0, 1]
    w_comp: Optional[np.ndarray]  # raw non-negative (n_gc, n_cpg) float64
    gc_min: int
    gc_max: int
    cpg_max: int
    flank_log_weights: Optional[np.ndarray]  # (L_flank, 4) float64 or None
    flank_dinuc_log_weights: Optional[np.ndarray]  # (L_flank-1, 16) float64 or None
    k_valid: int  # max(50, L_flank)
    cgi_starts: Optional[np.ndarray]  # sorted global starts for public CGI track or None
    cgi_ends: Optional[np.ndarray]  # sorted global ends for public CGI track or None
    cgi_depletion_weight: float
    has_flank: bool
    has_cgi: bool
    m_comp_by_end: Optional[np.ndarray]  # exact DP tail max per prefix k
    w_max_true: float
    p1_lut: Optional[np.ndarray]  # (w_end * m_comp_by_end) / w_max_true in [0, 1]
    comp_scale: Optional[np.ndarray]  # 1 / m_comp_by_end so p1 * (w_tail * comp_scale) == W / w_max_true
    w_comp_norm: Optional[np.ndarray]  # w_comp / w_max_true when w_end is None and not has_flank
    w_comp_max: float
    w_max_base: float = 1.0  # exact DP max for unshifted base w_end_base * w_comp_base * flank_base
    w_comp_base: Optional[np.ndarray] = None  # base un-tilted w_comp matching cached block-max
    flank_log_base: Optional[np.ndarray] = None  # base un-tilted flank_log_weights matching cached block-max
    flank_dinuc_base: Optional[np.ndarray] = None  # base un-tilted flank_dinuc_log_weights matching cached block-max
    r_end7_lut: Optional[np.ndarray] = None  # (16384,) per-sample end7 tilt multiplier in (0, 1]
    r_comp_lut: Optional[np.ndarray] = None  # (n_gc, n_cpg) per-sample GCxCpG tilt multiplier in (0, 1]
    delta_flank_log: Optional[np.ndarray] = None  # (L, 4) per-sample flank mono log-tilt (zero on < k_end)
    delta_dinuc_log: Optional[np.ndarray] = None  # (L-1, 16) per-sample flank dinuc log-tilt (zero on < k_end-1)
    delta_flank_max: float = 0.0  # exact 4-state DP upper bound for delta_flank_log + delta_dinuc_log
    has_phys_tilt: bool = False
    interior_kmer4_log_weights: Optional[np.ndarray] = None  # (256,) effective interior 4-mer log-weights (pos k_end..46)
    interior_kmer4_base: Optional[np.ndarray] = None  # (256,) base un-tilted interior 4-mer log-weights matching block-max
    delta_ik4_log: Optional[np.ndarray] = None  # (256,) per-sample interior 4-mer log-tilt
    delta_ik4_max: float = 0.0  # exact 64-state Viterbi DP upper bound for delta_ik4_log
    hp_log_weights: Optional[np.ndarray] = None  # (2,) effective `[w_hp8, w_hp12]` log-weights
    hp_log_base: Optional[np.ndarray] = None  # (2,) base un-tilted `[w_hp8, w_hp12]` matching block-max
    delta_hp_log: Optional[np.ndarray] = None  # (2,) per-sample `[d_hp8, d_hp12]` log-tilt
    delta_hp_max: float = 0.0  # exact max over {(0,0),(1,0),(1,1)} for delta_hp_log


def _encode_endk_np(b: np.ndarray, k_end: int) -> np.ndarray:
    if k_end == 7:
        return (
            (b[:, 0].astype(np.int32) << 12)
            | (b[:, 1].astype(np.int32) << 10)
            | (b[:, 2].astype(np.int32) << 8)
            | (b[:, 3].astype(np.int32) << 6)
            | (b[:, 4].astype(np.int32) << 4)
            | (b[:, 5].astype(np.int32) << 2)
            | b[:, 6].astype(np.int32)
        )
    if k_end == 6:
        return (
            (b[:, 0].astype(np.int32) << 10)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 6)
            | (b[:, 3].astype(np.int32) << 4)
            | (b[:, 4].astype(np.int32) << 2)
            | b[:, 5].astype(np.int32)
        )
    raise ValueError(f"Unsupported k_end={k_end}")


def _encode_endk_torch(b, k_end: int):
    bi = b.to(torch.int64)
    if k_end == 7:
        return (
            (bi[:, 0] << 12)
            | (bi[:, 1] << 10)
            | (bi[:, 2] << 8)
            | (bi[:, 3] << 6)
            | (bi[:, 4] << 4)
            | (bi[:, 5] << 2)
            | bi[:, 6]
        )
    if k_end == 6:
        return (
            (bi[:, 0] << 10)
            | (bi[:, 1] << 8)
            | (bi[:, 2] << 6)
            | (bi[:, 3] << 4)
            | (bi[:, 4] << 2)
            | bi[:, 5]
        )
    raise ValueError(f"Unsupported k_end={k_end}")


def _comp_bin_np(x50: np.ndarray, gc_min: int, gc_max: int, cpg_max: int) -> Tuple[np.ndarray, np.ndarray]:
    x = x50[:, :50]
    gc = ((x == 1) | (x == 2)).sum(axis=1, dtype=np.int32)
    cpg = ((x[:, :-1] == 1) & (x[:, 1:] == 2)).sum(axis=1, dtype=np.int32)
    gb = np.clip(gc, gc_min, gc_max) - gc_min
    cb = np.minimum(cpg, cpg_max)
    return gb, cb


def _comp_bin_torch(x50, gc_min: int, gc_max: int, cpg_max: int):
    x = x50[:, :50]
    gc = ((x == 1) | (x == 2)).sum(dim=1).to(torch.int64)
    cpg = ((x[:, :-1] == 1) & (x[:, 1:] == 2)).sum(dim=1).to(torch.int64)
    gb = gc.clamp(min=gc_min, max=gc_max) - gc_min
    cb = cpg.clamp(max=cpg_max)
    return gb, cb


def _viterbi_max_delta_flank_np(
    d_flank: Optional[np.ndarray],
    d_dinuc: Optional[np.ndarray],
    k_end: int = 7,
) -> float:
    """Exact 4-state Viterbi DP upper bound on `sum_{p>=k_end} d_flank[p, x_p] + sum_{p>=k_end-1} d_dinuc[p, x_p, x_{p+1}]`."""
    l_m = int(d_flank.shape[0]) if d_flank is not None else 0
    l_d = (int(d_dinuc.shape[0]) + 1) if d_dinuc is not None else 0
    L = max(l_m, l_d)
    start_p = max(1, int(k_end))
    if L <= start_p:
        return 0.0
    dp = np.zeros(4, dtype=np.float64)
    for p in range(start_p, L):
        m_p = d_flank[p] if (d_flank is not None and p < l_m) else np.zeros(4, dtype=np.float64)
        if d_dinuc is not None and (p - 1) < (l_d - 1):
            dn = d_dinuc[p - 1].reshape(4, 4)
            dp = m_p + np.max(dp[:, None] + dn, axis=0)
        else:
            dp = m_p + float(np.max(dp))
    return float(np.max(dp))


def _viterbi_max_delta_flank_ik4_np(
    d_flank: Optional[np.ndarray],
    d_dinuc: Optional[np.ndarray],
    d_ik4: Optional[np.ndarray],
    k_end: int = 7,
) -> float:
    """Exact 64-state Viterbi DP upper bound on `flank_logw(x) + interior_kmer4_logw(x)` over bases `k_end..L-1`.

    Strictly tighter than summing the separate 4-state flank DP and 64-state kmer4 DP while remaining
    100% mathematically guaranteed `>= eval_flank_logw(x) + eval_kmer4_logw(x)` for every ACGT sequence `x`.
    """
    from .end_model import viterbi_max_kmer4_np

    if d_ik4 is None or not np.any(d_ik4):
        return _viterbi_max_delta_flank_np(d_flank, d_dinuc, k_end=k_end)
    start_p = max(1, int(k_end))
    if d_dinuc is not None and np.any(d_dinuc):
        return _viterbi_max_delta_flank_np(d_flank, d_dinuc, k_end=k_end) + viterbi_max_kmer4_np(
            d_ik4, n_steps=max(0, 47 - start_p)
        )
    if start_p + 4 > 50:
        return _viterbi_max_delta_flank_np(d_flank, None, k_end=k_end)
    l_m = int(d_flank.shape[0]) if d_flank is not None else 0
    dk4 = np.asarray(d_ik4, dtype=np.float64).reshape(256)

    def _df_row(pos: int) -> np.ndarray:
        if d_flank is not None and pos < l_m:
            return np.asarray(d_flank[pos], dtype=np.float64)
        return np.zeros(4, dtype=np.float64)

    s_idx = np.arange(64, dtype=np.int32)
    b0 = (s_idx >> 4) & 3
    b1 = (s_idx >> 2) & 3
    b2 = s_idx & 3
    dp = _df_row(start_p)[b0] + _df_row(start_p + 1)[b1] + _df_row(start_p + 2)[b2]
    nb_of_ns = s_idx & 3
    prev_s = (np.arange(4, dtype=np.int32)[:, None] << 4) | (s_idx[None, :] >> 2)
    k4_val = dk4[(prev_s << 2) | nb_of_ns[None, :]]  # [4, 64]
    for p in range(start_p + 3, 50):
        m_p = _df_row(p)
        dp = np.max(dp[prev_s] + k4_val, axis=0) + m_p[nb_of_ns]
    ans = float(np.max(dp))
    if d_flank is not None and l_m > 50:
        ans += float(np.sum(np.max(d_flank[50:l_m], axis=1)))
    return ans


def _build_exact_acceptance_spec(
    profile: FragmentomicsProfile,
    contributor: Optional[ContributorSpec] = None,
    delta_t_end4: Optional[np.ndarray] = None,
    phys_tilts: Optional[Dict[str, Any]] = None,
) -> Optional[_ExactAcceptanceSpec]:
    """Build exact combined acceptance spec (`end7/end6 x comp x flank x cgi`) with true DP `w_max`."""
    from .end_model import compute_exact_combined_max

    raw7 = getattr(profile, "end7_weights", None)
    raw6 = getattr(profile, "end6_weights", None)
    raw_c = getattr(profile, "comp_gc_cpg_weights", None)
    raw_f = getattr(profile, "flank_log_weights", None)
    raw_fd = getattr(profile, "flank_dinuc_log_weights", None)
    raw_ik4 = getattr(profile, "interior_kmer4_log_weights", None)
    raw_hp = getattr(profile, "hp_log_weights", None)
    raw_cgi = getattr(profile, "cgi_intervals_global", None)
    cgi_w = float(getattr(profile, "cgi_depletion_weight", 1.0))

    has7 = raw7 is not None and len(raw7) > 0
    has6 = (not has7) and raw6 is not None and len(raw6) > 0
    has_c = raw_c is not None and np.asarray(raw_c).size > 0
    has_f = raw_f is not None and np.asarray(raw_f).size > 0
    has_fd = raw_fd is not None and np.asarray(raw_fd).size > 0
    has_ik4 = raw_ik4 is not None and np.asarray(raw_ik4).size > 0
    has_hp = raw_hp is not None and np.asarray(raw_hp).size >= 2 and np.any(np.asarray(raw_hp) != 0.0)
    has_cgi = raw_cgi is not None and np.asarray(raw_cgi).size > 0 and abs(cgi_w - 1.0) > 1e-12
    if not has7 and not has6 and not has_c and not has_f and not has_fd and not has_ik4 and not has_hp and not has_cgi:
        return None
    if has_cgi and (cgi_w <= 0.0 or cgi_w > 1.0 + 1e-12):
        raise ValueError(f"cgi_depletion_weight must be in (0, 1], got {cgi_w}")

    pt = phys_tilts or {}
    pt_end7 = pt.get("delta_end7")
    pt_comp = pt.get("delta_comp")
    pt_flank = pt.get("delta_flank")
    pt_dinuc = pt.get("delta_dinuc")
    pt_kmer4 = pt.get("delta_kmer4")
    pt_hp = pt.get("delta_hp")

    k_end = 7 if has7 else (6 if has6 else 0)
    w_end_base: Optional[np.ndarray] = None
    w_end: Optional[np.ndarray] = None
    r_end4_lut: Optional[np.ndarray] = None
    r_end7_lut: Optional[np.ndarray] = None
    if k_end > 0:
        w_end_base = np.asarray(raw7 if has7 else raw6, dtype=np.float64).copy()
        n_exp = 16384 if k_end == 7 else 4096
        if w_end_base.shape != (n_exp,):
            raise ValueError(f"end{k_end}_weights must have shape ({n_exp},), got {w_end_base.shape}")
        if not np.all(np.isfinite(w_end_base)) or np.any(w_end_base < 0.0):
            raise ValueError(f"end{k_end}_weights must be finite and non-negative")
        shift4 = 2 * (k_end - 4)  # 6 for 7-mer, 4 for 6-mer
        k4_map = np.arange(n_exp, dtype=np.int32) >> shift4
        shift_e4 = np.zeros(256, dtype=np.float64)
        has_shift = False
        if contributor is not None:
            if contributor.role == "fetal" and np.any(profile.fetal_end4_shift):
                shift_e4 += np.asarray(profile.fetal_end4_shift, dtype=np.float64)
                has_shift = True
            elif contributor.role == "ctdna" and np.any(profile.ctdna_end4_shift):
                shift_e4 += np.asarray(profile.ctdna_end4_shift, dtype=np.float64)
                has_shift = True
        if delta_t_end4 is not None and np.any(delta_t_end4):
            shift_e4 += np.asarray(delta_t_end4, dtype=np.float64)
            has_shift = True
        if pt_end7 is not None and k_end == 7 and len(pt_end7) == 16384:
            log_shift7 = np.asarray(pt_end7, dtype=np.float64) + (shift_e4[k4_map] if has_shift else 0.0)
            w_end = w_end_base * np.exp(log_shift7)
            r_end7_lut = np.exp(log_shift7 - float(log_shift7.max()))
        elif has_shift:
            w_end = w_end_base * np.exp(shift_e4[k4_map])
            r_end4_lut = np.exp(shift_e4 - float(shift_e4.max()))
        else:
            w_end = w_end_base.copy()

    gc_min = int(getattr(profile, "comp_gc_min", 6))
    gc_max = int(getattr(profile, "comp_gc_max", 36))
    cpg_max = int(getattr(profile, "comp_cpg_max", 2))
    w_comp_base: Optional[np.ndarray] = None
    w_comp: Optional[np.ndarray] = None
    r_comp_lut: Optional[np.ndarray] = None
    w_comp_max = 1.0
    if has_c:
        w_comp_base = np.asarray(raw_c, dtype=np.float64).copy()
        n_gc = gc_max - gc_min + 1
        n_cpg = cpg_max + 1
        if w_comp_base.shape != (n_gc, n_cpg):
            raise ValueError(f"comp_gc_cpg_weights must have shape {(n_gc, n_cpg)}, got {w_comp_base.shape}")
        if not np.all(np.isfinite(w_comp_base)) or np.any(w_comp_base < 0.0):
            raise ValueError("comp_gc_cpg_weights must be finite and non-negative")
        if pt_comp is not None and np.asarray(pt_comp).shape == (n_gc, n_cpg):
            dc = np.asarray(pt_comp, dtype=np.float64)
            w_comp = w_comp_base * np.exp(dc)
            # Restrict normalization max to combinatorially reachable positive-weight cells (2*cpg <= gc for gc < gc_max)
            gc_vals_c = np.arange(gc_min, gc_max + 1, dtype=np.int32)[:, None]
            cb_vals_c = np.arange(n_cpg, dtype=np.int32)[None, :]
            reach_c = (w_comp_base > 0.0) & ((2 * cb_vals_c <= gc_vals_c) | (gc_vals_c == gc_max))
            if np.any(reach_c):
                dc_max = float(np.max(np.where(reach_c, dc, -np.inf)))
                r_comp_lut = np.where(reach_c, np.exp(np.minimum(dc - dc_max, 0.0)), 0.0)
            else:
                r_comp_lut = np.exp(dc - float(dc.max()))
        else:
            w_comp = w_comp_base.copy()
        w_comp_max = float(w_comp.max())
        if w_comp_max <= 0.0:
            raise ValueError("comp_gc_cpg_weights must have max > 0")

    flank_lw_base: Optional[np.ndarray] = None
    if has_f:
        flank_lw_base = np.asarray(raw_f, dtype=np.float64).copy()
        if flank_lw_base.ndim != 2 or flank_lw_base.shape[1] != 4:
            raise ValueError(f"flank_log_weights must have shape (L, 4), got {flank_lw_base.shape}")
        if k_end > 0:
            flank_lw_base[:k_end, :] = 0.0
    flank_dn_base: Optional[np.ndarray] = None
    if has_fd:
        flank_dn_base = np.asarray(raw_fd, dtype=np.float64).copy()
        if flank_dn_base.ndim != 2 or flank_dn_base.shape[1] != 16:
            raise ValueError(f"flank_dinuc_log_weights must have shape (L-1, 16), got {flank_dn_base.shape}")
        if k_end > 1:
            flank_dn_base[: k_end - 1, :] = 0.0

    # Per-sample flank mono & interior dinuc16 physical tilts (strictly bounded by 4-state DP)
    delta_flank_log: Optional[np.ndarray] = None
    delta_dinuc_log: Optional[np.ndarray] = None
    delta_flank_max = 0.0
    l_base = max(
        int(flank_lw_base.shape[0]) if flank_lw_base is not None else 0,
        (int(flank_dn_base.shape[0]) + 1) if flank_dn_base is not None else 0,
        50,
    )
    if pt_flank is not None and np.asarray(pt_flank).size > 0:
        df_raw = np.asarray(pt_flank, dtype=np.float64)
        l_df = max(l_base, int(df_raw.shape[0]))
        delta_flank_log = np.zeros((l_df, 4), dtype=np.float64)
        delta_flank_log[: df_raw.shape[0], :] = df_raw
        if k_end > 0:
            delta_flank_log[:k_end, :] = 0.0
        if not np.any(delta_flank_log):
            delta_flank_log = None
    if pt_dinuc is not None and len(pt_dinuc) == 16 and np.any(pt_dinuc):
        l_dn = max(l_base, int(delta_flank_log.shape[0]) if delta_flank_log is not None else 50)
        delta_dinuc_log = np.zeros((l_dn - 1, 16), dtype=np.float64)
        p_lo = max(k_end - 1, 6) if k_end > 0 else 6
        p_hi = min(49, l_dn - 1)
        if p_hi > p_lo:
            delta_dinuc_log[p_lo:p_hi, :] = np.asarray(pt_dinuc, dtype=np.float64)[None, :]
        else:
            delta_dinuc_log = None
    if delta_flank_log is not None or delta_dinuc_log is not None:
        delta_flank_max = _viterbi_max_delta_flank_np(delta_flank_log, delta_dinuc_log, k_end=max(k_end, 7))

    flank_lw: Optional[np.ndarray] = None
    if flank_lw_base is not None or delta_flank_log is not None:
        l_f = max(
            int(flank_lw_base.shape[0]) if flank_lw_base is not None else 0,
            int(delta_flank_log.shape[0]) if delta_flank_log is not None else 0,
        )
        flank_lw = np.zeros((l_f, 4), dtype=np.float64)
        if flank_lw_base is not None:
            flank_lw[: flank_lw_base.shape[0], :] += flank_lw_base
        if delta_flank_log is not None:
            flank_lw[: delta_flank_log.shape[0], :] += delta_flank_log
    flank_dn: Optional[np.ndarray] = None
    if flank_dn_base is not None or delta_dinuc_log is not None:
        l_d = max(
            int(flank_dn_base.shape[0]) if flank_dn_base is not None else 0,
            int(delta_dinuc_log.shape[0]) if delta_dinuc_log is not None else 0,
        )
        flank_dn = np.zeros((l_d, 16), dtype=np.float64)
        if flank_dn_base is not None:
            flank_dn[: flank_dn_base.shape[0], :] += flank_dn_base
        if delta_dinuc_log is not None:
            flank_dn[: delta_dinuc_log.shape[0], :] += delta_dinuc_log

    ik4_lw_base: Optional[np.ndarray] = None
    if has_ik4:
        ik4_lw_base = np.asarray(raw_ik4, dtype=np.float64).copy()
        if ik4_lw_base.shape != (256,) or not np.all(np.isfinite(ik4_lw_base)):
            raise ValueError(f"interior_kmer4_log_weights must be finite shape (256,), got {ik4_lw_base.shape}")
        if not np.any(ik4_lw_base):
            ik4_lw_base = None

    delta_ik4_log: Optional[np.ndarray] = None
    delta_ik4_max = 0.0
    if pt_kmer4 is not None and np.asarray(pt_kmer4).size == 256:
        dk4 = np.asarray(pt_kmer4, dtype=np.float64).reshape(256)
        if np.all(np.isfinite(dk4)) and np.any(dk4):
            from .end_model import viterbi_max_kmer4_np

            delta_ik4_log = dk4.copy()
            if delta_flank_log is not None and delta_dinuc_log is None and max(k_end, 7) + 4 <= 50:
                delta_flank_max = _viterbi_max_delta_flank_ik4_np(
                    delta_flank_log, None, delta_ik4_log, k_end=max(k_end, 7)
                )
                delta_ik4_max = 0.0
            else:
                delta_ik4_max = viterbi_max_kmer4_np(delta_ik4_log, n_steps=max(0, 47 - max(k_end, 7)))

    ik4_lw: Optional[np.ndarray] = None
    if ik4_lw_base is not None or delta_ik4_log is not None:
        ik4_lw = np.zeros(256, dtype=np.float64)
        if ik4_lw_base is not None:
            ik4_lw += ik4_lw_base
        if delta_ik4_log is not None:
            ik4_lw += delta_ik4_log

    hp_lw_base: Optional[np.ndarray] = None
    if has_hp:
        hp_lw_base = np.asarray(raw_hp, dtype=np.float64).reshape(2).copy()
        if not np.all(np.isfinite(hp_lw_base)) or not np.any(hp_lw_base):
            hp_lw_base = None
    delta_hp_log: Optional[np.ndarray] = None
    delta_hp_max = 0.0
    if pt_hp is not None and np.asarray(pt_hp).size >= 2:
        dhp = np.asarray(pt_hp, dtype=np.float64).reshape(2)
        if np.all(np.isfinite(dhp)) and np.any(dhp):
            delta_hp_log = dhp.copy()
            delta_hp_max = float(max(0.0, float(dhp[0]), float(dhp[0] + dhp[1])))
    hp_lw: Optional[np.ndarray] = None
    if hp_lw_base is not None or delta_hp_log is not None:
        hp_lw = np.zeros(2, dtype=np.float64)
        if hp_lw_base is not None:
            hp_lw += hp_lw_base
        if delta_hp_log is not None:
            hp_lw += delta_hp_log

    has_flank = (flank_lw is not None) or (flank_dn is not None) or (ik4_lw is not None) or (hp_lw is not None)
    has_phys_tilt = (
        r_end7_lut is not None
        or r_comp_lut is not None
        or delta_flank_log is not None
        or delta_dinuc_log is not None
        or delta_ik4_log is not None
        or delta_hp_log is not None
    )
    l_mono = int(flank_lw.shape[0]) if flank_lw is not None else 0
    l_din = (int(flank_dn.shape[0]) + 1) if flank_dn is not None else 0
    k_valid = max(50, l_mono, l_din, k_end)

    cgi_starts: Optional[np.ndarray] = None
    cgi_ends: Optional[np.ndarray] = None
    if has_cgi:
        cgi_arr = np.asarray(raw_cgi, dtype=np.int64)
        if cgi_arr.ndim != 2 or cgi_arr.shape[1] != 2:
            raise ValueError(f"cgi_intervals_global must have shape (N, 2), got {cgi_arr.shape}")
        cgi_starts = np.ascontiguousarray(cgi_arr[:, 0])
        cgi_ends = np.ascontiguousarray(cgi_arr[:, 1])

    if w_end is None and w_comp is None and not has_flank:
        # Pure CGI weight only (<= 1.0)
        return _ExactAcceptanceSpec(
            k_end=0, w_end=None, w_end_base=None, r_end4_lut=None, w_comp=None,
            gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
            flank_log_weights=None, flank_dinuc_log_weights=None, k_valid=k_valid,
            cgi_starts=cgi_starts, cgi_ends=cgi_ends, cgi_depletion_weight=cgi_w,
            has_flank=False, has_cgi=True,
            m_comp_by_end=None, w_max_true=1.0, p1_lut=None, comp_scale=None, w_comp_norm=None, w_comp_max=1.0,
            w_max_base=1.0, w_comp_base=None, flank_log_base=None, flank_dinuc_base=None,
        )

    m_tail, w_max_true = compute_exact_combined_max(
        w_end,
        w_comp,
        gc_min=gc_min,
        gc_max=gc_max,
        cpg_max=cpg_max,
        flank_log_weights=flank_lw,
        flank_dinuc_log_weights=flank_dn,
        interior_kmer4_log_weights=ik4_lw,
        hp_log_weights=hp_lw,
    )
    need_base_dp = (r_end4_lut is not None) or has_phys_tilt
    if need_base_dp:
        _, w_max_base = compute_exact_combined_max(
            w_end_base,
            w_comp_base,
            gc_min=gc_min,
            gc_max=gc_max,
            cpg_max=cpg_max,
            flank_log_weights=flank_lw_base,
            flank_dinuc_log_weights=flank_dn_base,
            interior_kmer4_log_weights=ik4_lw_base,
            hp_log_weights=hp_lw_base,
        )
    else:
        w_max_base = w_max_true

    if w_end is not None:
        assert m_tail is not None
        p1_lut = (w_end * m_tail) / w_max_true
        need_stage2_tail = (w_comp is not None) or has_flank
        comp_scale = np.where(m_tail > 0.0, 1.0 / np.maximum(m_tail, 1e-30), 0.0) if need_stage2_tail else None
        return _ExactAcceptanceSpec(
            k_end=k_end, w_end=w_end, w_end_base=w_end_base, r_end4_lut=r_end4_lut,
            w_comp=w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
            flank_log_weights=flank_lw, flank_dinuc_log_weights=flank_dn, k_valid=k_valid,
            cgi_starts=cgi_starts, cgi_ends=cgi_ends, cgi_depletion_weight=cgi_w,
            has_flank=has_flank, has_cgi=has_cgi,
            m_comp_by_end=m_tail, w_max_true=w_max_true,
            p1_lut=p1_lut, comp_scale=comp_scale, w_comp_norm=None, w_comp_max=w_comp_max,
            w_max_base=w_max_base, w_comp_base=w_comp_base,
            flank_log_base=flank_lw_base, flank_dinuc_base=flank_dn_base,
            r_end7_lut=r_end7_lut, r_comp_lut=r_comp_lut,
            delta_flank_log=delta_flank_log, delta_dinuc_log=delta_dinuc_log,
            delta_flank_max=delta_flank_max, has_phys_tilt=has_phys_tilt,
            interior_kmer4_log_weights=ik4_lw,
            interior_kmer4_base=ik4_lw_base,
            delta_ik4_log=delta_ik4_log,
            delta_ik4_max=delta_ik4_max,
            hp_log_weights=hp_lw,
            hp_log_base=hp_lw_base,
            delta_hp_log=delta_hp_log,
            delta_hp_max=delta_hp_max,
        )
    else:
        w_comp_norm = (w_comp / w_max_true) if (w_comp is not None and not has_flank) else None
        return _ExactAcceptanceSpec(
            k_end=0, w_end=None, w_end_base=None, r_end4_lut=None,
            w_comp=w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
            flank_log_weights=flank_lw, flank_dinuc_log_weights=flank_dn, k_valid=k_valid,
            cgi_starts=cgi_starts, cgi_ends=cgi_ends, cgi_depletion_weight=cgi_w,
            has_flank=has_flank, has_cgi=has_cgi,
            m_comp_by_end=None, w_max_true=w_max_true,
            p1_lut=None, comp_scale=None, w_comp_norm=w_comp_norm, w_comp_max=w_comp_max,
            w_max_base=w_max_base, w_comp_base=w_comp_base,
            flank_log_base=flank_lw_base, flank_dinuc_base=flank_dn_base,
            r_end7_lut=r_end7_lut, r_comp_lut=r_comp_lut,
            delta_flank_log=delta_flank_log, delta_dinuc_log=delta_dinuc_log,
            delta_flank_max=delta_flank_max, has_phys_tilt=has_phys_tilt,
            interior_kmer4_log_weights=ik4_lw,
            interior_kmer4_base=ik4_lw_base,
            delta_ik4_log=delta_ik4_log,
            delta_ik4_max=delta_ik4_max,
            hp_log_weights=hp_lw,
            hp_log_base=hp_lw_base,
            delta_hp_log=delta_hp_log,
            delta_hp_max=delta_hp_max,
        )


def _eval_exact_weight_np(
    x: np.ndarray,
    spec: _ExactAcceptanceSpec,
    *,
    use_base_end: bool = False,
) -> np.ndarray:
    """Evaluate exact unnormalized combined weight `W(x) = w_end * w_comp * exp(flank)`.

    When `use_base_end=True`, evaluates the UN-TILTED base model matching cached block-max `M_b`
    (caller then multiplies by `_eval_tilt_mult_np(x, spec)`).
    """
    from .end_model import eval_flank_logw_np

    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    kv = min(x.shape[1], spec.k_valid)
    ok = (x[:, :kv] < 4).all(axis=1)
    if not ok.any():
        return out
    xs = x[ok, :kv]
    w = np.ones(len(xs), dtype=np.float64)
    we = spec.w_end_base if (use_base_end and spec.w_end_base is not None) else spec.w_end
    wc = spec.w_comp_base if (use_base_end and spec.w_comp_base is not None) else spec.w_comp
    fl_src = spec.flank_log_base if use_base_end else spec.flank_log_weights
    fd_src = spec.flank_dinuc_base if use_base_end else spec.flank_dinuc_log_weights
    ik4_src = spec.interior_kmer4_base if use_base_end else spec.interior_kmer4_log_weights
    hp_src = spec.hp_log_base if use_base_end else spec.hp_log_weights
    if we is not None:
        ke = _encode_endk_np(xs[:, : spec.k_end], spec.k_end)
        w *= we[ke]
    if wc is not None and kv >= 50:
        gb, cb = _comp_bin_np(xs, spec.gc_min, spec.gc_max, spec.cpg_max)
        w *= wc[gb, cb]
    if fl_src is not None or fd_src is not None or ik4_src is not None or hp_src is not None:
        fl_w = fl_src[:kv] if fl_src is not None else None
        fd_w = fd_src[: max(0, kv - 1)] if fd_src is not None else None
        w *= np.exp(
            eval_flank_logw_np(
                xs, fl_w, fd_w, k_end=spec.k_end,
                interior_kmer4_log_weights=ik4_src,
                hp_log_weights=hp_src,
            )
        )
    out[ok] = w
    return out


def _eval_tilt_mult_np(x: np.ndarray, spec: _ExactAcceptanceSpec) -> np.ndarray:
    """Evaluate exact per-sample residual tilt multiplier in `(0, 1]` on top of base `M_b`."""
    from .end_model import eval_flank_logw_np, eval_hp_logw_np, eval_kmer4_logw_np

    n = len(x)
    m = np.ones(n, dtype=np.float64)
    if n == 0:
        return m
    kv = min(x.shape[1], spec.k_valid)
    if spec.r_end7_lut is not None and spec.k_end == 7:
        ke = _encode_endk_np(x[:, :7], 7)
        m *= spec.r_end7_lut[ke]
    elif spec.r_end4_lut is not None:
        k4 = (
            (x[:, 0].astype(np.int32) << 6)
            | (x[:, 1].astype(np.int32) << 4)
            | (x[:, 2].astype(np.int32) << 2)
            | x[:, 3].astype(np.int32)
        )
        m *= spec.r_end4_lut[k4]
    if spec.r_comp_lut is not None and kv >= 50:
        gb, cb = _comp_bin_np(x, spec.gc_min, spec.gc_max, spec.cpg_max)
        m *= spec.r_comp_lut[gb, cb]
    if spec.delta_flank_log is not None or spec.delta_dinuc_log is not None:
        df_w = spec.delta_flank_log[:kv] if spec.delta_flank_log is not None else None
        dd_w = spec.delta_dinuc_log[: max(0, kv - 1)] if spec.delta_dinuc_log is not None else None
        lw = eval_flank_logw_np(x[:, :kv], df_w, dd_w, k_end=spec.k_end)
        m *= np.exp(lw - float(spec.delta_flank_max))
    if spec.delta_ik4_log is not None:
        lw_k4 = eval_kmer4_logw_np(x[:, :kv], spec.delta_ik4_log, k_end=spec.k_end)
        m *= np.exp(lw_k4 - float(spec.delta_ik4_max))
    if spec.delta_hp_log is not None:
        lw_hp = eval_hp_logw_np(x[:, :kv], spec.delta_hp_log)
        m *= np.exp(lw_hp - float(spec.delta_hp_max))
    return m


@dataclass
class GenerationResult:
    """Summary & provenance returned by FastCfDNAEngine.generate_fastq()."""

    sample_id: str
    n_fragments: int
    read_length: int
    paired: bool
    backend: str
    wall_seconds: float
    fragments_per_sec: float
    r1_path: Path
    r2_path: Optional[Path]
    truth_path: Optional[Path]
    metadata_path: Path
    r1_sha256: str
    r2_sha256: Optional[str]
    condition_name: str
    fetal_sex: str
    fetal_fraction: float
    stats: Dict[str, Any] = field(default_factory=dict)


class _ExactDosageSampler:
    """
    Exact base-pair piecewise-constant dosage sampler for one contributor across a PackedGenome.
    Supports whole-chromosome factors, PAR1/PAR2, sub-Mb deletions/duplications,
    aligner-survival weights, regional 100kb bin coverage weights, and female chrY cross-mapping floor.
    """

    def __init__(
        self,
        genome: PackedGenome,
        contributor: ContributorSpec,
        profile: FragmentomicsProfile,
        female_chry_floor: float = 0.0,
        bin_scale_by_contig: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.genome = genome
        self.contributor = contributor
        self.n_contigs = genome.n_contigs

        # Build exact half-open global intervals [(start, end, factor)] for every contig
        reg_by_c: Dict[int, List[RegionalDosage]] = {}
        for rd in contributor.regional_dosage:
            if genome.has_contig(rd.chrom):
                ci = genome.contig_index(rd.chrom)
                reg_by_c.setdefault(ci, []).append(rd)

        # Normalize chrom_factors, survival weights, and optional regional bin weights
        cf_norm = {normalize_contig_name(k): float(v) for k, v in contributor.chrom_factors.items()}
        surv_norm = {normalize_contig_name(k): float(v) for k, v in profile.chrom_survival_weights.items()}
        bin_norm: Dict[str, np.ndarray] = {}
        if bin_scale_by_contig:
            bin_norm = {normalize_contig_name(k): np.asarray(v, dtype=np.float64) for k, v in bin_scale_by_contig.items()}
        bin_size = max(1000, int(getattr(profile, "bin_size", 100_000)))

        # Default chromosome factor = ploidy / 2.0 (1.0 for diploid, 1.5 for triploid)
        default_auto = contributor.ploidy / 2.0

        start_parts: List[np.ndarray] = []
        end_parts: List[np.ndarray] = []
        weight_parts: List[np.ndarray] = []

        read_centric_se = not bool(profile.paired)
        for ci, cname in enumerate(genome.names):
            clen = int(genome.lengths[ci])
            coff = int(genome.offsets[ci])
            if clen < 600:
                continue
            max_pos = clen - 550
            # In read-centric SE mode, proposed position is the read's 5' cut-site p5.
            # Reserve a symmetric left margin so minus-strand fragments [p5 - fl + 1, p5]
            # stay strictly inside the contig for all fl <= 520 without boundary clamping.
            if read_centric_se:
                min_pos = 550 if clen >= 1200 else min(550, max(0, (clen - 600) // 2))
            else:
                min_pos = 0
            if max_pos <= min_pos:
                continue
            base_f = cf_norm.get(cname, default_auto)
            # Apply realistic female chrY cross-mapping floor on maternal contributor when Y=0
            if cname == "Y" and base_f == 0.0 and female_chry_floor > 0.0 and contributor.role == "maternal":
                base_f = female_chry_floor * (genome.total_length / max(clen, 1))
            surv = surv_norm.get(cname, 1.0)
            bw = bin_norm.get(cname)

            # Collect split breakpoints on this contig (PAR1/PAR2 on Y + regional_dosage overlays)
            overlays: List[Tuple[int, int, float]] = []
            if cname == "Y" and clen > 50_000_000:
                for ps, pe in GRCH38_PAR_REGIONS["Y"]:
                    s0 = max(min_pos, min(ps, max_pos))
                    e0 = max(s0, min(pe, max_pos))
                    if e0 > s0:
                        overlays.append((s0, e0, 0.0))
            for rd in reg_by_c.get(ci, []):
                s0 = max(min_pos, min(rd.start, max_pos))
                e0 = max(s0, min(rd.end, max_pos))
                if e0 > s0:
                    overlays.append((s0, e0, float(rd.copy_factor)))

            if bw is not None and len(bw) > 0:
                n_bins = (max_pos + bin_size - 1) // bin_size
                if len(bw) >= n_bins:
                    bw_use = bw[:n_bins]
                else:
                    bw_use = np.ones(n_bins, dtype=np.float64)
                    bw_use[: len(bw)] = bw
                if not overlays:
                    if base_f > 0.0 and surv > 0.0:
                        b_s = np.maximum(np.arange(n_bins, dtype=np.int64) * bin_size, min_pos)
                        b_e = np.minimum(np.arange(1, n_bins + 1, dtype=np.int64) * bin_size, max_pos)
                        lengths_b = np.maximum(0, b_e - b_s)
                        w_v = lengths_b.astype(np.float64) * (base_f * surv) * bw_use
                        keep = (lengths_b > 0) & (w_v > 0.0)
                        if keep.any():
                            start_parts.append(coff + b_s[keep])
                            end_parts.append(coff + b_e[keep])
                            weight_parts.append(w_v[keep])
                    continue
                # Intersect exact overlay breakpoints with bin grid
                bps = {min_pos, max_pos}
                for k in range(1, n_bins):
                    bp = int(k * bin_size)
                    if min_pos < bp < max_pos:
                        bps.add(bp)
                for s0, e0, _ in overlays:
                    bps.add(s0)
                    bps.add(e0)
                sorted_bps = sorted(bps)
                loc_s, loc_e, loc_w = [], [], []
                for a, b in zip(sorted_bps[:-1], sorted_bps[1:]):
                    if b <= a:
                        continue
                    mid = (a + b) // 2
                    f = base_f
                    for s0, e0, ofac in overlays:
                        if s0 <= mid < e0:
                            f = ofac
                    bi = min(a // bin_size, n_bins - 1)
                    w = (b - a) * f * surv * float(bw_use[bi])
                    if w > 0.0:
                        loc_s.append(coff + a)
                        loc_e.append(coff + b)
                        loc_w.append(w)
                if loc_s:
                    start_parts.append(np.asarray(loc_s, dtype=np.int64))
                    end_parts.append(np.asarray(loc_e, dtype=np.int64))
                    weight_parts.append(np.asarray(loc_w, dtype=np.float64))
            else:
                bps = {min_pos, max_pos}
                for s0, e0, _ in overlays:
                    bps.add(s0)
                    bps.add(e0)
                sorted_bps = sorted(bps)
                loc_s, loc_e, loc_w = [], [], []
                for a, b in zip(sorted_bps[:-1], sorted_bps[1:]):
                    if b <= a:
                        continue
                    mid = (a + b) // 2
                    f = base_f
                    for s0, e0, ofac in overlays:
                        if s0 <= mid < e0:
                            f = ofac
                    w = (b - a) * f * surv
                    if w > 0.0:
                        loc_s.append(coff + a)
                        loc_e.append(coff + b)
                        loc_w.append(w)
                if loc_s:
                    start_parts.append(np.asarray(loc_s, dtype=np.int64))
                    end_parts.append(np.asarray(loc_e, dtype=np.int64))
                    weight_parts.append(np.asarray(loc_w, dtype=np.float64))

        if not start_parts:
            raise ValueError(f"Zero total sampling weight for contributor {contributor.name!r}")
        self.starts = np.concatenate(start_parts)
        self.ends = np.concatenate(end_parts)
        self.lens = self.ends - self.starts
        w_arr = np.concatenate(weight_parts)
        self.total_weight = float(w_arr.sum())
        if self.total_weight <= 0.0:
            raise ValueError(f"Zero total sampling weight for contributor {contributor.name!r}")
        probs = w_arr / self.total_weight
        self.cdf = np.cumsum(probs)
        self.cdf[-1] = 1.0

    def propose_np(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `n` global positions proportionally to exact piecewise base-pair dosage."""
        u = rng.random(n)
        idx = np.searchsorted(self.cdf, u)
        idx = np.minimum(idx, len(self.starts) - 1)
        off = (rng.random(n) * self.lens[idx]).astype(np.int64)
        return self.starts[idx] + off

    def propose_torch(self, n: int, device, gen):
        """GPU twin of `propose_np` (float64 CDF for exact precision across 30k+ 100kb bins)."""
        if not hasattr(self, "_t_cdf") or self._t_cdf.device != device:
            self._t_cdf = torch.from_numpy(self.cdf.astype(np.float64)).to(device)
            self._t_starts = torch.from_numpy(self.starts).to(device)
            self._t_lens = torch.from_numpy(self.lens.astype(np.float64)).to(device)
        u = torch.rand(n, device=device, generator=gen, dtype=torch.float64)
        idx = torch.searchsorted(self._t_cdf, u).clamp(max=len(self.starts) - 1)
        off = (torch.rand(n, device=device, generator=gen, dtype=torch.float64) * self._t_lens[idx]).to(torch.int64)
        return self._t_starts[idx] + off


def _compress_gzip_chunk(data: bytes, level: int = 1) -> bytes:
    return compress_gzip_member(data, level=level)


def _apply_contributor_overlay_np(
    l_sub: np.ndarray,
    r_sub: np.ndarray,
    gp_sub: np.ndarray,
    fl_sub: np.ndarray,
    sb_sub: np.ndarray,
    contrib: ContributorSpec,
    genome: PackedGenome,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply optional `contrib.haplotype_overlay` hook to left/right read code arrays."""
    overlay = contrib.haplotype_overlay
    if overlay is None or len(gp_sub) == 0:
        return l_sub, r_sub
    chrom_indices, starts = genome.locate(gp_sub)
    base_ctx: Dict[str, Any] = {
        "contributor": contrib.name,
        "role": contrib.role,
        "chrom_indices": chrom_indices,
        "starts": starts,
        "fragment_lengths": fl_sub,
        "strand_bits": sb_sub,
    }
    l_out = np.asarray(overlay(l_sub, {**base_ctx, "end": "left"}), dtype=np.uint8)
    r_out = np.asarray(overlay(r_sub, {**base_ctx, "end": "right"}), dtype=np.uint8)
    if l_out.shape != l_sub.shape or r_out.shape != r_sub.shape:
        raise ValueError(
            f"haplotype_overlay on {contrib.name!r} returned shapes {(l_out.shape, r_out.shape)}, "
            f"expected {(l_sub.shape, r_sub.shape)}"
        )
    return l_out, r_out


# Module-level CPU worker state (mmap reference -> minimal memory per process)
_CPU_W_GENOME: Optional[PackedGenome] = None
_CPU_W_CFG: Optional[Dict[str, Any]] = None


_CPU_W_HAP_TABLE: Optional[SampleHaplotypeTable] = None


def _apply_snps_and_denom_np(
    x_kv: np.ndarray,
    p5: np.ndarray,
    st: np.ndarray,
    snp_pos: np.ndarray,
    snp_alt: np.ndarray,
    rho_snp_max: np.ndarray,
) -> np.ndarray:
    """Apply all haploid SNPs in each read's `[lo, hi]` window in-place and return `sum_{r in [lo,hi]} rho_snp_max[r]`."""
    m = len(snp_pos)
    n = len(p5)
    denom = np.zeros(n, dtype=np.float64)
    if m == 0 or n == 0:
        return denom
    k = int(x_kv.shape[1])
    lo = np.where(st, p5, p5 - (k - 1))
    hi = np.where(st, p5 + (k - 1), p5)
    idx0 = np.searchsorted(snp_pos, lo, side="left")
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not in_b.any():
            break
        hit = np.zeros(n, dtype=bool)
        ib_i = np.nonzero(in_b)[0]
        hit[ib_i] = snp_pos[idx[ib_i]] <= hi[ib_i]
        if not hit.any():
            break
        ai = np.nonzero(hit)[0]
        idx_a = idx[ai]
        g = snp_pos[idx_a]
        denom[ai] += rho_snp_max[idx_a]
        alt_p = snp_alt[idx_a]
        j = np.where(st[ai], g - p5[ai], p5[ai] - g)
        valid_j = (j >= 0) & (j < k)
        if valid_j.any():
            ai_v = ai[valid_j]
            j_v = j[valid_j]
            ap_v = alt_p[valid_j]
            not_n = x_kv[ai_v, j_v] < 4
            if not_n.any():
                ai_n = ai_v[not_n]
                j_n = j_v[not_n]
                ap_n = ap_v[not_n]
                x_kv[ai_n, j_n] = np.where(st[ai_n], ap_n, COMPLEMENT_LUT[ap_n])
        r += 1
    return denom


def _apply_snps_and_denom_torch(
    x_kv,
    p5,
    st,
    snp_pos_t,
    snp_alt_t,
    rho_snp_max_t,
    b_end_t=None,
    b_body_t=None,
    k_end_split: int = 0,
    b_r0_t=None,
    b_r1_t=None,
    b_r2_t=None,
    b_r3_t=None,
    k_r0: int = 0,
    k_r1: int = 0,
    k_r2: int = 0,
):
    """GPU PyTorch twin of `_apply_snps_and_denom_np` (with optional exact per-SNP 2- or 4-region bounds)."""
    device = x_kv.device
    m = int(snp_pos_t.numel())
    n = int(p5.numel())
    denom = torch.zeros(n, device=device, dtype=torch.float32)
    if m == 0 or n == 0:
        return denom
    k = int(x_kv.shape[1])
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
    lo = torch.where(st, p5, p5 - (k - 1))
    hi = torch.where(st, p5 + (k - 1), p5)
    idx0 = torch.searchsorted(snp_pos_t, lo, right=False)
    use_4reg = (
        b_r0_t is not None
        and b_r1_t is not None
        and b_r2_t is not None
        and b_r3_t is not None
    )
    use_split_b = (not use_4reg) and (b_end_t is not None) and (b_body_t is not None)
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not in_b.any():
            break
        safe_idx = idx.clamp(max=m - 1)
        hit = in_b & (snp_pos_t[safe_idx] <= hi)
        if not hit.any():
            break
        ai = torch.nonzero(hit, as_tuple=False).squeeze(1)
        idx_a = idx[ai]
        g = snp_pos_t[idx_a]
        alt_p = snp_alt_t[idx_a]
        j = torch.where(st[ai], g - p5[ai], p5[ai] - g)
        if use_4reg:
            b_hit = torch.where(
                j < k_r0,
                b_r0_t[idx_a],
                torch.where(j < k_r1, b_r1_t[idx_a], torch.where(j < k_r2, b_r2_t[idx_a], b_r3_t[idx_a])),
            )
            denom[ai] = denom[ai] + b_hit
        elif use_split_b:
            denom[ai] = denom[ai] + torch.where(j < k_end_split, b_end_t[idx_a], b_body_t[idx_a])
        else:
            denom[ai] = denom[ai] + rho_snp_max_t[idx_a]
        valid_j = (j >= 0) & (j < k)
        if valid_j.any():
            ai_v = ai[valid_j]
            j_v = j[valid_j]
            ap_v = alt_p[valid_j]
            not_n = x_kv[ai_v, j_v] < 4
            if not_n.any():
                ai_n = ai_v[not_n]
                j_n = j_v[not_n]
                ap_n = ap_v[not_n]
                x_kv[ai_n, j_n] = torch.where(st[ai_n], ap_n, comp_lut[ap_n.long()])
        r += 1
    return denom


def _fuse_acc_spec_np(acc_spec: _ExactAcceptanceSpec) -> Dict[str, Any]:
    """Pre-fuse base weights and per-sample physical tilts into single-pass NumPy arrays."""
    k_end = int(acc_spec.k_end)
    we_f_np = acc_spec.w_end_base.astype(np.float64).copy() if acc_spec.w_end_base is not None else None
    k_end_f = k_end
    if acc_spec.r_end7_lut is not None and k_end == 7:
        r7 = acc_spec.r_end7_lut.astype(np.float64)
        we_f_np = r7.copy() if we_f_np is None else (we_f_np * r7)
    elif acc_spec.r_end4_lut is not None:
        r4 = acc_spec.r_end4_lut.astype(np.float64)
        if we_f_np is not None and k_end == 7:
            we_f_np = we_f_np * r4[np.arange(16384, dtype=np.int32) >> 6]
        elif we_f_np is not None and k_end == 6:
            we_f_np = we_f_np * r4[np.arange(4096, dtype=np.int32) >> 4]
        else:
            we_f_np = r4.copy()
            k_end_f = 4

    wc_b_np = acc_spec.w_comp_base if acc_spec.w_comp_base is not None else acc_spec.w_comp
    wc_f_np = wc_b_np.astype(np.float64).copy() if wc_b_np is not None else None
    if acc_spec.r_comp_lut is not None:
        rc_np = acc_spec.r_comp_lut.astype(np.float64)
        wc_f_np = rc_np.copy() if wc_f_np is None else (wc_f_np * rc_np)

    fl_b_np = acc_spec.flank_log_base if acc_spec.flank_log_base is not None else acc_spec.flank_log_weights
    fd_b_np = acc_spec.flank_dinuc_base if acc_spec.flank_dinuc_base is not None else acc_spec.flank_dinuc_log_weights
    ik4_b_np = acc_spec.interior_kmer4_base
    hp_b_np = acc_spec.hp_log_base

    def _add_pad_rows(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if a is None and b is None:
            return None
        if a is None:
            return np.asarray(b, dtype=np.float64).copy()
        if b is None:
            return np.asarray(a, dtype=np.float64).copy()
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        L = max(aa.shape[0], bb.shape[0])
        out = np.zeros((L, aa.shape[1]), dtype=np.float64)
        out[: aa.shape[0]] += aa
        out[: bb.shape[0]] += bb
        return out

    fl_f_np = _add_pad_rows(fl_b_np, acc_spec.delta_flank_log)
    dn_f_np = _add_pad_rows(fd_b_np, acc_spec.delta_dinuc_log)
    ik4_f_np = None
    if ik4_b_np is not None or acc_spec.delta_ik4_log is not None:
        ik4_f_np = np.zeros(256, dtype=np.float64)
        if ik4_b_np is not None:
            ik4_f_np += np.asarray(ik4_b_np, dtype=np.float64).reshape(256)
        if acc_spec.delta_ik4_log is not None:
            ik4_f_np += np.asarray(acc_spec.delta_ik4_log, dtype=np.float64).reshape(256)
    hp_f_np = None
    if hp_b_np is not None or acc_spec.delta_hp_log is not None:
        hp_f_np = np.zeros(2, dtype=np.float64)
        if hp_b_np is not None:
            hp_f_np += np.asarray(hp_b_np, dtype=np.float64).reshape(2)
        if acc_spec.delta_hp_log is not None:
            hp_f_np += np.asarray(acc_spec.delta_hp_log, dtype=np.float64).reshape(2)

    return {
        "k_end_f": k_end_f,
        "we_f_np": we_f_np,
        "wc_b_np": wc_b_np,
        "wc_f_np": wc_f_np,
        "wc_fused_max": float(wc_f_np.max()) if wc_f_np is not None else 1.0,
        "fl_b_np": fl_b_np,
        "fd_b_np": fd_b_np,
        "ik4_b_np": ik4_b_np,
        "hp_b_np": hp_b_np,
        "fl_f_np": fl_f_np,
        "dn_f_np": dn_f_np,
        "ik4_f_np": ik4_f_np,
        "hp_f_np": hp_f_np,
        "d_log_shift": float(acc_spec.delta_flank_max + acc_spec.delta_ik4_max + acc_spec.delta_hp_max),
    }


def _build_4reg_luts_np(
    wc_b_np: np.ndarray,
    gc_min: int,
    cpg_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact `(3, 3, ng, ng, nc)` 1-bp GCxCpG ratio-max LUT and `(ng, ng, nc)` value-max LUT."""
    ng, nc = wc_b_np.shape
    wc_f = np.asarray(wc_b_np, dtype=np.float64)
    rc_pt = np.zeros((3, 3, ng, nc), dtype=np.float64)
    for gi in range(ng):
        g_up = 50 if gi == ng - 1 else (gc_min + gi)
        for ci in range(nc):
            if 2 * ci > g_up:
                continue
            v0 = float(wc_f[gi, ci])
            for dg in (-1, 0, 1):
                gi2_cands = []
                g_step = gi + dg
                if 0 <= g_step < ng:
                    gi2_cands.append(g_step)
                if (gi == 0 and gc_min > 0 and dg != 0) or (gi == ng - 1 and dg != 0):
                    gi2_cands.append(gi)
                if not gi2_cands:
                    continue
                for dc in (-1, 0, 1):
                    ci2_cands = []
                    c_step = ci + dc
                    if 0 <= c_step < nc:
                        ci2_cands.append(c_step)
                    if ci == nc - 1 and dc != 0:
                        ci2_cands.append(ci)
                    if not ci2_cands:
                        continue
                    for gi2 in gi2_cands:
                        g2_up = 50 if gi2 == ng - 1 else (gc_min + gi2)
                        for ci2 in ci2_cands:
                            if 2 * ci2 > g2_up:
                                continue
                            v1 = float(wc_f[gi2, ci2])
                            if v1 > 0.0:
                                if v0 <= 0.0:
                                    rc_pt[dg + 1, dc + 1, gi, ci] = np.inf
                                else:
                                    r = v1 / v0
                                    if r > rc_pt[dg + 1, dc + 1, gi, ci]:
                                        rc_pt[dg + 1, dc + 1, gi, ci] = r

    rc_lut = np.zeros((3, 3, ng, ng, nc), dtype=np.float32)
    for d_idx in range(9):
        dg_i, dc_i = divmod(d_idx, 3)
        pt = rc_pt[dg_i, dc_i]
        for g_lo in range(ng):
            cum_g = np.maximum.accumulate(pt[g_lo:, :], axis=0)
            cum_gc = np.maximum.accumulate(cum_g, axis=1)
            rc_lut[dg_i, dc_i, g_lo, g_lo:, :] = cum_gc.astype(np.float32)

    wc_lut = np.zeros((ng, ng, nc), dtype=np.float32)
    for g_lo in range(ng):
        cum_g = np.maximum.accumulate(wc_f[g_lo:, :], axis=0)
        cum_gc = np.maximum.accumulate(cum_g, axis=1)
        wc_lut[g_lo, g_lo:, :] = cum_gc.astype(np.float32)

    return rc_lut, wc_lut


def _cpu_worker_init(npy_path: str, meta_dict: Dict[str, Any], cfg_dict: Dict[str, Any]):
    global _CPU_W_GENOME, _CPU_W_CFG, _CPU_W_HAP_TABLE
    codes = np.load(npy_path, mmap_mode="r")
    _CPU_W_GENOME = PackedGenome(
        codes=codes,
        names=meta_dict["names"],
        lengths=meta_dict["lengths"],
        offsets=meta_dict["offsets"],
        source=meta_dict.get("source", ""),
        sha256=meta_dict.get("sha256", ""),
        npy_path=Path(npy_path),
    )
    _CPU_W_CFG = cfg_dict
    max_hap = 4 if any(int(c.haplotype_slot) >= 2 for c in cfg_dict.get("contributors", [])) else 3
    _CPU_W_HAP_TABLE = SampleHaplotypeTable(
        _CPU_W_GENOME, int(cfg_dict["seed"]), float(cfg_dict.get("snp_rate", 0.0)), n_haplotypes=max_hap
    )
    cfg_dict["_hap_copies_by_contrib"] = [
        _CPU_W_HAP_TABLE.copy_tables_for_contributor(c, _CPU_W_GENOME)
        for c in cfg_dict.get("contributors", [])
    ]


def _diverge_bases_np(seq_r: np.ndarray, sat_div: float, rng: np.random.Generator) -> np.ndarray:
    if sat_div <= 0.0 or seq_r.size == 0:
        return seq_r
    dm = (rng.random(seq_r.shape) < sat_div) & (seq_r < 4)
    if dm.any():
        di, dj = np.nonzero(dm)
        ud = rng.random(len(di), dtype=np.float32)
        rb = seq_r[di, dj]
        seq_r[di, dj] = np.where(
            ud < 0.67,
            _TI_LUT_NP[rb],
            np.where(ud < 0.835, _TV1_LUT_NP[rb], _TV2_LUT_NP[rb]),
        )
    return seq_r


def _sample_accepted_unmapped_np(
    k_u: int,
    rl: int,
    rng: np.random.Generator,
    acc_spec: Optional[_ExactAcceptanceSpec],
    max_loops_cfg: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Sample `k_u` unmapped human Markov-1 reads; passes through exact acceptance when `acc_spec` is set."""
    if k_u <= 0:
        return np.empty((0, rl), dtype=np.uint8), 0
    if acc_spec is None:
        return _rand_human_dinuc_np(k_u, rl, rng), k_u

    k_end = acc_spec.k_end
    p1_lut = acc_spec.p1_lut
    w_comp = acc_spec.w_comp
    comp_scale = acc_spec.comp_scale
    w_comp_norm = acc_spec.w_comp_norm
    gc_min, gc_max, cpg_max = acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max

    batch = min(200_000, max(16_384, k_u * 20))
    if max_loops_cfg is not None:
        max_loops = max(1, int(max_loops_cfg))
    else:
        max_loops = max(800, int(math.ceil(k_u / max(batch * 0.0005, 1.0))))

    acc_parts: List[np.ndarray] = []
    have = 0
    loops = 0
    while have < k_u and loops < max_loops:
        loops += 1
        if p1_lut is not None and k_end > 0:
            pref = _rand_human_dinuc_np(batch, k_end, rng)
            ke = _encode_endk_np(pref, k_end)
            m1 = rng.random(batch) < p1_lut[ke]
            if not m1.any():
                continue
            pref_s = pref[m1]
            ke_s = ke[m1]
            tail = _rand_human_dinuc_continue_np(pref_s[:, -1], rl - k_end, rng)
            cand = np.concatenate([pref_s, tail], axis=1)
            if comp_scale is not None and (w_comp is not None or acc_spec.has_flank):
                w_tail = np.ones(len(cand), dtype=np.float64)
                if w_comp is not None:
                    gb, cb = _comp_bin_np(cand, gc_min, gc_max, cpg_max)
                    w_tail *= w_comp[gb, cb]
                if acc_spec.has_flank:
                    from .end_model import eval_flank_logw_np
                    kv = min(rl, acc_spec.k_valid)
                    fl_w = acc_spec.flank_log_weights[:kv] if acc_spec.flank_log_weights is not None else None
                    fd_w = acc_spec.flank_dinuc_log_weights[: max(0, kv - 1)] if acc_spec.flank_dinuc_log_weights is not None else None
                    w_tail *= np.exp(
                        eval_flank_logw_np(
                            cand[:, :kv], fl_w, fd_w, k_end=k_end,
                            interior_kmer4_log_weights=acc_spec.interior_kmer4_log_weights,
                            hp_log_weights=acc_spec.hp_log_weights,
                        )
                    )
                m2 = rng.random(len(cand)) < (w_tail * comp_scale[ke_s])
                if not m2.any():
                    continue
                cand = cand[m2]
        else:
            cand = _rand_human_dinuc_np(batch, rl, rng)
            if acc_spec.has_flank:
                w_c = _eval_exact_weight_np(cand, acc_spec)
                m2 = rng.random(len(cand)) < (w_c / acc_spec.w_max_true)
            else:
                assert w_comp_norm is not None
                gb, cb = _comp_bin_np(cand, gc_min, gc_max, cpg_max)
                m2 = rng.random(len(cand)) < w_comp_norm[gb, cb]
            if not m2.any():
                continue
            cand = cand[m2]
        acc_parts.append(cand)
        have += len(cand)

    if have < k_u:
        raise RuntimeError(
            f"Unmapped rejection sampling exhausted loop budget ({loops}/{max_loops} loops): "
            f"accepted {have:,}/{k_u:,}. Refusing to emit unscored unmapped reads."
        )
    return np.vstack(acc_parts)[:k_u], 0


def _resolve_polyg_early_probs(profile: "FragmentomicsProfile", qc: Dict[str, Any]) -> Tuple[str, np.ndarray]:
    """Resolve effective early poly-G mode and per-sample error/prefix distribution."""
    mode = str(getattr(profile, "polyg_early_mode", "prefix"))
    probs = np.asarray(
        getattr(profile, "polyg_early_start_probs", np.array([0.22, 0.48, 0.10, 0.09, 0.07, 0.04], dtype=np.float64)),
        dtype=np.float64,
    )
    odds_raw = qc.get("polyg_early_g50_odds")
    if odds_raw is not None and float(odds_raw) > 0.0 and mode == "scatter" and len(probs) >= 2:
        odds_s = float(odds_raw)
        p0_s = odds_s / (1.0 + odds_s)
        probs_rest = np.maximum(probs[1:], 0.0)
        probs_rest = probs_rest / max(float(probs_rest.sum()), 1e-12)
        probs = np.concatenate([[p0_s], (1.0 - p0_s) * probs_rest])
    return mode, probs


def _normalize_polyg_early_probs(start_probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(start_probs, dtype=np.float64).reshape(-1)
    if len(probs) == 0 or float(probs.sum()) <= 0.0:
        probs = np.array([0.22, 0.48, 0.10, 0.09, 0.07, 0.04], dtype=np.float64)
    probs = np.maximum(probs, 0.0)
    return probs / float(probs.sum())


def _compute_polyg_early_w_max(
    rl: int,
    n_s: int,
    acc_spec: _ExactAcceptanceSpec,
    mode: str,
) -> float:
    """Compute exact tight upper bound `w_max_local <= acc_spec.w_max_true` over reachable early poly-G support."""
    w_true = float(acc_spec.w_max_true)
    if acc_spec.w_end is None and acc_spec.w_comp is None and not acc_spec.has_flank:
        return w_true
    kv = min(rl, acc_spec.k_valid)
    w50 = min(50, rl)
    k_end = int(acc_spec.k_end)
    fl = acc_spec.flank_log_weights[:kv] if acc_spec.flank_log_weights is not None else None
    dn = acc_spec.flank_dinuc_log_weights[: max(0, kv - 1)] if acc_spec.flank_dinuc_log_weights is not None else None
    ik4 = acc_spec.interior_kmer4_log_weights
    hp = acc_spec.hp_log_weights
    is_scatter = str(mode) == "scatter"

    if is_scatter:
        k_max = min(max(0, n_s - 1), w50)
        if acc_spec.w_end is not None and k_end > 0:
            idx = np.arange(4 ** k_end, dtype=np.int32)
            no_c = np.ones(len(idx), dtype=bool)
            n_non_g = np.zeros(len(idx), dtype=np.int32)
            for j in range(k_end):
                b = (idx >> (2 * (k_end - 1 - j))) & 3
                no_c &= (b != 1)
                n_non_g += (b != 2).astype(np.int32)
            reach_e = no_c & (n_non_g <= k_max)
            w_end_m = float(acc_spec.w_end[reach_e].max()) if np.any(reach_e) else 0.0
        else:
            w_end_m = 1.0

        if acc_spec.w_comp is not None and kv >= 50:
            gb_lo = int(np.clip(max(0, w50 - k_max), acc_spec.gc_min, acc_spec.gc_max)) - acc_spec.gc_min
            gb_hi = int(np.clip(w50, acc_spec.gc_min, acc_spec.gc_max)) - acc_spec.gc_min
            w_comp_m = float(acc_spec.w_comp[gb_lo : gb_hi + 1, 0].max())
        else:
            w_comp_m = 1.0

        from .end_model import eval_flank_logw_np

        g_all = np.full((1, kv), 2, dtype=np.uint8)
        L_g = float(
            eval_flank_logw_np(
                g_all, fl, dn, k_end=k_end, interior_kmer4_log_weights=ik4, hp_log_weights=None
            )[0]
        )
        k_body = min(k_max, max(0, w50 - k_end))
        k_dn = min(k_max, max(0, w50 - max(0, k_end - 1)))

        dL_fl = 0.0
        if fl is not None and k_body > 0:
            p_fl_hi = min(w50, kv, int(fl.shape[0]))
            if p_fl_hi > k_end:
                fl_sub = fl[k_end:p_fl_hi]
                pos_gain = np.maximum(0.0, np.maximum(fl_sub[:, 0] - fl_sub[:, 2], fl_sub[:, 3] - fl_sub[:, 2]))
                k_take = min(k_body, len(pos_gain))
                dL_fl = float(np.sort(pos_gain)[-k_take:].sum())

        dL_dn = 0.0
        if dn is not None and k_dn > 0:
            p_dn_lo = max(0, k_end - 1)
            p_dn_hi = min(w50, int(dn.shape[0]))
            if p_dn_hi > p_dn_lo:
                agt_dn = np.array([a * 4 + b for a in (0, 2, 3) for b in (0, 2, 3)], dtype=np.int32)
                max_gain_dn = float(np.maximum(0.0, dn[p_dn_lo:p_dn_hi, agt_dn] - dn[p_dn_lo:p_dn_hi, 10:11]).max())
                dL_dn = 2.0 * float(k_dn) * max_gain_dn

        dL_k4 = 0.0
        if ik4 is not None and min(50, kv) >= k_end + 4 and k_body > 0:
            k4_idx = np.arange(256, dtype=np.int32)
            agt4 = (
                (((k4_idx >> 6) & 3) != 1)
                & (((k4_idx >> 4) & 3) != 1)
                & (((k4_idx >> 2) & 3) != 1)
                & ((k4_idx & 3) != 1)
            )
            dL_k4 = 4.0 * float(k_body) * float(np.maximum(0.0, ik4[agt4] - ik4[170]).max())

        dL_hp = 0.0
        if hp is not None and len(hp) >= 2:
            dL_hp = float(max(0.0, float(hp[0]), float(hp[0] + hp[1])))

        return min(w_true, w_end_m * w_comp_m * math.exp(L_g + dL_fl + dL_dn + dL_k4 + dL_hp) * 1.001)

    if n_s <= 6:
        if acc_spec.w_end is not None and k_end > 0:
            idx = np.arange(4 ** k_end, dtype=np.int32)
            reach_e = np.ones(len(idx), dtype=bool)
            for j in range(max(0, n_s - 1), k_end):
                b = (idx >> (2 * (k_end - 1 - j))) & 3
                reach_e &= (b == 2)
            w_end_m = float(acc_spec.w_end[reach_e].max()) if np.any(reach_e) else 0.0
        else:
            w_end_m = 1.0

        if acc_spec.w_comp is not None and kv >= 50:
            gb_lo = int(np.clip(max(0, w50 - (n_s - 1)), acc_spec.gc_min, acc_spec.gc_max)) - acc_spec.gc_min
            gb_hi = int(np.clip(w50, acc_spec.gc_min, acc_spec.gc_max)) - acc_spec.gc_min
            cb_hi = min(acc_spec.cpg_max, n_s // 2)
            w_comp_m = float(acc_spec.w_comp[gb_lo : gb_hi + 1, : cb_hi + 1].max())
        else:
            w_comp_m = 1.0

        from .end_model import eval_flank_logw_np

        g_all = np.full((1, kv), 2, dtype=np.uint8)
        L_g = float(
            eval_flank_logw_np(
                g_all, fl, dn, k_end=k_end, interior_kmer4_log_weights=ik4, hp_log_weights=None
            )[0]
        )
        k_mut = max(0, min(n_s - 1, w50) - k_end)
        dL_fl = 0.0
        if fl is not None and k_mut > 0:
            p_fl_hi = min(n_s - 1, kv, int(fl.shape[0]))
            if p_fl_hi > k_end:
                fl_sub = fl[k_end:p_fl_hi]
                dL_fl = float(np.maximum(0.0, fl_sub.max(axis=1) - fl_sub[:, 2]).sum())
        dL_dn = 0.0
        if dn is not None:
            p_dn_lo = max(0, k_end - 1)
            p_dn_hi = min(n_s - 1, int(dn.shape[0]))
            if p_dn_hi > p_dn_lo:
                dL_dn = float(np.maximum(0.0, dn[p_dn_lo:p_dn_hi].max(axis=1) - dn[p_dn_lo:p_dn_hi, 10]).sum())
        dL_k4 = 0.0
        if ik4 is not None and min(50, kv) >= k_end + 4 and k_mut > 0:
            dL_k4 = 4.0 * float(k_mut) * float(np.maximum(0.0, ik4 - ik4[170]).max())
        dL_hp = 0.0
        if hp is not None and len(hp) >= 2:
            dL_hp = float(max(0.0, float(hp[0]), float(hp[0] + hp[1])))
        return min(w_true, w_end_m * w_comp_m * math.exp(L_g + dL_fl + dL_dn + dL_k4 + dL_hp) * 1.001)

    return w_true


def _sample_polyg_early_np(
    k_ep: int,
    rl: int,
    start_probs: np.ndarray,
    acc_spec: Optional[_ExactAcceptanceSpec],
    rng: np.random.Generator,
    max_loops_cfg: Optional[int] = None,
    mode: str = "prefix",
    w_max_local: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Sample `k_ep` early-onset NextSeq empty-cluster poly-G reads under exact `W(x)/W_max_true`.

    - ``mode='prefix'``: retains `s` uniform random early-cycle bases (`s ~ start_probs`, typically `0..5`)
      followed by pure `'G'` (`2`) across `s..rl`.
    - ``mode='scatter'``: pure `'G'` read with `k ~ start_probs` distinct uniformly scattered A/T dark-cycle
      errors across bases `0..min(50, rl)-1` (exact `gc = 50 - k`, zero prefix `CGGG` artifact, full-read low-Q).
    When `acc_spec` is active, every emitted read is scored under exact `W(x)/W_max_true` (0 unscored).
    """
    probs = _normalize_polyg_early_probs(start_probs)
    cdf = np.cumsum(probs)
    n_s = len(probs)
    pos_grid = np.arange(rl, dtype=np.int64)[None, :]
    is_scatter = str(mode) == "scatter"

    def _build_cand(s_draw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m_b = len(s_draw)
        cand = np.full((m_b, rl), 2, dtype=np.uint8)
        if is_scatter:
            w50 = min(50, rl)
            for k_err in range(1, min(n_s, w50 + 1)):
                rows_k = np.nonzero(s_draw == k_err)[0]
                if len(rows_k) == 0:
                    continue
                pos_k = np.argpartition(rng.random((len(rows_k), w50)), k_err - 1, axis=1)[:, :k_err]
                bases_k = np.where(rng.random((len(rows_k), k_err)) < 0.5, np.uint8(0), np.uint8(3))
                cand[rows_k[:, None], pos_k] = bases_k
            return cand, np.zeros(m_b, dtype=np.int64)
        if n_s > 1:
            pw = min(n_s - 1, rl)
            pref = rng.integers(0, 4, size=(m_b, pw), dtype=np.uint8)
            cand[:, :pw] = np.where(pos_grid[:, :pw] < s_draw[:, None], pref, np.uint8(2))
        return cand, s_draw.astype(np.int64)

    if acc_spec is None:
        s_draw = np.clip(np.searchsorted(cdf, rng.random(k_ep), side="right"), 0, n_s - 1)
        out, s_out = _build_cand(s_draw)
        return out, s_out, k_ep

    kv = min(rl, acc_spec.k_valid)
    if w_max_local is None:
        w_max_local = _compute_polyg_early_w_max(rl, n_s, acc_spec, mode)
    w_denom = float(w_max_local)
    batch = max(64, min(65_536, k_ep * 8)) if (w_denom < 0.25 * acc_spec.w_max_true) else max(512, min(65_536, k_ep * 48))
    max_loops = max(64, int(max_loops_cfg)) if max_loops_cfg is not None else 512
    acc_seqs: List[np.ndarray] = []
    acc_s: List[np.ndarray] = []
    have = 0
    for _ in range(max_loops):
        s_b = np.clip(np.searchsorted(cdf, rng.random(batch), side="right"), 0, n_s - 1)
        cand, s_out_b = _build_cand(s_b)
        w = _eval_exact_weight_np(cand[:, :kv], acc_spec)
        if w_denom > 0.0 and float(w.max()) > w_denom * 1.00001:
            raise AssertionError(
                f"_sample_polyg_early_np bound violated: w.max()={float(w.max()):.6g} > w_max_local={w_denom:.6g}"
            )
        if w_denom <= 0.0:
            if float(w.max()) > 0.0:
                raise AssertionError(
                    f"_sample_polyg_early_np bound violated: w.max()={float(w.max()):.6g} > w_max_local=0"
                )
            break
        keep = (w > 0.0) & (rng.random(batch) < (w / w_denom))
        if keep.any():
            acc_seqs.append(cand[keep])
            acc_s.append(s_out_b[keep])
            have += int(keep.sum())
            if have >= k_ep:
                break
    if have < k_ep:
        raise RuntimeError(
            f"Early-onset poly-G exact rejection sampling exhausted loop budget ({have}/{k_ep} accepted); "
            "refusing to emit unscored reads."
        )
    return np.vstack(acc_seqs)[:k_ep], np.concatenate(acc_s)[:k_ep].astype(np.int64), 0


def _apply_seq_pool_np(
    r1: np.ndarray,
    r2: Optional[np.ndarray],
    fl: np.ndarray,
    r_idx: np.ndarray,
    rl: int,
    pool: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    rate: float,
    sat_div: float,
    rng: np.random.Generator,
    exclude_mask: Optional[np.ndarray] = None,
    acc_spec: Optional[_ExactAcceptanceSpec] = None,
    max_loops_cfg: Optional[int] = None,
    counters: Optional[Dict[str, int]] = None,
    pool_label: str = "seq_pool",
) -> Optional[np.ndarray]:
    """Replace a fraction `rate` of reads with windows from `pool` (CPU NumPy).

    When `acc_spec` is active, every emitted pool read passes through the exact
    same combined acceptance `W(x) / W_max_true` (zero unscored reads; raises
    `RuntimeError` loudly if loop budget is exhausted).
    """
    if (
        rate <= 0.0
        or pool is None
        or getattr(pool, "ndim", 0) != 2
        or pool.shape[0] <= 0
        or pool.shape[1] < rl
    ):
        return None
    n = r1.shape[0]
    n_rep, l_rep = pool.shape
    mask = rng.random(n) < rate
    if exclude_mask is not None:
        mask = mask & (~exclude_mask)
    if not mask.any():
        return mask
    idx_r = np.nonzero(mask)[0]
    k_r = len(idx_r)
    if weights is not None and len(weights) == n_rep and float(np.sum(weights)) > 0.0:
        cdf_r = np.cumsum(np.asarray(weights, dtype=np.float64))
        cdf_r /= cdf_r[-1]
    else:
        cdf_r = None

    if acc_spec is None:
        if cdf_r is not None:
            p_idx = np.clip(np.searchsorted(cdf_r, rng.random(k_r), side="right"), 0, n_rep - 1)
        else:
            p_idx = rng.integers(0, n_rep, size=k_r)
        st_r = rng.random(k_r) < 0.5
        if r2 is not None:
            fl_r = np.clip(fl[idx_r], rl, l_rep)
            max_off = np.maximum(1, l_rep - fl_r + 1)
            off_r = np.floor(rng.random(k_r) * max_off).astype(np.int64)
            pos_l = off_r[:, None] + r_idx
            pos_r = (off_r + fl_r - 1)[:, None] - r_idx
            left_r = pool[p_idx[:, None], pos_l]
            right_r = COMPLEMENT_LUT[pool[p_idx[:, None], pos_r]]
            r1_rep = np.where(st_r[:, None], left_r, right_r)
            r2_rep = np.where(st_r[:, None], right_r, left_r)
        else:
            max_off = max(1, l_rep - rl + 1)
            off_r = rng.integers(0, max_off, size=k_r, dtype=np.int64)
            pos_l = off_r[:, None] + r_idx
            pos_r = (off_r + rl - 1)[:, None] - r_idx
            left_r = pool[p_idx[:, None], pos_l]
            right_r = COMPLEMENT_LUT[pool[p_idx[:, None], pos_r]]
            r1_rep = np.where(st_r[:, None], left_r, right_r)
            r2_rep = None

        if sat_div > 0.0:
            r1_rep = _diverge_bases_np(r1_rep.copy(), sat_div, rng)
            if r2_rep is not None:
                r2_rep = _diverge_bases_np(r2_rep.copy(), sat_div, rng)

        r1[idx_r] = r1_rep
        if r2 is not None and r2_rep is not None:
            r2[idx_r] = r2_rep
        if counters is not None:
            counters["n_unscored_reads"] = counters.get("n_unscored_reads", 0) + k_r
        return mask

    # Exact acceptance rejection loop over pool windows (zero unscored pool reads!)
    k_end = acc_spec.k_end
    p1_lut = acc_spec.p1_lut
    w_comp = acc_spec.w_comp
    comp_scale = acc_spec.comp_scale
    w_comp_norm = acc_spec.w_comp_norm
    gc_min, gc_max, cpg_max = acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max
    k_idx = np.arange(k_end, dtype=np.int64)[None, :] if k_end > 0 else None
    k_valid = min(acc_spec.k_valid, rl)

    batch = min(200_000, max(16_384, k_r * 20))
    if max_loops_cfg is not None:
        max_loops = max(1, int(max_loops_cfg))
    else:
        max_loops = max(800, int(math.ceil(k_r / max(batch * 0.0005, 1.0))))

    fl_pool = np.clip(fl[idx_r], rl, l_rep) if r2 is not None else None
    acc_r1: List[np.ndarray] = []
    acc_r2: List[np.ndarray] = []
    have = 0
    loops = 0
    max_off_se = max(1, l_rep - rl + 1)

    # Exact per-row max proposal when flank is active and sat_div == 0 (fast ~15-25% exact acceptance!)
    if acc_spec.has_flank and sat_div == 0.0 and r2 is None:
        from .end_model import build_pool_row_max

        row_max, _ = build_pool_row_max(
            pool, rl, acc_spec.w_end_base,
            acc_spec.w_comp_base if acc_spec.w_comp_base is not None else acc_spec.w_comp,
            gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
            flank_log_weights=acc_spec.flank_log_base if acc_spec.flank_log_base is not None else acc_spec.flank_log_weights,
            flank_dinuc_log_weights=acc_spec.flank_dinuc_base if acc_spec.flank_dinuc_base is not None else acc_spec.flank_dinuc_log_weights,
            interior_kmer4_log_weights=acc_spec.interior_kmer4_base,
            hp_log_weights=acc_spec.hp_log_base,
            device="cpu",
        )
        prior_w = np.asarray(weights, dtype=np.float64) if (weights is not None and len(weights) == n_rep and float(np.sum(weights)) > 0.0) else np.ones(n_rep, dtype=np.float64)
        eff_w = prior_w * row_max.astype(np.float64)
        eff_sum = float(eff_w.sum())
        if eff_sum <= 0.0:
            raise RuntimeError(
                f"Pool {pool_label!r} rejection sampling exhausted loop budget (0/{max_loops} loops): "
                f"all rows have zero acceptance weight. Refusing to emit unscored pool reads."
            )
        cdf_rm = np.cumsum(eff_w / eff_sum)
        cdf_rm[-1] = 1.0
        while have < k_r and loops < max_loops:
            loops += 1
            p_idx = np.clip(np.searchsorted(cdf_rm, rng.random(batch), side="right"), 0, n_rep - 1)
            st_r = rng.random(batch) < 0.5
            off_r = rng.integers(0, max_off_se, size=batch, dtype=np.int64)
            end_r = off_r + rl - 1
            left_s = pool[p_idx[:, None], off_r[:, None] + r_idx]
            right_s = COMPLEMENT_LUT[pool[p_idx[:, None], end_r[:, None] - r_idx]]
            r1_s = np.where(st_r[:, None], left_s, right_s)
            ok_acgt = (r1_s[:, :k_valid] < 4).all(axis=1)
            if not ok_acgt.any():
                continue
            r1_s = r1_s[ok_acgt]
            p_sub = p_idx[ok_acgt]
            w_b = _eval_exact_weight_np(r1_s, acc_spec, use_base_end=True)
            p_acc = (w_b / np.maximum(row_max[p_sub].astype(np.float64), 1e-30)) * _eval_tilt_mult_np(r1_s, acc_spec)
            m_acc = rng.random(len(r1_s)) < p_acc
            if not m_acc.any():
                continue
            acc_r1.append(r1_s[m_acc])
            have += int(m_acc.sum())
        if have < k_r:
            raise RuntimeError(
                f"Pool {pool_label!r} rejection sampling exhausted loop budget ({loops}/{max_loops} loops): "
                f"accepted {have:,}/{k_r:,}. Refusing to emit unscored pool reads."
            )
        r1[idx_r] = np.vstack(acc_r1)[:k_r]
        return mask

    while have < k_r and loops < max_loops:
        loops += 1
        if cdf_r is not None:
            p_idx = np.clip(np.searchsorted(cdf_r, rng.random(batch), side="right"), 0, n_rep - 1)
        else:
            p_idx = rng.integers(0, n_rep, size=batch)
        st_r = rng.random(batch) < 0.5
        if r2 is not None:
            assert fl_pool is not None
            fl_c = fl_pool[rng.integers(0, k_r, size=batch)]
            max_off = np.maximum(1, l_rep - fl_c + 1)
            off_r = np.floor(rng.random(batch) * max_off).astype(np.int64)
            end_r = off_r + fl_c - 1
        else:
            off_r = rng.integers(0, max_off_se, size=batch, dtype=np.int64)
            end_r = off_r + rl - 1

        if p1_lut is not None and k_end > 0 and k_idx is not None:
            l_k = pool[p_idx[:, None], off_r[:, None] + k_idx]
            r_k = COMPLEMENT_LUT[pool[p_idx[:, None], end_r[:, None] - k_idx]]
            b_k = np.where(st_r[:, None], l_k, r_k)
            if sat_div > 0.0:
                b_k = _diverge_bases_np(b_k.copy(), sat_div, rng)
            no_n = (b_k < 4).all(axis=1)
            if not no_n.any():
                continue
            p_idx, st_r, off_r, end_r, b_k = p_idx[no_n], st_r[no_n], off_r[no_n], end_r[no_n], b_k[no_n]
            ke = _encode_endk_np(b_k, k_end)
            m1 = rng.random(len(p_idx)) < p1_lut[ke]
            if not m1.any():
                continue
            p_idx, st_r, off_r, end_r, b_k, ke = p_idx[m1], st_r[m1], off_r[m1], end_r[m1], b_k[m1], ke[m1]
        else:
            b_k = None
            ke = None

        # Extract full rl bases on Stage-1A survivors
        pos_l = off_r[:, None] + r_idx
        pos_r = end_r[:, None] - r_idx
        left_s = pool[p_idx[:, None], pos_l]
        right_s = COMPLEMENT_LUT[pool[p_idx[:, None], pos_r]]
        r1_s = np.where(st_r[:, None], left_s, right_s)
        r2_s = np.where(st_r[:, None], right_s, left_s) if r2 is not None else None
        if sat_div > 0.0:
            if b_k is not None and k_end > 0:
                r1_s = r1_s.copy()
                r1_s[:, :k_end] = b_k
                r1_s[:, k_end:] = _diverge_bases_np(r1_s[:, k_end:], sat_div, rng)
            else:
                r1_s = _diverge_bases_np(r1_s.copy(), sat_div, rng)
            if r2_s is not None:
                r2_s = _diverge_bases_np(r2_s.copy(), sat_div, rng)

        ok_acgt = (r1_s[:, :k_valid] < 4).all(axis=1)
        if not ok_acgt.any():
            continue
        r1_s = r1_s[ok_acgt]
        if r2_s is not None:
            r2_s = r2_s[ok_acgt]
        if ke is not None:
            ke = ke[ok_acgt]

        if w_comp is not None or acc_spec.has_flank:
            if comp_scale is not None and ke is not None:
                w_tail = np.ones(len(r1_s), dtype=np.float64)
                if w_comp is not None:
                    gb, cb = _comp_bin_np(r1_s, gc_min, gc_max, cpg_max)
                    w_tail *= w_comp[gb, cb]
                if acc_spec.has_flank:
                    from .end_model import eval_flank_logw_np
                    fl_w = acc_spec.flank_log_weights[:k_valid] if acc_spec.flank_log_weights is not None else None
                    fd_w = acc_spec.flank_dinuc_log_weights[: max(0, k_valid - 1)] if acc_spec.flank_dinuc_log_weights is not None else None
                    w_tail *= np.exp(
                        eval_flank_logw_np(
                            r1_s[:, :k_valid], fl_w, fd_w, k_end=k_end,
                            interior_kmer4_log_weights=acc_spec.interior_kmer4_log_weights,
                            hp_log_weights=acc_spec.hp_log_weights,
                        )
                    )
                p2 = w_tail * comp_scale[ke]
            elif acc_spec.has_flank:
                p2 = _eval_exact_weight_np(r1_s, acc_spec) / acc_spec.w_max_true
            else:
                assert w_comp_norm is not None
                gb, cb = _comp_bin_np(r1_s, gc_min, gc_max, cpg_max)
                p2 = w_comp_norm[gb, cb]
            m2 = rng.random(len(r1_s)) < p2
            if not m2.any():
                continue
            r1_s = r1_s[m2]
            if r2_s is not None:
                r2_s = r2_s[m2]

        acc_r1.append(r1_s)
        if r2_s is not None:
            acc_r2.append(r2_s)
        have += len(r1_s)

    if have < k_r:
        raise RuntimeError(
            f"Pool {pool_label!r} rejection sampling exhausted loop budget ({loops}/{max_loops} loops): "
            f"accepted {have:,}/{k_r:,}. Refusing to emit unscored pool reads."
        )
    r1[idx_r] = np.vstack(acc_r1)[:k_r]
    if r2 is not None and acc_r2:
        r2[idx_r] = np.vstack(acc_r2)[:k_r]
    return mask


def _cpu_worker_plan_render_and_gz(task):
    """
    Fully parallel CPU worker: performs BOTH 2-Stage Cascaded Planning AND Rendering + Gzip
    directly inside the worker process (mmap reference, zero 8.3GB pickle IPC, scales linearly to 32+ cores!).
    """
    chunk_id, start_id, n_chunk, chunk_seed = task
    genome = _CPU_W_GENOME
    cfg = _CPU_W_CFG
    assert genome is not None and cfg is not None

    profile = cfg["profile"]
    hooks = cfg["hooks"]
    contribs = cfg["contributors"]
    theta_sample = cfg["theta_sample"]
    dup_rate = cfg["dup_rate"]

    # Reuse lightweight CPU engine bound to mmap genome
    eng = FastCfDNAEngine(genome=genome, profile=profile, backend="cpu")
    # Maternal cfDNA (~1-FF) is always XX regardless of fetal sex, so maternal chrY cross-mapping applies to both sexes
    female_floor = profile.female_chry_floor
    bin_scales = cfg.get("bin_scales")
    dosages = [
        _ExactDosageSampler(genome, c, profile, female_chry_floor=female_floor, bin_scale_by_contig=bin_scales)
        for c in contribs
    ]
    counts = eng._allocate_counts(n_chunk, contribs)

    hap_by_c = cfg.get("_hap_copies_by_contrib")
    gp_list, fl_list, st_list, cid_list, sb_list = [], [], [], [], []
    for idx, (c, cnt, d) in enumerate(zip(contribs, counts, dosages)):
        if cnt <= 0:
            continue
        gp, fl, st, sb = eng._plan_contributor_np(
            cnt, d, theta_sample, profile.e2_cap, c, dup_rate,
            np.random.default_rng(chunk_seed + idx * 7919), hooks.focus_regions,
            pileup_rate=cfg.get("pileup_rate"),
            hap_copies=hap_by_c[idx] if hap_by_c is not None else None,
            phys_tilts=cfg.get("phys_tilts"),
        )
        gp_list.append(gp)
        fl_list.append(fl)
        st_list.append(st)
        cid_list.append(np.full(len(gp), idx, dtype=np.int32))
        sb_list.append(sb)

    rng_p = np.random.default_rng(chunk_seed + 99991)
    gpos = np.concatenate(gp_list)
    fl = np.concatenate(fl_list)
    st = np.concatenate(st_list)
    cid = np.concatenate(cid_list)
    sbits = np.concatenate(sb_list)
    perm = rng_p.permutation(len(gpos))
    gpos, fl, st, cid, sbits = gpos[perm], fl[perm], st[perm], cid[perm], sbits[perm]

    local_counters: Dict[str, int] = {"n_unscored_reads": 0}
    cfg["_counters"] = local_counters
    cid_out, gz1, gz2, tgz = _cpu_worker_render_and_gz((chunk_id, start_id, gpos, fl, st, cid, sbits))
    return cid_out, gz1, gz2, tgz, float(fl.mean()), float(fl.var()), int(local_counters["n_unscored_reads"])


def _render_chunk_sequences_np(
    gpos: np.ndarray,
    fl: np.ndarray,
    st: np.ndarray,
    cid: np.ndarray,
    sbits: np.ndarray,
    genome: PackedGenome,
    cfg: Dict[str, Any],
    chunk_id: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Render `(r1, q1, r2_q)` uint8 base & Phred+33 arrays for one planned chunk."""
    n = len(gpos)
    rl = cfg["read_length"]
    paired = cfg["paired"]
    rng = np.random.default_rng(cfg["seed"] + chunk_id * 10007)

    r_idx = np.arange(rl, dtype=np.int64)[None, :]
    l_pos = np.clip(gpos[:, None] + r_idx, 0, genome.total_length - 1)
    r_pos = np.clip((gpos + fl - 1)[:, None] - r_idx, 0, genome.total_length - 1)
    left = genome.codes[l_pos].copy()
    right = COMPLEMENT_LUT[genome.codes[r_pos]]

    # Apply procedural diploid/triploid/UPD haplotypes & condition alterations per contributor
    contributors: List[ContributorSpec] = cfg["contributors"]
    snp_rate = cfg["snp_rate"]
    sample_seed = cfg["seed"]
    hap_by_c = cfg.get("_hap_copies_by_contrib")
    for c_idx, contrib in enumerate(contributors):
        mask = cid == c_idx
        if not mask.any():
            continue
        sub_idx = np.nonzero(mask)[0]
        if hap_by_c is not None and c_idx < len(hap_by_c):
            l_sub = left[sub_idx].copy()
            r_sub = right[sub_idx].copy()
            copies_c = hap_by_c[c_idx]
            n_cp = len(copies_c)
            if n_cp > 0 and any(len(cp) > 0 for cp, _ in copies_c):
                copy_ids = (sbits[sub_idx] & 3) % n_cp
                gp_sub = gpos[sub_idx]
                rp_sub = np.clip(gp_sub + fl[sub_idx] - 1, 0, genome.total_length - 1)
                for ci_k, (sp_c, sa_c) in enumerate(copies_c):
                    if len(sp_c) == 0:
                        continue
                    mc = copy_ids == ci_k
                    if not mc.any():
                        continue
                    mi = np.nonzero(mc)[0]
                    l_part = l_sub[mi]
                    r_part = r_sub[mi]
                    apply_copy_snps_window_np(l_part, gp_sub[mi], np.ones(len(mi), dtype=bool), sp_c, sa_c)
                    apply_copy_snps_window_np(r_part, rp_sub[mi], np.zeros(len(mi), dtype=bool), sp_c, sa_c)
                    l_sub[mi] = l_part
                    r_sub[mi] = r_part
        else:
            upd_g = [
                (genome.global_pos(u.chrom, u.start), genome.global_pos(u.chrom, min(u.end, genome.contig_length(u.chrom) - 1)), u.origin)
                for u in contrib.upd_intervals
                if genome.has_contig(u.chrom) and 0 <= u.start < genome.contig_length(u.chrom)
            ]
            l_sub = apply_procedural_haplotypes_np(
                left[sub_idx], l_pos[sub_idx], gpos[sub_idx], sbits[sub_idx],
                contrib.haplotype_slot, sample_seed, False, snp_rate, upd_g,
            )
            r_sub = apply_procedural_haplotypes_np(
                right[sub_idx], r_pos[sub_idx], gpos[sub_idx], sbits[sub_idx],
                contrib.haplotype_slot, sample_seed, True, snp_rate, upd_g,
            )
        l_sub, r_sub = apply_condition_alterations_np(
            l_sub, r_sub, gpos[sub_idx], fl[sub_idx], sbits[sub_idx],
            contrib, genome, rl, rng,
        )
        if contrib.haplotype_overlay is not None:
            l_sub, r_sub = _apply_contributor_overlay_np(
                l_sub, r_sub, gpos[sub_idx], fl[sub_idx], sbits[sub_idx], contrib, genome
            )
        left[sub_idx] = l_sub
        right[sub_idx] = r_sub

    # Adapter read-through when frag_len < read_len
    beyond = r_idx >= fl[:, None]
    if beyond.any():
        bi, bj = np.nonzero(beyond)
        ad_i = np.minimum(bj - fl[bi], rl - 1)
        left[bi, bj] = cfg["adapter1"][ad_i]
        right[bi, bj] = cfg["adapter2"][ad_i]

    r1 = np.where(st[:, None], left, right)
    r2 = np.where(st[:, None], right, left) if paired else None

    # Resolve exact acceptance spec (M1/M2 6-mer/7-mer + GCxCpG) so EVERY pool/artifact read is scored
    acc_spec: Optional[_ExactAcceptanceSpec] = cfg.get("acceptance_spec")
    if acc_spec is None and "profile" in cfg:
        prof_c = cfg["profile"]
        th_s = cfg.get("theta_sample")
        delta_e4 = (
            (np.asarray(th_s[:256], dtype=np.float64) - np.asarray(prof_c.theta[:256], dtype=np.float64))
            if th_s is not None
            else None
        )
        acc_spec = _build_exact_acceptance_spec(
            prof_c, contributor=None, delta_t_end4=delta_e4, phys_tilts=cfg.get("phys_tilts")
        )
    max_loops_cfg = getattr(cfg.get("profile"), "max_rejection_loops", None) if "profile" in cfg else None
    counters: Optional[Dict[str, int]] = cfg.get("_counters")

    # Pericentromeric / KI/GL repeat pool + GRCh38 MAPQ==0 pool injection (right before indels)
    sat_div = float(cfg.get("satellite_divergence_rate", 0.0))
    rep_m = _apply_seq_pool_np(
        r1,
        r2,
        fl,
        r_idx,
        rl,
        cfg.get("repeat_pool"),
        cfg.get("repeat_pool_weights"),
        float(cfg.get("repeat_pool_rate", 0.0)),
        sat_div,
        rng,
        acc_spec=acc_spec,
        max_loops_cfg=max_loops_cfg,
        counters=counters,
        pool_label="repeat_pool",
    )
    _apply_seq_pool_np(
        r1,
        r2,
        fl,
        r_idx,
        rl,
        cfg.get("low_mapq_pool"),
        cfg.get("low_mapq_weights"),
        float(cfg.get("low_mapq_rate", 0.0)),
        0.0,
        rng,
        exclude_mask=rep_m,
        acc_spec=acc_spec,
        max_loops_cfg=max_loops_cfg,
        counters=counters,
        pool_label="low_mapq_pool",
    )

    # Vectorized 1-2bp indels (germline + sequencing), interior >=7 to preserve full 5' 7-mer (0..6)
    indel_rate = float(cfg.get("indel_rate", 0.0))

    def apply_indels_np(seq: np.ndarray) -> None:
        if indel_rate <= 0.0 or rl < 15:
            return
        p_read = 1.0 - (1.0 - indel_rate) ** max(1, rl - 10)
        m = rng.random(n) < p_read
        if not m.any():
            return
        idx_i = np.nonzero(m)[0]
        k = len(idx_i)
        is_del = rng.random(k) < 0.5
        elen = np.where(rng.random(k) < 0.82, 1, 2)
        pos = rng.integers(7, rl - 4, size=k)
        rb1 = rng.integers(0, 4, size=k, dtype=np.uint8)
        rb2 = rng.integers(0, 4, size=k, dtype=np.uint8)
        for j in range(k):
            ri = int(idx_i[j])
            p0 = int(pos[j])
            el = int(elen[j])
            if is_del[j]:
                seq[ri, p0 : rl - el] = seq[ri, p0 + el : rl]
                seq[ri, rl - el] = rb1[j]
                if el == 2:
                    seq[ri, rl - 1] = rb2[j]
            else:
                seq[ri, p0 + el : rl] = seq[ri, p0 : rl - el]
                seq[ri, p0] = rb1[j]
                if el == 2:
                    seq[ri, p0 + 1] = rb2[j]

    apply_indels_np(r1)
    if r2 is not None:
        apply_indels_np(r2)

    # Realistic 3' soft-clip tail (CpG-depleted human Markov-1 3' divergence)
    softclip_rate = float(cfg.get("softclip_3p_rate", 0.0))

    def apply_softclip_np(seq: np.ndarray) -> Optional[np.ndarray]:
        if softclip_rate <= 0.0 or rl < 20:
            return None
        m = rng.random(n) < softclip_rate
        if not m.any():
            return None
        sc_mask = np.zeros((n, rl), dtype=bool)
        idx_i = np.nonzero(m)[0]
        max_sc = max(6, min(rl - 15, int(rl * 0.28)))
        min_start = 52 if rl >= 75 else max(34, rl - max_sc)
        sc_lens = rng.integers(5, max(6, min(max_sc, rl - min_start) + 1), size=len(idx_i))
        starts = rl - sc_lens
        rep_sc = _rand_human_dinuc_np(len(idx_i), int(sc_lens.max()), rng)
        for j, ri in enumerate(idx_i):
            s0 = int(starts[j])
            l_sc = int(sc_lens[j])
            sc_mask[ri, s0:] = True
            seq[ri, s0:] = rep_sc[j, :l_sc]
        return sc_mask

    sc1 = apply_softclip_np(r1)
    sc2 = apply_softclip_np(r2) if r2 is not None else None

    # 2-color poly-G artifact injection under exact acceptance when `acc_spec` is active
    polyg_rate = float(cfg["polyg_rate"])
    polyg_mode = str(cfg.get("polyg_mode", "tail"))
    polyg_early_rate = float(cfg.get("polyg_early_rate", 0.0))
    polyg_early_mode = str(cfg.get("polyg_early_mode", "prefix"))
    polyg_early_probs = cfg.get("polyg_early_start_probs", None)
    pg1_mask = None
    pg2_mask = None
    if polyg_rate > 0.0:
        pg_m = rng.random(n) < polyg_rate
        if pg_m.any():
            if polyg_mode == "full":
                if acc_spec is not None:
                    g50 = np.full((1, max(50, rl)), 2, dtype=np.uint8)
                    if float(_eval_exact_weight_np(g50, acc_spec)[0]) <= 0.0:
                        raise RuntimeError(
                            "polyg_mode='full' (all-G) has zero acceptance weight under exact end/composition table; "
                            "refusing to emit unscored poly-G reads."
                        )
                elif counters is not None:
                    counters["n_unscored_reads"] = counters.get("n_unscored_reads", 0) + int(pg_m.sum())
                r1[pg_m, :] = 2  # 'G'
                if r2 is not None:
                    r2[pg_m, :] = 2
            else:
                pg1_mask = np.zeros((n, rl), dtype=bool)
                idx_p = np.nonzero(pg_m)[0]
                lo_pg = (
                    max(50, rl // 2)
                    if (polyg_early_rate > 0.0 and rl > 54)
                    else max(acc_spec.k_end if acc_spec is not None else 1, rl // 2)
                )
                hi_pg = max(lo_pg + 1, rl - 4)
                p_starts = rng.integers(lo_pg, hi_pg, size=len(idx_p))
                if acc_spec is not None and (acc_spec.w_comp is not None or acc_spec.has_flank):
                    # Ensure any poly-G tail encroaching into bases <k_valid also obeys exact acceptance!
                    kv_pg = min(rl, acc_spec.k_valid)
                    max_try = max(64, int(max_loops_cfg) if max_loops_cfg is not None else 256)
                    for j_p, ri in enumerate(idx_p):
                        s0 = int(p_starts[j_p])
                        if s0 < kv_pg:
                            accepted_pg = False
                            for _ in range(max_try):
                                cand = r1[ri : ri + 1, :kv_pg].copy()
                                if s0 < kv_pg:
                                    cand[0, s0:] = 2
                                w_c = float(_eval_exact_weight_np(cand, acc_spec)[0])
                                if w_c > 0.0 and rng.random() < (w_c / acc_spec.w_max_true):
                                    accepted_pg = True
                                    break
                                s0 = int(rng.integers(lo_pg, hi_pg))
                                if s0 >= kv_pg:
                                    accepted_pg = True
                                    break
                            if not accepted_pg:
                                raise RuntimeError(
                                    "Poly-G tail rejection sampling exhausted loop budget; refusing unscored read."
                                )
                            p_starts[j_p] = s0
                for ri, s0 in zip(idx_p, p_starts):
                    r1[ri, int(s0) :] = 2
                    pg1_mask[ri, int(s0) :] = True
                if r2 is not None:
                    pg2_mask = np.zeros((n, rl), dtype=bool)
                    for ri, s0 in zip(idx_p, p_starts):
                        r2[ri, int(s0) :] = 2
                        pg2_mask[ri, int(s0) :] = True

    if polyg_early_rate > 0.0:
        ep_m = rng.random(n) < polyg_early_rate
        if ep_m.any():
            idx_ep = np.nonzero(ep_m)[0]
            ep_seqs, ep_s, ep_unsc = _sample_polyg_early_np(
                len(idx_ep), rl, polyg_early_probs, acc_spec, rng, max_loops_cfg=max_loops_cfg, mode=polyg_early_mode
            )
            if counters is not None and ep_unsc > 0:
                counters["n_unscored_reads"] = counters.get("n_unscored_reads", 0) + ep_unsc
            if pg1_mask is None:
                pg1_mask = np.zeros((n, rl), dtype=bool)
            for j_e, ri in enumerate(idx_ep):
                r1[ri] = ep_seqs[j_e]
                pg1_mask[ri, int(ep_s[j_e]) :] = True
            if r2 is not None:
                if pg2_mask is None:
                    pg2_mask = np.zeros((n, rl), dtype=bool)
                for j_e, ri in enumerate(idx_ep):
                    r2[ri] = ep_seqs[j_e]
                    pg2_mask[ri, int(ep_s[j_e]) :] = True

    # Realistic unmapped reads (CpG-depleted human Markov-1 background under exact acceptance)
    unmapped_rate = float(cfg.get("unmapped_rate", 0.0))
    unmap_m = None
    if unmapped_rate > 0.0:
        unmap_m = rng.random(n) < unmapped_rate
        if unmap_m.any():
            idx_u = np.nonzero(unmap_m)[0]
            k_u = len(idx_u)
            u_r1, n_unsc = _sample_accepted_unmapped_np(k_u, rl, rng, acc_spec, max_loops_cfg=max_loops_cfg)
            r1[idx_u] = u_r1
            if counters is not None and n_unsc > 0:
                counters["n_unscored_reads"] = counters.get("n_unscored_reads", 0) + n_unsc
            if r2 is not None:
                u_r2, _ = _sample_accepted_unmapped_np(k_u, rl, rng, acc_spec, max_loops_cfg=max_loops_cfg)
                r2[idx_u] = u_r2

    # Coupled AR(1) Phred quality + Q-coupled sequence-context sequencing errors
    q_lut_base = (10.0 ** (-np.arange(41, dtype=np.float32) / 10.0)).astype(np.float32)
    ti_prob = cfg["transition_prob"]
    ggc_boost = cfg["ggc_error_boost"]
    err_ctx_rate = cfg.get("err_ctx_rate")
    err_pos_rate = cfg.get("err_pos_rate")
    err_ctx_sub_cdf = cfg.get("err_ctx_sub_cdf")
    use_ctx_err = (
        err_ctx_rate is not None
        and len(err_ctx_rate) == 64
        and err_ctx_sub_cdf is not None
        and getattr(err_ctx_sub_cdf, "shape", None) == (64, 4)
    )
    use_pos_err = err_pos_rate is not None and len(err_pos_rate) >= rl
    rho = cfg["q_ar1_rho"]
    q_std = cfg["q_noise_std"]
    glitch_p = cfg["q_glitch_prob"]

    def synth_q_err(seq: np.ndarray, q_mean: np.ndarray, err_mult: float, sc_mask=None, pg_mask=None):
        low_cls = rng.random((n, 1)) < 0.12
        shift = np.where(low_cls, -rng.random((n, 1)) * 7.5, rng.normal(0.0, 1.2, (n, 1))).astype(np.float32)
        eps = rng.normal(0.0, q_std, size=(n, rl)).astype(np.float32)
        q_c = q_mean[None, :] + shift + eps
        q_c[:, 1:] = (1.0 - rho) * q_c[:, 1:] + rho * q_c[:, :-1]
        if glitch_p > 0.0:
            dip = rng.random((n, rl), dtype=np.float32) < glitch_p
            if dip.any():
                q_c[dip] -= 18.0
        if sc_mask is not None:
            q_c[sc_mask] -= 10.0
        if unmap_m is not None and unmap_m.any():
            q_c[unmap_m] -= 12.0
        q_ph = np.clip(np.rint(q_c), 2, 40).astype(np.uint8)
        if pg_mask is not None:
            q_ph[pg_mask] = 2
        p_err = (err_mult * q_lut_base[q_ph]).astype(np.float32)
        ctx_mat = None
        if use_ctx_err:
            sc_b = np.minimum(seq, 3).astype(np.int32)
            prv = np.concatenate([sc_b[:, :1], sc_b[:, :-1]], axis=1)
            nxt = np.concatenate([sc_b[:, 1:], sc_b[:, -1:]], axis=1)
            ctx_mat = (prv << 4) | (sc_b << 2) | nxt
            p_err *= err_ctx_rate[ctx_mat]
            if use_pos_err:
                p_err *= err_pos_rate[:rl][None, :]
        else:
            if use_pos_err:
                p_err *= err_pos_rate[:rl][None, :]
            if ggc_boost > 1.0 and rl >= 3:
                is_ggc = (seq[:, :-2] == 2) & (seq[:, 1:-1] == 2) & (seq[:, 2:] == 1)
                p_err[:, 2:] = np.where(is_ggc, p_err[:, 2:] * ggc_boost, p_err[:, 2:])
        err = (rng.random((n, rl), dtype=np.float32) < p_err) & (seq < 4)
        if pg_mask is not None:
            err &= ~pg_mask
        if err.any():
            ei, ej = np.nonzero(err)
            u = rng.random(len(ei), dtype=np.float32)
            if use_ctx_err and ctx_mat is not None:
                cdf = err_ctx_sub_cdf[ctx_mat[ei, ej]]
                alt = (
                    (u >= cdf[:, 0]).astype(np.uint8)
                    + (u >= cdf[:, 1]).astype(np.uint8)
                    + (u >= cdf[:, 2]).astype(np.uint8)
                )
                seq[ei, ej] = alt
            else:
                rb = seq[ei, ej]
                tv_split = ti_prob + 0.5 * (1.0 - ti_prob)
                seq[ei, ej] = np.where(u < ti_prob, _TI_LUT_NP[rb], np.where(u < tv_split, _TV1_LUT_NP[rb], _TV2_LUT_NP[rb]))
        return seq, q_ph + np.uint8(33)

    r1, q1 = synth_q_err(r1, cfg["q_mean_r1"], cfg["err_scale_r1"], sc1, pg1_mask)
    r2_q = synth_q_err(r2, cfg["q_mean_r2"], cfg["err_scale_r2"], sc2, pg2_mask) if r2 is not None else None
    return r1, q1, r2_q


def _cpu_worker_render_and_gz(task):
    """
    Pure-CPU worker: receives pre-planned chunk arrays `(chunk_id, start_id, gpos, fl, st, cid, sbits)`,
    slices R1/R2 from mmap genome, applies procedural haplotypes + condition alterations +
    coupled Q/context errors + adapter read-through + FASTQ ASCII packing + direct in-worker gzip!
    """
    chunk_id, start_id, gpos, fl, st, cid, sbits = task
    genome = _CPU_W_GENOME
    cfg = _CPU_W_CFG
    assert genome is not None and cfg is not None

    n = len(gpos)
    rl = cfg["read_length"]
    contributors: List[ContributorSpec] = cfg["contributors"]
    r1, q1, r2_q = _render_chunk_sequences_np(gpos, fl, st, cid, sbits, genome, cfg, chunk_id)

    # Fused ASCII FASTQ packing (zero-leakage neutral instrument headers)
    hdr = np.frombuffer(cfg["header_prefix"].encode("ascii"), dtype=np.uint8)
    hlen = len(hdr)
    rec_len = hlen + 9 + 1 + rl + 3 + rl + 1
    ids = np.arange(start_id, start_id + n, dtype=np.int64)
    powers9 = np.array([10**8, 10**7, 10**6, 10**5, 10**4, 10**3, 10**2, 10, 1], dtype=np.int64)
    digits = ((ids[:, None] // powers9[None, :]) % 10 + 48).astype(np.uint8)
    compress = bool(cfg.get("compress", True))

    def pack_gz(seq, qa) -> bytes:
        buf = np.empty((n, rec_len), dtype=np.uint8)
        buf[:, :hlen] = hdr
        buf[:, hlen : hlen + 9] = digits
        p0 = hlen + 9
        buf[:, p0] = 10
        buf[:, p0 + 1 : p0 + 1 + rl] = CODE_TO_ASCII[seq]
        p1 = p0 + 1 + rl
        buf[:, p1] = 10
        buf[:, p1 + 1] = 43
        buf[:, p1 + 2] = 10
        buf[:, p1 + 3 : p1 + 3 + rl] = qa
        buf[:, -1] = 10
        raw = buf.tobytes()
        return _compress_gzip_chunk(raw, level=1) if compress else raw

    gz1 = pack_gz(r1, q1)
    gz2 = pack_gz(r2_q[0], r2_q[1]) if r2_q is not None else None

    truth_gz = None
    if cfg["write_truth"]:
        cidx, local = genome.locate(gpos)
        cnames = genome.names
        rnames = [c.name for c in contributors]
        lines = [
            f"{start_id + i}\t{cnames[cidx[i]]}\t{local[i]}\t{fl[i]}\t{'+' if st[i] else '-'}\t{rnames[cid[i]]}\n"
            for i in range(n)
        ]
        raw_t = "".join(lines).encode("ascii")
        truth_gz = _compress_gzip_chunk(raw_t, level=1) if compress else raw_t

    return chunk_id, gz1, gz2, truth_gz


class FastCfDNAEngine:
    """
    Unified GPU + Multi-Core CPU 2-Stage Cascaded cfDNA Fragmentomics & Sequencing Engine.
    """

    def __init__(
        self,
        genome: Optional[PackedGenome] = None,
        profile: Optional[FragmentomicsProfile] = None,
        backend: str = "auto",
        device: Optional[str] = None,
    ):
        if genome is None:
            from .reference import resolve_reference

            genome = resolve_reference(None)
        self.genome = genome
        self.profile = profile if profile is not None else FragmentomicsProfile.v26_default()

        if backend == "auto":
            use_cuda = _HAS_TORCH and torch.cuda.is_available() and (device is None or "cuda" in str(device))
            self.backend = "cuda" if use_cuda else "cpu"
        elif backend in ("cuda", "gpu"):
            if not (_HAS_TORCH and torch.cuda.is_available()):
                raise RuntimeError("CUDA backend requested but PyTorch CUDA is unavailable")
            self.backend = "cuda"
        else:
            self.backend = "cpu"

        self.device = None
        self._genome_gpu = None
        self._block_max_cache: Dict[str, Tuple[np.ndarray, int, Dict[str, Any]]] = {}
        self._block_max_gpu_cache: Dict[str, Any] = {}
        self._pool_row_max_cache: Dict[str, Tuple[np.ndarray, Any]] = {}
        self._snp_s1_cache: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._last_plan_stats: Dict[str, Any] = {}
        self._last_run_plan_stats: List[Dict[str, Any]] = []
        if self.backend == "cuda":
            self.device = torch.device(device if device is not None else "cuda:0")
            # Transfer flat uint8 genome once into GPU VRAM (~3.1 GB for hg38, fits easily on >=8GB GPUs)
            self._genome_gpu = torch.from_numpy(np.array(self.genome.codes, dtype=np.uint8, copy=True)).to(self.device)
            self._pos_idx50 = torch.arange(50, device=self.device, dtype=torch.long)
            self._d_arange = torch.arange(6, device=self.device, dtype=torch.long).unsqueeze(0)

    def __enter__(self) -> "FastCfDNAEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._block_max_gpu_cache.clear()
        self._pool_row_max_cache.clear()
        self._genome_gpu = None
        self.release_gpu_cache()

    def release_gpu_cache(self) -> None:
        """Synchronize active CUDA device (if any) and release cached GPU memory."""
        dev_spec = str(self.device) if (self.backend == "cuda" and self.device is not None) else "cpu"
        release_cuda_cache(dev_spec)

    def _get_genome_block_max(self, acc_spec: _ExactAcceptanceSpec) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """Get or build exact genome-wide per-block max `M_b` for base sequence model (cached)."""
        from .end_model import _block_max_fingerprint, build_genome_block_max

        B = max(1, int(getattr(self.profile, "proposal_block_size", 250)))
        cgi_iv = getattr(self.profile, "cgi_intervals_global", None) if acc_spec.has_cgi else None
        wc_b = acc_spec.w_comp_base if acc_spec.w_comp_base is not None else acc_spec.w_comp
        fl_b = acc_spec.flank_log_base if acc_spec.flank_log_base is not None else acc_spec.flank_log_weights
        fd_b = acc_spec.flank_dinuc_base if acc_spec.flank_dinuc_base is not None else acc_spec.flank_dinuc_log_weights
        ik4_b = acc_spec.interior_kmer4_base
        hp_b = acc_spec.hp_log_base
        fp = _block_max_fingerprint(
            self.genome.total_length, self.genome.n_contigs, B,
            acc_spec.w_end_base, wc_b,
            acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max,
            fl_b, fd_b,
            cgi_iv, acc_spec.cgi_depletion_weight,
            interior_kmer4_log_weights=ik4_b,
            hp_log_weights=hp_b,
        )
        if fp not in self._block_max_cache:
            dev_s = str(self.device) if (self.backend == "cuda" and self.device is not None) else "cpu"
            bmax, diag = build_genome_block_max(
                self.genome,
                acc_spec.w_end_base,
                wc_b,
                gc_min=acc_spec.gc_min,
                gc_max=acc_spec.gc_max,
                cpg_max=acc_spec.cpg_max,
                flank_log_weights=fl_b,
                flank_dinuc_log_weights=fd_b,
                interior_kmer4_log_weights=ik4_b,
                hp_log_weights=hp_b,
                cgi_intervals_global=cgi_iv,
                cgi_depletion_weight=acc_spec.cgi_depletion_weight,
                block_size=B,
                device=dev_s,
                cache_dir=getattr(self.profile, "proposal_cache_dir", None),
            )
            self._block_max_cache[fp] = (bmax, B, diag)
        return self._block_max_cache[fp]

    @staticmethod
    def _dosage_to_block_density(
        dosage: _ExactDosageSampler,
        n_blocks: int,
        block_size: int,
        total_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map exact piecewise-constant dosage intervals onto per-block max density `d_block_max`."""
        starts = dosage.starts
        ends = dosage.ends
        w_iv = np.empty(len(dosage.cdf), dtype=np.float64)
        w_iv[0] = dosage.cdf[0]
        if len(w_iv) > 1:
            w_iv[1:] = dosage.cdf[1:] - dosage.cdf[:-1]
        dens_iv = w_iv / np.maximum(ends - starts, 1).astype(np.float64)

        d_bmax = np.zeros(n_blocks, dtype=np.float64)
        b0s = starts // block_size
        b1s = (ends - 1) // block_size
        # Boundary blocks get exact max over overlapping intervals; interior blocks get exact slice assign
        np.maximum.at(d_bmax, b0s, dens_iv)
        np.maximum.at(d_bmax, b1s, dens_iv)
        wide = np.nonzero(b1s > b0s + 1)[0]
        for idx_i in wide:
            d_bmax[int(b0s[idx_i]) + 1 : int(b1s[idx_i])] = dens_iv[idx_i]

        widths = np.full(n_blocks, float(block_size), dtype=np.float64)
        if n_blocks > 0:
            widths[-1] = float(total_len - (n_blocks - 1) * block_size)
        return d_bmax, dens_iv, widths

    def _prepare_maternal_carriers(self, hooks: ConditionHooks) -> List[ContributorSpec]:
        """
        Mirror any `PointMutation(maternal_carrier=True)` onto the maternal contributor at
        heterozygous alt_fraction=0.5 (authentic Mendelian carrier biology for AR/XLR disorders!).
        """
        contribs = [
            ContributorSpec(
                name=c.name,
                fraction=c.fraction,
                role=c.role,
                length_profile=c.length_profile,
                ploidy=c.ploidy,
                chrom_factors=dict(c.chrom_factors),
                regional_dosage=list(c.regional_dosage),
                mutations=list(c.mutations),
                repeats=list(c.repeats),
                inversions=list(c.inversions),
                upd_intervals=list(c.upd_intervals),
                epigenetic_shifts=list(c.epigenetic_shifts),
                haplotype_slot=c.haplotype_slot,
                length_weights=tuple(float(x) for x in c.length_weights) if c.length_weights is not None else None,
                length_shift_bp=float(c.length_shift_bp),
                haplotype_overlay=c.haplotype_overlay,
                metadata=dict(c.metadata),
            )
            for c in hooks.contributors
        ]
        mat_list = [c for c in contribs if c.role == "maternal"]
        if mat_list:
            mat = mat_list[0]
            seen = {(m.chrom, m.pos0, m.alt) for m in mat.mutations}
            for c in contribs:
                if c.role == "maternal":
                    continue
                for m in c.mutations:
                    if m.maternal_carrier and (m.chrom, m.pos0, m.alt) not in seen:
                        mat.mutations.append(
                            PointMutation(
                                chrom=m.chrom,
                                pos0=m.pos0,
                                ref=m.ref,
                                alt=m.alt,
                                alt_fraction=0.5,
                                maternal_carrier=False,
                                gene=m.gene,
                            )
                        )
                        seen.add((m.chrom, m.pos0, m.alt))
        return contribs

    def _length_cdf(
        self,
        profile_name: str,
        *,
        contributor: Optional[ContributorSpec] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = self.profile
        lv = p.len_values
        if contributor is not None and contributor.length_weights is not None:
            w = np.asarray(contributor.length_weights, dtype=np.float64)
            if w.ndim != 1 or len(w) != len(lv):
                raise ValueError(
                    f"Contributor {contributor.name!r} length_weights length {len(w)} != len(profile.len_values) ({len(lv)})"
                )
            if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
                raise ValueError(f"Contributor {contributor.name!r} length_weights must be finite, non-negative, and sum > 0")
        elif profile_name == "fetal":
            w = p.len_w_fetal
        elif profile_name == "ctdna":
            w = p.len_w_ctdna
        else:
            w = p.len_w_maternal
        w = np.asarray(w, dtype=np.float64)
        w = w / w.sum()
        shift_bp = float(contributor.length_shift_bp) if contributor is not None else 0.0
        if shift_bp != 0.0 and len(lv) > 1:
            lv_f = lv.astype(np.float64)
            w_shifted = np.interp(lv_f - shift_bp, lv_f, w, left=0.0, right=0.0)
            w_shifted = np.maximum(w_shifted, 0.0)
            tot_s = float(w_shifted.sum())
            if tot_s > 0.0:
                w = w_shifted / tot_s
            else:
                w = np.zeros_like(w)
                w[-1 if shift_bp > 0.0 else 0] = 1.0
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return lv, cdf

    @staticmethod
    def _pcr_zipf_cdf(alpha: float, max_size: int) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute discrete power-law extra-copy counts `k=1..max_size-1`, CDF, and E[k]."""
        k_max = max(2, int(max_size))
        ks = np.arange(1, k_max, dtype=np.float64)
        probs = ks ** (-float(alpha))
        probs /= probs.sum()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        expected_k = float((ks * probs).sum())
        return ks.astype(np.int64), cdf, expected_k

    def _resolve_end6_lut(self, contributor: ContributorSpec) -> Optional[np.ndarray]:
        """Return exact `w / max(w)` 6-mer acceptance LUT (4096,) when `profile.end6_weights` is set."""
        raw = getattr(self.profile, "end6_weights", None)
        if raw is None or len(raw) == 0:
            return None
        w6 = np.asarray(raw, dtype=np.float64).copy()
        if w6.shape != (4096,):
            raise ValueError(f"profile.end6_weights must have shape (4096,), got {w6.shape}")
        if not np.all(np.isfinite(w6)) or np.any(w6 < 0.0):
            raise ValueError("profile.end6_weights must be finite and non-negative")
        if contributor.role == "fetal" and np.any(self.profile.fetal_end4_shift):
            w6 *= np.exp(np.asarray(self.profile.fetal_end4_shift, dtype=np.float64)[np.arange(4096) >> 4])
        elif contributor.role == "ctdna" and np.any(self.profile.ctdna_end4_shift):
            w6 *= np.exp(np.asarray(self.profile.ctdna_end4_shift, dtype=np.float64)[np.arange(4096) >> 4])
        w_max = float(w6.max())
        if w_max <= 0.0:
            raise ValueError("profile.end6_weights must have max(w) > 0")
        return w6 / w_max

    @staticmethod
    def _stage2_true_max(
        t_pb: np.ndarray,
        t_gc: np.ndarray,
        t_k4: np.ndarray,
        t_ed: np.ndarray,
        t_hp: np.ndarray,
        use_sym: bool,
    ) -> Tuple[bool, float]:
        """Exact coupled DP supremum over all 4^50 ACGT 50-mers for Stage-2 energy.

        Maximizes `e_ed(x) + e_pb(x) + alpha * (t_gc[gc(x)] + mean(t_k4(x)))`
        simultaneously over all 4^50 strings via exact dynamic programming on
        state `(last_3_bases in 0..63, gc_count in 0..50)`, plus the non-negative
        homopolymer terms. Guarantees `e2(x) <= eff_cap` for every ACGT string
        with zero quantile clipping while eliminating impossible slack between
        overlapping positional, dinucleotide, 4-mer, and GC terms.
        """
        has_s2 = bool(
            np.any(t_pb) or np.any(t_gc) or np.any(t_k4) or np.any(t_ed) or np.any(t_hp)
        )
        if not has_s2:
            return False, 0.0

        pb = np.asarray(t_pb, dtype=np.float64)
        gc_w = np.asarray(t_gc, dtype=np.float64)
        k4_w = np.asarray(t_k4, dtype=np.float64)
        ed = np.asarray(t_ed, dtype=np.float64)
        hp = np.asarray(t_hp, dtype=np.float64)
        alpha = 0.5 if use_sym else 1.0
        k4_step = (alpha / 47.0) * k4_w

        # Base case: prefix x[0..2] (64 3-mers), state (s3 in 0..63, gc in 0..50)
        s3_all = np.arange(64, dtype=np.int64)
        b0 = (s3_all >> 4) & 3
        b1 = (s3_all >> 2) & 3
        b2 = s3_all & 3
        init_gc = ((b0 == 1) | (b0 == 2)).astype(np.int64) + ((b1 == 1) | (b1 == 2)).astype(np.int64) + ((b2 == 1) | (b2 == 2)).astype(np.int64)
        init_score = pb[0, b0] + pb[1, b1] + pb[2, b2] + ed[0, (b0 << 2) | b1] + ed[1, (b1 << 2) | b2]

        dp = np.full((64, 51), -np.inf, dtype=np.float64)
        dp[s3_all, init_gc] = init_score

        b_drop = np.arange(4, dtype=np.int64)[:, None]
        mid2 = np.arange(16, dtype=np.int64)[None, :]
        mid2_1d = np.arange(16, dtype=np.int64)
        prev_last = mid2_1d & 3
        k4_base = ((b_drop << 4) | mid2) << 2  # shape (4, 16)

        for p in range(3, 50):
            dp_view = dp.reshape(4, 16, 51)
            new_dp = np.full((64, 51), -np.inf, dtype=np.float64)
            ed_row = ed[p - 1] if p <= 6 else None
            for b in range(4):
                # Maximize over dropped base x[p-3] in {0..3}
                best = (dp_view + k4_step[k4_base | b][:, :, None]).max(axis=0)  # (16, 51)
                add = pb[p, b]
                if ed_row is not None:
                    best = best + (add + ed_row[(prev_last << 2) | b])[:, None]
                else:
                    best = best + add
                dst = (mid2_1d << 2) | b
                if b == 1 or b == 2:
                    new_dp[dst, 1 : p + 2] = best[:, : p + 1]
                else:
                    new_dp[dst, : p + 1] = best[:, : p + 1]
            dp = new_dp

        dp_final = dp + (alpha * gc_w)[None, :]
        single_max = float(dp_final.max()) + alpha * (max(0.0, float(hp[0])) + max(0.0, float(hp[1])))
        eff_cap = (2.0 * single_max if use_sym else single_max) + 1e-5
        return True, eff_cap

    def _pileup_accepted_categorical_np(
        self,
        p_starts_arr: np.ndarray,
        acc_spec: _ExactAcceptanceSpec,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact posterior categorical `(ps_all[2N], st_all[2N], cdf[2N])` for pileup starts under `acc_spec`."""
        ps = np.clip(np.asarray(p_starts_arr, dtype=np.int64), 0, max(0, self.genome.total_length - 1))
        n_ps = len(ps)
        p_w_arr = getattr(self.profile, "pileup_weights", None)
        if p_w_arr is not None and len(p_w_arr) == n_ps and float(np.sum(p_w_arr)) > 0.0:
            pw = np.asarray(p_w_arr, dtype=np.float64)
            pw = pw / pw.sum()
        else:
            pw = np.full(n_ps, 1.0 / max(n_ps, 1), dtype=np.float64)

        rl_p = int(self.profile.read_length)
        g_lim = max(0, self.genome.total_length - 1)
        ps_2n = np.concatenate([ps, ps])
        st_2n = np.concatenate([np.ones(n_ps, dtype=bool), np.zeros(n_ps, dtype=bool)])
        p5_2n = np.where(st_2n, ps_2n, np.clip(ps_2n + rl_p - 1, 0, g_lim))
        step = np.where(st_2n, 1, -1)
        kv_p = min(rl_p, acc_spec.k_valid)
        idx_kv = np.clip(p5_2n[:, None] + step[:, None] * np.arange(kv_p, dtype=np.int64)[None, :], 0, g_lim)
        raw = self.genome.codes[idx_kv]
        x_kv = np.where(st_2n[:, None], raw, COMPLEMENT_LUT[raw])
        w_acc = _eval_exact_weight_np(x_kv, acc_spec)
        prior_2n = np.concatenate([0.5 * pw, 0.5 * pw])
        post = prior_2n * w_acc
        tot = float(post.sum())
        if tot <= 0.0:
            raise RuntimeError(
                "All pileup_starts have zero acceptance weight under exact end/composition table; "
                "refusing to emit unscored pileup reads."
            )
        cdf = np.cumsum(post / tot)
        cdf[-1] = 1.0
        return ps_2n, st_2n, cdf

    def _plan_contributor_np(
        self,
        n_target: int,
        dosage: _ExactDosageSampler,
        theta: np.ndarray,
        e2_cap: float,
        contributor: ContributorSpec,
        dup_rate: float,
        rng: np.random.Generator,
        focus_regions: Sequence[FocusRegion] = (),
        pileup_rate: Optional[float] = None,
        hap_copies: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        phys_tilts: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact 2-Stage Cascaded Planning on CPU NumPy for one contributor.

        Uses exact acceptance `W(x) / W_max_true` with true maximums (no quantile caps),
        read-centric SE sampling (minus-strand 5' end invariant to fragment length),
        5'-end-preserving epigenetic length shifts, exact pileup scoring, and fails
        loudly if the loop budget is exhausted (zero unscored fallback reads).
        """
        if n_target <= 0:
            z64 = np.empty(0, dtype=np.int64)
            return z64, z64, np.empty(0, dtype=bool), z64

        genome = self.genome.codes
        delta_t_end4 = np.asarray(theta[0:256], dtype=np.float64) - np.asarray(self.profile.theta[0:256], dtype=np.float64)
        acc_spec = _build_exact_acceptance_spec(
            self.profile, contributor, delta_t_end4=delta_t_end4, phys_tilts=phys_tilts
        )
        t_end4 = theta[0:256].copy()
        if contributor.role == "fetal":
            t_end4 += self.profile.fetal_end4_shift
        elif contributor.role == "ctdna":
            t_end4 += self.profile.ctdna_end4_shift
        w1_lut = np.exp(t_end4 - float(t_end4.max())).astype(np.float64)
        t_pb = theta[256:456].reshape(50, 4)
        t_gc = theta[456:507]
        t_k4 = theta[507:763]
        t_ed = theta[763:859].reshape(6, 16)
        t_hp = theta[859:861]

        # Reserve optional explicit targeted-capture focus fragments (0 for pure WGS!)
        focus_pos_parts: List[np.ndarray] = []
        n_focus_tot = 0
        for fr in focus_regions:
            if not self.genome.has_contig(fr.chrom):
                continue
            nf = int(round(n_target * fr.fraction))
            if nf <= 0:
                continue
            gs = self.genome.global_pos(fr.chrom, max(0, fr.start))
            ge = self.genome.global_pos(fr.chrom, min(fr.end, self.genome.contig_length(fr.chrom) - 550))
            if ge > gs:
                focus_pos_parts.append(rng.integers(gs, ge, size=nf, dtype=np.int64))
                n_focus_tot += nf

        n_main = max(0, n_target - n_focus_tot)
        n_unique = int(round(n_main * (1.0 - dup_rate)))
        pos_idx4 = np.arange(4, dtype=np.int64)[None, :]
        k_end = acc_spec.k_end if acc_spec is not None else 0
        pos_idx_ke = np.arange(k_end, dtype=np.int64)[None, :] if k_end > 0 else None
        k_valid_se = acc_spec.k_valid if acc_spec is not None else 50
        pos_idx_kv = np.arange(k_valid_se, dtype=np.int64)[None, :]
        pos_idx50 = np.arange(50, dtype=np.int64)[None, :]
        d_idx6 = np.arange(6, dtype=np.int64)[None, :]
        p_idx50 = np.arange(50, dtype=np.int64)[None, :]

        lv, lcdf = self._length_cdf(contributor.length_profile, contributor=contributor)
        read_centric_se = not bool(self.profile.paired)
        use_sym = bool(getattr(self.profile, "symmetric_ends", True) and self.profile.paired)

        # Exact true-max caps (NO 0.9995/0.999 quantile capping!)
        s1_cap_sym = float(2.0 * t_end4.max())
        has_stage2, eff_cap = self._stage2_true_max(t_pb, t_gc, t_k4, t_ed, t_hp, use_sym)

        def _extract_se_win_np(p5_arr: np.ndarray, st_arr: np.ndarray, offs: np.ndarray) -> np.ndarray:
            step = np.where(st_arr, 1, -1)
            idx = np.clip(p5_arr[:, None] + step[:, None] * offs, 0, self.genome.total_length - 1)
            raw = genome[idx]
            return np.where(st_arr[:, None], raw, COMPLEMENT_LUT[raw])

        def _extract_r1_50_pe_np(pos_arr: np.ndarray, fl_arr: np.ndarray, st_arr: np.ndarray) -> np.ndarray:
            start_p = np.where(st_arr, pos_arr, np.clip(pos_arr + fl_arr - 1, 0, self.genome.total_length - 1))
            return _extract_se_win_np(start_p, st_arr, pos_idx50)

        def _extract_both_50_np(pos_arr: np.ndarray, fl_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            fwd_idx = np.clip(pos_arr[:, None] + pos_idx50, 0, self.genome.total_length - 1)
            rev_idx = np.clip((pos_arr + fl_arr - 1)[:, None] - pos_idx50, 0, self.genome.total_length - 1)
            return genome[fwd_idx], COMPLEMENT_LUT[genome[rev_idx]]

        acc_pos: List[np.ndarray] = []
        acc_fl: List[np.ndarray] = []
        acc_st: List[np.ndarray] = []
        acc_copy: List[np.ndarray] = []
        has_pre_snps = bool(hap_copies is not None and any(len(cp) > 0 for cp, _ in hap_copies))
        if has_pre_snps and hap_copies is not None:
            copies_eff = list(hap_copies)
            n_cp = len(copies_eff)
            copy_targets = rng.multinomial(n_unique, np.full(n_cp, 1.0 / n_cp)).tolist() if n_unique > 0 else [0] * n_cp
        else:
            n_cp = len(hap_copies) if (hap_copies is not None and len(hap_copies) > 0) else 2
            copies_eff = [(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8))]
            copy_targets = [n_unique]

        cand_batch = min(500_000, max(65_536, n_unique * (8 if use_sym else 4)))
        cfg_max_loops = getattr(self.profile, "max_rejection_loops", None)
        if cfg_max_loops is not None:
            max_loops = max(1, int(cfg_max_loops))
        else:
            has_comp = acc_spec is not None and (acc_spec.w_comp is not None or acc_spec.has_flank)
            base_min = 800 if (use_sym or has_comp or k_end == 7) else 400
            max_loops = max(base_min, int(math.ceil(n_unique / max(cand_batch * 0.0005, 1.0))))

        # Exact precomputed genome-wide block-max proposal (M2.3a/c acceptance guard >= 2%)
        use_block_max = (
            read_centric_se
            and acc_spec is not None
            and len(focus_regions) == 0
            and int(getattr(self.profile, "proposal_block_size", 250)) > 0
            and (acc_spec.has_flank or acc_spec.has_cgi)
            and n_unique > 0
        )
        if use_block_max:
            from .end_model import eval_cgi_mult_np

            assert acc_spec is not None
            block_max, B_blk, _ = self._get_genome_block_max(acc_spec)
            n_blocks = len(block_max)
            d_bmax, dens_iv, widths_b = self._dosage_to_block_density(
                dosage, n_blocks, B_blk, self.genome.total_length
            )
            pi_b = d_bmax * block_max.astype(np.float64) * widths_b
            pi_sum = float(pi_b.sum())
            if pi_sum <= 0.0:
                raise RuntimeError(
                    f"Exact block-max proposal has zero total weight for contributor {contributor.name!r}."
                )
            cdf_b = np.cumsum(pi_b / pi_sum)
            cdf_b[-1] = 1.0
            r_e4 = acc_spec.r_end4_lut
            n_iv = len(dosage.starts)
            w_max_s1 = float(acc_spec.w_max_base) * max(1.0, float(acc_spec.cgi_depletion_weight))

            for copy_id, ((snp_pos, snp_alt), n_u_copy) in enumerate(zip(copies_eff, copy_targets)):
                if n_u_copy <= 0:
                    continue
                m_snps = len(snp_pos)
                if m_snps > 0:
                    b_lo = np.clip((snp_pos - (k_valid_se - 1)) // B_blk, 0, n_blocks - 1)
                    b_hi = np.clip((snp_pos + (k_valid_se - 1)) // B_blk, 0, n_blocks - 1)
                    max_span = int((b_hi - b_lo).max())
                    rho_snp_max = d_bmax[b_lo].copy()
                    for step_b in range(1, max_span + 1):
                        rho_snp_max = np.maximum(rho_snp_max, d_bmax[np.minimum(b_lo + step_b, b_hi)])
                    sum_rho_snp = float(rho_snp_max.sum())
                    z0 = 2.0 * pi_sum
                    z1 = 2.0 * float(k_valid_se) * w_max_s1 * sum_rho_snp
                    p_s1 = (z1 / (z0 + z1)) if sum_rho_snp > 0.0 else 0.0
                    cdf_snp = np.cumsum(rho_snp_max / max(sum_rho_snp, 1e-30))
                    cdf_snp[-1] = 1.0
                else:
                    rho_snp_max = np.empty(0, dtype=np.float64)
                    p_s1 = 0.0
                    cdf_snp = np.empty(0, dtype=np.float64)

                c_pos: List[np.ndarray] = []
                c_st: List[np.ndarray] = []
                c_have = 0
                c_loops = 0
                c_batch = min(500_000, max(65_536, n_u_copy * 4))
                while c_have < n_u_copy and c_loops < max_loops:
                    c_loops += 1
                    n_s1 = int(rng.binomial(c_batch, p_s1)) if p_s1 > 0.0 else 0
                    n_s0 = c_batch - n_s1
                    acc_p5_parts: List[np.ndarray] = []
                    acc_st_parts: List[np.ndarray] = []
                    acc_x50_parts: List[np.ndarray] = []

                    # Stratum 0: reads with 0 SNPs in [0..k_valid-1] under cached reference M_b
                    if n_s0 > 0:
                        b_idx = np.clip(np.searchsorted(cdf_b, rng.random(n_s0), side="right"), 0, n_blocks - 1)
                        off_b = np.floor(rng.random(n_s0) * widths_b[b_idx]).astype(np.int64)
                        p5_c = b_idx.astype(np.int64) * B_blk + off_b
                        st_c = rng.integers(0, 2, size=n_s0, dtype=np.uint8).astype(bool)
                        iv = np.searchsorted(dosage.ends, p5_c, side="right")
                        in_iv = (iv < n_iv) & (p5_c >= dosage.starts[np.minimum(iv, n_iv - 1)])
                        if in_iv.any():
                            b_idx, p5_c, st_c, iv = b_idx[in_iv], p5_c[in_iv], st_c[in_iv], iv[in_iv]
                            if m_snps > 0:
                                lo0 = np.where(st_c, p5_c, p5_c - (k_valid_se - 1))
                                hi0 = np.where(st_c, p5_c + (k_valid_se - 1), p5_c)
                                i0 = np.searchsorted(snp_pos, lo0, side="left")
                                no_snp = (i0 >= m_snps) | (snp_pos[np.minimum(i0, m_snps - 1)] > hi0)
                                b_idx, p5_c, st_c, iv = b_idx[no_snp], p5_c[no_snp], st_c[no_snp], iv[no_snp]
                            if len(p5_c) > 0:
                                p_dos = dens_iv[iv] / np.maximum(d_bmax[b_idx], 1e-30)
                                x_kv = _extract_se_win_np(p5_c, st_c, pos_idx_kv)
                                ok_acgt = (x_kv < 4).all(axis=1)
                                if ok_acgt.any():
                                    b_idx, p5_c, st_c, p_dos, x_kv = (
                                        b_idx[ok_acgt], p5_c[ok_acgt], st_c[ok_acgt], p_dos[ok_acgt], x_kv[ok_acgt]
                                    )
                                    w_base = _eval_exact_weight_np(x_kv, acc_spec, use_base_end=True)
                                    if acc_spec.has_cgi:
                                        w_base *= eval_cgi_mult_np(
                                            p5_c, acc_spec.cgi_starts, acc_spec.cgi_ends, acc_spec.cgi_depletion_weight
                                        )
                                    p_acc = p_dos * (w_base / np.maximum(block_max[b_idx].astype(np.float64), 1e-30))
                                    if acc_spec.has_phys_tilt or r_e4 is not None:
                                        p_acc *= _eval_tilt_mult_np(x_kv, acc_spec)
                                    m1 = rng.random(len(p5_c)) < p_acc
                                    if m1.any():
                                        acc_p5_parts.append(p5_c[m1])
                                        acc_st_parts.append(st_c[m1])
                                        acc_x50_parts.append(x_kv[m1, :50])

                    # Stratum 1: reads with >= 1 germline SNP in [0..k_valid-1] under exact DP bound w_max_s1
                    if n_s1 > 0 and m_snps > 0:
                        si = np.clip(np.searchsorted(cdf_snp, rng.random(n_s1), side="right"), 0, m_snps - 1)
                        delta = rng.integers(0, k_valid_se, size=n_s1, dtype=np.int64)
                        st_c = rng.integers(0, 2, size=n_s1, dtype=np.uint8).astype(bool)
                        p5_c = np.where(st_c, snp_pos[si] - delta, snp_pos[si] + delta)
                        valid_p = (p5_c >= 0) & (p5_c < self.genome.total_length)
                        if valid_p.any():
                            p5_c, st_c = p5_c[valid_p], st_c[valid_p]
                            iv = np.searchsorted(dosage.ends, p5_c, side="right")
                            in_iv = (iv < n_iv) & (p5_c >= dosage.starts[np.minimum(iv, n_iv - 1)])
                            if in_iv.any():
                                p5_c, st_c, iv = p5_c[in_iv], st_c[in_iv], iv[in_iv]
                                x_kv = _extract_se_win_np(p5_c, st_c, pos_idx_kv)
                                denom_rho = _apply_snps_and_denom_np(x_kv, p5_c, st_c, snp_pos, snp_alt, rho_snp_max)
                                ok_acgt = (x_kv < 4).all(axis=1) & (denom_rho > 0.0)
                                if ok_acgt.any():
                                    p5_c, st_c, iv, x_kv, denom_rho = (
                                        p5_c[ok_acgt], st_c[ok_acgt], iv[ok_acgt], x_kv[ok_acgt], denom_rho[ok_acgt]
                                    )
                                    w_base = _eval_exact_weight_np(x_kv, acc_spec, use_base_end=True)
                                    if acc_spec.has_cgi:
                                        w_base *= eval_cgi_mult_np(
                                            p5_c, acc_spec.cgi_starts, acc_spec.cgi_ends, acc_spec.cgi_depletion_weight
                                        )
                                    p_acc = (dens_iv[iv] / denom_rho) * (w_base / w_max_s1)
                                    if acc_spec.has_phys_tilt or r_e4 is not None:
                                        p_acc *= _eval_tilt_mult_np(x_kv, acc_spec)
                                    m1 = rng.random(len(p5_c)) < p_acc
                                    if m1.any():
                                        acc_p5_parts.append(p5_c[m1])
                                        acc_st_parts.append(st_c[m1])
                                        acc_x50_parts.append(x_kv[m1, :50])

                    if not acc_p5_parts:
                        continue
                    s1_p5 = np.concatenate(acc_p5_parts) if len(acc_p5_parts) > 1 else acc_p5_parts[0]
                    s1_st = np.concatenate(acc_st_parts) if len(acc_st_parts) > 1 else acc_st_parts[0]
                    x50 = np.vstack(acc_x50_parts) if len(acc_x50_parts) > 1 else acc_x50_parts[0]
                    if has_stage2:
                        e2 = self._score_stage2_np(x50, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
                        m2 = rng.random(len(s1_p5)) < np.exp(e2 - eff_cap)
                        if not m2.any():
                            continue
                        s1_p5, s1_st = s1_p5[m2], s1_st[m2]
                    if c_have + len(s1_p5) > n_u_copy:
                        need_rem = n_u_copy - c_have
                        if len(acc_p5_parts) > 1:
                            # Randomly subsample across [S0, S1] so final-batch slicing never truncates Stratum 1!
                            perm_rem = rng.permutation(len(s1_p5))[:need_rem]
                            s1_p5 = s1_p5[perm_rem]
                            s1_st = s1_st[perm_rem]
                        else:
                            s1_p5 = s1_p5[:need_rem]
                            s1_st = s1_st[:need_rem]
                    c_pos.append(s1_p5)
                    c_st.append(s1_st)
                    c_have += len(s1_p5)

                if c_have < n_u_copy:
                    raise RuntimeError(
                        f"Rejection sampling exhausted loop budget ({c_loops}/{max_loops} loops): "
                        f"accepted {c_have:,}/{n_u_copy:,} unique fragments for contributor {contributor.name!r}. "
                        "Refusing to fall back to unfiltered proposals."
                    )
                acc_pos.append(np.concatenate(c_pos)[:n_u_copy])
                acc_st.append(np.concatenate(c_st)[:n_u_copy])
                acc_copy.append(np.full(n_u_copy, copy_id, dtype=np.int64))
            have = n_unique
            loops = 0

        if not use_block_max:
            for copy_id, ((snp_pos, snp_alt), n_u_copy) in enumerate(zip(copies_eff, copy_targets)):
                if n_u_copy <= 0:
                    continue
                m_snps = len(snp_pos)
                c_pos_list: List[np.ndarray] = []
                c_fl_list: List[np.ndarray] = []
                c_st_list: List[np.ndarray] = []
                c_have = 0
                c_loops = 0
                c_batch = min(500_000, max(65_536, n_u_copy * (8 if use_sym else 4)))
                while c_have < n_u_copy and c_loops < max_loops:
                    c_loops += 1
                    pos = dosage.propose_np(c_batch, rng)
                    st_c = rng.integers(0, 2, size=c_batch, dtype=np.uint8).astype(bool)
                    if read_centric_se:
                        ke_s1: Optional[np.ndarray] = None
                        if acc_spec is not None:
                            if acc_spec.p1_lut is not None and pos_idx_ke is not None:
                                bk = _extract_se_win_np(pos, st_c, pos_idx_ke)
                                if m_snps > 0:
                                    apply_copy_snps_window_np(bk, pos, st_c, snp_pos, snp_alt)
                                no_n = (bk < 4).all(axis=1)
                                pos, st_c, bk = pos[no_n], st_c[no_n], bk[no_n]
                                if len(pos) == 0:
                                    continue
                                ke = _encode_endk_np(bk, k_end)
                                m1 = rng.random(len(pos)) < acc_spec.p1_lut[ke]
                                s1_p5, s1_st, ke_s1 = pos[m1], st_c[m1], ke[m1]
                            else:
                                s1_p5, s1_st = pos, st_c
                        else:
                            b4 = _extract_se_win_np(pos, st_c, pos_idx4)
                            if m_snps > 0:
                                apply_copy_snps_window_np(b4, pos, st_c, snp_pos, snp_alt)
                            no_n = (b4 < 4).all(axis=1)
                            pos, st_c, b4 = pos[no_n], st_c[no_n], b4[no_n]
                            if len(pos) == 0:
                                continue
                            k4 = (
                                (b4[:, 0].astype(np.int32) << 6)
                                | (b4[:, 1].astype(np.int32) << 4)
                                | (b4[:, 2].astype(np.int32) << 2)
                                | b4[:, 3].astype(np.int32)
                            )
                            m1 = rng.random(len(pos)) < w1_lut[k4]
                            s1_p5, s1_st = pos[m1], st_c[m1]
                        if len(s1_p5) == 0:
                            continue
                        x = _extract_se_win_np(s1_p5, s1_st, pos_idx_kv)
                        if m_snps > 0:
                            apply_copy_snps_window_np(x, s1_p5, s1_st, snp_pos, snp_alt)
                        ok_acgt = (x < 4).all(axis=1)
                        s1_p5, s1_st, x = s1_p5[ok_acgt], s1_st[ok_acgt], x[ok_acgt]
                        if ke_s1 is not None:
                            ke_s1 = ke_s1[ok_acgt]
                        if len(s1_p5) == 0:
                            continue
                        if acc_spec is not None and (acc_spec.w_comp is not None or acc_spec.has_flank or acc_spec.has_cgi):
                            if acc_spec.comp_scale is not None and ke_s1 is not None:
                                w_tail = np.ones(len(s1_p5), dtype=np.float64)
                                if acc_spec.w_comp is not None:
                                    gb, cb = _comp_bin_np(x, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                                    w_tail *= acc_spec.w_comp[gb, cb]
                                if acc_spec.has_flank:
                                    from .end_model import eval_flank_logw_np
                                    w_tail *= np.exp(
                                        eval_flank_logw_np(
                                            x, acc_spec.flank_log_weights, acc_spec.flank_dinuc_log_weights,
                                            k_end=k_end,
                                            interior_kmer4_log_weights=acc_spec.interior_kmer4_log_weights,
                                            hp_log_weights=acc_spec.hp_log_weights,
                                        )
                                    )
                                p_comp = w_tail * acc_spec.comp_scale[ke_s1]
                            elif acc_spec.has_flank:
                                p_comp = _eval_exact_weight_np(x, acc_spec) / acc_spec.w_max_true
                            elif acc_spec.w_comp_norm is not None:
                                gb, cb = _comp_bin_np(x, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                                p_comp = acc_spec.w_comp_norm[gb, cb]
                            else:
                                p_comp = np.ones(len(s1_p5), dtype=np.float64)
                            if acc_spec.has_cgi:
                                from .end_model import eval_cgi_mult_np
                                p_comp = p_comp * eval_cgi_mult_np(s1_p5, acc_spec.cgi_starts, acc_spec.cgi_ends, acc_spec.cgi_depletion_weight)
                            mc = rng.random(len(s1_p5)) < p_comp
                            if not mc.any():
                                continue
                            s1_p5, s1_st, x = s1_p5[mc], s1_st[mc], x[mc]
                        if has_stage2:
                            e2 = self._score_stage2_np(x[:, :50], t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
                            p2 = np.exp(e2 - eff_cap)
                            m2 = rng.random(len(s1_p5)) < p2
                            if not m2.any():
                                continue
                            s1_p5, s1_st = s1_p5[m2], s1_st[m2]
                        c_pos_list.append(s1_p5)
                        c_st_list.append(s1_st)
                        c_have += len(s1_p5)
                    elif use_sym:
                        fl_c = lv[np.minimum(np.searchsorted(lcdf, rng.random(c_batch)), len(lv) - 1)].astype(np.int64)
                        p_end = np.clip(pos + fl_c - 1, max(5, k_end), self.genome.total_length - 1)
                        kl_s1: Optional[np.ndarray] = None
                        kr_s1: Optional[np.ndarray] = None
                        if acc_spec is not None:
                            if acc_spec.p1_lut is not None and pos_idx_ke is not None:
                                bl = genome[np.clip(pos[:, None] + pos_idx_ke, 0, self.genome.total_length - 1)].copy()
                                br = COMPLEMENT_LUT[genome[np.clip(p_end[:, None] - pos_idx_ke, 0, self.genome.total_length - 1)]]
                                if m_snps > 0:
                                    apply_copy_snps_window_np(bl, pos, np.ones(len(pos), dtype=bool), snp_pos, snp_alt)
                                    apply_copy_snps_window_np(br, p_end, np.zeros(len(pos), dtype=bool), snp_pos, snp_alt)
                                no_n = (bl < 4).all(axis=1) & (br < 4).all(axis=1)
                                pos, fl_c, st_c, bl, br = pos[no_n], fl_c[no_n], st_c[no_n], bl[no_n], br[no_n]
                                if len(pos) == 0:
                                    continue
                                kl = _encode_endk_np(bl, k_end)
                                kr = _encode_endk_np(br, k_end)
                                m1 = rng.random(len(pos)) < (acc_spec.p1_lut[kl] * acc_spec.p1_lut[kr])
                                s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                                kl_s1, kr_s1 = kl[m1], kr[m1]
                            else:
                                s1_pos, s1_fl, s1_st = pos, fl_c, st_c
                        else:
                            bl = genome[np.clip(pos[:, None] + pos_idx4, 0, self.genome.total_length - 1)].copy()
                            br = COMPLEMENT_LUT[genome[np.clip(p_end[:, None] - pos_idx4, 0, self.genome.total_length - 1)]]
                            if m_snps > 0:
                                apply_copy_snps_window_np(bl, pos, np.ones(len(pos), dtype=bool), snp_pos, snp_alt)
                                apply_copy_snps_window_np(br, p_end, np.zeros(len(pos), dtype=bool), snp_pos, snp_alt)
                            no_n = (bl < 4).all(axis=1) & (br < 4).all(axis=1)
                            pos, fl_c, st_c, bl, br = pos[no_n], fl_c[no_n], st_c[no_n], bl[no_n], br[no_n]
                            if len(pos) == 0:
                                continue
                            k4_l = (bl[:, 0].astype(np.int32) << 6) | (bl[:, 1].astype(np.int32) << 4) | (bl[:, 2].astype(np.int32) << 2) | bl[:, 3].astype(np.int32)
                            k4_r = (br[:, 0].astype(np.int32) << 6) | (br[:, 1].astype(np.int32) << 4) | (br[:, 2].astype(np.int32) << 2) | br[:, 3].astype(np.int32)
                            p1 = np.exp((t_end4[k4_l] + t_end4[k4_r]) - s1_cap_sym)
                            m1 = rng.random(len(pos)) < p1
                            s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                        if len(s1_pos) == 0:
                            continue
                        xl, xr = _extract_both_50_np(s1_pos, s1_fl)
                        if m_snps > 0:
                            xl = xl.copy()
                            p_end_s1 = np.clip(s1_pos + s1_fl - 1, 0, self.genome.total_length - 1)
                            apply_copy_snps_window_np(xl, s1_pos, np.ones(len(s1_pos), dtype=bool), snp_pos, snp_alt)
                            apply_copy_snps_window_np(xr, p_end_s1, np.zeros(len(s1_pos), dtype=bool), snp_pos, snp_alt)
                        ok_acgt = (xl < 4).all(axis=1) & (xr < 4).all(axis=1)
                        s1_pos, s1_fl, s1_st, xl, xr = s1_pos[ok_acgt], s1_fl[ok_acgt], s1_st[ok_acgt], xl[ok_acgt], xr[ok_acgt]
                        if kl_s1 is not None and kr_s1 is not None:
                            kl_s1, kr_s1 = kl_s1[ok_acgt], kr_s1[ok_acgt]
                        if len(s1_pos) == 0:
                            continue
                        if acc_spec is not None and acc_spec.w_comp is not None:
                            gbl, cbl = _comp_bin_np(xl, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            gbr, cbr = _comp_bin_np(xr, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            if acc_spec.comp_scale is not None and kl_s1 is not None and kr_s1 is not None:
                                p_comp = (acc_spec.w_comp[gbl, cbl] * acc_spec.comp_scale[kl_s1]) * (
                                    acc_spec.w_comp[gbr, cbr] * acc_spec.comp_scale[kr_s1]
                                )
                            else:
                                assert acc_spec.w_comp_norm is not None
                                p_comp = acc_spec.w_comp_norm[gbl, cbl] * acc_spec.w_comp_norm[gbr, cbr]
                            mc = rng.random(len(s1_pos)) < p_comp
                            if not mc.any():
                                continue
                            s1_pos, s1_fl, s1_st, xl, xr = s1_pos[mc], s1_fl[mc], s1_st[mc], xl[mc], xr[mc]
                        if has_stage2:
                            e2 = self._score_stage2_sym_np(xl, xr, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
                            p2 = np.exp(e2 - eff_cap)
                            m2 = rng.random(len(s1_pos)) < p2
                            if not m2.any():
                                continue
                            s1_pos, s1_fl, s1_st = s1_pos[m2], s1_fl[m2], s1_st[m2]
                        c_pos_list.append(s1_pos)
                        c_fl_list.append(s1_fl)
                        c_st_list.append(s1_st)
                        c_have += len(s1_pos)
                    else:
                        fl_c = lv[np.minimum(np.searchsorted(lcdf, rng.random(c_batch)), len(lv) - 1)].astype(np.int64)
                        p5_c = np.where(st_c, pos, np.clip(pos + fl_c - 1, max(5, k_end), self.genome.total_length - 1))
                        ke_s1 = None
                        if acc_spec is not None:
                            if acc_spec.p1_lut is not None and pos_idx_ke is not None:
                                bk = _extract_se_win_np(p5_c, st_c, pos_idx_ke)
                                if m_snps > 0:
                                    apply_copy_snps_window_np(bk, p5_c, st_c, snp_pos, snp_alt)
                                no_n = (bk < 4).all(axis=1)
                                pos, fl_c, st_c, bk = pos[no_n], fl_c[no_n], st_c[no_n], bk[no_n]
                                if len(pos) == 0:
                                    continue
                                ke = _encode_endk_np(bk, k_end)
                                m1 = rng.random(len(pos)) < acc_spec.p1_lut[ke]
                                s1_pos, s1_fl, s1_st, ke_s1 = pos[m1], fl_c[m1], st_c[m1], ke[m1]
                            else:
                                s1_pos, s1_fl, s1_st = pos, fl_c, st_c
                        else:
                            b4 = _extract_se_win_np(p5_c, st_c, pos_idx4)
                            if m_snps > 0:
                                apply_copy_snps_window_np(b4, p5_c, st_c, snp_pos, snp_alt)
                            no_n = (b4 < 4).all(axis=1)
                            pos, fl_c, st_c, b4 = pos[no_n], fl_c[no_n], st_c[no_n], b4[no_n]
                            if len(pos) == 0:
                                continue
                            k4 = (b4[:, 0].astype(np.int32) << 6) | (b4[:, 1].astype(np.int32) << 4) | (b4[:, 2].astype(np.int32) << 2) | b4[:, 3].astype(np.int32)
                            m1 = rng.random(len(pos)) < w1_lut[k4]
                            s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                        if len(s1_pos) == 0:
                            continue
                        x = _extract_r1_50_pe_np(s1_pos, s1_fl, s1_st)
                        if m_snps > 0:
                            sp_s1 = np.where(s1_st, s1_pos, np.clip(s1_pos + s1_fl - 1, 0, self.genome.total_length - 1))
                            apply_copy_snps_window_np(x, sp_s1, s1_st, snp_pos, snp_alt)
                        ok_acgt = (x < 4).all(axis=1)
                        s1_pos, s1_fl, s1_st, x = s1_pos[ok_acgt], s1_fl[ok_acgt], s1_st[ok_acgt], x[ok_acgt]
                        if ke_s1 is not None:
                            ke_s1 = ke_s1[ok_acgt]
                        if len(s1_pos) == 0:
                            continue
                        if acc_spec is not None and acc_spec.w_comp is not None:
                            gb, cb = _comp_bin_np(x, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            if acc_spec.comp_scale is not None and ke_s1 is not None:
                                p_comp = acc_spec.w_comp[gb, cb] * acc_spec.comp_scale[ke_s1]
                            else:
                                assert acc_spec.w_comp_norm is not None
                                p_comp = acc_spec.w_comp_norm[gb, cb]
                            mc = rng.random(len(s1_pos)) < p_comp
                            if not mc.any():
                                continue
                            s1_pos, s1_fl, s1_st, x = s1_pos[mc], s1_fl[mc], s1_st[mc], x[mc]
                        if has_stage2:
                            e2 = self._score_stage2_np(x, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
                            p2 = np.exp(e2 - eff_cap)
                            m2 = rng.random(len(s1_pos)) < p2
                            if not m2.any():
                                continue
                            s1_pos, s1_fl, s1_st = s1_pos[m2], s1_fl[m2], s1_st[m2]
                        c_pos_list.append(s1_pos)
                        c_fl_list.append(s1_fl)
                        c_st_list.append(s1_st)
                        c_have += len(s1_pos)

                if c_have < n_u_copy:
                    raise RuntimeError(
                        f"Rejection sampling exhausted loop budget ({c_loops}/{max_loops} loops): "
                        f"accepted {c_have:,}/{n_u_copy:,} unique fragments for contributor {contributor.name!r}. "
                        "Refusing to fall back to unfiltered proposals."
                    )
                acc_pos.append(np.concatenate(c_pos_list)[:n_u_copy])
                acc_st.append(np.concatenate(c_st_list)[:n_u_copy])
                if not read_centric_se:
                    acc_fl.append(np.concatenate(c_fl_list)[:n_u_copy])
                acc_copy.append(np.full(n_u_copy, copy_id, dtype=np.int64))
            have = n_unique
            loops = 0

        if have < n_unique:
            raise RuntimeError(
                f"Rejection sampling exhausted loop budget ({loops}/{max_loops} loops): "
                f"accepted {have:,}/{n_unique:,} unique fragments for contributor {contributor.name!r}. "
                "Refusing to fall back to unfiltered proposals."
            )

        if n_unique == 0:
            gpos_u = np.empty(0, dtype=np.int64)
            fl_u = np.empty(0, dtype=np.int64)
            st_u = np.empty(0, dtype=bool)
            sbits_u = np.empty(0, dtype=np.int64)
        elif read_centric_se:
            p5_u = np.concatenate(acc_pos)[:n_unique]
            st_u = np.concatenate(acc_st)[:n_unique]
            cp_u = np.concatenate(acc_copy)[:n_unique]
            fl_u = lv[np.minimum(np.searchsorted(lcdf, rng.random(n_unique)), len(lv) - 1)].astype(np.int64)
            cidx_u, loc_u = self.genome.locate(p5_u)
            clen_u = self.genome.lengths[cidx_u]
            fl_u = np.where(st_u, np.minimum(fl_u, np.maximum(1, clen_u - loc_u)), np.minimum(fl_u, np.maximum(1, loc_u + 1)))
            gpos_u = np.where(st_u, p5_u, p5_u - fl_u + 1)
            sbits_u = (rng.integers(0, 1 << 28, size=n_unique, dtype=np.int64) << 2) | (cp_u & 3)
            if has_pre_snps and n_unique > 1:
                perm_u = rng.permutation(n_unique)
                gpos_u, fl_u, st_u, sbits_u = gpos_u[perm_u], fl_u[perm_u], st_u[perm_u], sbits_u[perm_u]
        else:
            gpos_u = np.concatenate(acc_pos)[:n_unique]
            fl_u = np.concatenate(acc_fl)[:n_unique]
            st_u = np.concatenate(acc_st)[:n_unique]
            cp_u = np.concatenate(acc_copy)[:n_unique]
            sbits_u = (rng.integers(0, 1 << 28, size=n_unique, dtype=np.int64) << 2) | (cp_u & 3)
            if has_pre_snps and n_unique > 1:
                perm_u = rng.permutation(n_unique)
                gpos_u, fl_u, st_u, sbits_u = gpos_u[perm_u], fl_u[perm_u], st_u[perm_u], sbits_u[perm_u]

        n_dup = n_main - n_unique
        p_parts, f_parts, s_parts, sb_parts = [gpos_u], [fl_u], [st_u], [sbits_u]
        if n_dup > 0 and n_unique > 0:
            alpha_pcr = float(getattr(self.profile, "pcr_cluster_zipf_alpha", 0.0))
            if alpha_pcr > 0.0:
                ks_int, cdf_k, expected_k = self._pcr_zipf_cdf(
                    alpha_pcr, int(getattr(self.profile, "pcr_cluster_max_size", 64))
                )
                dup_parts: List[np.ndarray] = []
                have_d = 0
                while have_d < n_dup:
                    need = n_dup - have_d
                    n_fams = int(math.ceil(need / max(expected_k, 1.0) * 1.25)) + 64
                    src_fams = rng.integers(0, n_unique, size=n_fams)
                    k_idx = np.minimum(np.searchsorted(cdf_k, rng.random(n_fams), side="right"), len(ks_int) - 1)
                    k_fams = ks_int[k_idx]
                    chunk_d = np.repeat(src_fams, k_fams)
                    dup_parts.append(chunk_d)
                    have_d += len(chunk_d)
                dup_src = np.concatenate(dup_parts)[:n_dup]
            else:
                dup_src = rng.integers(0, n_unique, size=n_dup)
            p_parts.append(gpos_u[dup_src])
            f_parts.append(fl_u[dup_src])
            s_parts.append(st_u[dup_src])
            sb_parts.append(sbits_u[dup_src])
        for fp in focus_pos_parts:
            p_parts.append(fp)
            f_parts.append(lv[np.minimum(np.searchsorted(lcdf, rng.random(len(fp))), len(lv) - 1)].astype(np.int64))
            s_parts.append(rng.integers(0, 2, size=len(fp), dtype=np.uint8).astype(bool))
            sb_parts.append((rng.integers(0, 1 << 28, size=len(fp), dtype=np.int64) << 2) | rng.integers(0, n_cp, size=len(fp), dtype=np.int64))
        gpos = np.concatenate(p_parts)[:n_target]
        fl = np.concatenate(f_parts)[:n_target]
        st = np.concatenate(s_parts)[:n_target]
        sbits = np.concatenate(sb_parts)[:n_target]

        eff_pileup_rate = (
            float(getattr(self.profile, "pileup_rate", 0.0))
            if pileup_rate is None
            else float(pileup_rate)
        )
        p_starts_arr = getattr(self.profile, "pileup_starts", None)
        n_pileup_scope = min(n_main, len(gpos))
        if (
            eff_pileup_rate > 0.0
            and p_starts_arr is not None
            and len(p_starts_arr) > 0
            and n_pileup_scope > 0
        ):
            pm = rng.random(n_pileup_scope) < eff_pileup_rate
            if pm.any():
                idx_pm = np.nonzero(pm)[0]
                k_pm = len(idx_pm)
                if acc_spec is not None:
                    # Exact importance sampling over (pileup_start, strand) weighted by W(x)
                    ps_2n, st_2n, cdf_2n = self._pileup_accepted_categorical_np(p_starts_arr, acc_spec)
                    draw_i = np.clip(np.searchsorted(cdf_2n, rng.random(k_pm), side="right"), 0, len(ps_2n) - 1)
                    ps_drawn = ps_2n[draw_i]
                    st_drawn = st_2n[draw_i]
                    st[idx_pm] = st_drawn
                else:
                    n_ps = len(p_starts_arr)
                    p_w_arr = getattr(self.profile, "pileup_weights", None)
                    if p_w_arr is not None and len(p_w_arr) == n_ps and float(np.sum(p_w_arr)) > 0.0:
                        cdf_p = np.cumsum(np.asarray(p_w_arr, dtype=np.float64))
                        cdf_p /= cdf_p[-1]
                        ps_idx = np.clip(np.searchsorted(cdf_p, rng.random(k_pm), side="right"), 0, n_ps - 1)
                    else:
                        ps_idx = rng.integers(0, n_ps, size=k_pm)
                    ps_drawn = np.clip(
                        np.asarray(p_starts_arr, dtype=np.int64)[ps_idx],
                        0,
                        max(0, self.genome.total_length - 1),
                    )
                cidx_p, _ = self.genome.locate(ps_drawn)
                c_off = self.genome.offsets[cidx_p]
                c_end = self.genome.ends[cidx_p]
                fl_pm = fl[idx_pm]
                if not self.profile.paired:
                    rl_p = int(self.profile.read_length)
                    p5_pm = np.where(st[idx_pm], ps_drawn, np.minimum(c_end - 1, ps_drawn + rl_p - 1))
                    max_fl_plus = np.maximum(1, c_end - p5_pm)
                    max_fl_minus = np.maximum(1, p5_pm - c_off + 1)
                    fl_pm = np.where(st[idx_pm], np.minimum(fl_pm, max_fl_plus), np.minimum(fl_pm, max_fl_minus))
                    fl[idx_pm] = fl_pm
                    gpos[idx_pm] = np.where(st[idx_pm], p5_pm, p5_pm - fl_pm + 1)
                else:
                    max_ps = np.maximum(c_off, c_end - fl_pm)
                    gpos[idx_pm] = np.minimum(np.maximum(ps_drawn, c_off), max_ps)

        for es in contributor.epigenetic_shifts:
            if es.length_shift_bp != 0.0 and self.genome.has_contig(es.chrom) and 0 <= es.start < self.genome.contig_length(es.chrom):
                gs = self.genome.global_pos(es.chrom, es.start)
                ge = self.genome.global_pos(es.chrom, min(es.end, self.genome.contig_length(es.chrom) - 1))
                cidx_es = self.genome.contig_index(es.chrom)
                c_off_es = int(self.genome.offsets[cidx_es])
                c_end_es = int(self.genome.ends[cidx_es])
                # Preserve exact 5' end on both strands (`gpos` for '+', `gpos + fl - 1` for '-')
                p5_all = np.where(st, gpos, gpos + fl - 1)
                m = (p5_all >= gs) & (p5_all < ge)
                if m.any():
                    st_m = st[m]
                    p5_m = p5_all[m]
                    fl_new = np.clip(fl[m] + int(round(es.length_shift_bp)), 50, 520)
                    max_fl_plus = np.maximum(1, c_end_es - p5_m)
                    max_fl_minus = np.maximum(1, p5_m - c_off_es + 1)
                    fl_new = np.where(st_m, np.minimum(fl_new, max_fl_plus), np.minimum(fl_new, max_fl_minus))
                    fl[m] = fl_new
                    gpos[m] = np.where(st_m, p5_m, p5_m - fl_new + 1)

        return gpos, fl, st, sbits

    @staticmethod
    def _score_stage2_parts_np(x, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50) -> Tuple[np.ndarray, np.ndarray]:
        din = (x[:, :6].astype(np.int32) << 2) | x[:, 1:7].astype(np.int32)
        e_bnd = t_ed[d_idx6, din].sum(axis=1) + t_pb[p_idx50, x].sum(axis=1)
        gc = ((x == 1) | (x == 2)).sum(axis=1)
        e_bulk = t_gc[gc].copy()
        if np.any(t_k4):
            k4_all = (
                (x[:, :-3].astype(np.int32) << 6)
                | (x[:, 1:-2].astype(np.int32) << 4)
                | (x[:, 2:-1].astype(np.int32) << 2)
                | x[:, 3:].astype(np.int32)
            )
            e_bulk += t_k4[k4_all].mean(axis=1)
        if t_hp[0] != 0.0 or t_hp[1] != 0.0:
            same = x[:, 1:] == x[:, :-1]
            if t_hp[0] != 0.0:
                win7 = np.lib.stride_tricks.sliding_window_view(same, 7, axis=1).all(axis=2).any(axis=1)
                e_bulk += t_hp[0] * win7.astype(np.float32)
            if t_hp[1] != 0.0:
                win11 = np.lib.stride_tricks.sliding_window_view(same, 11, axis=1).all(axis=2).any(axis=1)
                e_bulk += t_hp[1] * win11.astype(np.float32)
        return e_bnd, e_bulk

    @classmethod
    def _score_stage2_np(cls, x, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50) -> np.ndarray:
        e_bnd, e_bulk = cls._score_stage2_parts_np(x, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
        return e_bnd + e_bulk

    @classmethod
    def _score_stage2_sym_np(cls, xl, xr, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50) -> np.ndarray:
        eb_l, ek_l = cls._score_stage2_parts_np(xl, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
        eb_r, ek_r = cls._score_stage2_parts_np(xr, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
        return (eb_l + eb_r) + 0.5 * (ek_l + ek_r)

    def _plan_contributor_torch(
        self,
        n_target: int,
        dosage: _ExactDosageSampler,
        theta_np: np.ndarray,
        e2_cap: float,
        contributor: ContributorSpec,
        dup_rate: float,
        seed: int,
        focus_regions: Sequence[FocusRegion] = (),
        pileup_rate: Optional[float] = None,
        hap_copies: Optional[Sequence[Tuple[Any, Any]]] = None,
        phys_tilts: Optional[Dict[str, Any]] = None,
        acc_spec: Optional[_ExactAcceptanceSpec] = None,
    ):
        """Exact 2-Stage Cascaded Planning on CUDA GPU (supports symmetric 2-end PE & SE)."""
        device = self.device
        gen = torch.Generator(device=device).manual_seed(seed)
        if n_target <= 0:
            z = torch.empty(0, device=device, dtype=torch.long)
            return z, z, torch.empty(0, device=device, dtype=torch.bool), z

        th = torch.from_numpy(theta_np).to(device=device, dtype=torch.float32)
        if acc_spec is None:
            delta_t_end4 = np.asarray(theta_np[0:256], dtype=np.float64) - np.asarray(self.profile.theta[0:256], dtype=np.float64)
            acc_spec = _build_exact_acceptance_spec(
                self.profile, contributor, delta_t_end4=delta_t_end4, phys_tilts=phys_tilts
            )
        k_end = acc_spec.k_end if acc_spec is not None else 0
        p1_lut_t = (
            torch.from_numpy(acc_spec.p1_lut.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.p1_lut is not None)
            else None
        )
        w_comp_t = (
            torch.from_numpy(acc_spec.w_comp.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.w_comp is not None)
            else None
        )
        comp_scale_t = (
            torch.from_numpy(acc_spec.comp_scale.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.comp_scale is not None)
            else None
        )
        w_comp_norm_t = (
            torch.from_numpy(acc_spec.w_comp_norm.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.w_comp_norm is not None)
            else None
        )
        t_end4 = th[0:256].clone()
        if contributor.role == "fetal":
            t_end4 += torch.from_numpy(self.profile.fetal_end4_shift).to(device)
        elif contributor.role == "ctdna":
            t_end4 += torch.from_numpy(self.profile.ctdna_end4_shift).to(device)
        w1_lut = torch.exp(t_end4 - t_end4.max())
        t_pb = th[256:456].view(50, 4)
        t_gc = th[456:507]
        t_k4 = th[507:763]
        t_ed = th[763:859].view(6, 16)
        t_hp = th[859:861]
        use_k4 = bool(t_k4.abs().sum() > 0)
        use_hp = bool(t_hp.abs().sum() > 0)
        read_centric_se = not bool(self.profile.paired)
        use_sym = bool(getattr(self.profile, "symmetric_ends", True) and self.profile.paired)
        has_stage2, eff_cap = self._stage2_true_max(
            theta_np[256:456].reshape(50, 4),
            theta_np[456:507],
            theta_np[507:763],
            theta_np[763:859].reshape(6, 16),
            theta_np[859:861],
            use_sym,
        )
        s1_cap_sym = float(2.0 * t_end4.max())

        def score_s2_parts(x_t):
            xi = x_t.to(torch.int64)
            d_idx = (xi[:, :6] << 2) | xi[:, 1:7]
            e_bnd = t_ed[self._d_arange, d_idx].sum(dim=1) + t_pb[self._pos_idx50.unsqueeze(0), xi].sum(dim=1)
            gc = ((xi == 1) | (xi == 2)).sum(dim=1)
            e_bulk = t_gc[gc]
            if use_k4:
                k4_all = (xi[:, :-3] << 6) | (xi[:, 1:-2] << 4) | (xi[:, 2:-1] << 2) | xi[:, 3:]
                e_bulk = e_bulk + t_k4[k4_all].mean(dim=1)
            if use_hp:
                same = xi[:, 1:] == xi[:, :-1]
                hp8 = same.unfold(1, 7, 1).all(dim=2).any(dim=1).to(torch.float32)
                hp12 = same.unfold(1, 11, 1).all(dim=2).any(dim=1).to(torch.float32)
                e_bulk = e_bulk + t_hp[0] * hp8 + t_hp[1] * hp12
            return e_bnd, e_bulk

        def score_s2(x_t):
            eb, ek = score_s2_parts(x_t)
            return eb + ek

        def score_s2_sym(xl_t, xr_t):
            ebl, ekl = score_s2_parts(xl_t)
            ebr, ekr = score_s2_parts(xr_t)
            return (ebl + ebr) + 0.5 * (ekl + ekr)

        focus_parts = []
        n_focus_tot = 0
        for fr in focus_regions:
            if not self.genome.has_contig(fr.chrom):
                continue
            nf = int(round(n_target * fr.fraction))
            if nf <= 0:
                continue
            gs = self.genome.global_pos(fr.chrom, max(0, fr.start))
            ge = self.genome.global_pos(fr.chrom, min(fr.end, self.genome.contig_length(fr.chrom) - 550))
            if ge > gs:
                focus_parts.append(torch.randint(gs, ge, (nf,), device=device, generator=gen, dtype=torch.long))
                n_focus_tot += nf

        n_main = max(0, n_target - n_focus_tot)
        n_unique = int(round(n_main * (1.0 - dup_rate)))

        lv_np, lcdf_np = self._length_cdf(contributor.length_profile, contributor=contributor)
        lv_t = torch.from_numpy(lv_np).to(device=device, dtype=torch.long)
        lcdf_t = torch.from_numpy(lcdf_np.astype(np.float32)).to(device)
        comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
        g_lim = self.genome.total_length - 1

        pos_idx4_t = torch.arange(4, device=device, dtype=torch.long)
        pos_idx_ke_t = torch.arange(k_end, device=device, dtype=torch.long) if k_end > 0 else None
        k_valid_se = acc_spec.k_valid if acc_spec is not None else 50
        pos_idx_kv_t = torch.arange(k_valid_se, device=device, dtype=torch.long)
        flank_log_t = (
            torch.from_numpy(acc_spec.flank_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.flank_log_weights is not None)
            else None
        )
        flank_dn_t = (
            torch.from_numpy(acc_spec.flank_dinuc_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.flank_dinuc_log_weights is not None)
            else None
        )
        ik4_t = (
            torch.from_numpy(acc_spec.interior_kmer4_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.interior_kmer4_log_weights is not None)
            else None
        )
        hp_t = (
            torch.from_numpy(acc_spec.hp_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec is not None and acc_spec.hp_log_weights is not None)
            else None
        )
        cgi_s_t = (
            torch.from_numpy(acc_spec.cgi_starts).to(device=device)
            if (acc_spec is not None and acc_spec.cgi_starts is not None)
            else None
        )
        cgi_e_t = (
            torch.from_numpy(acc_spec.cgi_ends).to(device=device)
            if (acc_spec is not None and acc_spec.cgi_ends is not None)
            else None
        )

        def _extract_se_win_t(p5_t, st_t, offs_t):
            step = torch.where(st_t, torch.ones_like(p5_t), -torch.ones_like(p5_t))
            idx = (p5_t.unsqueeze(1) + step.unsqueeze(1) * offs_t.unsqueeze(0)).clamp(0, g_lim)
            raw = self._genome_gpu[idx]
            return torch.where(st_t.unsqueeze(1), raw, comp_lut[raw.long()])

        def _extract_r1_50_t(pos_t, fl_t, st_t):
            start_p = torch.where(st_t, pos_t, (pos_t + fl_t - 1).clamp(0, g_lim))
            return _extract_se_win_t(start_p, st_t, self._pos_idx50)

        def _extract_both_50_t(pos_t, fl_t):
            fwd_i = (pos_t.unsqueeze(1) + self._pos_idx50.unsqueeze(0)).clamp(0, g_lim)
            rev_i = ((pos_t + fl_t - 1).unsqueeze(1) - self._pos_idx50.unsqueeze(0)).clamp(0, g_lim)
            return self._genome_gpu[fwd_i], comp_lut[self._genome_gpu[rev_i].long()]

        acc_pos, acc_fl, acc_st, acc_copy = [], [], [], []
        has_pre_snps = bool(hap_copies is not None and any(int(cp.numel()) > 0 for cp, _ in hap_copies))
        rng_copy = np.random.default_rng(seed + 131071)
        if has_pre_snps and hap_copies is not None:
            copies_eff = list(hap_copies)
            n_cp = len(copies_eff)
            copy_targets = rng_copy.multinomial(n_unique, np.full(n_cp, 1.0 / n_cp)).tolist() if n_unique > 0 else [0] * n_cp
        else:
            n_cp = len(hap_copies) if (hap_copies is not None and len(hap_copies) > 0) else 2
            copies_eff = [(torch.empty(0, device=device, dtype=torch.long), torch.empty(0, device=device, dtype=torch.uint8))]
            copy_targets = [n_unique]

        have = 0
        cand_batch = min(2_500_000, max(131_072, n_unique * (8 if use_sym else 4)))
        cfg_max_loops = getattr(self.profile, "max_rejection_loops", None)
        if cfg_max_loops is not None:
            max_loops = max(1, int(cfg_max_loops))
        else:
            has_comp = acc_spec is not None and (acc_spec.w_comp is not None or acc_spec.has_flank)
            base_min = 800 if (use_sym or has_comp or k_end == 7) else 400
            max_loops = max(base_min, int(math.ceil(n_unique / max(cand_batch * 0.0005, 1.0))))
        loops = 0

        # Exact precomputed genome-wide block-max proposal on GPU (M2.3a/c + M3.0 pre-acceptance SNPs)
        use_block_max = (
            read_centric_se
            and acc_spec is not None
            and len(focus_regions) == 0
            and int(getattr(self.profile, "proposal_block_size", 250)) > 0
            and (acc_spec.has_flank or acc_spec.has_cgi)
            and n_unique > 0
        )
        if use_block_max:
            from .end_model import eval_cgi_mult_torch, eval_flank_logw_torch

            assert acc_spec is not None
            block_max_np, B_blk, bm_diag = self._get_genome_block_max(acc_spec)
            fp_bm = bm_diag["fingerprint"]
            n_blocks = len(block_max_np)
            if fp_bm not in self._block_max_gpu_cache:
                bmax_gpu = torch.from_numpy(block_max_np).to(device=device)
                widths_gpu = torch.full((n_blocks,), float(B_blk), device=device, dtype=torch.float32)
                if n_blocks > 0:
                    widths_gpu[-1] = float(self.genome.total_length - (n_blocks - 1) * B_blk)
                b_start_gpu = torch.arange(n_blocks, device=device, dtype=torch.long) * B_blk
                self._block_max_gpu_cache[fp_bm] = (bmax_gpu, widths_gpu, bmax_gpu.double() * widths_gpu.double(), b_start_gpu)
            bmax_t, widths_t, bmax_w_f64_t, b_start_t = self._block_max_gpu_cache[fp_bm]

            # Pure-GPU exact per-block max dosage density & CDF (<2 ms, zero 250 MB host copies!)
            w_iv_np = np.empty(len(dosage.cdf), dtype=np.float64)
            w_iv_np[0] = dosage.cdf[0]
            if len(w_iv_np) > 1:
                w_iv_np[1:] = dosage.cdf[1:] - dosage.cdf[:-1]
            dens_iv_np = w_iv_np / np.maximum(dosage.ends - dosage.starts, 1).astype(np.float64)
            d_starts_t = torch.from_numpy(dosage.starts).to(device=device)
            d_ends_t = torch.from_numpy(dosage.ends).to(device=device)
            dens_iv_t = torch.from_numpy(dens_iv_np.astype(np.float32)).to(device=device)
            n_iv = int(d_starts_t.numel())

            iv0 = torch.searchsorted(d_ends_t, b_start_t, right=True)
            in0 = (iv0 < n_iv) & (b_start_t >= d_starts_t[iv0.clamp(max=n_iv - 1)])
            d_bmax_t = torch.where(in0, dens_iv_t[iv0.clamp(max=n_iv - 1)], torch.zeros(1, device=device, dtype=torch.float32))
            b0s_t = torch.div(d_starts_t, B_blk, rounding_mode="floor").clamp(max=n_blocks - 1)
            b1s_t = torch.div(d_ends_t - 1, B_blk, rounding_mode="floor").clamp(max=n_blocks - 1)
            d_bmax_t.scatter_reduce_(0, b0s_t, dens_iv_t, reduce="amax", include_self=True)
            d_bmax_t.scatter_reduce_(0, b1s_t, dens_iv_t, reduce="amax", include_self=True)

            pi_b_t = d_bmax_t.double() * bmax_w_f64_t
            cdf_b_t = torch.cumsum(pi_b_t, dim=0)
            pi_sum = float(cdf_b_t[-1].item())
            if pi_sum <= 0.0:
                raise RuntimeError(
                    f"GPU exact block-max proposal has zero total weight for contributor {contributor.name!r}."
                )
            cdf_b_t /= pi_sum
            cdf_b_t[-1] = 1.0
            w_end_base_t = (
                torch.from_numpy(acc_spec.w_end_base.astype(np.float32)).to(device=device)
                if acc_spec.w_end_base is not None
                else None
            )
            wc_b_np = acc_spec.w_comp_base if acc_spec.w_comp_base is not None else acc_spec.w_comp
            w_comp_base_t = (
                torch.from_numpy(wc_b_np.astype(np.float32)).to(device=device)
                if wc_b_np is not None
                else None
            )
            fl_b_np = acc_spec.flank_log_base if acc_spec.flank_log_base is not None else acc_spec.flank_log_weights
            flank_log_base_t = (
                torch.from_numpy(fl_b_np.astype(np.float32)).to(device=device)
                if fl_b_np is not None
                else None
            )
            fd_b_np = acc_spec.flank_dinuc_base if acc_spec.flank_dinuc_base is not None else acc_spec.flank_dinuc_log_weights
            flank_dn_base_t = (
                torch.from_numpy(fd_b_np.astype(np.float32)).to(device=device)
                if fd_b_np is not None
                else None
            )
            ik4_b_np = acc_spec.interior_kmer4_base
            ik4_base_t = (
                torch.from_numpy(ik4_b_np.astype(np.float32)).to(device=device)
                if ik4_b_np is not None
                else None
            )
            hp_b_np = acc_spec.hp_log_base
            hp_base_t = (
                torch.from_numpy(hp_b_np.astype(np.float32)).to(device=device)
                if hp_b_np is not None
                else None
            )
            has_flank_base = (flank_log_base_t is not None) or (flank_dn_base_t is not None) or (ik4_base_t is not None) or (hp_base_t is not None)
            r_end7_t = (
                torch.from_numpy(acc_spec.r_end7_lut.astype(np.float32)).to(device=device)
                if acc_spec.r_end7_lut is not None
                else None
            )
            r_end4_t = (
                torch.from_numpy(acc_spec.r_end4_lut.astype(np.float32)).to(device=device)
                if acc_spec.r_end4_lut is not None
                else None
            )
            r_comp_t = (
                torch.from_numpy(acc_spec.r_comp_lut.astype(np.float32)).to(device=device)
                if acc_spec.r_comp_lut is not None
                else None
            )
            d_fl_t = (
                torch.from_numpy(acc_spec.delta_flank_log.astype(np.float32)).to(device=device)
                if acc_spec.delta_flank_log is not None
                else None
            )
            d_dn_t = (
                torch.from_numpy(acc_spec.delta_dinuc_log.astype(np.float32)).to(device=device)
                if acc_spec.delta_dinuc_log is not None
                else None
            )
            d_ik4_t = (
                torch.from_numpy(acc_spec.delta_ik4_log.astype(np.float32)).to(device=device)
                if acc_spec.delta_ik4_log is not None
                else None
            )
            d_hp_t = (
                torch.from_numpy(acc_spec.delta_hp_log.astype(np.float32)).to(device=device)
                if acc_spec.delta_hp_log is not None
                else None
            )
            d_fl_max = float(acc_spec.delta_flank_max)
            d_ik4_max = float(acc_spec.delta_ik4_max)
            d_hp_max = float(acc_spec.delta_hp_max)
            w_max_s1 = float(acc_spec.w_max_base) * max(1.0, float(acc_spec.cgi_depletion_weight))

            # Exact single-base body mutation upper-bound ratio `r_body_1bp` for isolated SNPs at offset >= k_end
            r_body_1bp = float("inf")
            if k_end < k_valid_se:
                r_c_1bp = 1.0
                if wc_b_np is not None:
                    ng, nc = wc_b_np.shape
                    rm = 1.0
                    gc_mn = int(acc_spec.gc_min)
                    for gi in range(ng):
                        g_up = 50 if gi == ng - 1 else (gc_mn + gi)
                        for ci in range(nc):
                            if 2 * ci > g_up:
                                continue
                            v0 = float(wc_b_np[gi, ci])
                            for dg in (-1, 0, 1):
                                for dc in (-1, 0, 1):
                                    if dg == 0 and dc == 0:
                                        continue
                                    gi2, ci2 = gi + dg, ci + dc
                                    if 0 <= gi2 < ng and 0 <= ci2 < nc:
                                        g2_up = 50 if gi2 == ng - 1 else (gc_mn + gi2)
                                        if 2 * ci2 > g2_up:
                                            continue
                                        v1 = float(wc_b_np[gi2, ci2])
                                        if v1 > 0.0:
                                            if v0 <= 0.0:
                                                rm = float("inf")
                                            else:
                                                rm = max(rm, v1 / v0)
                    r_c_1bp = rm
                r_fl_1bp = 1.0
                if fl_b_np is not None and fl_b_np.shape[0] > k_end:
                    r_fl_1bp = float(np.exp(float((fl_b_np[k_end:].max(axis=1) - fl_b_np[k_end:].min(axis=1)).max())))
                r_dn_1bp = 1.0
                if fd_b_np is not None and fd_b_np.shape[0] > max(0, k_end - 1):
                    sp_dn = fd_b_np[max(0, k_end - 1) :]
                    r_dn_1bp = float(np.exp(2.0 * float((sp_dn.max(axis=1) - sp_dn.min(axis=1)).max())))
                r_k4_1bp = 1.0
                if ik4_b_np is not None:
                    r_k4_1bp = float(np.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())))
                r_hp_1bp = 1.0
                if hp_b_np is not None:
                    r_hp_1bp = float(np.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))))
                if math.isfinite(r_c_1bp):
                    r_body_1bp = r_c_1bp * r_fl_1bp * r_dn_1bp * r_k4_1bp * r_hp_1bp * 1.0005

            from .end_model import viterbi_max_kmer4_np

            # Pre-fuse base weights and per-sample physical tilts ONCE per sample for 100% exact single-pass scoring
            fused = _fuse_acc_spec_np(acc_spec)
            k_end_f = int(fused["k_end_f"])
            we_fused_t = (
                torch.from_numpy(fused["we_f_np"].astype(np.float32)).to(device=device)
                if fused["we_f_np"] is not None
                else None
            )
            pos_idx_kef_t = (
                torch.arange(k_end_f, device=device, dtype=torch.long) if (we_fused_t is not None and k_end_f > 0) else None
            )
            wc_fused_t = (
                torch.from_numpy(fused["wc_f_np"].astype(np.float32)).to(device=device)
                if fused["wc_f_np"] is not None
                else None
            )
            wc_fused_max = float(fused["wc_fused_max"])
            fl_f_np = fused["fl_f_np"]
            dn_f_np = fused["dn_f_np"]
            ik4_f_np = fused["ik4_f_np"]
            hp_f_np = fused["hp_f_np"]
            fl_fused_t = torch.from_numpy(fl_f_np.astype(np.float32)).to(device=device) if fl_f_np is not None else None
            dn_fused_t = torch.from_numpy(dn_f_np.astype(np.float32)).to(device=device) if dn_f_np is not None else None
            ik4_fused_t = torch.from_numpy(ik4_f_np.astype(np.float32)).to(device=device) if ik4_f_np is not None else None
            hp_fused_t = torch.from_numpy(hp_f_np.astype(np.float32)).to(device=device) if hp_f_np is not None else None
            has_tail_f = (
                (fl_fused_t is not None)
                or (dn_fused_t is not None)
                or (ik4_fused_t is not None)
                or (hp_fused_t is not None)
                or acc_spec.has_cgi
            )
            d_log_shift = float(fused["d_log_shift"])
            # Exact mathematically guaranteed upper bound on `exp(tail_log - d_log_shift) * cgi_mult`
            fl_ik4_cap = _viterbi_max_delta_flank_ik4_np(
                fl_f_np[:k_valid_se] if fl_f_np is not None else None,
                dn_f_np[: max(0, k_valid_se - 1)] if dn_f_np is not None else None,
                ik4_f_np if (ik4_f_np is not None and min(50, k_valid_se) >= k_end + 4) else None,
                k_end=k_end,
            )
            if k_end == 0:
                if fl_f_np is not None and fl_f_np.shape[0] > 0:
                    fl_ik4_cap += max(0.0, float(fl_f_np[0].max()))
                if ik4_f_np is not None and min(50, k_valid_se) >= 4:
                    fl_ik4_cap += max(0.0, float(ik4_f_np.max()))
            hp_cap = (
                max(0.0, float(hp_f_np[0]), float(hp_f_np[0] + hp_f_np[1]))
                if hp_f_np is not None
                else 0.0
            )
            cgi_cap = max(1.0, float(acc_spec.cgi_depletion_weight)) if acc_spec.has_cgi else 1.0
            m_tail_max = float(math.exp(fl_ik4_cap + hp_cap - d_log_shift) * cgi_cap * 1.0005)
            has_flank_f = (fl_fused_t is not None) or (dn_fused_t is not None) or (ik4_fused_t is not None) or (hp_fused_t is not None)

            # Exact 4-region per-SNP precomputation (Opt 4): [0..k_end), [k_end..k_r1), [k_r1..k_r2), [k_r2..k_valid_se)
            k_r0 = int(k_end)
            k_r1 = min(k_end + 2, 50, k_valid_se)
            k_r2 = min(50, k_valid_se)
            n0_r = k_r0
            n1_r = k_r1 - k_r0
            n2_r = k_r2 - k_r1
            n3_r = k_valid_se - k_r2
            use_4reg_cap = (wc_b_np is not None) and (k_end < k_valid_se)
            rc_range_lut_t = wc_range_lut_t = off99_t = None
            tail_base_cap = 1.0
            r_fl_r1 = r_fl_r2 = r_fl_r3 = 1.0
            r_dn_r1 = r_dn_r2 = r_dn_r3 = 1.0
            r_k4_1bp = r_hp_1bp = 1.0
            r_body_1bp = float("inf")
            if use_4reg_cap:
                assert wc_b_np is not None
                rc_lut_np, wc_lut_np = _build_4reg_luts_np(wc_b_np, int(acc_spec.gc_min), int(acc_spec.cpg_max))
                rc_range_lut_t = torch.from_numpy(rc_lut_np).to(device=device)
                wc_range_lut_t = torch.from_numpy(wc_lut_np).to(device=device)
                off99_t = torch.arange(-49, 50, device=device, dtype=torch.long)

                fl_ik4_base_cap = _viterbi_max_delta_flank_ik4_np(
                    fl_b_np[:k_valid_se] if fl_b_np is not None else None,
                    fd_b_np[: max(0, k_valid_se - 1)] if fd_b_np is not None else None,
                    ik4_b_np if (ik4_b_np is not None and min(50, k_valid_se) >= k_end + 4) else None,
                    k_end=k_end,
                )
                if k_end == 0:
                    if fl_b_np is not None and fl_b_np.shape[0] > 0:
                        fl_ik4_base_cap += max(0.0, float(fl_b_np[0].max()))
                    if ik4_b_np is not None and min(50, k_valid_se) >= 4:
                        fl_ik4_base_cap += max(0.0, float(ik4_b_np.max()))
                hp_base_cap = (
                    max(0.0, float(hp_b_np[0]), float(hp_b_np[0] + hp_b_np[1]))
                    if hp_b_np is not None
                    else 0.0
                )
                tail_base_cap = float(math.exp(fl_ik4_base_cap + hp_base_cap) * cgi_cap * 1.0005)

                def _fl_span(lo_p: int, hi_p: int) -> float:
                    if fl_b_np is None or hi_p <= lo_p or fl_b_np.shape[0] <= lo_p:
                        return 1.0
                    sl = fl_b_np[lo_p : min(hi_p, int(fl_b_np.shape[0]))]
                    return float(np.exp(float((sl.max(axis=1) - sl.min(axis=1)).max()))) if sl.shape[0] > 0 else 1.0

                def _dn_span(lo_p: int, hi_p: int) -> float:
                    if fd_b_np is None or hi_p <= lo_p:
                        return 1.0
                    dn_lo_e = max(0, k_end - 1)
                    dn_hi_e = min(int(fd_b_np.shape[0]), k_valid_se - 1)
                    p0 = max(dn_lo_e, lo_p - 1)
                    p1 = min(dn_hi_e, hi_p)
                    if p1 <= p0:
                        return 1.0
                    sl = fd_b_np[p0:p1]
                    return float(np.exp(2.0 * float((sl.max(axis=1) - sl.min(axis=1)).max())))

                r_fl_r1 = _fl_span(k_r0, k_r1)
                r_fl_r2 = _fl_span(k_r1, k_r2)
                r_fl_r3 = _fl_span(k_r2, k_valid_se)
                r_dn_r1 = _dn_span(k_r0, k_r1)
                r_dn_r2 = _dn_span(k_r1, k_r2)
                r_dn_r3 = _dn_span(k_r2, k_valid_se)
                if ik4_b_np is not None:
                    r_k4_1bp = float(np.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())))
                if hp_b_np is not None:
                    r_hp_1bp = float(np.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))))
            elif k_end < k_valid_se:
                # wc_b_np is None fallback: single-base body bound (r_c_1bp = 1.0)
                r_fl_1bp = 1.0
                if fl_b_np is not None and fl_b_np.shape[0] > k_end:
                    r_fl_1bp = float(np.exp(float((fl_b_np[k_end:].max(axis=1) - fl_b_np[k_end:].min(axis=1)).max())))
                r_dn_1bp = 1.0
                if fd_b_np is not None and fd_b_np.shape[0] > max(0, k_end - 1):
                    sp_dn = fd_b_np[max(0, k_end - 1) :]
                    r_dn_1bp = float(np.exp(2.0 * float((sp_dn.max(axis=1) - sp_dn.min(axis=1)).max())))
                r_k4_1bp_fb = float(np.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min()))) if ik4_b_np is not None else 1.0
                r_hp_1bp_fb = float(np.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1])))) if hp_b_np is not None else 1.0
                r_body_1bp = r_fl_1bp * r_dn_1bp * r_k4_1bp_fb * r_hp_1bp_fb * 1.0005

            def _eval_tail_fused_t(x_kv_in, p5_in):
                if has_flank_f:
                    tv = torch.exp(
                        eval_flank_logw_torch(
                            x_kv_in, fl_fused_t, dn_fused_t, k_end=k_end,
                            interior_kmer4_t=ik4_fused_t, hp_log_t=hp_fused_t,
                        )
                        - d_log_shift
                    )
                else:
                    tv = torch.full((p5_in.numel(),), math.exp(-d_log_shift), device=device, dtype=torch.float32)
                if acc_spec.has_cgi:
                    tv = tv * eval_cgi_mult_torch(p5_in, cgi_s_t, cgi_e_t, acc_spec.cgi_depletion_weight)
                return tv

            base_accept_rate = float(bm_diag.get("exact_block_accept_rate", 0.05))
            total_tilt_bound = float(d_log_shift)
            if acc_spec.r_end7_lut is not None:
                re_pos = acc_spec.r_end7_lut[acc_spec.r_end7_lut > 0.0]
                if len(re_pos) > 0:
                    total_tilt_bound += max(0.0, -float(np.mean(np.log(np.maximum(re_pos, 1e-12)))))
            elif acc_spec.r_end4_lut is not None:
                re_pos = acc_spec.r_end4_lut[acc_spec.r_end4_lut > 0.0]
                if len(re_pos) > 0:
                    total_tilt_bound += max(0.0, -float(np.mean(np.log(np.maximum(re_pos, 1e-12)))))
            if acc_spec.r_comp_lut is not None:
                rc_pos = acc_spec.r_comp_lut[acc_spec.r_comp_lut > 0.0]
                if len(rc_pos) > 0:
                    total_tilt_bound += max(0.0, -float(np.mean(np.log(np.maximum(rc_pos, 1e-12)))))
            if has_stage2:
                total_tilt_bound += max(0.0, float(eff_cap))
            est_acc0 = max(base_accept_rate * math.exp(-min(total_tilt_bound, 20.0)), 1e-4)
            n_proposed_tot = 0
            n_loops_tot = 0

            for copy_id, ((snp_pos_t, snp_alt_t), n_u_copy) in enumerate(zip(copies_eff, copy_targets)):
                if n_u_copy <= 0:
                    continue
                m_snps = int(snp_pos_t.numel())
                use_tight_s1 = False
                use_4reg_s1 = False
                b_end_snp_t = b_body_snp_t = p_end_snp_t = None
                b_r0_t = b_r1_t = b_r2_t = b_r3_t = None
                p_c0_t = p_c1_t = p_c2_t = None
                iso_s1_t = None
                if m_snps > 0:
                    b_lo = torch.div(snp_pos_t - (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
                    b_hi = torch.div(snp_pos_t + (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
                    max_span = int((b_hi - b_lo).max().item())
                    rho_snp_max_t = d_bmax_t[b_lo].clone()
                    for step_b in range(1, max_span + 1):
                        b_cur = torch.minimum(b_lo + step_b, b_hi)
                        rho_snp_max_t = torch.maximum(rho_snp_max_t, d_bmax_t[b_cur])
                    z0 = 2.0 * pi_sum
                    if use_4reg_cap:
                        assert rc_range_lut_t is not None and wc_range_lut_t is not None and off99_t is not None
                        s1_cache_key = (fp_bm, k_end, k_valid_se, id(snp_pos_t), id(snp_alt_t))
                        cached_s1 = self._snp_s1_cache.get(s1_cache_key)
                        if cached_s1 is not None and cached_s1[0] is snp_pos_t and cached_s1[1] is snp_alt_t:
                            _, _, iso_s1_t, w_r0_t, w_r1_t, w_r2_t, w_r3_t = cached_s1
                        else:
                            m_local_snp_t = bmax_t[b_lo].clone()
                            for step_b in range(1, max_span + 1):
                                m_local_snp_t = torch.maximum(m_local_snp_t, bmax_t[torch.minimum(b_lo + step_b, b_hi)])
                            ng_s1, nc_s1 = wc_b_np.shape
                            gc_min_s1 = int(acc_spec.gc_min)
                            iso_s1_t = (snp_pos_t >= 50) & (snp_pos_t < self.genome.total_length - 50)
                            if m_snps > 1:
                                gaps_s = snp_pos_t[1:] - snp_pos_t[:-1]
                                close_s = gaps_s < k_valid_se
                                iso_s1_t[:-1] &= ~close_s
                                iso_s1_t[1:] &= ~close_s

                            w_r0_t = torch.full((m_snps,), w_max_s1, device=device, dtype=torch.float32)
                            w_r1_t = torch.full((m_snps,), w_max_s1, device=device, dtype=torch.float32)
                            w_r2_t = torch.full((m_snps,), w_max_s1, device=device, dtype=torch.float32)
                            w_r3_t = torch.full((m_snps,), w_max_s1, device=device, dtype=torch.float32)

                            iso_all_idx = torch.nonzero(iso_s1_t, as_tuple=False).squeeze(1)
                            r_1bp_r1 = float(r_fl_r1 * r_dn_r1 * r_k4_1bp * r_hp_1bp * 1.0005)
                            r_1bp_r2 = float(r_fl_r2 * r_dn_r2 * r_k4_1bp * r_hp_1bp * 1.0005)
                            r_1bp_r3 = float(r_fl_r3 * r_dn_r3 * 1.0005)
                            for c_s in range(0, int(iso_all_idx.numel()), 250_000):
                                sub_idx = iso_all_idx[c_s : c_s + 250_000]
                                s_pos_c = snp_pos_t[sub_idx]
                                s_alt_c = snp_alt_t[sub_idx]
                                win = self._genome_gpu[s_pos_c.unsqueeze(1) + off99_t.unsqueeze(0)]
                                if k_end > 0:
                                    has_n_end = (win[:, 49 - (k_end - 1) : 49 + k_end] >= 4).any(dim=1)
                                else:
                                    has_n_end = torch.zeros(win.shape[0], device=device, dtype=torch.bool)
                                iso_clean = (~has_n_end) & (win[:, 48] < 4) & (win[:, 49] < 4) & (win[:, 50] < 4)

                                is_gc_w = (win == 1) | (win == 2)
                                cs_gc = torch.zeros((win.shape[0], 100), device=device, dtype=torch.int16)
                                torch.cumsum(is_gc_w, dim=1, dtype=torch.int16, out=cs_gc[:, 1:])
                                gc_50 = cs_gc[:, 50:] - cs_gc[:, :50]
                                gc_50_min = gc_50.min(dim=1).values.to(torch.long)
                                gc_50_max = gc_50.max(dim=1).values.to(torch.long)

                                is_cpg_w = (win[:, :-1] == 1) & (win[:, 1:] == 2)
                                cs_cpg = torch.zeros((win.shape[0], 99), device=device, dtype=torch.int16)
                                torch.cumsum(is_cpg_w, dim=1, dtype=torch.int16, out=cs_cpg[:, 1:])
                                cpg_50_max = (cs_cpg[:, 49:] - cs_cpg[:, :50]).max(dim=1).values.to(torch.long)

                                ref_w = win[:, 49].to(torch.long)
                                prv_w = win[:, 48].to(torch.long)
                                nxt_w = win[:, 50].to(torch.long)
                                alt_w = s_alt_c.to(torch.long)
                                dg = ((alt_w == 1) | (alt_w == 2)).to(torch.long) - ((ref_w == 1) | (ref_w == 2)).to(torch.long)
                                dc_prv = ((prv_w == 1) & (alt_w == 2)).to(torch.long) - ((prv_w == 1) & (ref_w == 2)).to(torch.long)
                                dc_nxt = ((alt_w == 1) & (nxt_w == 2)).to(torch.long) - ((ref_w == 1) & (nxt_w == 2)).to(torch.long)
                                dc_both = dc_prv + dc_nxt

                                g_lo = (gc_50_min - gc_min_s1).clamp(0, ng_s1 - 1)
                                g_hi = (gc_50_max - gc_min_s1).clamp(0, ng_s1 - 1)
                                c_hi = cpg_50_max.clamp(0, nc_s1 - 1)
                                r_c_loc = torch.maximum(
                                    rc_range_lut_t[dg + 1, dc_both + 1, g_lo, g_hi, c_hi],
                                    torch.maximum(
                                        rc_range_lut_t[dg + 1, dc_prv + 1, g_lo, g_hi, c_hi],
                                        rc_range_lut_t[dg + 1, dc_nxt + 1, g_lo, g_hi, c_hi],
                                    ),
                                )
                                fin_rc = torch.isfinite(r_c_loc)
                                m_loc_sub = m_local_snp_t[sub_idx]

                                if k_end > 0 and w_end_base_t is not None:
                                    win_e = win[:, 49 - (k_end - 1) : 49 + k_end].clone()
                                    win_e[:, k_end - 1] = s_alt_c
                                    win_e = win_e.clamp(max=3)
                                    win_e_rc = comp_lut[win_e.long()]
                                    w_end_loc_max = torch.zeros(win.shape[0], device=device, dtype=torch.float32)
                                    for off_e in range(k_end):
                                        ke_p = _encode_endk_torch(win_e[:, off_e : off_e + k_end], k_end)
                                        w_end_loc_max = torch.maximum(w_end_loc_max, w_end_base_t[ke_p])
                                        ke_m = _encode_endk_torch(win_e_rc[:, off_e : off_e + k_end].flip(dims=(1,)), k_end)
                                        w_end_loc_max = torch.maximum(w_end_loc_max, w_end_base_t[ke_m])
                                    dc_inc = ((prv_w == 1) & (alt_w == 2)).to(torch.long) + ((alt_w == 1) & (nxt_w == 2)).to(torch.long)
                                    g_lo_m = (gc_50_min + dg - gc_min_s1).clamp(0, ng_s1 - 1)
                                    g_hi_m = (gc_50_max + dg - gc_min_s1).clamp(0, ng_s1 - 1)
                                    c_hi_m = (cpg_50_max + dc_inc).clamp(0, nc_s1 - 1)
                                    w_comp_loc_max = wc_range_lut_t[g_lo_m, g_hi_m, c_hi_m]
                                    w_r0_c = (w_end_loc_max * w_comp_loc_max * float(tail_base_cap)).clamp(max=w_max_s1)
                                    w_r0_t[sub_idx] = torch.where(iso_clean, w_r0_c, w_max_s1)

                                w_r1_t[sub_idx] = torch.where(
                                    iso_clean & fin_rc, (m_loc_sub * r_c_loc * r_1bp_r1).clamp(max=w_max_s1), w_max_s1
                                )
                                w_r2_t[sub_idx] = torch.where(
                                    iso_clean & fin_rc, (m_loc_sub * r_c_loc * r_1bp_r2).clamp(max=w_max_s1), w_max_s1
                                )
                                w_r3_t[sub_idx] = torch.where(
                                    iso_clean, (m_loc_sub * r_1bp_r3).clamp(max=w_max_s1), w_max_s1
                                )

                            non_iso_clean = (
                                (~iso_s1_t)
                                & (snp_pos_t >= (k_valid_se - 1))
                                & (snp_pos_t < self.genome.total_length - (k_valid_se - 1))
                            )
                            non_iso_idx = torch.nonzero(non_iso_clean, as_tuple=False).squeeze(1)
                            if int(non_iso_idx.numel()) > 0:
                                w_len_ni = 2 * k_valid_se - 1
                                off_wlen_t = torch.arange(-(k_valid_se - 1), k_valid_se, device=device, dtype=torch.long)
                                z_f32 = torch.zeros(1, device=device, dtype=torch.float32)
                                for c_s in range(0, int(non_iso_idx.numel()), 100_000):
                                    sub = non_iso_idx[c_s : c_s + 100_000]
                                    s_pos_c = snp_pos_t[sub]
                                    mut_win = self._genome_gpu[s_pos_c.unsqueeze(1) + off_wlen_t.unsqueeze(0)].clone()
                                    apply_copy_snps_window_torch(
                                        mut_win,
                                        s_pos_c - (k_valid_se - 1),
                                        torch.ones(s_pos_c.numel(), device=device, dtype=torch.bool),
                                        snp_pos_t,
                                        snp_alt_t,
                                    )
                                    if k_end > 0 and w_end_base_t is not None:
                                        mut_win_rc = comp_lut[mut_win.long()]
                                        w_end_mut_max = torch.zeros(mut_win.shape[0], device=device, dtype=torch.float32)
                                        m_base_off = (k_valid_se - 1) - (k_end - 1)
                                        for off_e in range(k_valid_se):
                                            win_p = mut_win[:, off_e : off_e + k_end]
                                            ok_p = (win_p < 4).all(dim=1)
                                            ke_p = _encode_endk_torch(win_p.clamp(max=3), k_end)
                                            w_end_mut_max = torch.maximum(
                                                w_end_mut_max, torch.where(ok_p, w_end_base_t[ke_p], z_f32)
                                            )

                                            win_m = mut_win_rc[:, m_base_off + off_e : m_base_off + off_e + k_end].flip(dims=(1,))
                                            ok_m = (win_m < 4).all(dim=1)
                                            ke_m = _encode_endk_torch(win_m.clamp(max=3), k_end)
                                            w_end_mut_max = torch.maximum(
                                                w_end_mut_max, torch.where(ok_m, w_end_base_t[ke_m], z_f32)
                                            )
                                    else:
                                        w_end_mut_max = torch.ones(mut_win.shape[0], device=device, dtype=torch.float32)

                                    is_gc_m = (mut_win == 1) | (mut_win == 2)
                                    cs_gc_m = torch.zeros((mut_win.shape[0], w_len_ni + 1), device=device, dtype=torch.int16)
                                    torch.cumsum(is_gc_m, dim=1, dtype=torch.int16, out=cs_gc_m[:, 1:])
                                    gc_50_m = cs_gc_m[:, 50:] - cs_gc_m[:, : w_len_ni - 49]
                                    gc_50_min_m = gc_50_m.min(dim=1).values.to(torch.long)
                                    gc_50_max_m = gc_50_m.max(dim=1).values.to(torch.long)

                                    is_cpg_m = (mut_win[:, :-1] == 1) & (mut_win[:, 1:] == 2)
                                    cs_cpg_m = torch.zeros((mut_win.shape[0], w_len_ni), device=device, dtype=torch.int16)
                                    torch.cumsum(is_cpg_m, dim=1, dtype=torch.int16, out=cs_cpg_m[:, 1:])
                                    cpg_50_max_m = (cs_cpg_m[:, 49:] - cs_cpg_m[:, : w_len_ni - 49]).max(dim=1).values.to(torch.long)

                                    g_lo_ni = (gc_50_min_m - gc_min_s1).clamp(0, ng_s1 - 1)
                                    g_hi_ni = (gc_50_max_m - gc_min_s1).clamp(0, ng_s1 - 1)
                                    c_hi_ni = cpg_50_max_m.clamp(0, nc_s1 - 1)
                                    w_comp_mut_max = wc_range_lut_t[g_lo_ni, g_hi_ni, c_hi_ni]

                                    w_ni = (w_end_mut_max * w_comp_mut_max * float(tail_base_cap)).clamp(max=w_max_s1)
                                    w_r0_t[sub] = w_r1_t[sub] = w_r2_t[sub] = w_r3_t[sub] = w_ni

                            if len(self._snp_s1_cache) >= 8:
                                self._snp_s1_cache.pop(next(iter(self._snp_s1_cache)))
                            self._snp_s1_cache[s1_cache_key] = (
                                snp_pos_t, snp_alt_t, iso_s1_t, w_r0_t, w_r1_t, w_r2_t, w_r3_t
                            )

                        b_r0_t = rho_snp_max_t * w_r0_t
                        b_r1_t = rho_snp_max_t * w_r1_t
                        b_r2_t = rho_snp_max_t * w_r2_t
                        b_r3_t = rho_snp_max_t * w_r3_t
                        w_snp_f64 = (
                            float(n0_r) * b_r0_t.double()
                            + float(n1_r) * b_r1_t.double()
                            + float(n2_r) * b_r2_t.double()
                            + float(n3_r) * b_r3_t.double()
                        )
                        sum_w_snp = float(w_snp_f64.sum().item())
                        z1 = 2.0 * sum_w_snp
                        p_s1 = (z1 / (z0 + z1)) if sum_w_snp > 0.0 else 0.0
                        cdf_snp_t = torch.cumsum(w_snp_f64 / max(sum_w_snp, 1e-30), dim=0)
                        cdf_snp_t[-1] = 1.0
                        inv_w_s = 1.0 / w_snp_f64.clamp(min=1e-30)
                        p_c0_t = (float(n0_r) * b_r0_t.double() * inv_w_s).float()
                        p_c1_t = ((float(n0_r) * b_r0_t.double() + float(n1_r) * b_r1_t.double()) * inv_w_s).float()
                        p_c2_t = (
                            (float(n0_r) * b_r0_t.double() + float(n1_r) * b_r1_t.double() + float(n2_r) * b_r2_t.double())
                            * inv_w_s
                        ).float()
                        use_4reg_s1 = True
                        use_tight_s1 = True
                    elif math.isfinite(r_body_1bp) and k_end < k_valid_se:
                        m_local_snp_t = bmax_t[b_lo].clone()
                        for step_b in range(1, max_span + 1):
                            m_local_snp_t = torch.maximum(m_local_snp_t, bmax_t[torch.minimum(b_lo + step_b, b_hi)])
                        iso = torch.ones(m_snps, device=device, dtype=torch.bool)
                        if m_snps > 1:
                            gaps_s = snp_pos_t[1:] - snp_pos_t[:-1]
                            close_s = gaps_s < k_valid_se
                            iso[:-1] &= ~close_s
                            iso[1:] &= ~close_s
                        w_body_b = torch.where(
                            iso,
                            (m_local_snp_t * float(r_body_1bp)).clamp(max=w_max_s1),
                            torch.full_like(m_local_snp_t, w_max_s1),
                        )
                        b_end_snp_t = rho_snp_max_t * w_max_s1
                        b_body_snp_t = rho_snp_max_t * w_body_b
                        w_snp_f64 = float(k_end) * b_end_snp_t.double() + float(k_valid_se - k_end) * b_body_snp_t.double()
                        sum_w_snp = float(w_snp_f64.sum().item())
                        z1 = 2.0 * sum_w_snp
                        p_s1 = (z1 / (z0 + z1)) if sum_w_snp > 0.0 else 0.0
                        cdf_snp_t = torch.cumsum(w_snp_f64 / max(sum_w_snp, 1e-30), dim=0)
                        cdf_snp_t[-1] = 1.0
                        p_end_snp_t = ((float(k_end) * b_end_snp_t.double()) / w_snp_f64.clamp(min=1e-30)).float()
                        use_tight_s1 = True
                    else:
                        rho_snp_f64 = rho_snp_max_t.double()
                        sum_rho_snp = float(rho_snp_f64.sum().item())
                        z1 = 2.0 * float(k_valid_se) * w_max_s1 * sum_rho_snp
                        p_s1 = (z1 / (z0 + z1)) if sum_rho_snp > 0.0 else 0.0
                        cdf_snp_t = torch.cumsum(rho_snp_f64 / max(sum_rho_snp, 1e-30), dim=0)
                        cdf_snp_t[-1] = 1.0
                else:
                    rho_snp_max_t = torch.empty(0, device=device, dtype=torch.float32)
                    p_s1 = 0.0
                    cdf_snp_t = torch.empty(0, device=device, dtype=torch.float64)

                c_pos_t, c_st_t = [], []
                c_have = 0
                c_loops = 0
                c_prop_tot = 0
                bm_batch = min(4_000_000, max(524_288, n_u_copy * 16))
                while c_have < n_u_copy and c_loops < max_loops:
                    c_loops += 1
                    rem_need = n_u_copy - c_have
                    if c_have > 0 and c_prop_tot > 0:
                        obs_acc = max(float(c_have) / float(c_prop_tot), 1e-4)
                        loop_batch = min(bm_batch, max(65_536, int(math.ceil((rem_need / obs_acc) * 1.12))))
                    elif c_loops == 1:
                        loop_batch = min(bm_batch, max(262_144, int(math.ceil((rem_need / max(est_acc0, 0.01)) * 1.15))))
                    else:
                        loop_batch = bm_batch
                    c_prop_tot += loop_batch
                    n_s1 = int(rng_copy.binomial(loop_batch, p_s1)) if p_s1 > 0.0 else 0
                    n_s0 = loop_batch - n_s1
                    acc_p5_p, acc_st_p, acc_x50_p = [], [], []

                    def _finish_s1_stage23(p5_s, st_s, scale_s, u_s, x_kv_s, w_ec_s):
                        if p5_s.numel() == 0:
                            return
                        if wc_fused_t is not None:
                            gb_loc, cb_loc = _comp_bin_torch(x_kv_s, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            w_ec_s = w_ec_s * wc_fused_t[gb_loc, cb_loc]
                        if has_tail_f:
                            k2 = u_s < (scale_s * w_ec_s * m_tail_max)
                            if k2.any():
                                p5_s, st_s, scale_s, u_s, x_kv_s, w_ec_s = (
                                    p5_s[k2], st_s[k2], scale_s[k2], u_s[k2], x_kv_s[k2], w_ec_s[k2]
                                )
                                tail_v = _eval_tail_fused_t(x_kv_s, p5_s)
                                m1 = u_s < (scale_s * w_ec_s * tail_v)
                                if m1.any():
                                    acc_p5_p.append(p5_s[m1])
                                    acc_st_p.append(st_s[m1])
                                    acc_x50_p.append(x_kv_s[m1, :50])
                        else:
                            m1 = u_s < (scale_s * w_ec_s * math.exp(-d_log_shift))
                            if m1.any():
                                acc_p5_p.append(p5_s[m1])
                                acc_st_p.append(st_s[m1])
                                acc_x50_p.append(x_kv_s[m1, :50])

                    # Stratum 0: reads with 0 SNPs in [0..k_valid-1] under cached reference M_b
                    if n_s0 > 0:
                        u_b = torch.rand(n_s0, device=device, generator=gen, dtype=torch.float64)
                        b_idx = torch.searchsorted(cdf_b_t, u_b, right=True).clamp(max=n_blocks - 1)
                        off_b = torch.floor(
                            torch.rand(n_s0, device=device, generator=gen) * widths_t[b_idx]
                        ).to(torch.long)
                        p5_c = b_idx * B_blk + off_b
                        st_c = torch.randint(0, 2, (n_s0,), device=device, generator=gen, dtype=torch.bool)
                        iv = torch.searchsorted(d_ends_t, p5_c, right=True)
                        in_iv = (iv < n_iv) & (p5_c >= d_starts_t[iv.clamp(max=n_iv - 1)])
                        if in_iv.any():
                            b_idx, p5_c, st_c, iv = b_idx[in_iv], p5_c[in_iv], st_c[in_iv], iv[in_iv]
                            if m_snps > 0:
                                lo0 = torch.where(st_c, p5_c, p5_c - (k_valid_se - 1))
                                hi0 = torch.where(st_c, p5_c + (k_valid_se - 1), p5_c)
                                i0 = torch.searchsorted(snp_pos_t, lo0, right=False)
                                no_snp = (i0 >= m_snps) | (snp_pos_t[i0.clamp(max=m_snps - 1)] > hi0)
                                b_idx, p5_c, st_c, iv = b_idx[no_snp], p5_c[no_snp], st_c[no_snp], iv[no_snp]
                            if p5_c.numel() > 0:
                                scale_b = (dens_iv_t[iv] / d_bmax_t[b_idx].clamp(min=1e-30)) / bmax_t[b_idx].clamp(min=1e-30)
                                u_acc = torch.rand(p5_c.numel(), device=device, generator=gen)
                                w_end_v = None
                                if we_fused_t is not None and pos_idx_kef_t is not None:
                                    # Stage 1 exact early-exit on 7-bp end window before gathering full 75-bp read!
                                    x_ke = _extract_se_win_t(p5_c, st_c, pos_idx_kef_t)
                                    ok_e = (x_ke < 4).all(dim=1)
                                    if ok_e.any():
                                        p5_c, st_c, scale_b, u_acc, x_ke = (
                                            p5_c[ok_e], st_c[ok_e], scale_b[ok_e], u_acc[ok_e], x_ke[ok_e]
                                        )
                                        w_end_v = we_fused_t[_encode_endk_torch(x_ke, k_end_f)]
                                        k1 = u_acc < (scale_b * w_end_v * (wc_fused_max * m_tail_max))
                                        p5_c, st_c, scale_b, u_acc, w_end_v = (
                                            p5_c[k1], st_c[k1], scale_b[k1], u_acc[k1], w_end_v[k1]
                                        )
                                    else:
                                        p5_c = p5_c[:0]
                                if p5_c.numel() > 0:
                                    x_kv = _extract_se_win_t(p5_c, st_c, pos_idx_kv_t)
                                    ok_acgt = (x_kv < 4).all(dim=1)
                                    if ok_acgt.any():
                                        p5_c, st_c, scale_b, u_acc, x_kv = (
                                            p5_c[ok_acgt], st_c[ok_acgt], scale_b[ok_acgt], u_acc[ok_acgt], x_kv[ok_acgt]
                                        )
                                        w_ec = w_end_v[ok_acgt] if w_end_v is not None else torch.ones(p5_c.numel(), device=device, dtype=torch.float32)
                                        _finish_s1_stage23(p5_c, st_c, scale_b, u_acc, x_kv, w_ec)

                    # Stratum 1: reads with >= 1 germline SNP in [0..k_valid-1] under exact 4-region per-SNP bound
                    if n_s1 > 0 and m_snps > 0:
                        u_s = torch.rand(n_s1, device=device, generator=gen, dtype=torch.float64)
                        si = torch.searchsorted(cdf_snp_t, u_s, right=True).clamp(max=m_snps - 1)
                        if use_4reg_s1:
                            assert p_c0_t is not None and p_c1_t is not None and p_c2_t is not None
                            u_reg = torch.rand(n_s1, device=device, generator=gen)
                            c0 = p_c0_t[si] if n0_r > 0 else torch.zeros(n_s1, device=device, dtype=torch.float32)
                            c1 = p_c1_t[si] if n1_r > 0 else c0
                            c2 = p_c2_t[si] if n2_r > 0 else c1
                            if n3_r == 0:
                                if n2_r > 0:
                                    c2 = torch.full_like(c2, 2.0)
                                elif n1_r > 0:
                                    c1 = torch.full_like(c1, 2.0)
                                else:
                                    c0 = torch.full_like(c0, 2.0)
                            m_r0 = (u_reg < c0) if n0_r > 0 else torch.zeros(n_s1, device=device, dtype=torch.bool)
                            m_r1 = ((~m_r0) & (u_reg < c1)) if n1_r > 0 else torch.zeros(n_s1, device=device, dtype=torch.bool)
                            m_r2 = ((~m_r0) & (~m_r1) & (u_reg < c2)) if n2_r > 0 else torch.zeros(n_s1, device=device, dtype=torch.bool)
                            m_r3 = (~m_r0) & (~m_r1) & (~m_r2)
                            delta = torch.empty(n_s1, device=device, dtype=torch.long)
                            if n0_r > 0:
                                delta = torch.where(m_r0, torch.randint(0, k_r0, (n_s1,), device=device, generator=gen, dtype=torch.long), delta)
                            if n1_r > 0:
                                delta = torch.where(m_r1, torch.randint(k_r0, k_r1, (n_s1,), device=device, generator=gen, dtype=torch.long), delta)
                            if n2_r > 0:
                                delta = torch.where(m_r2, torch.randint(k_r1, k_r2, (n_s1,), device=device, generator=gen, dtype=torch.long), delta)
                            if n3_r > 0:
                                delta = torch.where(m_r3, torch.randint(k_r2, k_valid_se, (n_s1,), device=device, generator=gen, dtype=torch.long), delta)
                        elif use_tight_s1 and p_end_snp_t is not None and k_end > 0:
                            is_end_d = torch.rand(n_s1, device=device, generator=gen) < p_end_snp_t[si]
                            d_end = torch.randint(0, k_end, (n_s1,), device=device, generator=gen, dtype=torch.long)
                            d_body = torch.randint(k_end, k_valid_se, (n_s1,), device=device, generator=gen, dtype=torch.long)
                            delta = torch.where(is_end_d, d_end, d_body)
                        else:
                            delta = torch.randint(0, k_valid_se, (n_s1,), device=device, generator=gen, dtype=torch.long)
                        st_c = torch.randint(0, 2, (n_s1,), device=device, generator=gen, dtype=torch.bool)
                        p5_c = torch.where(st_c, snp_pos_t[si] - delta, snp_pos_t[si] + delta)
                        valid_p = (p5_c >= 0) & (p5_c < self.genome.total_length)
                        if valid_p.any():
                            p5_c, st_c = p5_c[valid_p], st_c[valid_p]
                            if use_4reg_s1:
                                si_v, d_v = si[valid_p], delta[valid_p]
                            iv = torch.searchsorted(d_ends_t, p5_c, right=True)
                            in_iv = (iv < n_iv) & (p5_c >= d_starts_t[iv.clamp(max=n_iv - 1)])
                            if in_iv.any():
                                p5_c, st_c, iv = p5_c[in_iv], st_c[in_iv], iv[in_iv]
                                if use_4reg_s1:
                                    assert iso_s1_t is not None and b_r1_t is not None and b_r2_t is not None and b_r3_t is not None
                                    si_v, d_v = si_v[in_iv], d_v[in_iv]
                                    fast_mask = iso_s1_t[si_v] & (d_v >= max(k_end, k_end_f))
                                    if fast_mask.any():
                                        p5_f = p5_c[fast_mask]
                                        st_f = st_c[fast_mask]
                                        iv_f = iv[fast_mask]
                                        si_f = si_v[fast_mask]
                                        d_f = d_v[fast_mask]
                                        denom_f = torch.where(
                                            d_f < k_r1, b_r1_t[si_f], torch.where(d_f < k_r2, b_r2_t[si_f], b_r3_t[si_f])
                                        )
                                        ok_df = denom_f > 0.0
                                        if ok_df.any():
                                            p5_f, st_f, iv_f, si_f, d_f, denom_f = (
                                                p5_f[ok_df], st_f[ok_df], iv_f[ok_df], si_f[ok_df], d_f[ok_df], denom_f[ok_df]
                                            )
                                            scale_f = dens_iv_t[iv_f] / denom_f
                                            u_f = torch.rand(p5_f.numel(), device=device, generator=gen)
                                            w_end_vf = None
                                            if we_fused_t is not None and pos_idx_kef_t is not None:
                                                # Stage-1 exact 7-bp early-exit BEFORE 75-bp gather (0 SNPs in 0..k_end_f-1!)
                                                x_ke_f = _extract_se_win_t(p5_f, st_f, pos_idx_kef_t)
                                                ok_ef = (x_ke_f < 4).all(dim=1)
                                                if ok_ef.any():
                                                    p5_f, st_f, si_f, d_f, scale_f, u_f, x_ke_f = (
                                                        p5_f[ok_ef], st_f[ok_ef], si_f[ok_ef], d_f[ok_ef], scale_f[ok_ef], u_f[ok_ef], x_ke_f[ok_ef]
                                                    )
                                                    w_end_vf = we_fused_t[_encode_endk_torch(x_ke_f, k_end_f)]
                                                    k1_f = u_f < (scale_f * w_end_vf * (wc_fused_max * m_tail_max))
                                                    p5_f, st_f, si_f, d_f, scale_f, u_f, w_end_vf = (
                                                        p5_f[k1_f], st_f[k1_f], si_f[k1_f], d_f[k1_f], scale_f[k1_f], u_f[k1_f], w_end_vf[k1_f]
                                                    )
                                                else:
                                                    p5_f = p5_f[:0]
                                            if p5_f.numel() > 0:
                                                x_kv_f = _extract_se_win_t(p5_f, st_f, pos_idx_kv_t)
                                                ar_f = torch.arange(p5_f.numel(), device=device, dtype=torch.long)
                                                not_n_snp = x_kv_f[ar_f, d_f] < 4
                                                if not_n_snp.any():
                                                    ar_n = ar_f[not_n_snp]
                                                    d_n = d_f[not_n_snp]
                                                    alt_n = snp_alt_t[si_f[not_n_snp]]
                                                    x_kv_f[ar_n, d_n] = torch.where(st_f[not_n_snp], alt_n, comp_lut[alt_n.long()])
                                                ok_acgt_f = (x_kv_f < 4).all(dim=1)
                                                if ok_acgt_f.any():
                                                    p5_f, st_f, scale_f, u_f, x_kv_f = (
                                                        p5_f[ok_acgt_f], st_f[ok_acgt_f], scale_f[ok_acgt_f], u_f[ok_acgt_f], x_kv_f[ok_acgt_f]
                                                    )
                                                    w_ec_f = w_end_vf[ok_acgt_f] if w_end_vf is not None else torch.ones(p5_f.numel(), device=device, dtype=torch.float32)
                                                    _finish_s1_stage23(p5_f, st_f, scale_f, u_f, x_kv_f, w_ec_f)

                                    gen_mask = ~fast_mask
                                    p5_g, st_g, iv_g = p5_c[gen_mask], st_c[gen_mask], iv[gen_mask]
                                else:
                                    p5_g, st_g, iv_g = p5_c, st_c, iv

                                if p5_g.numel() > 0:
                                    x_kv = _extract_se_win_t(p5_g, st_g, pos_idx_kv_t)
                                    denom_rho = _apply_snps_and_denom_torch(
                                        x_kv, p5_g, st_g, snp_pos_t, snp_alt_t, rho_snp_max_t,
                                        b_end_t=b_end_snp_t, b_body_t=b_body_snp_t, k_end_split=k_end,
                                        b_r0_t=b_r0_t, b_r1_t=b_r1_t, b_r2_t=b_r2_t, b_r3_t=b_r3_t,
                                        k_r0=k_r0, k_r1=k_r1, k_r2=k_r2,
                                    )
                                    ok_acgt = (x_kv < 4).all(dim=1) & (denom_rho > 0.0)
                                    if ok_acgt.any():
                                        p5_g, st_g, iv_g, x_kv, denom_rho = (
                                            p5_g[ok_acgt], st_g[ok_acgt], iv_g[ok_acgt], x_kv[ok_acgt], denom_rho[ok_acgt]
                                        )
                                        scale_s1 = (dens_iv_t[iv_g] / denom_rho) if use_tight_s1 else ((dens_iv_t[iv_g] / denom_rho) / w_max_s1)
                                        u_acc = torch.rand(p5_g.numel(), device=device, generator=gen)
                                        if we_fused_t is not None and k_end_f > 0:
                                            w_ec = we_fused_t[_encode_endk_torch(x_kv[:, :k_end_f], k_end_f)]
                                            k1 = u_acc < (scale_s1 * w_ec * (wc_fused_max * m_tail_max))
                                            p5_g, st_g, scale_s1, u_acc, x_kv, w_ec = (
                                                p5_g[k1], st_g[k1], scale_s1[k1], u_acc[k1], x_kv[k1], w_ec[k1]
                                            )
                                        else:
                                            w_ec = torch.ones(p5_g.numel(), device=device, dtype=torch.float32)
                                        _finish_s1_stage23(p5_g, st_g, scale_s1, u_acc, x_kv, w_ec)

                    if not acc_p5_p:
                        continue
                    s1_p5 = torch.cat(acc_p5_p) if len(acc_p5_p) > 1 else acc_p5_p[0]
                    s1_st = torch.cat(acc_st_p) if len(acc_st_p) > 1 else acc_st_p[0]
                    x50 = torch.cat(acc_x50_p, dim=0) if len(acc_x50_p) > 1 else acc_x50_p[0]
                    if has_stage2:
                        e2 = score_s2(x50)
                        m2 = torch.rand(s1_p5.numel(), device=device, generator=gen) < torch.exp(e2 - eff_cap)
                        if not m2.any():
                            continue
                        s1_p5, s1_st = s1_p5[m2], s1_st[m2]
                    if c_have + int(s1_p5.numel()) > n_u_copy:
                        need_rem = n_u_copy - c_have
                        if len(acc_p5_p) > 1:
                            # Randomly subsample across [S0, S1_fast, S1_gen] so final-batch slicing never truncates Stratum 1!
                            perm_rem = torch.randperm(int(s1_p5.numel()), device=device, generator=gen)[:need_rem]
                            s1_p5 = s1_p5[perm_rem]
                            s1_st = s1_st[perm_rem]
                        else:
                            s1_p5 = s1_p5[:need_rem]
                            s1_st = s1_st[:need_rem]
                    c_pos_t.append(s1_p5)
                    c_st_t.append(s1_st)
                    c_have += int(s1_p5.numel())

                if c_have < n_u_copy:
                    raise RuntimeError(
                        f"Rejection sampling exhausted loop budget ({c_loops}/{max_loops} loops): "
                        f"accepted {c_have:,}/{n_u_copy:,} unique fragments for contributor {contributor.name!r}. "
                        "Refusing to fall back to unfiltered proposals."
                    )
                n_proposed_tot += c_prop_tot
                n_loops_tot += c_loops
                acc_pos.append(torch.cat(c_pos_t)[:n_u_copy])
                acc_st.append(torch.cat(c_st_t)[:n_u_copy])
                acc_copy.append(torch.full((n_u_copy,), copy_id, device=device, dtype=torch.long))
            self._last_plan_stats = {
                "contributor": contributor.name,
                "n_unique": int(n_unique),
                "n_proposed": int(n_proposed_tot),
                "actual_eff_acc": float(n_unique) / float(max(n_proposed_tot, 1)),
                "est_acc0": float(est_acc0),
                "n_loops": int(n_loops_tot),
            }
            have = n_unique
            loops = 0

        if not use_block_max:
            for copy_id, ((snp_pos_t, snp_alt_t), n_u_copy) in enumerate(zip(copies_eff, copy_targets)):
                if n_u_copy <= 0:
                    continue
                m_snps = int(snp_pos_t.numel())
                c_pos_t, c_fl_t, c_st_t = [], [], []
                c_have = 0
                c_loops = 0
                c_batch = min(2_500_000, max(131_072, n_u_copy * (8 if use_sym else 4)))
                while c_have < n_u_copy and c_loops < max_loops:
                    c_loops += 1
                    pos = dosage.propose_torch(c_batch, device, gen)
                    st_c = torch.randint(0, 2, (c_batch,), device=device, generator=gen, dtype=torch.bool)
                    if read_centric_se:
                        ke_s1 = None
                        if acc_spec is not None:
                            if p1_lut_t is not None and pos_idx_ke_t is not None:
                                bk = _extract_se_win_t(pos, st_c, pos_idx_ke_t)
                                if m_snps > 0:
                                    apply_copy_snps_window_torch(bk, pos, st_c, snp_pos_t, snp_alt_t)
                                no_n = (bk < 4).all(dim=1)
                                pos, st_c, bk = pos[no_n], st_c[no_n], bk[no_n]
                                if pos.numel() == 0:
                                    continue
                                ke = _encode_endk_torch(bk, k_end)
                                m1 = torch.rand(pos.numel(), device=device, generator=gen) < p1_lut_t[ke]
                                s1_p5, s1_st, ke_s1 = pos[m1], st_c[m1], ke[m1]
                            else:
                                s1_p5, s1_st = pos, st_c
                        else:
                            b4_u8 = _extract_se_win_t(pos, st_c, pos_idx4_t)
                            if m_snps > 0:
                                apply_copy_snps_window_torch(b4_u8, pos, st_c, snp_pos_t, snp_alt_t)
                            b4 = b4_u8.to(torch.int64)
                            no_n = (b4 < 4).all(dim=1)
                            pos, st_c, b4 = pos[no_n], st_c[no_n], b4[no_n]
                            if pos.numel() == 0:
                                continue
                            k4 = (b4[:, 0] << 6) | (b4[:, 1] << 4) | (b4[:, 2] << 2) | b4[:, 3]
                            m1 = torch.rand(pos.numel(), device=device, generator=gen) < w1_lut[k4]
                            s1_p5, s1_st = pos[m1], st_c[m1]
                        if s1_p5.numel() == 0:
                            continue
                        x_kv = _extract_se_win_t(s1_p5, s1_st, pos_idx_kv_t)
                        if m_snps > 0:
                            apply_copy_snps_window_torch(x_kv, s1_p5, s1_st, snp_pos_t, snp_alt_t)
                        ok_acgt = (x_kv < 4).all(dim=1)
                        s1_p5, s1_st, x_kv = s1_p5[ok_acgt], s1_st[ok_acgt], x_kv[ok_acgt]
                        if ke_s1 is not None:
                            ke_s1 = ke_s1[ok_acgt]
                        if s1_p5.numel() == 0:
                            continue
                        if acc_spec is not None and (w_comp_t is not None or acc_spec.has_flank or acc_spec.has_cgi):
                            if comp_scale_t is not None and ke_s1 is not None:
                                w_tail = torch.ones(s1_p5.numel(), device=device, dtype=torch.float32)
                                if w_comp_t is not None:
                                    gb, cb = _comp_bin_torch(x_kv, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                                    w_tail = w_tail * w_comp_t[gb, cb]
                                if acc_spec.has_flank:
                                    from .end_model import eval_flank_logw_torch
                                    w_tail = w_tail * torch.exp(
                                        eval_flank_logw_torch(
                                            x_kv, flank_log_t, flank_dn_t, k_end=k_end,
                                            interior_kmer4_t=ik4_t, hp_log_t=hp_t,
                                        )
                                    )
                                p_comp = w_tail * comp_scale_t[ke_s1]
                            elif acc_spec.has_flank:
                                from .end_model import eval_flank_logw_torch
                                w_tot = torch.exp(
                                    eval_flank_logw_torch(
                                        x_kv, flank_log_t, flank_dn_t, k_end=k_end,
                                        interior_kmer4_t=ik4_t, hp_log_t=hp_t,
                                    )
                                )
                                if w_comp_t is not None:
                                    gb, cb = _comp_bin_torch(x_kv, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                                    w_tot = w_tot * w_comp_t[gb, cb]
                                p_comp = w_tot / float(acc_spec.w_max_true)
                            elif w_comp_norm_t is not None:
                                gb, cb = _comp_bin_torch(x_kv, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                                p_comp = w_comp_norm_t[gb, cb]
                            else:
                                p_comp = torch.ones(s1_p5.numel(), device=device, dtype=torch.float32)
                            if acc_spec.has_cgi:
                                from .end_model import eval_cgi_mult_torch
                                p_comp = p_comp * eval_cgi_mult_torch(s1_p5, cgi_s_t, cgi_e_t, acc_spec.cgi_depletion_weight)
                            mc = torch.rand(s1_p5.numel(), device=device, generator=gen) < p_comp
                            if not mc.any():
                                continue
                            s1_p5, s1_st, x_kv = s1_p5[mc], s1_st[mc], x_kv[mc]
                        if has_stage2:
                            e2 = score_s2(x_kv[:, :50])
                            p2 = torch.exp(e2 - eff_cap)
                            m2 = torch.rand(s1_p5.numel(), device=device, generator=gen) < p2
                            if not m2.any():
                                continue
                            s1_p5, s1_st = s1_p5[m2], s1_st[m2]
                        c_pos_t.append(s1_p5)
                        c_st_t.append(s1_st)
                        c_have += int(s1_p5.numel())
                    elif use_sym:
                        fl_c = lv_t[torch.searchsorted(lcdf_t, torch.rand(c_batch, device=device, generator=gen)).clamp(max=len(lv_np) - 1)]
                        p_end = (pos + fl_c - 1).clamp(max(5, k_end), g_lim)
                        kl_s1 = None
                        kr_s1 = None
                        if acc_spec is not None:
                            if p1_lut_t is not None and pos_idx_ke_t is not None:
                                bl = self._genome_gpu[(pos.unsqueeze(1) + pos_idx_ke_t.unsqueeze(0)).clamp(0, g_lim)]
                                br = comp_lut[self._genome_gpu[(p_end.unsqueeze(1) - pos_idx_ke_t.unsqueeze(0)).clamp(0, g_lim)].long()]
                                if m_snps > 0:
                                    apply_copy_snps_window_torch(bl, pos, torch.ones(pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                                    apply_copy_snps_window_torch(br, p_end, torch.zeros(pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                                no_n = (bl < 4).all(dim=1) & (br < 4).all(dim=1)
                                pos, fl_c, st_c, bl, br = pos[no_n], fl_c[no_n], st_c[no_n], bl[no_n], br[no_n]
                                if pos.numel() == 0:
                                    continue
                                kl = _encode_endk_torch(bl, k_end)
                                kr = _encode_endk_torch(br, k_end)
                                m1 = torch.rand(pos.numel(), device=device, generator=gen) < (p1_lut_t[kl] * p1_lut_t[kr])
                                s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                                kl_s1, kr_s1 = kl[m1], kr[m1]
                            else:
                                s1_pos, s1_fl, s1_st = pos, fl_c, st_c
                        else:
                            bl4 = self._genome_gpu[(pos.unsqueeze(1) + pos_idx4_t.unsqueeze(0)).clamp(0, g_lim)]
                            br4 = comp_lut[self._genome_gpu[(p_end.unsqueeze(1) - pos_idx4_t.unsqueeze(0)).clamp(0, g_lim)].long()]
                            if m_snps > 0:
                                apply_copy_snps_window_torch(bl4, pos, torch.ones(pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                                apply_copy_snps_window_torch(br4, p_end, torch.zeros(pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                            no_n = (bl4 < 4).all(dim=1) & (br4 < 4).all(dim=1)
                            pos, fl_c, st_c, bl4, br4 = pos[no_n], fl_c[no_n], st_c[no_n], bl4[no_n].to(torch.int64), br4[no_n].to(torch.int64)
                            if pos.numel() == 0:
                                continue
                            k4_l = (bl4[:, 0] << 6) | (bl4[:, 1] << 4) | (bl4[:, 2] << 2) | bl4[:, 3]
                            k4_r = (br4[:, 0] << 6) | (br4[:, 1] << 4) | (br4[:, 2] << 2) | br4[:, 3]
                            p1 = torch.exp((t_end4[k4_l] + t_end4[k4_r]) - s1_cap_sym)
                            m1 = torch.rand(pos.numel(), device=device, generator=gen) < p1
                            s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                        if s1_pos.numel() == 0:
                            continue
                        xl, xr = _extract_both_50_t(s1_pos, s1_fl)
                        if m_snps > 0:
                            p_end_s1 = (s1_pos + s1_fl - 1).clamp(0, g_lim)
                            apply_copy_snps_window_torch(xl, s1_pos, torch.ones(s1_pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                            apply_copy_snps_window_torch(xr, p_end_s1, torch.zeros(s1_pos.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t)
                        ok_acgt = (xl < 4).all(dim=1) & (xr < 4).all(dim=1)
                        s1_pos, s1_fl, s1_st, xl, xr = s1_pos[ok_acgt], s1_fl[ok_acgt], s1_st[ok_acgt], xl[ok_acgt], xr[ok_acgt]
                        if kl_s1 is not None and kr_s1 is not None:
                            kl_s1, kr_s1 = kl_s1[ok_acgt], kr_s1[ok_acgt]
                        if s1_pos.numel() == 0:
                            continue
                        if acc_spec is not None and w_comp_t is not None:
                            gbl, cbl = _comp_bin_torch(xl, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            gbr, cbr = _comp_bin_torch(xr, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            if comp_scale_t is not None and kl_s1 is not None and kr_s1 is not None:
                                p_comp = (w_comp_t[gbl, cbl] * comp_scale_t[kl_s1]) * (w_comp_t[gbr, cbr] * comp_scale_t[kr_s1])
                            else:
                                assert w_comp_norm_t is not None
                                p_comp = w_comp_norm_t[gbl, cbl] * w_comp_norm_t[gbr, cbr]
                            mc = torch.rand(s1_pos.numel(), device=device, generator=gen) < p_comp
                            if not mc.any():
                                continue
                            s1_pos, s1_fl, s1_st, xl, xr = s1_pos[mc], s1_fl[mc], s1_st[mc], xl[mc], xr[mc]
                        if has_stage2:
                            e2 = score_s2_sym(xl, xr)
                            p2 = torch.exp(e2 - eff_cap)
                            m2 = torch.rand(s1_pos.numel(), device=device, generator=gen) < p2
                            if not m2.any():
                                continue
                            s1_pos, s1_fl, s1_st = s1_pos[m2], s1_fl[m2], s1_st[m2]
                        c_pos_t.append(s1_pos)
                        c_fl_t.append(s1_fl)
                        c_st_t.append(s1_st)
                        c_have += int(s1_pos.numel())
                    else:
                        fl_c = lv_t[torch.searchsorted(lcdf_t, torch.rand(c_batch, device=device, generator=gen)).clamp(max=len(lv_np) - 1)]
                        p5_c = torch.where(st_c, pos, (pos + fl_c - 1).clamp(max(5, k_end), g_lim))
                        ke_s1 = None
                        if acc_spec is not None:
                            if p1_lut_t is not None and pos_idx_ke_t is not None:
                                bk = _extract_se_win_t(p5_c, st_c, pos_idx_ke_t)
                                if m_snps > 0:
                                    apply_copy_snps_window_torch(bk, p5_c, st_c, snp_pos_t, snp_alt_t)
                                no_n = (bk < 4).all(dim=1)
                                pos, fl_c, st_c, bk = pos[no_n], fl_c[no_n], st_c[no_n], bk[no_n]
                                if pos.numel() == 0:
                                    continue
                                ke = _encode_endk_torch(bk, k_end)
                                m1 = torch.rand(pos.numel(), device=device, generator=gen) < p1_lut_t[ke]
                                s1_pos, s1_fl, s1_st, ke_s1 = pos[m1], fl_c[m1], st_c[m1], ke[m1]
                            else:
                                s1_pos, s1_fl, s1_st = pos, fl_c, st_c
                        else:
                            b4_u8 = _extract_se_win_t(p5_c, st_c, pos_idx4_t)
                            if m_snps > 0:
                                apply_copy_snps_window_torch(b4_u8, p5_c, st_c, snp_pos_t, snp_alt_t)
                            b4 = b4_u8.to(torch.int64)
                            no_n = (b4 < 4).all(dim=1)
                            pos, fl_c, st_c, b4 = pos[no_n], fl_c[no_n], st_c[no_n], b4[no_n]
                            if pos.numel() == 0:
                                continue
                            k4 = (b4[:, 0] << 6) | (b4[:, 1] << 4) | (b4[:, 2] << 2) | b4[:, 3]
                            m1 = torch.rand(pos.numel(), device=device, generator=gen) < w1_lut[k4]
                            s1_pos, s1_fl, s1_st = pos[m1], fl_c[m1], st_c[m1]
                        if s1_pos.numel() == 0:
                            continue
                        x50 = _extract_r1_50_t(s1_pos, s1_fl, s1_st)
                        if m_snps > 0:
                            sp_s1 = torch.where(s1_st, s1_pos, (s1_pos + s1_fl - 1).clamp(0, g_lim))
                            apply_copy_snps_window_torch(x50, sp_s1, s1_st, snp_pos_t, snp_alt_t)
                        ok_acgt = (x50 < 4).all(dim=1)
                        s1_pos, s1_fl, s1_st, x50 = s1_pos[ok_acgt], s1_fl[ok_acgt], s1_st[ok_acgt], x50[ok_acgt]
                        if ke_s1 is not None:
                            ke_s1 = ke_s1[ok_acgt]
                        if s1_pos.numel() == 0:
                            continue
                        if acc_spec is not None and w_comp_t is not None:
                            gb, cb = _comp_bin_torch(x50, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                            if comp_scale_t is not None and ke_s1 is not None:
                                p_comp = w_comp_t[gb, cb] * comp_scale_t[ke_s1]
                            else:
                                assert w_comp_norm_t is not None
                                p_comp = w_comp_norm_t[gb, cb]
                            mc = torch.rand(s1_pos.numel(), device=device, generator=gen) < p_comp
                            if not mc.any():
                                continue
                            s1_pos, s1_fl, s1_st, x50 = s1_pos[mc], s1_fl[mc], s1_st[mc], x50[mc]
                        if has_stage2:
                            e2 = score_s2(x50)
                            p2 = torch.exp(e2 - eff_cap)
                            m2 = torch.rand(s1_pos.numel(), device=device, generator=gen) < p2
                            if not m2.any():
                                continue
                            s1_pos, s1_fl, s1_st = s1_pos[m2], s1_fl[m2], s1_st[m2]
                        c_pos_t.append(s1_pos)
                        c_fl_t.append(s1_fl)
                        c_st_t.append(s1_st)
                        c_have += int(s1_pos.numel())

                if c_have < n_u_copy:
                    raise RuntimeError(
                        f"Rejection sampling exhausted loop budget ({c_loops}/{max_loops} loops): "
                        f"accepted {c_have:,}/{n_u_copy:,} unique fragments for contributor {contributor.name!r}. "
                        "Refusing to fall back to unfiltered proposals."
                    )
                acc_pos.append(torch.cat(c_pos_t)[:n_u_copy])
                acc_st.append(torch.cat(c_st_t)[:n_u_copy])
                if not read_centric_se:
                    acc_fl.append(torch.cat(c_fl_t)[:n_u_copy])
                acc_copy.append(torch.full((n_u_copy,), copy_id, device=device, dtype=torch.long))
            have = n_unique
            loops = 0

        if have < n_unique:
            raise RuntimeError(
                f"Rejection sampling exhausted loop budget ({loops}/{max_loops} loops): "
                f"accepted {have:,}/{n_unique:,} unique fragments for contributor {contributor.name!r}. "
                "Refusing to fall back to unfiltered proposals."
            )

        if n_unique == 0:
            gpos_u = torch.empty(0, device=device, dtype=torch.long)
            fl_u = torch.empty(0, device=device, dtype=torch.long)
            st_u = torch.empty(0, device=device, dtype=torch.bool)
            sbits_u = torch.empty(0, device=device, dtype=torch.long)
        elif read_centric_se:
            p5_u = torch.cat(acc_pos)[:n_unique]
            st_u = torch.cat(acc_st)[:n_unique]
            cp_u = torch.cat(acc_copy)[:n_unique]
            fl_u = lv_t[torch.searchsorted(lcdf_t, torch.rand(n_unique, device=device, generator=gen)).clamp(max=len(lv_np) - 1)]
            ends_t = torch.from_numpy(self.genome.ends).to(device=device)
            offs_t = torch.from_numpy(self.genome.offsets).to(device=device)
            lens_t = torch.from_numpy(self.genome.lengths).to(device=device)
            cidx_u = torch.searchsorted(ends_t, p5_u, right=True).clamp(max=self.genome.n_contigs - 1)
            loc_u = p5_u - offs_t[cidx_u]
            fl_u = torch.where(st_u, torch.minimum(fl_u, (lens_t[cidx_u] - loc_u).clamp(min=1)), torch.minimum(fl_u, (loc_u + 1).clamp(min=1)))
            gpos_u = torch.where(st_u, p5_u, p5_u - fl_u + 1)
            sbits_u = (torch.randint(0, 1 << 28, (n_unique,), device=device, generator=gen, dtype=torch.long) << 2) | (cp_u & 3)
            if has_pre_snps and n_unique > 1:
                perm_u = torch.randperm(n_unique, device=device, generator=gen)
                gpos_u, fl_u, st_u, sbits_u = gpos_u[perm_u], fl_u[perm_u], st_u[perm_u], sbits_u[perm_u]
        else:
            gpos_u = torch.cat(acc_pos)[:n_unique]
            fl_u = torch.cat(acc_fl)[:n_unique]
            st_u = torch.cat(acc_st)[:n_unique]
            cp_u = torch.cat(acc_copy)[:n_unique]
            sbits_u = (torch.randint(0, 1 << 28, (n_unique,), device=device, generator=gen, dtype=torch.long) << 2) | (cp_u & 3)
            if has_pre_snps and n_unique > 1:
                perm_u = torch.randperm(n_unique, device=device, generator=gen)
                gpos_u, fl_u, st_u, sbits_u = gpos_u[perm_u], fl_u[perm_u], st_u[perm_u], sbits_u[perm_u]

        p_parts, f_parts, s_parts, sb_parts = [gpos_u], [fl_u], [st_u], [sbits_u]
        n_dup = n_main - n_unique
        if n_dup > 0 and n_unique > 0:
            alpha_pcr = float(getattr(self.profile, "pcr_cluster_zipf_alpha", 0.0))
            if alpha_pcr > 0.0:
                ks_int, cdf_k, expected_k = self._pcr_zipf_cdf(
                    alpha_pcr, int(getattr(self.profile, "pcr_cluster_max_size", 64))
                )
                ks_t = torch.from_numpy(ks_int).to(device=device)
                cdf_t = torch.from_numpy(cdf_k.astype(np.float32)).to(device=device)
                cdf_t[-1] = 1.0
                dup_parts = []
                have_d = 0
                while have_d < n_dup:
                    need = n_dup - have_d
                    n_fams = int(math.ceil(need / max(expected_k, 1.0) * 1.25)) + 64
                    src_fams = torch.randint(0, n_unique, (n_fams,), device=device, generator=gen)
                    u_k = torch.rand(n_fams, device=device, generator=gen)
                    k_idx = torch.searchsorted(cdf_t, u_k, right=True).clamp(max=ks_t.numel() - 1)
                    k_fams = ks_t[k_idx]
                    chunk_d = torch.repeat_interleave(src_fams, k_fams)
                    dup_parts.append(chunk_d)
                    have_d += int(chunk_d.numel())
                dup_src = torch.cat(dup_parts)[:n_dup]
            else:
                dup_src = torch.randint(0, n_unique, (n_dup,), device=device, generator=gen)
            p_parts.append(gpos_u[dup_src])
            f_parts.append(fl_u[dup_src])
            s_parts.append(st_u[dup_src])
            sb_parts.append(sbits_u[dup_src])
        for fp in focus_parts:
            p_parts.append(fp)
            f_parts.append(lv_t[torch.searchsorted(lcdf_t, torch.rand(fp.numel(), device=device, generator=gen)).clamp(max=len(lv_np) - 1)])
            s_parts.append(torch.randint(0, 2, (fp.numel(),), device=device, generator=gen, dtype=torch.bool))
            sb_parts.append(
                (torch.randint(0, 1 << 28, (fp.numel(),), device=device, generator=gen, dtype=torch.long) << 2)
                | torch.randint(0, n_cp, (fp.numel(),), device=device, generator=gen, dtype=torch.long)
            )
        gpos = torch.cat(p_parts)[:n_target]
        fl = torch.cat(f_parts)[:n_target]
        st = torch.cat(s_parts)[:n_target]
        sbits = torch.cat(sb_parts)[:n_target]

        eff_pileup_rate = (
            float(getattr(self.profile, "pileup_rate", 0.0))
            if pileup_rate is None
            else float(pileup_rate)
        )
        p_starts_arr = getattr(self.profile, "pileup_starts", None)
        n_pileup_scope = min(n_main, int(gpos.numel()))
        if (
            eff_pileup_rate > 0.0
            and p_starts_arr is not None
            and len(p_starts_arr) > 0
            and n_pileup_scope > 0
        ):
            pm = torch.rand(n_pileup_scope, device=device, generator=gen) < eff_pileup_rate
            if pm.any():
                idx_pm = torch.nonzero(pm, as_tuple=False).squeeze(1)
                k_pm = int(idx_pm.numel())
                if acc_spec is not None:
                    ps_2n, st_2n, cdf_2n = self._pileup_accepted_categorical_np(p_starts_arr, acc_spec)
                    ps_2n_t = torch.from_numpy(ps_2n).to(device=device)
                    st_2n_t = torch.from_numpy(st_2n).to(device=device)
                    cdf_2n_t = torch.from_numpy(cdf_2n.astype(np.float64)).to(device=device)
                    draw_i = torch.searchsorted(
                        cdf_2n_t, torch.rand(k_pm, device=device, generator=gen, dtype=torch.float64), right=True
                    ).clamp(max=ps_2n_t.numel() - 1)
                    ps_drawn = ps_2n_t[draw_i]
                    st[idx_pm] = st_2n_t[draw_i]
                else:
                    ps_t = torch.from_numpy(np.asarray(p_starts_arr, dtype=np.int64)).to(device=device)
                    n_ps = int(ps_t.numel())
                    p_w_arr = getattr(self.profile, "pileup_weights", None)
                    if p_w_arr is not None and len(p_w_arr) == n_ps and float(np.sum(p_w_arr)) > 0.0:
                        cdf_p = np.cumsum(np.asarray(p_w_arr, dtype=np.float64))
                        cdf_p = (cdf_p / cdf_p[-1]).astype(np.float32)
                        cdf_t = torch.from_numpy(cdf_p).to(device=device)
                        ps_idx = torch.searchsorted(
                            cdf_t, torch.rand(k_pm, device=device, generator=gen), right=True
                        ).clamp(max=n_ps - 1)
                    else:
                        ps_idx = torch.randint(0, n_ps, (k_pm,), device=device, generator=gen)
                    ps_drawn = ps_t[ps_idx].clamp(0, max(0, self.genome.total_length - 1))
                ends_t = torch.from_numpy(self.genome.ends).to(device=device)
                offs_t = torch.from_numpy(self.genome.offsets).to(device=device)
                cidx_p = torch.searchsorted(ends_t, ps_drawn, right=True).clamp(
                    max=self.genome.n_contigs - 1
                )
                c_off = offs_t[cidx_p]
                c_end = ends_t[cidx_p]
                fl_pm = fl[idx_pm]
                if not self.profile.paired:
                    rl_p = int(self.profile.read_length)
                    p5_pm = torch.where(st[idx_pm], ps_drawn, torch.minimum(c_end - 1, ps_drawn + rl_p - 1))
                    max_fl_plus = (c_end - p5_pm).clamp(min=1)
                    max_fl_minus = (p5_pm - c_off + 1).clamp(min=1)
                    fl_pm = torch.where(st[idx_pm], torch.minimum(fl_pm, max_fl_plus), torch.minimum(fl_pm, max_fl_minus))
                    fl[idx_pm] = fl_pm
                    gpos[idx_pm] = torch.where(st[idx_pm], p5_pm, p5_pm - fl_pm + 1)
                else:
                    max_ps = torch.maximum(c_off, c_end - fl_pm)
                    gpos[idx_pm] = torch.minimum(torch.maximum(ps_drawn, c_off), max_ps)

        for es in contributor.epigenetic_shifts:
            if es.length_shift_bp != 0.0 and self.genome.has_contig(es.chrom) and 0 <= es.start < self.genome.contig_length(es.chrom):
                gs = self.genome.global_pos(es.chrom, es.start)
                ge = self.genome.global_pos(es.chrom, min(es.end, self.genome.contig_length(es.chrom) - 1))
                cidx_es = self.genome.contig_index(es.chrom)
                c_off_es = int(self.genome.offsets[cidx_es])
                c_end_es = int(self.genome.ends[cidx_es])
                p5_all = torch.where(st, gpos, gpos + fl - 1)
                m = (p5_all >= gs) & (p5_all < ge)
                if m.any():
                    fl_new = (fl + int(round(es.length_shift_bp))).clamp(50, 520)
                    max_fl_plus = (c_end_es - p5_all).clamp(min=1)
                    max_fl_minus = (p5_all - c_off_es + 1).clamp(min=1)
                    fl_new = torch.where(st, torch.minimum(fl_new, max_fl_plus), torch.minimum(fl_new, max_fl_minus))
                    fl = torch.where(m, fl_new, fl)
                    gpos_shifted = torch.where(st, p5_all, p5_all - fl_new + 1)
                    gpos = torch.where(m, gpos_shifted, gpos)

        return gpos, fl, st, sbits

    def _allocate_counts(self, n_fragments: int, contribs: Sequence[ContributorSpec]) -> List[int]:
        raw = [int(round(n_fragments * c.fraction)) for c in contribs]
        diff = n_fragments - sum(raw)
        if diff != 0 and raw:
            largest = int(np.argmax(raw))
            raw[largest] = max(0, raw[largest] + diff)
        return raw

    def generate_fastq(
        self,
        n_fragments: Optional[int],
        output_dir: Union[str, Path],
        sample_id: str = "sample",
        hooks: Optional[ConditionHooks] = None,
        seed: int = 42,
        write_truth: bool = True,
        enable_latents: bool = True,
        workers: Optional[int] = None,
        chunk_size: int = 100_000,
        compress: bool = True,
        phys_tilts_override: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        """
        Generate a complete euploid or conditioned cfDNA FASTQ.GZ (or uncompressed FASTQ)
        library (+ truth sidecar + metadata.json).
        Auto-dispatches to CUDA GPU (~300k+ frag/s) or Multi-Core CPU (~200k+ frag/s).
        """
        t0 = time.perf_counter()
        if hooks is None:
            hooks = ConditionHooks.euploid()
        hooks.validate()
        contribs = self._prepare_maternal_carriers(hooks)

        rng = np.random.default_rng(seed)
        phys_tilts = (
            phys_tilts_override
            if phys_tilts_override is not None
            else self.profile.sample_physical_latents(rng, enable_latents=enable_latents)
        )
        if phys_tilts is not None:
            theta_sample = self.profile.theta.copy()
            qc_s = phys_tilts["qc_latents"]
            dup_rate = float(qc_s["dup_mean"])
        else:
            theta_sample, dup_rate = self.profile.sample_cohort_theta(rng, enable_latents=enable_latents)
            qc_s = self.profile.sample_qc_latents(rng, enable_latents=enable_latents)
            if enable_latents and "dup_mean" in self.profile.qc_latent_names:
                dup_rate = float(qc_s["dup_mean"])
        if n_fragments is None:
            if qc_s.get("target_fragments") is None:
                raise ValueError(
                    "n_fragments=None requires 'log_depth' in profile.qc_latent_names with enable_latents=True"
                )
            n_fragments = int(qc_s["target_fragments"])
        else:
            n_fragments = int(n_fragments)

        counts = self._allocate_counts(n_fragments, contribs)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fq_ext = ".fastq.gz" if compress else ".fastq"
        tr_ext = ".truth.tsv.gz" if compress else ".truth.tsv"
        r1_path = out_dir / f"{sample_id}_R1{fq_ext}"
        r2_path = (out_dir / f"{sample_id}_R2{fq_ext}") if self.profile.paired else None
        truth_path = (out_dir / f"{sample_id}{tr_ext}") if write_truth else None
        meta_path = out_dir / f"{sample_id}.metadata.json"

        bin_scales = self.profile.sample_bin_scales(rng, enable_latents=enable_latents)
        if phys_tilts is not None:
            q_delta_r1 = float(qc_s.get("q_delta_r1", 0.0))
            q_delta_r2 = float(qc_s.get("q_delta_r2", q_delta_r1))
        else:
            q_sstd = float(getattr(self.profile, "q_sample_std", 0.0))
            if enable_latents and q_sstd > 0.0:
                q_delta_r1 = float(rng.normal(0.0, q_sstd))
                q_delta_r2 = float(q_delta_r1 + rng.normal(0.0, q_sstd * 0.5))
            else:
                q_delta_r1 = 0.0
                q_delta_r2 = 0.0
        # Maternal cfDNA is always XX regardless of fetal sex, so maternal chrY cross-mapping applies to both sexes
        female_floor = self.profile.female_chry_floor

        dosages = [
            _ExactDosageSampler(
                self.genome, c, self.profile, female_chry_floor=female_floor, bin_scale_by_contig=bin_scales
            )
            for c in contribs
        ]

        if self.backend == "cuda":
            stats = self._run_cuda_fastq(
                n_fragments, contribs, counts, dosages, theta_sample, dup_rate, hooks,
                seed, r1_path, r2_path, truth_path, chunk_size, q_delta_r1, q_delta_r2,
                compress=compress, qc_latents=qc_s, phys_tilts=phys_tilts,
            )
        else:
            stats = self._run_cpu_fastq(
                n_fragments, contribs, counts, dosages, theta_sample, dup_rate, hooks,
                seed, r1_path, r2_path, truth_path, workers, chunk_size, bin_scales, q_delta_r1, q_delta_r2,
                compress=compress, qc_latents=qc_s, phys_tilts=phys_tilts,
            )

        stats["sampled_qc_latents"] = {
            "unmapped_rate": float(qc_s["unmapped_rate"]),
            "softclip_3p_rate": float(qc_s["softclip_3p_rate"]),
            "repeat_pool_rate": float(qc_s["repeat_pool_rate"]),
            "low_mapq_rate": float(qc_s["low_mapq_rate"]),
            "pileup_rate": float(qc_s["pileup_rate"]),
            "polyg_rate": float(qc_s["polyg_rate"]),
            "polyg_early_rate": float(qc_s.get("polyg_early_rate", getattr(self.profile, "polyg_early_rate", 0.0))),
            "err_scale_r1": float(qc_s["err_scale_r1"]),
            "err_scale_r2": float(qc_s["err_scale_r2"]),
            "seq_indel_rate": float(qc_s["seq_indel_rate"]),
            "dup_mean": float(dup_rate),
            "target_fragments": int(qc_s["target_fragments"]) if qc_s["target_fragments"] is not None else None,
        }
        if "polyg_early_g50_odds" in qc_s:
            stats["sampled_qc_latents"]["polyg_early_g50_odds"] = float(qc_s["polyg_early_g50_odds"])

        dt = time.perf_counter() - t0
        fps = n_fragments / max(dt, 1e-9)

        def sha256_file(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            return h.hexdigest()

        r1_sha = stats.pop("r1_sha256", None) or sha256_file(r1_path)
        r2_sha = (stats.pop("r2_sha256", None) or sha256_file(r2_path)) if r2_path is not None else None

        meta = {
            "engine": "cfdna-gen-v2",
            "backend": self.backend,
            "profile": self.profile.name,
            "platform": self.profile.platform,
            "sample_id": sample_id,
            "seed": int(seed),
            "n_fragments": int(n_fragments),
            "read_length": int(self.profile.read_length),
            "paired": bool(self.profile.paired),
            "condition_name": hooks.condition_name,
            "fetal_sex": hooks.fetal_sex,
            "fetal_fraction": float(hooks.fetal_fraction),
            "contributors": [
                {"name": c.name, "role": c.role, "fraction": c.fraction, "count": int(cnt), "ploidy": c.ploidy}
                for c, cnt in zip(contribs, counts)
            ],
            "wall_seconds": round(dt, 4),
            "fragments_per_sec": round(fps, 1),
            "r1_sha256": r1_sha,
            "r2_sha256": r2_sha,
            "stats": stats,
            "hooks_metadata": hooks.metadata,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return GenerationResult(
            sample_id=sample_id,
            n_fragments=n_fragments,
            read_length=self.profile.read_length,
            paired=self.profile.paired,
            backend=self.backend,
            wall_seconds=dt,
            fragments_per_sec=fps,
            r1_path=r1_path,
            r2_path=r2_path,
            truth_path=truth_path,
            metadata_path=meta_path,
            r1_sha256=r1_sha,
            r2_sha256=r2_sha,
            condition_name=hooks.condition_name,
            fetal_sex=hooks.fetal_sex,
            fetal_fraction=hooks.fetal_fraction,
            stats=stats,
        )

    def _run_cuda_fastq(
        self,
        n_fragments: int,
        contribs: List[ContributorSpec],
        counts: List[int],
        dosages: List[_ExactDosageSampler],
        theta_sample: np.ndarray,
        dup_rate: float,
        hooks: ConditionHooks,
        seed: int,
        r1_path: Optional[Path],
        r2_path: Optional[Path],
        truth_path: Optional[Path],
        chunk_size: int,
        q_delta_r1: float = 0.0,
        q_delta_r2: float = 0.0,
        compress: bool = True,
        qc_latents: Optional[Dict[str, Any]] = None,
        collect_features: bool = False,
        collect_k: int = 50,
        collect_max_reads: int = 500_000,
        sort_by_coord: bool = False,
        compute_strand_split: bool = False,
        phys_tilts: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            return self._run_cuda_fastq_impl(
                n_fragments=n_fragments,
                contribs=contribs,
                counts=counts,
                dosages=dosages,
                theta_sample=theta_sample,
                dup_rate=dup_rate,
                hooks=hooks,
                seed=seed,
                r1_path=r1_path,
                r2_path=r2_path,
                truth_path=truth_path,
                chunk_size=chunk_size,
                q_delta_r1=q_delta_r1,
                q_delta_r2=q_delta_r2,
                compress=compress,
                qc_latents=qc_latents,
                collect_features=collect_features,
                collect_k=collect_k,
                collect_max_reads=collect_max_reads,
                sort_by_coord=sort_by_coord,
                compute_strand_split=compute_strand_split,
                phys_tilts=phys_tilts,
            )
        finally:
            release_cuda_cache(str(self.device) if self.device is not None else None)

    def _run_cuda_fastq_impl(
        self,
        n_fragments: int,
        contribs: List[ContributorSpec],
        counts: List[int],
        dosages: List[_ExactDosageSampler],
        theta_sample: np.ndarray,
        dup_rate: float,
        hooks: ConditionHooks,
        seed: int,
        r1_path: Optional[Path],
        r2_path: Optional[Path],
        truth_path: Optional[Path],
        chunk_size: int,
        q_delta_r1: float = 0.0,
        q_delta_r2: float = 0.0,
        compress: bool = True,
        qc_latents: Optional[Dict[str, Any]] = None,
        collect_features: bool = False,
        collect_k: int = 50,
        collect_max_reads: int = 500_000,
        sort_by_coord: bool = False,
        compute_strand_split: bool = False,
        phys_tilts: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        device = self.device
        p = self.profile
        qc = qc_latents or {}
        rl = p.read_length
        paired = p.paired

        # 1. Build per-sample deterministic haploid SNP tables once and plan all contributors on GPU
        max_hap = (
            4
            if any(int(c.haplotype_slot) >= 2 for c in contribs)
            else (
                3
                if any(int(c.haplotype_slot) == 1 or any(u.origin == "paternal" for u in c.upd_intervals) for c in contribs)
                else 2
            )
        )
        hap_table = SampleHaplotypeTable(self.genome, seed, p.germline_haploid_snp_rate, n_haplotypes=max_hap)
        hap_copies_gpu = [hap_table.copy_tables_torch(c, self.genome, device) for c in contribs]

        delta_t_end4_gpu = np.asarray(theta_sample[0:256], dtype=np.float64) - np.asarray(p.theta[0:256], dtype=np.float64)
        acc_spec_gpu = _build_exact_acceptance_spec(
            p, contributor=None, delta_t_end4=delta_t_end4_gpu, phys_tilts=phys_tilts
        )

        pileup_rate = float(qc.get("pileup_rate", getattr(p, "pileup_rate", 0.0)))
        self._last_run_plan_stats = []
        gp_list, fl_list, st_list, cid_list, sb_list = [], [], [], [], []
        for idx, (c, cnt, d) in enumerate(zip(contribs, counts, dosages)):
            if cnt <= 0:
                continue
            c_has_shift = (
                (c.role == "fetal" and float(np.max(np.abs(p.fetal_end4_shift))) > 1e-12)
                or (c.role == "ctdna" and float(np.max(np.abs(p.ctdna_end4_shift))) > 1e-12)
            )
            gp, fl, st, sb = self._plan_contributor_torch(
                cnt, d, theta_sample, p.e2_cap, c, dup_rate, seed + idx * 7919, hooks.focus_regions,
                pileup_rate=pileup_rate,
                hap_copies=hap_copies_gpu[idx],
                phys_tilts=phys_tilts,
                acc_spec=(None if c_has_shift else acc_spec_gpu),
            )
            if self._last_plan_stats:
                self._last_run_plan_stats.append(dict(self._last_plan_stats))
            gp_list.append(gp)
            fl_list.append(fl)
            st_list.append(st)
            cid_list.append(torch.full((gp.numel(),), idx, device=device, dtype=torch.long))
            sb_list.append(sb)

        gpos_all = torch.cat(gp_list)
        fl_all = torch.cat(fl_list)
        st_all = torch.cat(st_list)
        cid_all = torch.cat(cid_list)
        sb_all = torch.cat(sb_list)

        # Interleave contributors randomly (O(N) GPU randperm -> zero contributor ordering leakage!)
        gen = torch.Generator(device=device).manual_seed(seed + 99991)
        perm = torch.randperm(gpos_all.numel(), device=device, generator=gen)
        gpos_all = gpos_all[perm]
        fl_all = fl_all[perm]
        st_all = st_all[perm]
        cid_all = cid_all[perm]
        sb_all = sb_all[perm]

        # 2. Chunked GPU rendering + 16-thread parallel gzip write!
        base_ascii = torch.tensor([65, 67, 71, 84, 78], device=device, dtype=torch.uint8)
        comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
        ti_lut = torch.tensor([2, 3, 0, 1, 4], device=device, dtype=torch.uint8)
        tv1_lut = torch.tensor([1, 0, 3, 2, 4], device=device, dtype=torch.uint8)
        tv2_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
        adapter1 = torch.from_numpy(p.adapter1[:rl]).to(device=device, dtype=torch.uint8)
        adapter2 = torch.from_numpy(p.adapter2[:rl]).to(device=device, dtype=torch.uint8)
        q_m1 = torch.from_numpy((p.q_mean_r1[:rl] + q_delta_r1).astype(np.float32)).to(device=device, dtype=torch.float32)
        q_m2 = torch.from_numpy((p.q_mean_r2[:rl] + q_delta_r2).astype(np.float32)).to(device=device, dtype=torch.float32)
        r_idx = torch.arange(rl, device=device, dtype=torch.long)
        seq_indel_rate = float(qc.get("seq_indel_rate", getattr(p, "seq_indel_rate", 0.0)))
        indel_rate = float(getattr(p, "germline_indel_rate", 0.0)) + seq_indel_rate
        softclip_rate = float(qc.get("softclip_3p_rate", getattr(p, "softclip_3p_rate", 0.0)))
        unmapped_rate = float(qc.get("unmapped_rate", getattr(p, "unmapped_rate", 0.0)))
        err_scale_r1 = float(qc.get("err_scale_r1", p.err_scale_r1))
        err_scale_r2 = float(qc.get("err_scale_r2", p.err_scale_r2))
        polyg_rate = float(qc.get("polyg_rate", getattr(p, "polyg_rate", 0.0)))
        polyg_mode = str(getattr(p, "polyg_mode", "tail"))
        polyg_early_rate = float(qc.get("polyg_early_rate", getattr(p, "polyg_early_rate", 0.0)))
        polyg_early_mode, polyg_early_probs = _resolve_polyg_early_probs(p, qc)

        hdr_bytes = p.header_prefix.encode("ascii")
        hlen = len(hdr_bytes)
        hdr_gpu = torch.from_numpy(np.frombuffer(hdr_bytes, dtype=np.uint8).copy()).to(device)
        rec_len = hlen + 9 + 1 + rl + 3 + rl + 1
        powers9 = torch.tensor([10**8, 10**7, 10**6, 10**5, 10**4, 10**3, 10**2, 10, 1], device=device, dtype=torch.long)

        has_special = any(c.mutations or c.repeats or c.inversions or c.haplotype_overlay is not None for c in contribs)
        upd_by_c = [
            [
                (self.genome.global_pos(u.chrom, u.start), self.genome.global_pos(u.chrom, min(u.end, self.genome.contig_length(u.chrom) - 1)), u.origin)
                for u in c.upd_intervals
                if self.genome.has_contig(u.chrom) and 0 <= u.start < self.genome.contig_length(u.chrom)
            ]
            for c in contribs
        ]
        rng_alt = np.random.default_rng(seed + 54321)

        def _prep_pool_gpu(pool_arr, w_arr, rate: float):
            valid = (
                rate > 0.0
                and pool_arr is not None
                and getattr(pool_arr, "ndim", 0) == 2
                and pool_arr.shape[0] > 0
                and pool_arr.shape[1] >= rl
            )
            if not valid:
                return None, None
            p_gpu = torch.from_numpy(np.ascontiguousarray(pool_arr, dtype=np.uint8)).to(device=device)
            cdf_gpu = None
            if w_arr is not None and len(w_arr) == pool_arr.shape[0] and float(np.sum(w_arr)) > 0.0:
                cdf_np = np.cumsum(np.asarray(w_arr, dtype=np.float64))
                cdf_np = (cdf_np / cdf_np[-1]).astype(np.float32)
                cdf_gpu = torch.from_numpy(cdf_np).to(device=device)
            return p_gpu, cdf_gpu

        rep_rate = float(qc.get("repeat_pool_rate", getattr(p, "repeat_pool_rate", 0.0)))
        sat_div_rate = float(getattr(p, "satellite_divergence_rate", 0.0))
        rep_w_eff = (
            phys_tilts["repeat_pool_weights"]
            if (phys_tilts is not None and phys_tilts.get("repeat_pool_weights") is not None)
            else getattr(p, "repeat_pool_weights", None)
        )
        rep_pool_gpu, rep_cdf_gpu = _prep_pool_gpu(
            getattr(p, "repeat_pool", None), rep_w_eff, rep_rate
        )
        low_mapq_rate = float(qc.get("low_mapq_rate", getattr(p, "low_mapq_rate", 0.0)))
        low_mapq_pool_gpu, low_mapq_cdf_gpu = _prep_pool_gpu(
            getattr(p, "low_mapq_pool", None), getattr(p, "low_mapq_weights", None), low_mapq_rate
        )
        dinuc_cdf_gpu = torch.from_numpy(_HUMAN_COND_CDF_NP).to(device=device)
        dinuc4_cdf_gpu = torch.from_numpy(_HUMAN_COND4_CDF_NP).to(device=device)

        # Reuse pre-built `acc_spec_gpu` for pool/unmapped/poly-G scoring (zero unscored reads!)
        k_end_gpu = acc_spec_gpu.k_end if acc_spec_gpu is not None else 0
        p1_lut_gpu = (
            torch.from_numpy(acc_spec_gpu.p1_lut.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.p1_lut is not None)
            else None
        )
        w_comp_gpu = (
            torch.from_numpy(acc_spec_gpu.w_comp.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.w_comp is not None)
            else None
        )
        wc_b_gpu_np = (
            (acc_spec_gpu.w_comp_base if acc_spec_gpu.w_comp_base is not None else acc_spec_gpu.w_comp)
            if acc_spec_gpu is not None
            else None
        )
        comp_scale_gpu = (
            torch.from_numpy(acc_spec_gpu.comp_scale.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.comp_scale is not None)
            else None
        )
        w_comp_norm_gpu = (
            torch.from_numpy(acc_spec_gpu.w_comp_norm.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.w_comp_norm is not None)
            else None
        )
        flank_log_gpu = (
            torch.from_numpy(acc_spec_gpu.flank_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.flank_log_weights is not None)
            else None
        )
        flank_dn_gpu = (
            torch.from_numpy(acc_spec_gpu.flank_dinuc_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.flank_dinuc_log_weights is not None)
            else None
        )
        fl_b_gpu_np = (
            (acc_spec_gpu.flank_log_base if acc_spec_gpu.flank_log_base is not None else acc_spec_gpu.flank_log_weights)
            if acc_spec_gpu is not None
            else None
        )
        fd_b_gpu_np = (
            (acc_spec_gpu.flank_dinuc_base if acc_spec_gpu.flank_dinuc_base is not None else acc_spec_gpu.flank_dinuc_log_weights)
            if acc_spec_gpu is not None
            else None
        )
        ik4_gpu = (
            torch.from_numpy(acc_spec_gpu.interior_kmer4_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.interior_kmer4_log_weights is not None)
            else None
        )
        hp_gpu = (
            torch.from_numpy(acc_spec_gpu.hp_log_weights.astype(np.float32)).to(device=device)
            if (acc_spec_gpu is not None and acc_spec_gpu.hp_log_weights is not None)
            else None
        )
        k_idx_gpu = torch.arange(k_end_gpu, device=device, dtype=torch.long) if k_end_gpu > 0 else None
        max_loops_cfg_gpu = getattr(p, "max_rejection_loops", None)
        n_unscored_gpu = 0

        # Pre-fuse GPU pool tensors & tail envelope ONCE outside chunk loop (Opt 3)
        we_fused_gpu = pos_idx_kef_gpu = wc_fused_gpu = None
        fl_fused_gpu = dn_fused_gpu = ik4_fused_gpu = hp_fused_gpu = None
        k_end_f_gpu = k_end_gpu
        wc_fused_max_gpu = 1.0
        d_log_shift_gpu = 0.0
        m_tail_max_gpu = 1.0
        has_flank_f_gpu = False
        if acc_spec_gpu is not None:
            fused_gpu = _fuse_acc_spec_np(acc_spec_gpu)
            k_end_f_gpu = int(fused_gpu["k_end_f"])
            we_fused_gpu = (
                torch.from_numpy(fused_gpu["we_f_np"].astype(np.float32)).to(device=device)
                if fused_gpu["we_f_np"] is not None
                else None
            )
            pos_idx_kef_gpu = (
                torch.arange(k_end_f_gpu, device=device, dtype=torch.long)
                if (we_fused_gpu is not None and k_end_f_gpu > 0)
                else None
            )
            wc_fused_gpu = (
                torch.from_numpy(fused_gpu["wc_f_np"].astype(np.float32)).to(device=device)
                if fused_gpu["wc_f_np"] is not None
                else None
            )
            wc_fused_max_gpu = float(fused_gpu["wc_fused_max"])
            fl_fg = fused_gpu["fl_f_np"]
            dn_fg = fused_gpu["dn_f_np"]
            ik4_fg = fused_gpu["ik4_f_np"]
            hp_fg = fused_gpu["hp_f_np"]
            fl_fused_gpu = torch.from_numpy(fl_fg.astype(np.float32)).to(device=device) if fl_fg is not None else None
            dn_fused_gpu = torch.from_numpy(dn_fg.astype(np.float32)).to(device=device) if dn_fg is not None else None
            ik4_fused_gpu = torch.from_numpy(ik4_fg.astype(np.float32)).to(device=device) if ik4_fg is not None else None
            hp_fused_gpu = torch.from_numpy(hp_fg.astype(np.float32)).to(device=device) if hp_fg is not None else None
            d_log_shift_gpu = float(fused_gpu["d_log_shift"])
            has_flank_f_gpu = (
                (fl_fused_gpu is not None)
                or (dn_fused_gpu is not None)
                or (ik4_fused_gpu is not None)
                or (hp_fused_gpu is not None)
            )
            kv_p_cap = min(acc_spec_gpu.k_valid, rl)
            fl_ik4_cap_p = _viterbi_max_delta_flank_ik4_np(
                fl_fg[:kv_p_cap] if fl_fg is not None else None,
                dn_fg[: max(0, kv_p_cap - 1)] if dn_fg is not None else None,
                ik4_fg if (ik4_fg is not None and min(50, kv_p_cap) >= k_end_gpu + 4) else None,
                k_end=k_end_gpu,
            )
            if k_end_gpu == 0:
                if fl_fg is not None and fl_fg.shape[0] > 0:
                    fl_ik4_cap_p += max(0.0, float(fl_fg[0].max()))
                if ik4_fg is not None and min(50, kv_p_cap) >= 4:
                    fl_ik4_cap_p += max(0.0, float(ik4_fg.max()))
            hp_cap_p = (
                max(0.0, float(hp_fg[0]), float(hp_fg[0] + hp_fg[1]))
                if hp_fg is not None
                else 0.0
            )
            m_tail_max_gpu = float(math.exp(fl_ik4_cap_p + hp_cap_p - d_log_shift_gpu) * 1.0005)

        # Opt 1: Exact tilted k_end-mer Markov-1 unmapped proposal precomputation (once per sample)
        q_unmap_cdf_gpu = None
        w_comp_max_u = 1.0
        m_tail_u = 1.0
        denom_u = 1.0
        kv_u = rl
        if acc_spec_gpu is not None and unmapped_rate > 0.0 and acc_spec_gpu.w_end is not None and k_end_gpu > 0:
            pi_exact = np.diff(np.concatenate([[0.0], _HUMAN_PI_CDF_NP.astype(np.float64)]))
            T_exact = np.diff(np.concatenate([np.zeros((4, 1)), _HUMAN_COND_CDF_NP.astype(np.float64)], axis=1), axis=1)
            ke_u_idx = np.arange(4 ** k_end_gpu, dtype=np.int64)
            b_u_cols = [(ke_u_idx >> (2 * (k_end_gpu - 1 - j))) & 3 for j in range(k_end_gpu)]
            p_unmap_k = pi_exact[b_u_cols[0]].copy()
            for j in range(1, k_end_gpu):
                p_unmap_k *= T_exact[b_u_cols[j - 1], b_u_cols[j]]
            q_w = p_unmap_k * acc_spec_gpu.w_end.astype(np.float64)
            q_sum = float(q_w.sum())
            if q_sum <= 0.0:
                raise RuntimeError(
                    "Tilted Markov-1 unmapped proposal has zero total weight; refusing to emit unscored unmapped reads."
                )
            q_cdf_np = np.cumsum(q_w / q_sum)
            q_cdf_np[-1] = 1.0
            q_unmap_cdf_gpu = torch.from_numpy(q_cdf_np.astype(np.float64)).to(device=device)
            w_comp_max_u = float(acc_spec_gpu.w_comp.max()) if w_comp_gpu is not None else 1.0
            kv_u = min(rl, acc_spec_gpu.k_valid)
            if acc_spec_gpu.has_flank:
                fl_u = acc_spec_gpu.flank_log_weights[:kv_u] if acc_spec_gpu.flank_log_weights is not None else None
                dn_u = acc_spec_gpu.flank_dinuc_log_weights[: max(0, kv_u - 1)] if acc_spec_gpu.flank_dinuc_log_weights is not None else None
                ik4_u = (
                    acc_spec_gpu.interior_kmer4_log_weights
                    if (acc_spec_gpu.interior_kmer4_log_weights is not None and min(50, kv_u) >= k_end_gpu + 4)
                    else None
                )
                fl_ik4_cap_u = _viterbi_max_delta_flank_ik4_np(fl_u, dn_u, ik4_u, k_end=k_end_gpu)
                hp_u = acc_spec_gpu.hp_log_weights
                hp_cap_u = (
                    max(0.0, float(hp_u[0]), float(hp_u[0] + hp_u[1]))
                    if (hp_u is not None and len(hp_u) >= 2)
                    else 0.0
                )
                m_tail_u = math.exp(fl_ik4_cap_u + hp_cap_u) * 1.0005
            else:
                m_tail_u = 1.0
            denom_u = w_comp_max_u * m_tail_u

        # Opt 2: Precompute exact tight early poly-G local-support bound ONCE outside chunk loop
        polyg_early_w_max_gpu: Optional[float] = None
        if acc_spec_gpu is not None and polyg_early_rate > 0.0:
            polyg_early_w_max_gpu = _compute_polyg_early_w_max(
                rl, len(_normalize_polyg_early_probs(polyg_early_probs)), acc_spec_gpu, polyg_early_mode
            )

        # Opt 3: Hoist error context tensors outside chunk loop
        _ecr_raw = getattr(p, "err_ctx_rate", None)
        _epr_raw = getattr(p, "err_pos_rate", None)
        _ecdf_raw = getattr(p, "err_ctx_sub_cdf", None)
        use_ctx_err_gpu = (
            _ecr_raw is not None
            and len(_ecr_raw) == 64
            and _ecdf_raw is not None
            and getattr(_ecdf_raw, "shape", None) == (64, 4)
        )
        err_ctx_rate_t = (
            torch.from_numpy(np.asarray(_ecr_raw, dtype=np.float32)).to(device=device)
            if use_ctx_err_gpu
            else None
        )
        err_ctx_cdf_t = (
            torch.from_numpy(np.asarray(_ecdf_raw, dtype=np.float32)).to(device=device)
            if use_ctx_err_gpu
            else None
        )
        err_pos_rate_t = (
            torch.from_numpy(np.asarray(_epr_raw[:rl], dtype=np.float32)).to(device=device)
            if (_epr_raw is not None and len(_epr_raw) >= rl)
            else None
        )

        # Precompute exact per-row max M_row for GPU pools when flank is active and sat_div == 0
        def _prep_pool_rowmax_gpu(pool_np, w_np, rate: float, div_r: float, tag: str):
            if (
                acc_spec_gpu is None
                or not acc_spec_gpu.has_flank
                or div_r > 0.0
                or paired
                or rate <= 0.0
                or pool_np is None
                or getattr(pool_np, "ndim", 0) != 2
                or pool_np.shape[0] <= 0
                or pool_np.shape[1] < rl
            ):
                return None, None
            from .end_model import _block_max_fingerprint, build_pool_row_max

            fp_p = _block_max_fingerprint(
                pool_np.shape[0] * 100000 + pool_np.shape[1], rl, hash(tag) & 0xFFFF,
                acc_spec_gpu.w_end_base, wc_b_gpu_np,
                acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max,
                fl_b_gpu_np, fd_b_gpu_np,
                None, 1.0,
                interior_kmer4_log_weights=acc_spec_gpu.interior_kmer4_base,
                hp_log_weights=acc_spec_gpu.hp_log_base,
            ) + f"_{id(pool_np)}"
            if fp_p not in self._pool_row_max_cache:
                rm_np, _ = build_pool_row_max(
                    pool_np, rl, acc_spec_gpu.w_end_base, wc_b_gpu_np,
                    gc_min=acc_spec_gpu.gc_min, gc_max=acc_spec_gpu.gc_max, cpg_max=acc_spec_gpu.cpg_max,
                    flank_log_weights=fl_b_gpu_np,
                    flank_dinuc_log_weights=fd_b_gpu_np,
                    interior_kmer4_log_weights=acc_spec_gpu.interior_kmer4_base,
                    hp_log_weights=acc_spec_gpu.hp_log_base,
                    device=str(device),
                )
                self._pool_row_max_cache[fp_p] = (rm_np, torch.from_numpy(rm_np).to(device=device))
            rm_np, rm_t = self._pool_row_max_cache[fp_p]
            n_r = pool_np.shape[0]
            prior_w = np.asarray(w_np, dtype=np.float64) if (w_np is not None and len(w_np) == n_r and float(np.sum(w_np)) > 0.0) else np.ones(n_r, dtype=np.float64)
            eff_w = prior_w * rm_np.astype(np.float64)
            es = float(eff_w.sum())
            if es <= 0.0:
                return rm_t, None
            cdf_rm = np.cumsum(eff_w / es)
            cdf_rm[-1] = 1.0
            return rm_t, torch.from_numpy(cdf_rm.astype(np.float64)).to(device=device)

        rep_rm_gpu, rep_cdf_rm_gpu = _prep_pool_rowmax_gpu(
            getattr(p, "repeat_pool", None), rep_w_eff, rep_rate, sat_div_rate, "rep"
        )
        lmq_rm_gpu, lmq_cdf_rm_gpu = _prep_pool_rowmax_gpu(
            getattr(p, "low_mapq_pool", None), getattr(p, "low_mapq_weights", None), low_mapq_rate, 0.0, "lmq"
        )

        stats: Dict[str, Any] = {
            "mean_fragment_length": float(fl_all.float().mean().cpu()),
            "std_fragment_length": float(fl_all.float().std().cpu()),
            "n_unscored_reads": 0,
        }
        gz1_futs, gz2_futs, tr_futs = [], [], []
        n_threads = min(16, max(4, (os.cpu_count() or 8) // 2))

        from contextlib import ExitStack

        stride_feat = max(1, (n_fragments + int(collect_max_reads) - 1) // int(collect_max_reads)) if collect_features else 1
        r1_feat_parts: List[Any] = []
        st_feat_parts: List[Any] = []
        write_files = (not collect_features) and (r1_path is not None)

        with ThreadPoolExecutor(max_workers=n_threads if write_files else 1) as pool, torch.inference_mode(), ExitStack() as stack:
            f1_raw = stack.enter_context(open(r1_path, "wb")) if (write_files and not compress and r1_path is not None) else None
            f2_raw = stack.enter_context(open(r2_path, "wb")) if (write_files and not compress and r2_path is not None) else None
            ft_raw = stack.enter_context(open(truth_path, "wb")) if (write_files and not compress and truth_path is not None) else None
            raw_io_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if (f1_raw is not None) else None
            h1_raw = hashlib.sha256() if f1_raw is not None else None
            h2_raw = hashlib.sha256() if f2_raw is not None else None
            raw_io_futs = []
            if ft_raw is not None:
                ft_raw.write(b"read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n")

            def _sample_pool_rm_se_gpu(k_r: int, pool_gpu, rm_gpu, cdf_rm_gpu, label: str):
                if k_r <= 0:
                    return torch.empty((0, rl), device=device, dtype=torch.uint8)
                n_rep, l_rep = pool_gpu.shape
                batch_p = min(1_000_000, max(131_072, k_r * 25))
                if max_loops_cfg_gpu is not None:
                    max_lp = max(1, int(max_loops_cfg_gpu))
                else:
                    max_lp = max(800, int(math.ceil(k_r / max(batch_p * 0.0005, 1.0))))
                if cdf_rm_gpu is None:
                    raise RuntimeError(
                        f"GPU pool {label!r} rejection sampling exhausted loop budget (0/{max_lp} loops): "
                        "all rows have zero acceptance weight. Refusing to emit unscored pool reads."
                    )
                from .end_model import eval_flank_logw_torch

                max_off_se = max(1, l_rep - rl + 1)
                k_valid_p = min(acc_spec_gpu.k_valid, rl)
                acc_r1_t = []
                have_p = 0
                loops_p = 0
                while have_p < k_r and loops_p < max_lp:
                    loops_p += 1
                    p_idx = torch.searchsorted(
                        cdf_rm_gpu, torch.rand(batch_p, device=device, generator=gen, dtype=torch.float64), right=True
                    ).clamp(max=n_rep - 1)
                    st_r = torch.rand(batch_p, device=device, generator=gen) < 0.5
                    off_r = torch.randint(0, max_off_se, (batch_p,), device=device, generator=gen)
                    end_r = off_r + rl - 1
                    scale_p = 1.0 / rm_gpu[p_idx].clamp(min=1e-30)
                    u_p = torch.rand(batch_p, device=device, generator=gen)
                    w_end_p = None
                    if we_fused_gpu is not None and pos_idx_kef_gpu is not None:
                        l_k = pool_gpu[p_idx.unsqueeze(1), off_r.unsqueeze(1) + pos_idx_kef_gpu.unsqueeze(0)]
                        r_k = comp_lut[pool_gpu[p_idx.unsqueeze(1), end_r.unsqueeze(1) - pos_idx_kef_gpu.unsqueeze(0)].long()]
                        b_k = torch.where(st_r.unsqueeze(1), l_k, r_k)
                        no_ne = (b_k < 4).all(dim=1)
                        if not no_ne.any():
                            continue
                        p_idx, st_r, off_r, end_r, scale_p, u_p, b_k = (
                            p_idx[no_ne], st_r[no_ne], off_r[no_ne], end_r[no_ne], scale_p[no_ne], u_p[no_ne], b_k[no_ne]
                        )
                        w_end_p = we_fused_gpu[_encode_endk_torch(b_k, k_end_f_gpu)]
                        k1_p = u_p < (scale_p * w_end_p * (wc_fused_max_gpu * m_tail_max_gpu))
                        if not k1_p.any():
                            continue
                        p_idx, st_r, off_r, end_r, scale_p, u_p, w_end_p = (
                            p_idx[k1_p], st_r[k1_p], off_r[k1_p], end_r[k1_p], scale_p[k1_p], u_p[k1_p], w_end_p[k1_p]
                        )
                    left_s = pool_gpu[p_idx.unsqueeze(1), off_r.unsqueeze(1) + r_idx.unsqueeze(0)]
                    right_s = comp_lut[pool_gpu[p_idx.unsqueeze(1), end_r.unsqueeze(1) - r_idx.unsqueeze(0)].long()]
                    r1_s = torch.where(st_r.unsqueeze(1), left_s, right_s)
                    ok_acgt = (r1_s[:, :k_valid_p] < 4).all(dim=1)
                    if not ok_acgt.any():
                        continue
                    r1_s, scale_p, u_p = r1_s[ok_acgt], scale_p[ok_acgt], u_p[ok_acgt]
                    w_ec_p = w_end_p[ok_acgt] if w_end_p is not None else torch.ones(r1_s.shape[0], device=device, dtype=torch.float32)
                    if wc_fused_gpu is not None:
                        gb_p, cb_p = _comp_bin_torch(r1_s, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                        w_ec_p = w_ec_p * wc_fused_gpu[gb_p, cb_p]
                    if has_flank_f_gpu:
                        k2_p = u_p < (scale_p * w_ec_p * m_tail_max_gpu)
                        if not k2_p.any():
                            continue
                        r1_s, scale_p, u_p, w_ec_p = r1_s[k2_p], scale_p[k2_p], u_p[k2_p], w_ec_p[k2_p]
                        fl_g = fl_fused_gpu[:k_valid_p] if fl_fused_gpu is not None else None
                        fd_g = dn_fused_gpu[: max(0, k_valid_p - 1)] if dn_fused_gpu is not None else None
                        w_tail_p = torch.exp(
                            eval_flank_logw_torch(
                                r1_s[:, :k_valid_p], fl_g, fd_g, k_end=k_end_gpu,
                                interior_kmer4_t=ik4_fused_gpu, hp_log_t=hp_fused_gpu,
                            )
                            - d_log_shift_gpu
                        )
                        m_acc = u_p < (scale_p * w_ec_p * w_tail_p)
                    else:
                        m_acc = u_p < (scale_p * w_ec_p * math.exp(-d_log_shift_gpu))
                    if not m_acc.any():
                        continue
                    r1_acc = r1_s[m_acc]
                    acc_r1_t.append(r1_acc)
                    have_p += int(r1_acc.shape[0])
                if have_p < k_r:
                    raise RuntimeError(
                        f"GPU pool {label!r} rejection sampling exhausted loop budget ({loops_p}/{max_lp} loops): "
                        f"accepted {have_p:,}/{k_r:,}. Refusing to emit unscored pool reads."
                    )
                return torch.cat(acc_r1_t, dim=0)[:k_r]

            def _sample_unmapped_gpu(k_u: int):
                nonlocal n_unscored_gpu
                if k_u <= 0:
                    return torch.empty((0, rl), device=device, dtype=torch.uint8)
                if acc_spec_gpu is None:
                    n_unscored_gpu += k_u
                    return _rand_human_dinuc_gpu(
                        k_u, rl, device, gen, cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu
                    )
                batch_u = min(600_000, max(131_072, k_u * 40))
                if max_loops_cfg_gpu is not None:
                    max_lu = max(1, int(max_loops_cfg_gpu))
                else:
                    max_lu = max(800, int(math.ceil(k_u / max(batch_u * 0.0005, 1.0))))
                acc_u = []
                have_u = 0
                loops_u = 0
                while have_u < k_u and loops_u < max_lu:
                    loops_u += 1
                    if q_unmap_cdf_gpu is not None:
                        ke = torch.searchsorted(
                            q_unmap_cdf_gpu,
                            torch.rand(batch_u, device=device, generator=gen, dtype=torch.float64),
                            right=True,
                        ).clamp(max=len(q_unmap_cdf_gpu) - 1)
                        pref = torch.empty((batch_u, k_end_gpu), device=device, dtype=torch.uint8)
                        for j in range(k_end_gpu):
                            pref[:, j] = ((ke >> (2 * (k_end_gpu - 1 - j))) & 3).to(torch.uint8)
                        tail = _rand_human_dinuc_continue_gpu(
                            pref[:, -1], rl - k_end_gpu, device, gen,
                            cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu,
                        )
                        cand = torch.cat([pref, tail], dim=1)
                        if (w_comp_gpu is not None) or acc_spec_gpu.has_flank:
                            u_acc = torch.rand(cand.shape[0], device=device, generator=gen)
                            if w_comp_gpu is not None:
                                gb, cb = _comp_bin_torch(
                                    cand, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max
                                )
                                w_c = w_comp_gpu[gb, cb]
                                k1 = u_acc < (w_c / w_comp_max_u)
                                if not k1.any():
                                    continue
                                cand, u_acc, w_c = cand[k1], u_acc[k1], w_c[k1]
                            else:
                                w_c = torch.ones(cand.shape[0], device=device, dtype=torch.float32)
                            if acc_spec_gpu.has_flank and cand.shape[0] > 0:
                                from .end_model import eval_flank_logw_torch

                                fl_g = flank_log_gpu[:kv_u] if flank_log_gpu is not None else None
                                fd_g = flank_dn_gpu[: max(0, kv_u - 1)] if flank_dn_gpu is not None else None
                                w_tail = torch.exp(
                                    eval_flank_logw_torch(
                                        cand[:, :kv_u], fl_g, fd_g, k_end=k_end_gpu,
                                        interior_kmer4_t=ik4_gpu, hp_log_t=hp_gpu,
                                    )
                                )
                                m2 = u_acc < ((w_c * w_tail) / denom_u)
                                if not m2.any():
                                    continue
                                cand = cand[m2]
                    elif p1_lut_gpu is not None and k_end_gpu > 0:
                        pref = _rand_human_dinuc_gpu(
                            batch_u, k_end_gpu, device, gen, cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu
                        )
                        ke = _encode_endk_torch(pref, k_end_gpu)
                        m1 = torch.rand(batch_u, device=device, generator=gen) < p1_lut_gpu[ke]
                        if not m1.any():
                            continue
                        pref_s, ke_s = pref[m1], ke[m1]
                        tail = _rand_human_dinuc_continue_gpu(
                            pref_s[:, -1], rl - k_end_gpu, device, gen,
                            cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu,
                        )
                        cand = torch.cat([pref_s, tail], dim=1)
                        if comp_scale_gpu is not None and (w_comp_gpu is not None or acc_spec_gpu.has_flank):
                            w_tail = torch.ones(cand.shape[0], device=device, dtype=torch.float32)
                            if w_comp_gpu is not None:
                                gb, cb = _comp_bin_torch(cand, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                                w_tail = w_tail * w_comp_gpu[gb, cb]
                            if acc_spec_gpu.has_flank:
                                from .end_model import eval_flank_logw_torch
                                kv_u_fb = min(rl, acc_spec_gpu.k_valid)
                                fl_g = flank_log_gpu[:kv_u_fb] if flank_log_gpu is not None else None
                                fd_g = flank_dn_gpu[: max(0, kv_u_fb - 1)] if flank_dn_gpu is not None else None
                                w_tail = w_tail * torch.exp(
                                    eval_flank_logw_torch(
                                        cand[:, :kv_u_fb], fl_g, fd_g, k_end=k_end_gpu,
                                        interior_kmer4_t=ik4_gpu, hp_log_t=hp_gpu,
                                    )
                                )
                            m2 = torch.rand(cand.shape[0], device=device, generator=gen) < (w_tail * comp_scale_gpu[ke_s])
                            if not m2.any():
                                continue
                            cand = cand[m2]
                    else:
                        cand = _rand_human_dinuc_gpu(
                            batch_u, rl, device, gen, cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu
                        )
                        if acc_spec_gpu.has_flank:
                            from .end_model import eval_flank_logw_torch
                            kv_u_fb = min(rl, acc_spec_gpu.k_valid)
                            fl_g = flank_log_gpu[:kv_u_fb] if flank_log_gpu is not None else None
                            fd_g = flank_dn_gpu[: max(0, kv_u_fb - 1)] if flank_dn_gpu is not None else None
                            w_tot = torch.exp(
                                eval_flank_logw_torch(
                                    cand[:, :kv_u_fb], fl_g, fd_g, k_end=k_end_gpu,
                                    interior_kmer4_t=ik4_gpu, hp_log_t=hp_gpu,
                                )
                            )
                            if w_comp_gpu is not None:
                                gb, cb = _comp_bin_torch(cand, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                                w_tot = w_tot * w_comp_gpu[gb, cb]
                            m2 = torch.rand(cand.shape[0], device=device, generator=gen) < (w_tot / float(acc_spec_gpu.w_max_true))
                        else:
                            assert w_comp_norm_gpu is not None
                            gb, cb = _comp_bin_torch(cand, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                            m2 = torch.rand(cand.shape[0], device=device, generator=gen) < w_comp_norm_gpu[gb, cb]
                        if not m2.any():
                            continue
                        cand = cand[m2]
                    acc_u.append(cand)
                    have_u += int(cand.shape[0])
                if have_u < k_u:
                    raise RuntimeError(
                        f"GPU unmapped rejection sampling exhausted loop budget ({loops_u}/{max_lu} loops): "
                        f"accepted {have_u:,}/{k_u:,}. Refusing to emit unscored unmapped reads."
                    )
                return torch.cat(acc_u, dim=0)[:k_u]

            use_prebatch_rep = (
                (not paired) and (acc_spec_gpu is not None) and (rep_pool_gpu is not None) and (rep_rate > 0.0) and (rep_rm_gpu is not None)
            )
            use_prebatch_lmq = (
                (not paired) and (acc_spec_gpu is not None) and (low_mapq_pool_gpu is not None) and (low_mapq_rate > 0.0) and (lmq_rm_gpu is not None)
            )
            rep_mask_all = rep_r1_all = lmq_mask_all = lmq_r1_all = None
            rep_off = lmq_off = 0
            if use_prebatch_rep or (use_prebatch_lmq and (not paired) and rep_pool_gpu is not None and rep_rate > 0.0):
                rep_mask_all = torch.rand(n_fragments, device=device, generator=gen) < rep_rate
                if use_prebatch_rep:
                    k_rep_tot = int(rep_mask_all.sum().item())
                    rep_r1_all = _sample_pool_rm_se_gpu(
                        k_rep_tot, rep_pool_gpu, rep_rm_gpu, rep_cdf_rm_gpu, "repeat_pool"
                    )
            if use_prebatch_lmq:
                lmq_mask_all = torch.rand(n_fragments, device=device, generator=gen) < low_mapq_rate
                if rep_mask_all is not None:
                    lmq_mask_all = lmq_mask_all & (~rep_mask_all)
                k_lmq_tot = int(lmq_mask_all.sum().item())
                lmq_r1_all = _sample_pool_rm_se_gpu(
                    k_lmq_tot, low_mapq_pool_gpu, lmq_rm_gpu, lmq_cdf_rm_gpu, "low_mapq_pool"
                )

            unmap_mask_all = unmap_r1_all = unmap_r2_all = None
            u_off = 0
            if unmapped_rate > 0.0:
                unmap_mask_all = torch.rand(n_fragments, device=device, generator=gen) < unmapped_rate
                k_u_tot = int(unmap_mask_all.sum().item())
                if k_u_tot > 0:
                    unmap_r1_all = _sample_unmapped_gpu(k_u_tot)
                    if paired:
                        unmap_r2_all = _sample_unmapped_gpu(k_u_tot)

            for start in range(0, n_fragments, chunk_size):
                end = min(n_fragments, start + chunk_size)
                n = end - start
                gp = gpos_all[start:end]
                fl = fl_all[start:end]
                st = st_all[start:end]
                cid = cid_all[start:end]
                sb = sb_all[start:end]

                if (not paired) and (not has_special):
                    p5_r1 = torch.where(st, gp, (gp + fl - 1).clamp(0, self.genome.total_length - 1))
                    step_r1 = torch.where(st, 1, -1)
                    r1_pos = (p5_r1.unsqueeze(1) + step_r1.unsqueeze(1) * r_idx.unsqueeze(0)).clamp(
                        0, self.genome.total_length - 1
                    )
                    raw_r1 = self._genome_gpu[r1_pos]
                    r1 = torch.where(st.unsqueeze(1), raw_r1, comp_lut[raw_r1.long()]).clone()
                    for c_idx, c in enumerate(contribs):
                        mask = cid == c_idx
                        if not mask.any():
                            continue
                        idx_t = torch.nonzero(mask, as_tuple=False).squeeze(1)
                        copies_c = hap_copies_gpu[c_idx]
                        n_cp = len(copies_c)
                        if n_cp > 0 and any(int(sp.numel()) > 0 for sp, _ in copies_c):
                            copy_ids = (sb[idx_t] & 3) % n_cp
                            for ci_k, (sp_t, sa_t) in enumerate(copies_c):
                                if int(sp_t.numel()) == 0:
                                    continue
                                mc = copy_ids == ci_k
                                if not mc.any():
                                    continue
                                mi = idx_t[mc]
                                r1_part = r1[mi]
                                apply_copy_snps_window_torch(r1_part, p5_r1[mi], st[mi], sp_t, sa_t)
                                r1[mi] = r1_part
                    beyond = r_idx.unsqueeze(0) >= fl.unsqueeze(1)
                    if beyond.any():
                        ad_i = (r_idx.unsqueeze(0) - fl.unsqueeze(1)).clamp(0, rl - 1)
                        ad_seq = torch.where(st.unsqueeze(1), adapter1[ad_i], adapter2[ad_i])
                        r1 = torch.where(beyond, ad_seq, r1)
                    r2 = None
                else:
                    l_pos = (gp.unsqueeze(1) + r_idx.unsqueeze(0)).clamp(0, self.genome.total_length - 1)
                    r_pos = ((gp + fl - 1).unsqueeze(1) - r_idx.unsqueeze(0)).clamp(0, self.genome.total_length - 1)
                    left = self._genome_gpu[l_pos].clone()
                    right = comp_lut[self._genome_gpu[r_pos].long()].clone()

                    # Deterministic pre-acceptance diploid/triploid/UPD germline haplotypes per contributor on GPU
                    for c_idx, c in enumerate(contribs):
                        mask = cid == c_idx
                        if not mask.any():
                            continue
                        idx_t = torch.nonzero(mask, as_tuple=False).squeeze(1)
                        copies_c = hap_copies_gpu[c_idx]
                        n_cp = len(copies_c)
                        if n_cp > 0 and any(int(sp.numel()) > 0 for sp, _ in copies_c):
                            copy_ids = (sb[idx_t] & 3) % n_cp
                            gp_sub = gp[idx_t]
                            rp_sub = (gp_sub + fl[idx_t] - 1).clamp(0, self.genome.total_length - 1)
                            for ci_k, (sp_t, sa_t) in enumerate(copies_c):
                                if int(sp_t.numel()) == 0:
                                    continue
                                mc = copy_ids == ci_k
                                if not mc.any():
                                    continue
                                mi = idx_t[mc]
                                l_part = left[mi]
                                r_part = right[mi]
                                apply_copy_snps_window_torch(
                                    l_part, gp[mi], torch.ones(mi.numel(), device=device, dtype=torch.bool), sp_t, sa_t
                                )
                                apply_copy_snps_window_torch(
                                    r_part, rp_sub[mc], torch.zeros(mi.numel(), device=device, dtype=torch.bool), sp_t, sa_t
                                )
                                left[mi] = l_part
                                right[mi] = r_part

                    # Sparse molecular alterations (SNV/indel/repeat/inversion) — only hits overlapping reads!
                    if has_special:
                        l_np = left.cpu().numpy()
                        r_np = right.cpu().numpy()
                        gp_np = gp.cpu().numpy()
                        fl_np = fl.cpu().numpy()
                        sb_np = sb.cpu().numpy()
                        cid_np = cid.cpu().numpy()
                        for c_idx, c in enumerate(contribs):
                            if not (c.mutations or c.repeats or c.inversions or c.haplotype_overlay is not None):
                                continue
                            sub = np.nonzero(cid_np == c_idx)[0]
                            if len(sub) == 0:
                                continue
                            ls, rs = apply_condition_alterations_np(
                                l_np[sub], r_np[sub], gp_np[sub], fl_np[sub], sb_np[sub],
                                c, self.genome, rl, rng_alt,
                            )
                            if c.haplotype_overlay is not None:
                                ls, rs = _apply_contributor_overlay_np(
                                    ls, rs, gp_np[sub], fl_np[sub], sb_np[sub], c, self.genome
                                )
                            l_np[sub], r_np[sub] = ls, rs
                        left = torch.from_numpy(l_np).to(device)
                        right = torch.from_numpy(r_np).to(device)

                    # Adapter read-through when frag_len < read_len
                    beyond = r_idx.unsqueeze(0) >= fl.unsqueeze(1)
                    if beyond.any():
                        ad_i = (r_idx.unsqueeze(0) - fl.unsqueeze(1)).clamp(0, rl - 1)
                        left = torch.where(beyond, adapter1[ad_i], left)
                        right = torch.where(beyond, adapter2[ad_i], right)

                    r1 = torch.where(st.unsqueeze(1), left, right)
                    r2 = torch.where(st.unsqueeze(1), right, left) if paired else None

                # Pericentromeric / KI/GL repeat pool + GRCh38 MAPQ==0 pool injection (under exact acceptance!)
                def _diverge_tensor_gpu(seq_r, div_rate: float):
                    if div_rate <= 0.0 or seq_r.numel() == 0:
                        return seq_r
                    dm = (torch.rand(seq_r.shape, device=device, generator=gen) < div_rate) & (seq_r < 4)
                    if dm.any():
                        ud = torch.rand(seq_r.shape, device=device, generator=gen)
                        sl = seq_r.long()
                        alt_d = torch.where(
                            ud < 0.67,
                            ti_lut[sl],
                            torch.where(ud < 0.835, tv1_lut[sl], tv2_lut[sl]),
                        )
                        seq_r = torch.where(dm, alt_d, seq_r)
                    return seq_r

                def _apply_pool_gpu(
                    r1_t, r2_t, pool_gpu, cdf_gpu, rate: float, div_rate: float = 0.0, exclude_mask=None, label: str = "pool",
                    rm_gpu=None, cdf_rm_gpu=None, mask_override=None,
                ):
                    nonlocal n_unscored_gpu
                    if pool_gpu is None or rate <= 0.0:
                        return r1_t, r2_t, None
                    mask = mask_override if mask_override is not None else (torch.rand(n, device=device, generator=gen) < rate)
                    if exclude_mask is not None:
                        mask = mask & (~exclude_mask)
                    if not mask.any():
                        return r1_t, r2_t, mask
                    idx_r = torch.nonzero(mask, as_tuple=False).squeeze(1)
                    k_r = int(idx_r.numel())
                    n_rep, l_rep = pool_gpu.shape

                    if acc_spec_gpu is None:
                        if cdf_gpu is not None:
                            p_idx = torch.searchsorted(
                                cdf_gpu, torch.rand(k_r, device=device, generator=gen), right=True
                            ).clamp(max=n_rep - 1)
                        else:
                            p_idx = torch.randint(0, n_rep, (k_r,), device=device, generator=gen)
                        st_r = torch.rand(k_r, device=device, generator=gen) < 0.5
                        if r2_t is not None:
                            fl_r = fl[idx_r].clamp(min=rl, max=l_rep)
                            max_off = (l_rep - fl_r + 1).clamp(min=1)
                            off_r = torch.floor(
                                torch.rand(k_r, device=device, generator=gen) * max_off.float()
                            ).to(torch.long)
                            pos_l = off_r.unsqueeze(1) + r_idx.unsqueeze(0)
                            pos_r = (off_r + fl_r - 1).unsqueeze(1) - r_idx.unsqueeze(0)
                            left_r = pool_gpu[p_idx.unsqueeze(1), pos_l]
                            right_r = comp_lut[pool_gpu[p_idx.unsqueeze(1), pos_r].long()]
                            r1_rep = torch.where(st_r.unsqueeze(1), left_r, right_r)
                            r2_rep = torch.where(st_r.unsqueeze(1), right_r, left_r)
                        else:
                            max_off = max(1, l_rep - rl + 1)
                            off_r = torch.randint(0, max_off, (k_r,), device=device, generator=gen)
                            pos_l = off_r.unsqueeze(1) + r_idx.unsqueeze(0)
                            pos_r = (off_r + rl - 1).unsqueeze(1) - r_idx.unsqueeze(0)
                            left_r = pool_gpu[p_idx.unsqueeze(1), pos_l]
                            right_r = comp_lut[pool_gpu[p_idx.unsqueeze(1), pos_r].long()]
                            r1_rep = torch.where(st_r.unsqueeze(1), left_r, right_r)
                            r2_rep = None

                        if div_rate > 0.0:
                            r1_rep = _diverge_tensor_gpu(r1_rep, div_rate)
                            if r2_rep is not None:
                                r2_rep = _diverge_tensor_gpu(r2_rep, div_rate)

                        r1_t[idx_r] = r1_rep
                        if r2_t is not None and r2_rep is not None:
                            r2_t[idx_r] = r2_rep
                        n_unscored_gpu += k_r
                        return r1_t, r2_t, mask

                    # Exact per-row max proposal on GPU with Stage-1/Stage-2 early-exit & pre-fused scoring
                    if rm_gpu is not None and r2_t is None and div_rate == 0.0:
                        r1_t[idx_r] = _sample_pool_rm_se_gpu(k_r, pool_gpu, rm_gpu, cdf_rm_gpu, label)
                        return r1_t, r2_t, mask

                    # Exact GPU rejection loop over pool windows (zero unscored reads!)
                    batch_p = min(500_000, max(32_768, k_r * 20))
                    if max_loops_cfg_gpu is not None:
                        max_lp = max(1, int(max_loops_cfg_gpu))
                    else:
                        max_lp = max(800, int(math.ceil(k_r / max(batch_p * 0.0005, 1.0))))
                    fl_pool_t = fl[idx_r].clamp(min=rl, max=l_rep) if r2_t is not None else None
                    max_off_se = max(1, l_rep - rl + 1)
                    k_valid_p = min(acc_spec_gpu.k_valid, rl)
                    acc_r1_t, acc_r2_t = [], []
                    have_p = 0
                    loops_p = 0

                    while have_p < k_r and loops_p < max_lp:
                        loops_p += 1
                        if cdf_gpu is not None:
                            p_idx = torch.searchsorted(
                                cdf_gpu, torch.rand(batch_p, device=device, generator=gen), right=True
                            ).clamp(max=n_rep - 1)
                        else:
                            p_idx = torch.randint(0, n_rep, (batch_p,), device=device, generator=gen)
                        st_r = torch.rand(batch_p, device=device, generator=gen) < 0.5
                        if r2_t is not None:
                            assert fl_pool_t is not None
                            fl_c = fl_pool_t[torch.randint(0, k_r, (batch_p,), device=device, generator=gen)]
                            max_off = (l_rep - fl_c + 1).clamp(min=1)
                            off_r = torch.floor(
                                torch.rand(batch_p, device=device, generator=gen) * max_off.float()
                            ).to(torch.long)
                            end_r = off_r + fl_c - 1
                        else:
                            off_r = torch.randint(0, max_off_se, (batch_p,), device=device, generator=gen)
                            end_r = off_r + rl - 1

                        if p1_lut_gpu is not None and k_idx_gpu is not None:
                            l_k = pool_gpu[p_idx.unsqueeze(1), off_r.unsqueeze(1) + k_idx_gpu.unsqueeze(0)]
                            r_k = comp_lut[pool_gpu[p_idx.unsqueeze(1), end_r.unsqueeze(1) - k_idx_gpu.unsqueeze(0)].long()]
                            b_k = torch.where(st_r.unsqueeze(1), l_k, r_k)
                            if div_rate > 0.0:
                                b_k = _diverge_tensor_gpu(b_k, div_rate)
                            no_n = (b_k < 4).all(dim=1)
                            if not no_n.any():
                                continue
                            p_idx, st_r, off_r, end_r, b_k = p_idx[no_n], st_r[no_n], off_r[no_n], end_r[no_n], b_k[no_n]
                            ke = _encode_endk_torch(b_k, k_end_gpu)
                            m1 = torch.rand(p_idx.numel(), device=device, generator=gen) < p1_lut_gpu[ke]
                            if not m1.any():
                                continue
                            p_idx, st_r, off_r, end_r, b_k, ke = p_idx[m1], st_r[m1], off_r[m1], end_r[m1], b_k[m1], ke[m1]
                        else:
                            b_k = None
                            ke = None

                        pos_l = off_r.unsqueeze(1) + r_idx.unsqueeze(0)
                        pos_r = end_r.unsqueeze(1) - r_idx.unsqueeze(0)
                        left_s = pool_gpu[p_idx.unsqueeze(1), pos_l]
                        right_s = comp_lut[pool_gpu[p_idx.unsqueeze(1), pos_r].long()]
                        r1_s = torch.where(st_r.unsqueeze(1), left_s, right_s)
                        r2_s = torch.where(st_r.unsqueeze(1), right_s, left_s) if r2_t is not None else None
                        if div_rate > 0.0:
                            if b_k is not None and k_end_gpu > 0:
                                r1_s = r1_s.clone()
                                r1_s[:, :k_end_gpu] = b_k
                                r1_s[:, k_end_gpu:] = _diverge_tensor_gpu(r1_s[:, k_end_gpu:], div_rate)
                            else:
                                r1_s = _diverge_tensor_gpu(r1_s, div_rate)
                            if r2_s is not None:
                                r2_s = _diverge_tensor_gpu(r2_s, div_rate)

                        ok_acgt = (r1_s[:, :k_valid_p] < 4).all(dim=1)
                        if not ok_acgt.any():
                            continue
                        r1_s = r1_s[ok_acgt]
                        if r2_s is not None:
                            r2_s = r2_s[ok_acgt]
                        if ke is not None:
                            ke = ke[ok_acgt]

                        if w_comp_gpu is not None or acc_spec_gpu.has_flank:
                            if comp_scale_gpu is not None and ke is not None:
                                w_tail = torch.ones(r1_s.shape[0], device=device, dtype=torch.float32)
                                if w_comp_gpu is not None:
                                    gb, cb = _comp_bin_torch(r1_s, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                                    w_tail = w_tail * w_comp_gpu[gb, cb]
                                if acc_spec_gpu.has_flank:
                                    from .end_model import eval_flank_logw_torch
                                    fl_g = flank_log_gpu[:k_valid_p] if flank_log_gpu is not None else None
                                    fd_g = flank_dn_gpu[: max(0, k_valid_p - 1)] if flank_dn_gpu is not None else None
                                    w_tail = w_tail * torch.exp(
                                        eval_flank_logw_torch(
                                            r1_s[:, :k_valid_p], fl_g, fd_g, k_end=k_end_gpu,
                                            interior_kmer4_t=ik4_gpu, hp_log_t=hp_gpu,
                                        )
                                    )
                                p2 = w_tail * comp_scale_gpu[ke]
                            elif acc_spec_gpu.has_flank:
                                from .end_model import eval_flank_logw_torch
                                fl_g = flank_log_gpu[:k_valid_p] if flank_log_gpu is not None else None
                                fd_g = flank_dn_gpu[: max(0, k_valid_p - 1)] if flank_dn_gpu is not None else None
                                w_tot = torch.exp(
                                    eval_flank_logw_torch(
                                        r1_s[:, :k_valid_p], fl_g, fd_g, k_end=k_end_gpu,
                                        interior_kmer4_t=ik4_gpu, hp_log_t=hp_gpu,
                                    )
                                )
                                if w_comp_gpu is not None:
                                    gb, cb = _comp_bin_torch(r1_s, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                                    w_tot = w_tot * w_comp_gpu[gb, cb]
                                p2 = w_tot / float(acc_spec_gpu.w_max_true)
                            else:
                                assert w_comp_norm_gpu is not None
                                gb, cb = _comp_bin_torch(r1_s, acc_spec_gpu.gc_min, acc_spec_gpu.gc_max, acc_spec_gpu.cpg_max)
                                p2 = w_comp_norm_gpu[gb, cb]
                            m2 = torch.rand(r1_s.shape[0], device=device, generator=gen) < p2
                            if not m2.any():
                                continue
                            r1_s = r1_s[m2]
                            if r2_s is not None:
                                r2_s = r2_s[m2]

                        acc_r1_t.append(r1_s)
                        if r2_s is not None:
                            acc_r2_t.append(r2_s)
                        have_p += int(r1_s.shape[0])

                    if have_p < k_r:
                        raise RuntimeError(
                            f"GPU pool {label!r} rejection sampling exhausted loop budget ({loops_p}/{max_lp} loops): "
                            f"accepted {have_p:,}/{k_r:,}. Refusing to emit unscored pool reads."
                        )
                    r1_t[idx_r] = torch.cat(acc_r1_t, dim=0)[:k_r]
                    if r2_t is not None and acc_r2_t:
                        r2_t[idx_r] = torch.cat(acc_r2_t, dim=0)[:k_r]
                    return r1_t, r2_t, mask

                if rep_r1_all is not None and rep_mask_all is not None:
                    rep_m = rep_mask_all[start:end]
                    if rep_m.any():
                        idx_r = torch.nonzero(rep_m, as_tuple=False).squeeze(1)
                        k_rep_chunk = int(idx_r.numel())
                        r1[idx_r] = rep_r1_all[rep_off : rep_off + k_rep_chunk]
                        rep_off += k_rep_chunk
                else:
                    r1, r2, rep_m = _apply_pool_gpu(
                        r1, r2, rep_pool_gpu, rep_cdf_gpu, rep_rate, div_rate=sat_div_rate, label="repeat_pool",
                        rm_gpu=rep_rm_gpu, cdf_rm_gpu=rep_cdf_rm_gpu,
                        mask_override=(rep_mask_all[start:end] if rep_mask_all is not None else None),
                    )
                if lmq_r1_all is not None and lmq_mask_all is not None:
                    lmq_m = lmq_mask_all[start:end]
                    if lmq_m.any():
                        idx_l = torch.nonzero(lmq_m, as_tuple=False).squeeze(1)
                        k_lmq_chunk = int(idx_l.numel())
                        r1[idx_l] = lmq_r1_all[lmq_off : lmq_off + k_lmq_chunk]
                        lmq_off += k_lmq_chunk
                else:
                    r1, r2, _ = _apply_pool_gpu(
                        r1, r2, low_mapq_pool_gpu, low_mapq_cdf_gpu, low_mapq_rate, div_rate=0.0, exclude_mask=rep_m, label="low_mapq_pool",
                        rm_gpu=lmq_rm_gpu, cdf_rm_gpu=lmq_cdf_rm_gpu,
                    )

                # Vectorized GPU 1-2bp indels (interior [7, rl-4) to preserve full 5' 7-mer 0..6)
                def apply_indels_gpu(seq):
                    if indel_rate <= 0.0 or rl < 15:
                        return seq
                    p_read = 1.0 - (1.0 - indel_rate) ** max(1, rl - 10)
                    m = torch.rand(n, device=device, generator=gen) < p_read
                    if not m.any():
                        return seq
                    idx_i = torch.nonzero(m, as_tuple=False).squeeze(1)
                    k = idx_i.numel()
                    sub = seq[idx_i]
                    is_del = torch.rand(k, device=device, generator=gen) < 0.5
                    el = torch.where(torch.rand(k, device=device, generator=gen) < 0.82, 1, 2)
                    pos = torch.randint(7, rl - 4, (k,), device=device, generator=gen)
                    # Build shifted source index map for deletions & insertions in one vectorized gather!
                    cols = r_idx.unsqueeze(0)  # [1, rl]
                    p_u = pos.unsqueeze(1)
                    e_u = el.unsqueeze(1)
                    del_src = torch.where(cols >= p_u, (cols + e_u).clamp(max=rl - 1), cols)
                    ins_src = torch.where(cols >= (p_u + e_u), (cols - e_u).clamp(min=0), cols)
                    src_idx = torch.where(is_del.unsqueeze(1), del_src, ins_src)
                    out_sub = torch.gather(sub, 1, src_idx)
                    # Fill newly introduced deletion tail or insertion interior bases randomly
                    need_rand = torch.where(
                        is_del.unsqueeze(1),
                        cols >= (rl - e_u),
                        (cols >= p_u) & (cols < (p_u + e_u)),
                    )
                    rand_b = torch.randint(0, 4, (k, rl), device=device, generator=gen, dtype=torch.uint8)
                    seq[idx_i] = torch.where(need_rand, rand_b, out_sub)
                    return seq

                r1 = apply_indels_gpu(r1)
                if r2 is not None:
                    r2 = apply_indels_gpu(r2)

                # Realistic 3' soft-clip tail on GPU (CpG-depleted human Markov-1 divergence, selected rows only)
                def apply_softclip_gpu(seq):
                    if softclip_rate <= 0.0 or rl < 20:
                        return seq, None
                    m = torch.rand(n, device=device, generator=gen) < softclip_rate
                    if not m.any():
                        return seq, None
                    idx_sc = torch.nonzero(m, as_tuple=False).squeeze(1)
                    k_sc = idx_sc.numel()
                    max_sc = max(6, min(rl - 15, int(rl * 0.28)))
                    min_start = 52 if rl >= 75 else max(34, rl - max_sc)
                    max_len = max(6, min(max_sc, rl - min_start) + 1)
                    sc_lens = torch.randint(5, max_len, (k_sc,), device=device, generator=gen)
                    starts = rl - sc_lens
                    sc_sub_mask = r_idx.unsqueeze(0) >= starts.unsqueeze(1)
                    rep_b = _rand_human_dinuc_gpu(
                        k_sc, rl, device, gen, cond_cdf_t=dinuc_cdf_gpu, cond4_cdf_t=dinuc4_cdf_gpu
                    )
                    seq[idx_sc] = torch.where(sc_sub_mask, rep_b, seq[idx_sc])
                    sc_mask = torch.zeros((n, rl), device=device, dtype=torch.bool)
                    sc_mask[idx_sc] = sc_sub_mask
                    return seq, sc_mask

                r1, sc1_mask = apply_softclip_gpu(r1)
                r2, sc2_mask = apply_softclip_gpu(r2) if r2 is not None else (None, None)

                pg1_mask = None
                pg2_mask = None
                if polyg_rate > 0.0:
                    pg_m = torch.rand(n, device=device, generator=gen) < polyg_rate
                    if pg_m.any():
                        if polyg_mode == "full":
                            if acc_spec_gpu is not None:
                                g50 = np.full((1, max(50, rl)), 2, dtype=np.uint8)
                                if float(_eval_exact_weight_np(g50, acc_spec_gpu)[0]) <= 0.0:
                                    raise RuntimeError(
                                        "polyg_mode='full' (all-G) has zero acceptance weight under exact end/composition table; "
                                        "refusing to emit unscored poly-G reads."
                                    )
                            else:
                                n_unscored_gpu += int(pg_m.sum().item())
                            r1[pg_m, :] = 2
                            if r2 is not None:
                                r2[pg_m, :] = 2
                        else:
                            lo_pg = (
                                max(50, rl // 2)
                                if (polyg_early_rate > 0.0 and rl > 54)
                                else max(k_end_gpu if acc_spec_gpu is not None else 1, rl // 2)
                            )
                            hi_pg = max(lo_pg + 1, rl - 4)
                            p_starts = torch.randint(lo_pg, hi_pg, (n,), device=device, generator=gen)
                            if acc_spec_gpu is not None and (acc_spec_gpu.w_comp is not None or acc_spec_gpu.has_flank):
                                # Vectorized exact batch re-acceptance for poly-G tails encroaching into <k_valid
                                kv_pg = min(rl, acc_spec_gpu.k_valid)
                                ps_np = p_starts[pg_m].cpu().numpy()
                                active = np.nonzero(ps_np < kv_pg)[0]
                                if len(active) > 0:
                                    r1_pg_np = r1[pg_m, :kv_pg].cpu().numpy()
                                    rng_pg = np.random.default_rng(seed + start + 31337)
                                    max_try_pg = max(64, int(max_loops_cfg_gpu) if max_loops_cfg_gpu is not None else 256)
                                    pos_grid = np.arange(kv_pg, dtype=np.int64)[None, :]
                                    for _ in range(max_try_pg):
                                        if len(active) == 0:
                                            break
                                        s_act = ps_np[active]
                                        cand = r1_pg_np[active].copy()
                                        cand[pos_grid >= s_act[:, None]] = 2
                                        w_c = _eval_exact_weight_np(cand, acc_spec_gpu)
                                        acc_ok = (w_c > 0.0) & (rng_pg.random(len(active)) < (w_c / acc_spec_gpu.w_max_true))
                                        active = active[~acc_ok]
                                        if len(active) == 0:
                                            break
                                        s_new = rng_pg.integers(lo_pg, hi_pg, size=len(active))
                                        ps_np[active] = s_new
                                        active = active[s_new < kv_pg]
                                    if len(active) > 0:
                                        raise RuntimeError(
                                            "GPU Poly-G tail rejection sampling exhausted loop budget; refusing unscored read."
                                        )
                                    p_starts[pg_m] = torch.from_numpy(ps_np).to(device=device, dtype=torch.long)
                            pg1_mask = pg_m.unsqueeze(1) & (r_idx.unsqueeze(0) >= p_starts.unsqueeze(1))
                            r1 = torch.where(pg1_mask, torch.tensor(2, device=device, dtype=torch.uint8), r1)
                            if r2 is not None:
                                pg2_mask = pg1_mask
                                r2 = torch.where(pg2_mask, torch.tensor(2, device=device, dtype=torch.uint8), r2)

                if polyg_early_rate > 0.0:
                    ep_m = torch.rand(n, device=device, generator=gen) < polyg_early_rate
                    if ep_m.any():
                        idx_ep = torch.nonzero(ep_m, as_tuple=False).squeeze(1)
                        k_ep = int(idx_ep.numel())
                        rng_ep = np.random.default_rng(seed + start + 61337)
                        ep_seqs, ep_s, ep_unsc = _sample_polyg_early_np(
                            k_ep, rl, polyg_early_probs, acc_spec_gpu, rng_ep,
                            max_loops_cfg=max_loops_cfg_gpu, mode=polyg_early_mode,
                            w_max_local=polyg_early_w_max_gpu,
                        )
                        n_unscored_gpu += int(ep_unsc)
                        ep_t = torch.from_numpy(ep_seqs).to(device=device, dtype=torch.uint8)
                        ep_s_t = torch.from_numpy(ep_s).to(device=device, dtype=torch.long)
                        r1[idx_ep] = ep_t
                        ep_sub_m = r_idx.unsqueeze(0) >= ep_s_t.unsqueeze(1)
                        if pg1_mask is None:
                            pg1_mask = torch.zeros((n, rl), device=device, dtype=torch.bool)
                        pg1_mask[idx_ep] = ep_sub_m
                        if r2 is not None:
                            r2[idx_ep] = ep_t
                            if pg2_mask is None:
                                pg2_mask = torch.zeros((n, rl), device=device, dtype=torch.bool)
                            pg2_mask[idx_ep] = ep_sub_m

                unmap_m = None
                if unmap_mask_all is not None:
                    unmap_m = unmap_mask_all[start:end]
                    if unmap_m.any():
                        idx_u = torch.nonzero(unmap_m, as_tuple=False).squeeze(1)
                        k_u_chunk = int(idx_u.numel())
                        r1[idx_u] = unmap_r1_all[u_off : u_off + k_u_chunk]
                        if r2 is not None and unmap_r2_all is not None:
                            r2[idx_u] = unmap_r2_all[u_off : u_off + k_u_chunk]
                        u_off += k_u_chunk

                def synth_q_err_gpu(seq, q_mean, err_mult, sc_mask=None, pg_mask=None):
                    low_c = torch.rand(n, 1, device=device, generator=gen) < 0.12
                    shift = torch.where(
                        low_c,
                        -torch.rand(n, 1, device=device, generator=gen) * 7.5,
                        torch.randn(n, 1, device=device, generator=gen) * 1.2,
                    )
                    q_c = q_mean.unsqueeze(0) + shift + torch.randn(n, rl, device=device, generator=gen) * p.q_noise_std
                    q_c[:, 1:] = (1.0 - p.q_ar1_rho) * q_c[:, 1:] + p.q_ar1_rho * q_c[:, :-1]
                    if p.q_glitch_prob > 0.0:
                        dip = torch.rand(n, rl, device=device, generator=gen) < p.q_glitch_prob
                        q_c = torch.where(dip, q_c - 18.0, q_c)
                    if sc_mask is not None:
                        q_c = torch.where(sc_mask, q_c - 10.0, q_c)
                    if unmap_m is not None and unmap_m.any():
                        q_c = torch.where(unmap_m.unsqueeze(1), q_c - 12.0, q_c)
                    q_ph = q_c.round().clamp(2, 40).to(torch.uint8)
                    if pg_mask is not None:
                        q_ph = torch.where(pg_mask, torch.tensor(2, device=device, dtype=torch.uint8), q_ph)
                    p_err = err_mult * torch.pow(10.0, -q_ph.to(torch.float32) / 10.0)
                    ctx_t = None
                    if use_ctx_err_gpu and err_ctx_rate_t is not None and err_ctx_cdf_t is not None:
                        sc_b = seq.clamp(max=3).to(torch.long)
                        prv = torch.cat([sc_b[:, :1], sc_b[:, :-1]], dim=1)
                        nxt = torch.cat([sc_b[:, 1:], sc_b[:, -1:]], dim=1)
                        ctx_t = (prv << 4) | (sc_b << 2) | nxt
                        p_err = p_err * err_ctx_rate_t[ctx_t]
                        if err_pos_rate_t is not None:
                            p_err = p_err * err_pos_rate_t.unsqueeze(0)
                    else:
                        if err_pos_rate_t is not None:
                            p_err = p_err * err_pos_rate_t.unsqueeze(0)
                        if p.ggc_error_boost > 1.0 and rl >= 3:
                            is_ggc = torch.zeros_like(seq, dtype=torch.bool)
                            is_ggc[:, 2:] = (seq[:, :-2] == 2) & (seq[:, 1:-1] == 2) & (seq[:, 2:] == 1)
                            p_err = torch.where(is_ggc, p_err * p.ggc_error_boost, p_err)
                    err = (torch.rand(n, rl, device=device, generator=gen) < p_err) & (seq < 4)
                    if pg_mask is not None:
                        err = err & (~pg_mask)
                    u_sub = torch.rand(n, rl, device=device, generator=gen)
                    if use_ctx_err_gpu and err_ctx_cdf_t is not None and ctx_t is not None:
                        cdf = err_ctx_cdf_t[ctx_t]
                        alt = (
                            (u_sub >= cdf[..., 0]).to(torch.uint8)
                            + (u_sub >= cdf[..., 1]).to(torch.uint8)
                            + (u_sub >= cdf[..., 2]).to(torch.uint8)
                        )
                    else:
                        tv_split = p.transition_prob + 0.5 * (1.0 - p.transition_prob)
                        alt = torch.where(
                            u_sub < p.transition_prob,
                            ti_lut[seq.long()],
                            torch.where(u_sub < tv_split, tv1_lut[seq.long()], tv2_lut[seq.long()]),
                        )
                    return torch.where(err, alt, seq), q_ph, err

                r1_s, r1_q, r1_e = synth_q_err_gpu(r1, q_m1, err_scale_r1, sc1_mask, pg1_mask)
                r2_s, r2_q, r2_e = synth_q_err_gpu(r2, q_m2, err_scale_r2, sc2_mask, pg2_mask) if r2 is not None else (None, None, None)

                if collect_features:
                    if sort_by_coord:
                        r1_feat_parts.append(r1_s[:, :collect_k].clone())
                        st_feat_parts.append(st.clone())
                    else:
                        first_off = (-start) % stride_feat
                        if first_off < n:
                            idx_sel = torch.arange(first_off, n, stride_feat, device=device, dtype=torch.long)
                            r1_feat_parts.append(r1_s[idx_sel, :collect_k].clone())
                            st_feat_parts.append(st[idx_sel].clone())
                    continue

                if start == 0:
                    stats["r1_mean_q"] = round(float(r1_q.float().mean().cpu()), 3)
                    stats["r1_error_rate"] = round(float(r1_e.float().mean().cpu()), 6)
                    stats["r1_mean_gc"] = round(float(((r1_s == 1) | (r1_s == 2)).float().mean().cpu()), 4)
                    if r2_q is not None:
                        stats["r2_mean_q"] = round(float(r2_q.float().mean().cpu()), 3)
                        stats["r2_error_rate"] = round(float(r2_e.float().mean().cpu()), 6)

                ids = torch.arange(start, end, device=device, dtype=torch.long)
                digits = ((ids.unsqueeze(1) // powers9.unsqueeze(0)) % 10 + 48).to(torch.uint8)

                def pack_gpu(seq_b, q_ph):
                    buf = torch.empty((n, rec_len), device=device, dtype=torch.uint8)
                    buf[:, :hlen] = hdr_gpu
                    buf[:, hlen : hlen + 9] = digits
                    p0 = hlen + 9
                    buf[:, p0] = 10
                    buf[:, p0 + 1 : p0 + 1 + rl] = base_ascii[seq_b.long()]
                    p1 = p0 + 1 + rl
                    buf[:, p1] = 10
                    buf[:, p1 + 1] = 43
                    buf[:, p1 + 2] = 10
                    buf[:, p1 + 3 : p1 + 3 + rl] = q_ph + 33
                    buf[:, -1] = 10
                    return buf.cpu().numpy().tobytes()

                if compress:
                    gz1_futs.append(pool.submit(_compress_gzip_chunk, pack_gpu(r1_s, r1_q)))
                    if r2_s is not None:
                        gz2_futs.append(pool.submit(_compress_gzip_chunk, pack_gpu(r2_s, r2_q)))
                else:
                    b1_raw = pack_gpu(r1_s, r1_q)
                    b2_raw = pack_gpu(r2_s, r2_q) if (r2_s is not None and f2_raw is not None) else None

                    def _write_hash_raw(b1, b2):
                        f1_raw.write(b1)
                        h1_raw.update(b1)
                        if b2 is not None:
                            f2_raw.write(b2)
                            h2_raw.update(b2)

                    raw_io_futs.append(raw_io_pool.submit(_write_hash_raw, b1_raw, b2_raw))

                if truth_path is not None:
                    gp_c = gp.cpu().numpy()
                    fl_c = fl.cpu().numpy()
                    st_c = st.cpu().numpy()
                    cid_c = cid.cpu().numpy()

                    def build_truth(s0, g_arr, f_arr, st_arr, ci_arr):
                        cidx, loc = self.genome.locate(g_arr)
                        cn = self.genome.names
                        rn = [c.name for c in contribs]
                        txt = "".join(
                            f"{s0 + i}\t{cn[cidx[i]]}\t{loc[i]}\t{f_arr[i]}\t{'+' if st_arr[i] else '-'}\t{rn[ci_arr[i]]}\n"
                            for i in range(len(g_arr))
                        )
                        raw_t = txt.encode("ascii")
                        return _compress_gzip_chunk(raw_t) if compress else raw_t

                    if compress:
                        tr_futs.append(pool.submit(build_truth, start, gp_c, fl_c, st_c, cid_c))
                    else:
                        ft_raw.write(build_truth(start, gp_c, fl_c, st_c, cid_c))

            if raw_io_futs:
                for fut in raw_io_futs:
                    fut.result()
                stats["r1_sha256"] = h1_raw.hexdigest()
                if h2_raw is not None:
                    stats["r2_sha256"] = h2_raw.hexdigest()

            if write_files and compress and r1_path is not None:
                with open(r1_path, "wb") as f1:
                    for fut in gz1_futs:
                        f1.write(fut.result())
                if r2_path is not None:
                    with open(r2_path, "wb") as f2:
                        for fut in gz2_futs:
                            f2.write(fut.result())
                if truth_path is not None:
                    hdr_t = _compress_gzip_chunk(b"read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n")
                    with open(truth_path, "wb") as ft:
                        ft.write(hdr_t)
                        for fut in tr_futs:
                            ft.write(fut.result())

        if collect_features:
            from .fast_features import compute_feature_vector_torch

            with torch.inference_mode():
                r1_sub = torch.cat(r1_feat_parts, dim=0)
                st_sub = torch.cat(st_feat_parts, dim=0)
                if sort_by_coord:
                    # gpos_all is monotonically ordered by (chrom_id, pos0)
                    order_t = torch.argsort(gpos_all, stable=True)
                    sel_t = order_t[::stride_feat]
                    r1_sub = r1_sub[sel_t]
                    st_sub = st_sub[sel_t]
                valid_t = (r1_sub < 4).all(dim=1)
                r1_v = r1_sub[valid_t]
                st_v = st_sub[valid_t]
                if int(r1_v.shape[0]) > int(collect_max_reads):
                    r1_v = r1_v[: int(collect_max_reads)]
                    st_v = st_v[: int(collect_max_reads)]
                n_v = int(r1_v.shape[0])
                feat862 = compute_feature_vector_torch(r1_v, k=collect_k)
                idx_200 = torch.from_numpy(
                    np.linspace(0, n_v - 1, min(200_000, n_v), dtype=np.int64)
                ).to(device=device)
                dup32_200k = float(compute_feature_vector_torch(r1_v[idx_200], k=collect_k)[861])
                feat_out: Dict[str, Any] = {
                    "n_total": int(n_fragments),
                    "n_used_500k": n_v,
                    "stride_500k": int(stride_feat),
                    "feat862": feat862,
                    "dup32_500k": float(feat862[861]),
                    "dup32_200k_gw": dup32_200k,
                    "plus_strand_frac": float(st_v.float().mean().item()) if n_v > 0 else float("nan"),
                    "n_unscored_reads": int(n_unscored_gpu),
                }
                if compute_strand_split and bool(st_v.any().item()) and bool((~st_v).any().item()):
                    feat_out["feat862_plus"] = compute_feature_vector_torch(r1_v[st_v], k=collect_k)
                    feat_out["feat862_minus"] = compute_feature_vector_torch(r1_v[~st_v], k=collect_k)
                return feat_out

        stats["n_unscored_reads"] = int(n_unscored_gpu)
        return stats

    def _run_cpu_fastq(
        self,
        n_fragments: int,
        contribs: List[ContributorSpec],
        counts: List[int],
        dosages: List[_ExactDosageSampler],
        theta_sample: np.ndarray,
        dup_rate: float,
        hooks: ConditionHooks,
        seed: int,
        r1_path: Path,
        r2_path: Optional[Path],
        truth_path: Optional[Path],
        workers: Optional[int],
        chunk_size: int,
        bin_scales: Optional[Dict[str, np.ndarray]] = None,
        q_delta_r1: float = 0.0,
        q_delta_r2: float = 0.0,
        compress: bool = True,
        qc_latents: Optional[Dict[str, Any]] = None,
        phys_tilts: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = self.profile
        qc = qc_latents or {}
        rng = np.random.default_rng(seed + 17)

        n_workers = workers if workers is not None else min(16, max(1, (os.cpu_count() or 4) // 2))
        use_mp = n_workers > 1 and n_fragments >= 100_000 and self.genome.npy_path is not None and self.genome.npy_path.exists()

        seq_indel_rate = float(qc.get("seq_indel_rate", getattr(p, "seq_indel_rate", 0.0)))
        rep_w_eff = (
            phys_tilts["repeat_pool_weights"]
            if (phys_tilts is not None and phys_tilts.get("repeat_pool_weights") is not None)
            else getattr(p, "repeat_pool_weights", None)
        )
        cfg_dict = {
            "read_length": p.read_length,
            "paired": p.paired,
            "seed": seed,
            "contributors": contribs,
            "profile": p,
            "hooks": hooks,
            "theta_sample": theta_sample,
            "phys_tilts": phys_tilts,
            "dup_rate": dup_rate,
            "bin_scales": bin_scales,
            "snp_rate": p.germline_haploid_snp_rate,
            "indel_rate": float(getattr(p, "germline_indel_rate", 0.0)) + seq_indel_rate,
            "softclip_3p_rate": float(qc.get("softclip_3p_rate", getattr(p, "softclip_3p_rate", 0.0))),
            "unmapped_rate": float(qc.get("unmapped_rate", getattr(p, "unmapped_rate", 0.0))),
            "repeat_pool": getattr(p, "repeat_pool", None),
            "repeat_pool_weights": rep_w_eff,
            "repeat_pool_rate": float(qc.get("repeat_pool_rate", getattr(p, "repeat_pool_rate", 0.0))),
            "low_mapq_pool": getattr(p, "low_mapq_pool", None),
            "low_mapq_weights": getattr(p, "low_mapq_weights", None),
            "low_mapq_rate": float(qc.get("low_mapq_rate", getattr(p, "low_mapq_rate", 0.0))),
            "pileup_rate": float(qc.get("pileup_rate", getattr(p, "pileup_rate", 0.0))),
            "satellite_divergence_rate": float(getattr(p, "satellite_divergence_rate", 0.0)),
            "compress": bool(compress),
            "adapter1": p.adapter1[: p.read_length],
            "adapter2": p.adapter2[: p.read_length],
            "polyg_rate": float(qc.get("polyg_rate", getattr(p, "polyg_rate", 0.0))),
            "polyg_mode": str(getattr(p, "polyg_mode", "tail")),
            "polyg_early_rate": float(qc.get("polyg_early_rate", getattr(p, "polyg_early_rate", 0.0))),
            "polyg_early_mode": _resolve_polyg_early_probs(p, qc)[0],
            "polyg_early_start_probs": _resolve_polyg_early_probs(p, qc)[1],
            "transition_prob": p.transition_prob,
            "ggc_error_boost": p.ggc_error_boost,
            "err_ctx_rate": getattr(p, "err_ctx_rate", None),
            "err_pos_rate": getattr(p, "err_pos_rate", None),
            "err_ctx_sub_cdf": getattr(p, "err_ctx_sub_cdf", None),
            "q_ar1_rho": p.q_ar1_rho,
            "q_noise_std": p.q_noise_std,
            "q_glitch_prob": p.q_glitch_prob,
            "q_mean_r1": (p.q_mean_r1[: p.read_length] + q_delta_r1).astype(np.float32),
            "q_mean_r2": (p.q_mean_r2[: p.read_length] + q_delta_r2).astype(np.float32),
            "err_scale_r1": float(qc.get("err_scale_r1", p.err_scale_r1)),
            "err_scale_r2": float(qc.get("err_scale_r2", p.err_scale_r2)),
            "header_prefix": p.header_prefix,
            "write_truth": truth_path is not None,
        }

        if use_mp:
            # Fully parallel planning + rendering + gzip inside worker processes!
            n_chunks = max(n_workers * 2, (n_fragments + chunk_size - 1) // chunk_size)
            per_chunk = n_fragments // n_chunks
            rem = n_fragments - per_chunk * n_chunks
            mp_tasks = []
            s0 = 0
            for cid_blk in range(n_chunks):
                nc = per_chunk + (1 if cid_blk < rem else 0)
                if nc > 0:
                    mp_tasks.append((cid_blk, s0, nc, seed + (cid_blk + 1) * 104729))
                    s0 += nc
            meta_dict = {
                "names": self.genome.names,
                "lengths": self.genome.lengths.tolist(),
                "offsets": self.genome.offsets.tolist(),
                "source": self.genome.source,
                "sha256": self.genome.sha256,
            }
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_cpu_worker_init,
                initargs=(str(self.genome.npy_path), meta_dict, cfg_dict),
            ) as ex:
                mp_res = list(ex.map(_cpu_worker_plan_render_and_gz, mp_tasks))
            mp_res.sort(key=lambda r: r[0])
            mean_fl = float(np.mean([r[4] for r in mp_res]))
            std_fl = float(np.sqrt(np.mean([r[5] for r in mp_res])))
            stats: Dict[str, Any] = {
                "mean_fragment_length": round(mean_fl, 2),
                "std_fragment_length": round(std_fl, 2),
                "n_unscored_reads": int(sum(r[6] for r in mp_res)),
            }
            results = [(r[0], r[1], r[2], r[3]) for r in mp_res]
        else:
            # Single-process CPU path (for small samples or in-memory synthetic genomes)
            max_hap = (
                4
                if any(int(c.haplotype_slot) >= 2 for c in contribs)
                else (
                    3
                    if any(int(c.haplotype_slot) == 1 or any(u.origin == "paternal" for u in c.upd_intervals) for c in contribs)
                    else 2
                )
            )
            hap_table = SampleHaplotypeTable(self.genome, seed, p.germline_haploid_snp_rate, n_haplotypes=max_hap)
            hap_by_c = [hap_table.copy_tables_for_contributor(c, self.genome) for c in contribs]
            cfg_dict["_hap_copies_by_contrib"] = hap_by_c

            gp_list, fl_list, st_list, cid_list, sb_list = [], [], [], [], []
            for idx, (c, cnt, d) in enumerate(zip(contribs, counts, dosages)):
                if cnt <= 0:
                    continue
                gp, fl, st, sb = self._plan_contributor_np(
                    cnt, d, theta_sample, p.e2_cap, c, dup_rate,
                    np.random.default_rng(seed + idx * 7919), hooks.focus_regions,
                    pileup_rate=cfg_dict["pileup_rate"],
                    hap_copies=hap_by_c[idx],
                    phys_tilts=phys_tilts,
                )
                gp_list.append(gp)
                fl_list.append(fl)
                st_list.append(st)
                cid_list.append(np.full(len(gp), idx, dtype=np.int32))
                sb_list.append(sb)

            gpos_all = np.concatenate(gp_list)
            fl_all = np.concatenate(fl_list)
            st_all = np.concatenate(st_list)
            cid_all = np.concatenate(cid_list)
            sb_all = np.concatenate(sb_list)

            perm = rng.permutation(len(gpos_all))
            gpos_all, fl_all, st_all, cid_all, sb_all = (
                gpos_all[perm], fl_all[perm], st_all[perm], cid_all[perm], sb_all[perm],
            )
            eff_chunk = min(chunk_size, max(8192, n_fragments))
            tasks = []
            cid_blk = 0
            for s0 in range(0, n_fragments, eff_chunk):
                e0 = min(n_fragments, s0 + eff_chunk)
                tasks.append((cid_blk, s0, gpos_all[s0:e0], fl_all[s0:e0], st_all[s0:e0], cid_all[s0:e0], sb_all[s0:e0]))
                cid_blk += 1
            local_counters: Dict[str, int] = {"n_unscored_reads": 0}
            cfg_dict["_counters"] = local_counters
            global _CPU_W_GENOME, _CPU_W_CFG
            _CPU_W_GENOME = self.genome
            _CPU_W_CFG = cfg_dict
            results = [_cpu_worker_render_and_gz(t) for t in tasks]
            stats = {
                "mean_fragment_length": round(float(fl_all.mean()), 2),
                "std_fragment_length": round(float(fl_all.std()), 2),
                "n_unscored_reads": int(local_counters["n_unscored_reads"]),
            }

        results.sort(key=lambda r: r[0])
        with open(r1_path, "wb") as f1:
            for _, gz1, _, _ in results:
                f1.write(gz1)
        if r2_path is not None:
            with open(r2_path, "wb") as f2:
                for _, _, gz2, _ in results:
                    if gz2 is not None:
                        f2.write(gz2)
        if truth_path is not None:
            hdr_raw = b"read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n"
            hdr_t = _compress_gzip_chunk(hdr_raw) if compress else hdr_raw
            with open(truth_path, "wb") as ft:
                ft.write(hdr_t)
                for _, _, _, tgz in results:
                    if tgz is not None:
                        ft.write(tgz)

        return stats

    def generate_fragments(
        self,
        n_fragments: int,
        hooks: Optional[ConditionHooks] = None,
        seed: int = 42,
        enable_latents: bool = False,
        fragment_lengths: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        phys_tilts_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate `n_fragments` in memory (returns full fragment DNA strings, coordinates,
        lengths, strands, contributors, R1/R2 arrays, and Phred quality arrays).
        Ideal for unit tests, downstream analytics, and direct Python workflows.
        """
        if hooks is None:
            hooks = ConditionHooks.euploid()
        hooks.validate()
        contribs = self._prepare_maternal_carriers(hooks)
        counts = self._allocate_counts(n_fragments, contribs)
        rng = np.random.default_rng(seed)
        phys_tilts = (
            phys_tilts_override
            if phys_tilts_override is not None
            else self.profile.sample_physical_latents(rng, enable_latents=enable_latents)
        )
        if phys_tilts is not None:
            theta_sample = self.profile.theta.copy()
            dup_rate = float(phys_tilts["qc_latents"]["dup_mean"])
        else:
            theta_sample, dup_rate = self.profile.sample_cohort_theta(rng, enable_latents=enable_latents)
        bin_scales = self.profile.sample_bin_scales(rng, enable_latents=enable_latents)
        # Maternal cfDNA is always XX regardless of fetal sex, so maternal chrY cross-mapping applies to both sexes
        female_floor = self.profile.female_chry_floor
        dosages = [
            _ExactDosageSampler(
                self.genome, c, self.profile, female_chry_floor=female_floor, bin_scale_by_contig=bin_scales
            )
            for c in contribs
        ]

        max_hap = (
            4
            if any(int(c.haplotype_slot) >= 2 for c in contribs)
            else (
                3
                if any(int(c.haplotype_slot) == 1 or any(u.origin == "paternal" for u in c.upd_intervals) for c in contribs)
                else 2
            )
        )
        hap_table = SampleHaplotypeTable(self.genome, seed, self.profile.germline_haploid_snp_rate, n_haplotypes=max_hap)
        hap_by_c = [hap_table.copy_tables_for_contributor(c, self.genome) for c in contribs]
        hap_by_c_gpu = (
            [hap_table.copy_tables_torch(c, self.genome, self.device) for c in contribs]
            if self.backend == "cuda"
            else None
        )

        gp_list, fl_list, st_list, cid_list, sb_list = [], [], [], [], []
        for idx, (c, cnt, d) in enumerate(zip(contribs, counts, dosages)):
            if cnt <= 0:
                continue
            if self.backend == "cuda":
                assert hap_by_c_gpu is not None
                gp, fl, st, sb = self._plan_contributor_torch(
                    cnt, d, theta_sample, self.profile.e2_cap, c, dup_rate, seed + idx * 7919, hooks.focus_regions,
                    hap_copies=hap_by_c_gpu[idx],
                    phys_tilts=phys_tilts,
                )
                gp_list.append(gp.cpu().numpy())
                fl_list.append(fl.cpu().numpy())
                st_list.append(st.cpu().numpy())
                sb_list.append(sb.cpu().numpy())
            else:
                gp, fl, st, sb = self._plan_contributor_np(
                    cnt, d, theta_sample, self.profile.e2_cap, c, dup_rate,
                    np.random.default_rng(seed + idx * 7919), hooks.focus_regions,
                    hap_copies=hap_by_c[idx],
                    phys_tilts=phys_tilts,
                )
                gp_list.append(gp)
                fl_list.append(fl)
                st_list.append(st)
                sb_list.append(sb)
            cid_list.append(np.full(cnt, idx, dtype=np.int32))

        gpos = np.concatenate(gp_list)
        fl = np.concatenate(fl_list)
        st = np.concatenate(st_list)
        cid = np.concatenate(cid_list)
        sb = np.concatenate(sb_list)

        perm = rng.permutation(len(gpos))
        gpos, fl, st, cid, sb = gpos[perm], fl[perm], st[perm], cid[perm], sb[perm]

        if fragment_lengths is not None:
            fl_old = fl
            if isinstance(fragment_lengths, int):
                fl_new = np.full(n_fragments, fragment_lengths, dtype=np.int64)
            else:
                fl_arr = np.asarray(fragment_lengths, dtype=np.int64)
                if len(fl_arr) != n_fragments:
                    raise ValueError(f"fragment_lengths length ({len(fl_arr)}) != n_fragments ({n_fragments})")
                fl_new = fl_arr
            if not self.profile.paired:
                # Preserve exact 5' cut-site on minus strand when length is overridden in SE mode
                p5 = np.where(st, gpos, gpos + fl_old - 1)
                cidx_o, loc_o = self.genome.locate(p5)
                clen_o = self.genome.lengths[cidx_o]
                fl_new = np.where(st, np.minimum(fl_new, np.maximum(1, clen_o - loc_o)), np.minimum(fl_new, np.maximum(1, loc_o + 1)))
                gpos = np.where(st, p5, p5 - fl_new + 1)
            fl = fl_new

        # Extract paired-end slices + apply haplotypes & condition alterations
        rl = self.profile.read_length
        r_idx = np.arange(rl, dtype=np.int64)[None, :]
        l_pos = np.clip(gpos[:, None] + r_idx, 0, self.genome.total_length - 1)
        r_pos = np.clip((gpos + fl - 1)[:, None] - r_idx, 0, self.genome.total_length - 1)
        left = self.genome.codes[l_pos].copy()
        right = COMPLEMENT_LUT[self.genome.codes[r_pos]]

        for c_idx, c in enumerate(contribs):
            sub = np.nonzero(cid == c_idx)[0]
            if len(sub) == 0:
                continue
            copies_c = hap_by_c[c_idx]
            n_cp = len(copies_c)
            if n_cp > 0 and any(len(cp) > 0 for cp, _ in copies_c):
                copy_ids = (sb[sub] & 3) % n_cp
                gp_sub = gpos[sub]
                rp_sub = np.clip(gp_sub + fl[sub] - 1, 0, self.genome.total_length - 1)
                for ci_k, (sp_c, sa_c) in enumerate(copies_c):
                    if len(sp_c) == 0:
                        continue
                    mc = copy_ids == ci_k
                    if not mc.any():
                        continue
                    mi = sub[mc]
                    l_part = left[mi]
                    r_part = right[mi]
                    apply_copy_snps_window_np(l_part, gpos[mi], np.ones(len(mi), dtype=bool), sp_c, sa_c)
                    apply_copy_snps_window_np(r_part, rp_sub[mc], np.zeros(len(mi), dtype=bool), sp_c, sa_c)
                    left[mi] = l_part
                    right[mi] = r_part
            left[sub], right[sub] = apply_condition_alterations_np(
                left[sub], right[sub], gpos[sub], fl[sub], sb[sub], c, self.genome, rl, rng
            )
            if c.haplotype_overlay is not None:
                left[sub], right[sub] = _apply_contributor_overlay_np(
                    left[sub], right[sub], gpos[sub], fl[sub], sb[sub], c, self.genome
                )

        r1 = np.where(st[:, None], left, right)
        r2 = np.where(st[:, None], right, left)

        # Build exact variable-length full fragment strings (A/C/G/T only)
        codes = self.genome.codes
        cidx, local = self.genome.locate(gpos)
        seqs: List[str] = []
        gcs = np.empty(n_fragments, dtype=np.float32)
        for i in range(n_fragments):
            li = int(fl[i])
            if li <= rl:
                arr = left[i, :li] if st[i] else right[i, :li]
            else:
                gs = int(gpos[i])
                raw = codes[gs : min(self.genome.total_length, gs + li)].copy()
                # Splice haplotype-mutated ends cleanly
                raw[: min(rl, len(raw))] = left[i, : min(rl, len(raw))]
                arr = raw if st[i] else COMPLEMENT_LUT[raw[::-1]]
            arr = np.where(arr < 4, arr, 0)
            gcs[i] = float(((arr == 1) | (arr == 2)).mean()) if len(arr) > 0 else 0.0
            seqs.append(CODE_TO_ASCII[arr].tobytes().decode("ascii"))

        return {
            "sequences": seqs,
            "lengths": fl,
            "gc_content": gcs,
            "gpos": gpos,
            "contig_indices": cidx,
            "contigs": [self.genome.names[i] for i in cidx],
            "positions": local,
            "strands": st,
            "contributor_ids": cid,
            "contributor_names": [contribs[i].name for i in cid],
            "r1_codes": r1,
            "r2_codes": r2,
        }

    def generate_sequences(
        self,
        n_sequences: int,
        fragment_lengths: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        target_gc: Optional[float] = None,
        target_ff: Optional[float] = 0.10,
        seed: int = 42,
    ) -> List[str]:
        """Return fragment sequences from this engine.

        ``target_ff`` is the fetal mixture weight. ``fragment_lengths`` fixes
        insert lengths when given. ``target_gc`` is accepted so older call
        sites still run; this method does not apply it. The autoregressive
        transformer is not called.
        """
        ff = 0.10 if target_ff is None else float(target_ff)
        hooks = ConditionHooks.euploid(fetal_fraction=ff)
        res = self.generate_fragments(
            n_sequences, hooks=hooks, seed=seed, enable_latents=False, fragment_lengths=fragment_lengths
        )
        return res["sequences"]

    def generate_fast_features(
        self,
        n_fragments: Optional[int],
        hooks: Optional[ConditionHooks] = None,
        seed: int = 42,
        enable_latents: bool = True,
        chunk_size: Optional[int] = None,
        max_reads: int = 500_000,
        k: int = 50,
        sort_by_coord: bool = False,
        compute_strand_split: bool = False,
        phys_tilts_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Dev-only FASTQ-equivalent 862-feature generator (in-memory, zero alignment/disk I/O).

        Executes the exact same planning + rendering sequence as `generate_fastq(..., workers=1)`
        and computes the 862-dim feature vector via `extract_features_from_rendered`.
        """
        from .fast_features import extract_features_from_rendered

        if hooks is None:
            hooks = ConditionHooks.euploid()
        hooks.validate()
        contribs = self._prepare_maternal_carriers(hooks)

        rng = np.random.default_rng(seed)
        phys_tilts = (
            phys_tilts_override
            if phys_tilts_override is not None
            else self.profile.sample_physical_latents(rng, enable_latents=enable_latents)
        )
        if phys_tilts is not None:
            theta_sample = self.profile.theta.copy()
            qc_s = phys_tilts["qc_latents"]
            dup_rate = float(qc_s["dup_mean"])
        else:
            theta_sample, dup_rate = self.profile.sample_cohort_theta(rng, enable_latents=enable_latents)
            qc_s = self.profile.sample_qc_latents(rng, enable_latents=enable_latents)
            if enable_latents and "dup_mean" in self.profile.qc_latent_names:
                dup_rate = float(qc_s["dup_mean"])
        if n_fragments is None:
            if qc_s.get("target_fragments") is None:
                raise ValueError(
                    "n_fragments=None requires 'log_depth' in profile.qc_latent_names with enable_latents=True"
                )
            n_fragments = int(qc_s["target_fragments"])
        else:
            n_fragments = int(n_fragments)

        counts = self._allocate_counts(n_fragments, contribs)
        bin_scales = self.profile.sample_bin_scales(rng, enable_latents=enable_latents)
        p = self.profile
        if phys_tilts is not None:
            q_delta_r1 = float(qc_s.get("q_delta_r1", 0.0))
            q_delta_r2 = float(qc_s.get("q_delta_r2", q_delta_r1))
        else:
            q_sstd = float(getattr(p, "q_sample_std", 0.0))
            if enable_latents and q_sstd > 0.0:
                q_delta_r1 = float(rng.normal(0.0, q_sstd))
                q_delta_r2 = float(q_delta_r1 + rng.normal(0.0, q_sstd * 0.5))
            else:
                q_delta_r1 = 0.0
                q_delta_r2 = 0.0

        female_floor = p.female_chry_floor
        dosages = [
            _ExactDosageSampler(
                self.genome, c, p, female_chry_floor=female_floor, bin_scale_by_contig=bin_scales
            )
            for c in contribs
        ]

        if self.backend == "cuda":
            eff_chunk_gpu = int(chunk_size) if chunk_size is not None else 500_000
            return self._run_cuda_fastq(
                n_fragments,
                contribs,
                counts,
                dosages,
                theta_sample,
                dup_rate,
                hooks,
                seed,
                r1_path=None,
                r2_path=None,
                truth_path=None,
                chunk_size=eff_chunk_gpu,
                q_delta_r1=q_delta_r1,
                q_delta_r2=q_delta_r2,
                compress=False,
                qc_latents=qc_s,
                collect_features=True,
                collect_k=k,
                collect_max_reads=max_reads,
                sort_by_coord=sort_by_coord,
                compute_strand_split=compute_strand_split,
                phys_tilts=phys_tilts,
            )

        cpu_chunk = int(chunk_size) if chunk_size is not None else 100_000

        seq_indel_rate = float(qc_s.get("seq_indel_rate", getattr(p, "seq_indel_rate", 0.0)))
        rep_w_eff = (
            phys_tilts["repeat_pool_weights"]
            if (phys_tilts is not None and phys_tilts.get("repeat_pool_weights") is not None)
            else getattr(p, "repeat_pool_weights", None)
        )
        cfg_dict = {
            "read_length": p.read_length,
            "paired": p.paired,
            "seed": seed,
            "contributors": contribs,
            "profile": p,
            "hooks": hooks,
            "theta_sample": theta_sample,
            "phys_tilts": phys_tilts,
            "dup_rate": dup_rate,
            "bin_scales": bin_scales,
            "snp_rate": p.germline_haploid_snp_rate,
            "indel_rate": float(getattr(p, "germline_indel_rate", 0.0)) + seq_indel_rate,
            "softclip_3p_rate": float(qc_s.get("softclip_3p_rate", getattr(p, "softclip_3p_rate", 0.0))),
            "unmapped_rate": float(qc_s.get("unmapped_rate", getattr(p, "unmapped_rate", 0.0))),
            "repeat_pool": getattr(p, "repeat_pool", None),
            "repeat_pool_weights": rep_w_eff,
            "repeat_pool_rate": float(qc_s.get("repeat_pool_rate", getattr(p, "repeat_pool_rate", 0.0))),
            "low_mapq_pool": getattr(p, "low_mapq_pool", None),
            "low_mapq_weights": getattr(p, "low_mapq_weights", None),
            "low_mapq_rate": float(qc_s.get("low_mapq_rate", getattr(p, "low_mapq_rate", 0.0))),
            "pileup_rate": float(qc_s.get("pileup_rate", getattr(p, "pileup_rate", 0.0))),
            "satellite_divergence_rate": float(getattr(p, "satellite_divergence_rate", 0.0)),
            "compress": False,
            "adapter1": p.adapter1[: p.read_length],
            "adapter2": p.adapter2[: p.read_length],
            "polyg_rate": float(qc_s.get("polyg_rate", getattr(p, "polyg_rate", 0.0))),
            "polyg_mode": str(getattr(p, "polyg_mode", "tail")),
            "polyg_early_rate": float(qc_s.get("polyg_early_rate", getattr(p, "polyg_early_rate", 0.0))),
            "polyg_early_mode": _resolve_polyg_early_probs(p, qc_s)[0],
            "polyg_early_start_probs": _resolve_polyg_early_probs(p, qc_s)[1],
            "transition_prob": p.transition_prob,
            "ggc_error_boost": p.ggc_error_boost,
            "err_ctx_rate": getattr(p, "err_ctx_rate", None),
            "err_pos_rate": getattr(p, "err_pos_rate", None),
            "err_ctx_sub_cdf": getattr(p, "err_ctx_sub_cdf", None),
            "q_ar1_rho": p.q_ar1_rho,
            "q_noise_std": p.q_noise_std,
            "q_glitch_prob": p.q_glitch_prob,
            "q_mean_r1": (p.q_mean_r1[: p.read_length] + q_delta_r1).astype(np.float32),
            "q_mean_r2": (p.q_mean_r2[: p.read_length] + q_delta_r2).astype(np.float32),
            "err_scale_r1": float(qc_s.get("err_scale_r1", p.err_scale_r1)),
            "err_scale_r2": float(qc_s.get("err_scale_r2", p.err_scale_r2)),
            "header_prefix": p.header_prefix,
            "write_truth": False,
        }

        max_hap = (
            4
            if any(int(c.haplotype_slot) >= 2 for c in contribs)
            else (
                3
                if any(int(c.haplotype_slot) == 1 or any(u.origin == "paternal" for u in c.upd_intervals) for c in contribs)
                else 2
            )
        )
        hap_table = SampleHaplotypeTable(self.genome, seed, p.germline_haploid_snp_rate, n_haplotypes=max_hap)
        hap_by_c = [hap_table.copy_tables_for_contributor(c, self.genome) for c in contribs]
        cfg_dict["_hap_copies_by_contrib"] = hap_by_c

        rng_perm = np.random.default_rng(seed + 17)
        gp_list, fl_list, st_list, cid_list, sb_list = [], [], [], [], []
        for idx, (c, cnt, d) in enumerate(zip(contribs, counts, dosages)):
            if cnt <= 0:
                continue
            gp, fl, st, sb = self._plan_contributor_np(
                cnt, d, theta_sample, p.e2_cap, c, dup_rate,
                np.random.default_rng(seed + idx * 7919), hooks.focus_regions,
                pileup_rate=cfg_dict["pileup_rate"],
                hap_copies=hap_by_c[idx],
                phys_tilts=phys_tilts,
            )
            gp_list.append(gp)
            fl_list.append(fl)
            st_list.append(st)
            cid_list.append(np.full(len(gp), idx, dtype=np.int32))
            sb_list.append(sb)

        gpos_all = np.concatenate(gp_list)
        fl_all = np.concatenate(fl_list)
        st_all = np.concatenate(st_list)
        cid_all = np.concatenate(cid_list)
        sb_all = np.concatenate(sb_list)

        perm = rng_perm.permutation(len(gpos_all))
        gpos_all, fl_all, st_all, cid_all, sb_all = (
            gpos_all[perm], fl_all[perm], st_all[perm], cid_all[perm], sb_all[perm],
        )

        local_counters: Dict[str, int] = {"n_unscored_reads": 0}
        cfg_dict["_counters"] = local_counters
        eff_chunk = min(cpu_chunk, max(8192, n_fragments))
        r1_parts: List[np.ndarray] = []
        cid_blk = 0
        for s0 in range(0, n_fragments, eff_chunk):
            e0 = min(n_fragments, s0 + eff_chunk)
            r1_c, _, _ = _render_chunk_sequences_np(
                gpos_all[s0:e0], fl_all[s0:e0], st_all[s0:e0], cid_all[s0:e0], sb_all[s0:e0],
                self.genome, cfg_dict, cid_blk,
            )
            r1_parts.append(r1_c[:, :k].copy())
            cid_blk += 1

        r1_k = np.vstack(r1_parts)
        chrom_ids = None
        pos0 = None
        if sort_by_coord:
            chrom_ids, pos0 = self.genome.locate(gpos_all)
        feat_out = extract_features_from_rendered(
            r1_k,
            strand=st_all,
            chrom_ids=chrom_ids,
            pos0=pos0,
            max_reads=max_reads,
            k=k,
            sort_by_coord=sort_by_coord,
            compute_strand_split=compute_strand_split,
        )
        feat_out["n_unscored_reads"] = int(local_counters["n_unscored_reads"])
        return feat_out

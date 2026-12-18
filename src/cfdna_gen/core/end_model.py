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

import hashlib
import os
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


_KMER4_RC_LUT_NP = np.array(
    [
        (((3 - (i & 3)) << 6) | ((3 - ((i >> 2) & 3)) << 4) | ((3 - ((i >> 4) & 3)) << 2) | (3 - ((i >> 6) & 3)))
        for i in range(256)
    ],
    dtype=np.int32,
)


def viterbi_max_kmer4_np(kmer4_log_weights: Optional[np.ndarray], n_steps: int = 40) -> float:
    """Exact 64-state Viterbi DP supremum `max_{x} sum_{j=0}^{n_steps-1} psi[k4_j]` over all ACGT strings."""
    if kmer4_log_weights is None or np.asarray(kmer4_log_weights).size == 0 or int(n_steps) <= 0:
        return 0.0
    psi = np.asarray(kmer4_log_weights, dtype=np.float64).reshape(256)
    if not np.any(psi):
        return 0.0
    # State s in 0..63 encodes last 3 bases (b_{t-2}, b_{t-1}, b_t).
    # Transition s -> next_s = ((s & 15) << 2) | b with 4-mer code (s << 2) | b.
    dp = np.zeros(64, dtype=np.float64)
    # Vectorized step: for each next_s in 0..63, predecessors are prev_s = (b0 << 4) | (next_s >> 2) for b0 in 0..3
    next_s = np.arange(64, dtype=np.int32)
    prev_s = (np.arange(4, dtype=np.int32)[:, None] << 4) | (next_s[None, :] >> 2)  # [4, 64]
    k4_code = (np.arange(4, dtype=np.int32)[:, None] << 6) | next_s[None, :]  # [4, 64]
    step_w = psi[k4_code]  # [4, 64]
    for _ in range(int(n_steps)):
        dp = (dp[prev_s] + step_w).max(axis=0)
    return float(dp.max())


def eval_kmer4_logw_np(
    x: np.ndarray,
    interior_kmer4_log_weights: Optional[np.ndarray],
    k_end: int = 7,
) -> np.ndarray:
    """Evaluate exact interior 4-mer log-weight `sum_{j=k_end}^{46} psi[k4_j]` on N-free uint8 `[N, >=50]`."""
    n = int(x.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if interior_kmer4_log_weights is None or np.asarray(interior_kmer4_log_weights).size == 0:
        return out
    kv = min(int(x.shape[1]), 50)
    j0 = max(0, int(k_end))
    if kv < j0 + 4:
        return out
    psi = np.asarray(interior_kmer4_log_weights, dtype=np.float64).reshape(256)
    xi = x[:, j0:kv].astype(np.int32)
    k4 = (xi[:, :-3] << 6) | (xi[:, 1:-2] << 4) | (xi[:, 2:-1] << 2) | xi[:, 3:]
    return psi[k4].sum(axis=1)


def eval_kmer4_logw_torch(
    x: Any,
    interior_kmer4_t: Any,
    k_end: int = 7,
) -> Any:
    """Evaluate exact interior 4-mer log-weight `sum_{j=k_end}^{46} psi[k4_j]` on GPU/torch `[N, >=50]`."""
    import torch

    dev = x.device
    if interior_kmer4_t is None or interior_kmer4_t.numel() == 0:
        return torch.zeros(x.shape[0], device=dev, dtype=torch.float32)
    kv = min(int(x.shape[1]), 50)
    j0 = max(0, int(k_end))
    if kv < j0 + 4:
        return torch.zeros(x.shape[0], device=dev, dtype=torch.float32)
    xs = x[:, j0:kv]
    if xs.dtype == torch.uint8:
        k4 = ((xs[:, :-3] << 6) | (xs[:, 1:-2] << 4) | (xs[:, 2:-1] << 2) | xs[:, 3:]).to(torch.int32)
    else:
        xi = xs.to(torch.int32)
        k4 = (xi[:, :-3] << 6) | (xi[:, 1:-2] << 4) | (xi[:, 2:-1] << 2) | xi[:, 3:]
    return interior_kmer4_t[k4].sum(dim=1)


def eval_hp_flags_np(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact `(hp8, hp12)` bool indicators on the first 50 bp of uint8 `[N, >=50]` array."""
    n = int(x.shape[0])
    if n == 0 or int(x.shape[1]) < 8:
        z = np.zeros(n, dtype=bool)
        return z, z
    xv = x[:, : min(int(x.shape[1]), 50)]
    same = xv[:, 1:] == xv[:, :-1]
    hp8 = np.lib.stride_tricks.sliding_window_view(same, 7, axis=1).all(axis=2).any(axis=1)
    if xv.shape[1] >= 12:
        hp12 = np.lib.stride_tricks.sliding_window_view(same, 11, axis=1).all(axis=2).any(axis=1)
    else:
        hp12 = np.zeros(n, dtype=bool)
    return hp8, hp12


def eval_hp_logw_np(x: np.ndarray, hp_log_weights: Optional[np.ndarray]) -> np.ndarray:
    """Evaluate exact 2-scalar homopolymer log-weight `w8 * I_hp8 + w12 * I_hp12` on `[N, >=50]`."""
    n = int(x.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if hp_log_weights is None or np.asarray(hp_log_weights).size < 2:
        return out
    w = np.asarray(hp_log_weights, dtype=np.float64).reshape(-1)
    w8, w12 = float(w[0]), float(w[1])
    if w8 == 0.0 and w12 == 0.0:
        return out
    hp8, hp12 = eval_hp_flags_np(x)
    if w8 != 0.0:
        out += w8 * hp8.astype(np.float64)
    if w12 != 0.0:
        out += w12 * hp12.astype(np.float64)
    return out


def eval_hp_logw_torch(x: Any, hp_log_t: Any) -> Any:
    """Evaluate exact 2-scalar homopolymer log-weight `w8 * I_hp8 + w12 * I_hp12` on GPU/torch `[N, >=50]`."""
    import torch

    dev = x.device
    if hp_log_t is None or hp_log_t.numel() < 2 or int(x.shape[1]) < 8:
        return torch.zeros(x.shape[0], device=dev, dtype=torch.float32)
    xv = x[:, : min(int(x.shape[1]), 50)]
    same = xv[:, 1:] == xv[:, :-1]
    hp8 = same.unfold(1, 7, 1).all(dim=2).any(dim=1)
    out = hp8.to(torch.float32) * hp_log_t[0]
    if xv.shape[1] >= 12:
        hp12 = same.unfold(1, 11, 1).all(dim=2).any(dim=1)
        out = out + hp12.to(torch.float32) * hp_log_t[1]
    return out


def compute_exact_combined_max(
    w_end: Optional[np.ndarray],
    w_comp: Optional[np.ndarray],
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    flank_log_weights: Optional[np.ndarray] = None,
    flank_dinuc_log_weights: Optional[np.ndarray] = None,
    interior_kmer4_log_weights: Optional[np.ndarray] = None,
    hp_log_weights: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """Compute exact combinatorial upper bound `W_max_true` over ALL 4^K ACGT strings.

    Supports any combination of:
      - `w_end`: `(4096,)` 6-mer or `(16384,)` 7-mer prefix weights
      - `w_comp`: `(n_gc, n_cpg)` GC x CpG composition weights over bases `0..49`
      - `flank_log_weights`: `(L_flank, 4)` position-specific mononucleotide log-weights
        over offsets `k_end .. L_flank-1` (rows `0..k_end-1` ignored / zero)
      - `flank_dinuc_log_weights`: `(L_flank - 1, 16)` position-specific dinucleotide
        log-weights over pairs `(j, j+1)` for `j >= k_end - 1`

    Uses exact coupled backward dynamic programming over `(prev_base, gc_50, cpg_50)`
    so `W(x) <= w_end[k(x)] * m_tail_by_end[k(x)] <= w_max_true` holds for EVERY
    possible ACGT string of length `K = max(50, L_flank)` with zero quantile clipping.
    """
    has_end = w_end is not None and len(w_end) > 0
    has_comp = w_comp is not None and np.asarray(w_comp).size > 0
    has_flank = flank_log_weights is not None and np.asarray(flank_log_weights).size > 0
    has_fdinuc = flank_dinuc_log_weights is not None and np.asarray(flank_dinuc_log_weights).size > 0
    has_ik4 = interior_kmer4_log_weights is not None and np.asarray(interior_kmer4_log_weights).size > 0
    has_hp = hp_log_weights is not None and np.asarray(hp_log_weights).size >= 2 and np.any(np.asarray(hp_log_weights) != 0.0)
    if not has_end and not has_comp and not has_flank and not has_fdinuc and not has_ik4 and not has_hp:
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

    if has_comp:
        wc = np.asarray(w_comp, dtype=np.float64)
        n_gc = int(gc_max) - int(gc_min) + 1
        n_cpg = int(cpg_max) + 1
        if wc.shape != (n_gc, n_cpg):
            raise ValueError(f"w_comp must have shape {(n_gc, n_cpg)}, got {wc.shape}")
        if not np.all(np.isfinite(wc)) or np.any(wc < 0.0):
            raise ValueError("w_comp must be finite and non-negative")
    else:
        wc = None
        n_gc = 0
        n_cpg = 0

    hp_mult = 1.0
    if has_hp:
        hp_w = np.asarray(hp_log_weights, dtype=np.float64).reshape(-1)
        # Note: I_hp12 == 1 implies I_hp8 == 1, so max over {(0,0), (1,0), (1,1)} is max(0, w8, w8+w12)
        hp_mult = float(np.exp(max(0.0, float(hp_w[0]), float(hp_w[0] + hp_w[1]))))
    ik4_mult = (
        float(np.exp(viterbi_max_kmer4_np(interior_kmer4_log_weights, n_steps=max(0, 47 - k_end))))
        if has_ik4
        else 1.0
    ) * hp_mult

    # Fast path when no flank terms are active (exact M1/M2 behavior)
    if not has_flank and not has_fdinuc:
        if not has_comp:
            if not has_end:
                return None, ik4_mult
            assert we is not None
            w_max = float(we.max()) * ik4_mult
            if w_max <= 0.0:
                raise ValueError("w_end must have max > 0")
            return np.full(n_end, ik4_mult, dtype=np.float64), w_max
        assert wc is not None
        if not has_end:
            w_max = float(wc.max()) * ik4_mult
            if w_max <= 0.0:
                raise ValueError("w_comp must have max > 0")
            return None, w_max
        assert we is not None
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
                    m_comp[mask] = float(wc[g_lo_b : g_hi_b + 1, c_lo_b:].max()) * ik4_mult
        w_max_true = float((we * m_comp).max())
        if w_max_true <= 0.0:
            raise ValueError("Combined (w_end * w_comp) table has zero maximum weight")
        return m_comp, w_max_true

    # Exact coupled backward DP including flank_log_weights and/or flank_dinuc_log_weights
    l_mono = int(np.asarray(flank_log_weights).shape[0]) if has_flank else 0
    l_din = (int(np.asarray(flank_dinuc_log_weights).shape[0]) + 1) if has_fdinuc else 0
    l_flank = max(50, l_mono, l_din)

    beta = np.zeros((l_flank, 4), dtype=np.float64)
    if has_flank:
        b_in = np.asarray(flank_log_weights, dtype=np.float64)
        if b_in.ndim != 2 or b_in.shape[1] != 4:
            raise ValueError(f"flank_log_weights must have shape (L, 4), got {b_in.shape}")
        if not np.all(np.isfinite(b_in)):
            raise ValueError("flank_log_weights must be finite")
        beta[: b_in.shape[0], :] = b_in
    if k_end > 0:
        beta[:k_end, :] = 0.0

    gamma = np.zeros((l_flank - 1, 16), dtype=np.float64)
    if has_fdinuc:
        g_in = np.asarray(flank_dinuc_log_weights, dtype=np.float64)
        if g_in.ndim != 2 or g_in.shape[1] != 16:
            raise ValueError(f"flank_dinuc_log_weights must have shape (L-1, 16), got {g_in.shape}")
        if not np.all(np.isfinite(g_in)):
            raise ValueError("flank_dinuc_log_weights must be finite")
        gamma[: g_in.shape[0], :] = g_in
    if k_end > 1:
        gamma[: k_end - 1, :] = 0.0

    # Tail DP for offsets 50 .. l_flank-1 (uncoupled from gc_50/cpg_50, coupled via prev_b at 49)
    tail50 = np.zeros(4, dtype=np.float64)
    for j in range(l_flank - 1, 49, -1):
        t_new = np.full(4, -1e30, dtype=np.float64)
        for prev_b in range(4):
            for b in range(4):
                v = beta[j, b] + gamma[j - 1, (prev_b << 2) | b] + tail50[b]
                if v > t_new[prev_b]:
                    t_new[prev_b] = v
        tail50 = t_new

    # Coupled DP for offsets 49 down to k_end tracking (prev_b, gc_50, cpg_50_clamped)
    n_c_dp = n_cpg if has_comp else 1
    c_max_dp = int(cpg_max) if has_comp else 0
    V = np.full((4, 51, n_c_dp), -1e30, dtype=np.float64)
    if has_comp:
        assert wc is not None
        log_wc = np.where(wc > 0.0, np.log(np.maximum(wc, 1e-300)), -1e30)
        for g in range(51):
            gb = min(n_gc - 1, max(0, g - int(gc_min)))
            for c in range(n_c_dp):
                V[:, g, c] = log_wc[gb, c] + tail50
    else:
        for prev_b in range(4):
            V[prev_b, :, 0] = tail50[prev_b]

    start_j = max(k_end, 1)
    for j in range(49, start_j - 1, -1):
        V_new = np.full((4, 51, n_c_dp), -1e30, dtype=np.float64)
        for b in range(4):
            is_gc = 1 if b in (1, 2) else 0
            bj = beta[j, b]
            g_src = np.arange(0, 51 - is_gc)
            g_dst = g_src + is_gc
            for prev_b in range(4):
                add_cpg = 1 if (has_comp and prev_b == 1 and b == 2) else 0
                step_val = bj + gamma[j - 1, (prev_b << 2) | b]
                for c in range(n_c_dp):
                    c_dst = min(c + add_cpg, c_max_dp)
                    V_new[prev_b, g_src, c] = np.maximum(
                        V_new[prev_b, g_src, c], step_val + V[b, g_dst, c_dst]
                    )
        V = V_new

    if not has_end:
        # Handle pos 0 when k_end == 0
        best_log = -1e30
        for b0 in range(4):
            g0 = 1 if b0 in (1, 2) else 0
            best_log = max(best_log, float(beta[0, b0] + V[b0, g0, 0]))
        w_max_true = float(np.exp(best_log)) * ik4_mult
        if w_max_true <= 0.0:
            raise ValueError("Combined (w_comp * flank) table has zero maximum weight")
        return None, w_max_true

    assert we is not None
    ks = np.arange(n_end, dtype=np.int32)
    b_cols = [(ks >> (2 * (k_end - 1 - pos))) & 3 for pos in range(k_end)]
    k_gc = np.zeros(n_end, dtype=np.int32)
    for bc in b_cols:
        k_gc += ((bc == 1) | (bc == 2)).astype(np.int32)
    k_cpg = np.zeros(n_end, dtype=np.int32)
    for pos in range(k_end - 1):
        k_cpg += ((b_cols[pos] == 1) & (b_cols[pos + 1] == 2)).astype(np.int32)
    k_cpg_c = np.minimum(k_cpg, c_max_dp) if has_comp else np.zeros(n_end, dtype=np.int32)
    last_b = b_cols[k_end - 1]

    v_end = V[last_b, k_gc, k_cpg_c]
    m_tail = np.where(v_end > -1e20, np.exp(np.minimum(v_end, 500.0)), 0.0) * ik4_mult
    w_max_true = float((we * m_tail).max())
    if w_max_true <= 0.0:
        raise ValueError("Combined (w_end * w_comp * flank) table has zero maximum weight")
    return m_tail, w_max_true


def eval_flank_logw_np(
    x: np.ndarray,
    flank_log_weights: Optional[np.ndarray],
    flank_dinuc_log_weights: Optional[np.ndarray] = None,
    k_end: int = 7,
    interior_kmer4_log_weights: Optional[np.ndarray] = None,
    hp_log_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate exact flank (+ optional interior 4-mer + optional hp8/hp12) log-weight for `[N, >=L]` array."""
    n = int(x.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if flank_log_weights is not None and flank_log_weights.size > 0:
        L = int(flank_log_weights.shape[0])
        j0 = max(0, int(k_end))
        if L > j0:
            rows = np.arange(j0, L, dtype=np.int32)[None, :]
            out += flank_log_weights[rows, x[:, j0:L]].sum(axis=1)
    if flank_dinuc_log_weights is not None and flank_dinuc_log_weights.size > 0:
        Ld = int(flank_dinuc_log_weights.shape[0])
        j0 = max(0, int(k_end) - 1)
        if Ld > j0:
            d16 = (x[:, j0:Ld].astype(np.int32) << 2) | x[:, j0 + 1 : Ld + 1].astype(np.int32)
            rows = np.arange(j0, Ld, dtype=np.int32)[None, :]
            out += flank_dinuc_log_weights[rows, d16].sum(axis=1)
    if interior_kmer4_log_weights is not None and np.asarray(interior_kmer4_log_weights).size > 0:
        out += eval_kmer4_logw_np(x, interior_kmer4_log_weights, k_end=k_end)
    if hp_log_weights is not None and np.asarray(hp_log_weights).size >= 2:
        out += eval_hp_logw_np(x, hp_log_weights)
    return out


def eval_flank_logw_torch(
    x: Any,
    flank_log_t: Any,
    flank_dinuc_t: Any = None,
    k_end: int = 7,
    interior_kmer4_t: Any = None,
    hp_log_t: Any = None,
) -> Any:
    """Evaluate exact flank (+ optional interior 4-mer + optional hp8/hp12) log-weight on GPU/torch `[N, >=L]`."""
    import torch

    dev = x.device
    out = torch.zeros(x.shape[0], device=dev, dtype=torch.float32)
    if flank_log_t is not None and flank_log_t.numel() > 0:
        L = int(flank_log_t.shape[0])
        j0 = max(0, int(k_end))
        if L > j0:
            rows = torch.arange(j0, L, device=dev, dtype=torch.long).unsqueeze(0)
            out = out + flank_log_t[rows, x[:, j0:L].long()].sum(dim=1)
    if flank_dinuc_t is not None and flank_dinuc_t.numel() > 0:
        Ld = int(flank_dinuc_t.shape[0])
        j0 = max(0, int(k_end) - 1)
        if Ld > j0:
            d16 = (x[:, j0:Ld].long() << 2) | x[:, j0 + 1 : Ld + 1].long()
            rows = torch.arange(j0, Ld, device=dev, dtype=torch.long).unsqueeze(0)
            out = out + flank_dinuc_t[rows, d16].sum(dim=1)
    if interior_kmer4_t is not None and interior_kmer4_t.numel() > 0:
        out = out + eval_kmer4_logw_torch(x, interior_kmer4_t, k_end=k_end)
    if hp_log_t is not None and hp_log_t.numel() >= 2:
        out = out + eval_hp_logw_torch(x, hp_log_t)
    return out


def eval_cgi_mult_np(
    p5: np.ndarray,
    cgi_starts: Optional[np.ndarray],
    cgi_ends: Optional[np.ndarray],
    cgi_weight: float,
) -> np.ndarray:
    """Return per-position multiplier (`cgi_weight` inside public CGI intervals, `1.0` outside)."""
    out = np.ones(len(p5), dtype=np.float64)
    if cgi_starts is None or len(cgi_starts) == 0 or abs(float(cgi_weight) - 1.0) < 1e-12:
        return out
    idx = np.searchsorted(cgi_starts, p5, side="right") - 1
    ok = idx >= 0
    if ok.any():
        in_iv = np.zeros(len(p5), dtype=bool)
        in_iv[ok] = p5[ok] < cgi_ends[idx[ok]]
        out[in_iv] = float(cgi_weight)
    return out


def eval_cgi_mult_torch(
    p5: Any,
    cgi_starts_t: Any,
    cgi_ends_t: Any,
    cgi_weight: float,
) -> Any:
    """GPU/torch per-position multiplier for public CGI intervals."""
    import torch

    out = torch.ones(p5.shape[0], device=p5.device, dtype=torch.float32)
    if cgi_starts_t is None or cgi_starts_t.numel() == 0 or abs(float(cgi_weight) - 1.0) < 1e-12:
        return out
    idx = torch.searchsorted(cgi_starts_t, p5, right=True) - 1
    ok = idx >= 0
    in_iv = ok & (p5 < cgi_ends_t[idx.clamp(min=0)])
    return torch.where(in_iv, float(cgi_weight), out)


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


def _block_max_fingerprint(
    genome_total_len: int,
    n_contigs: int,
    block_size: int,
    w_end: Optional[np.ndarray],
    w_comp: Optional[np.ndarray],
    gc_min: int,
    gc_max: int,
    cpg_max: int,
    flank_log_weights: Optional[np.ndarray],
    flank_dinuc_log_weights: Optional[np.ndarray],
    cgi_intervals_global: Optional[np.ndarray],
    cgi_depletion_weight: float,
    interior_kmer4_log_weights: Optional[np.ndarray] = None,
    hp_log_weights: Optional[np.ndarray] = None,
) -> str:
    h = hashlib.sha256()
    h.update(f"v1|L={genome_total_len}|C={n_contigs}|B={block_size}|{gc_min}:{gc_max}:{cpg_max}|{cgi_depletion_weight:.8f}".encode("ascii"))
    for arr in (w_end, w_comp, flank_log_weights, flank_dinuc_log_weights, cgi_intervals_global):
        if arr is not None and np.asarray(arr).size > 0:
            a = np.ascontiguousarray(arr)
            h.update(str(a.shape).encode("ascii"))
            h.update(a.tobytes())
        else:
            h.update(b"|empty|")
    if interior_kmer4_log_weights is not None and np.asarray(interior_kmer4_log_weights).size > 0:
        a = np.ascontiguousarray(interior_kmer4_log_weights, dtype=np.float64)
        h.update(b"|ik4|")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    if hp_log_weights is not None and np.asarray(hp_log_weights).size >= 2 and np.any(np.asarray(hp_log_weights) != 0.0):
        a = np.ascontiguousarray(hp_log_weights, dtype=np.float64).reshape(2)
        h.update(b"|hp|")
        h.update(a.tobytes())
    return h.hexdigest()[:20]


def build_genome_block_max(
    genome: Any,
    w_end: Optional[np.ndarray],
    w_comp: Optional[np.ndarray],
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    flank_log_weights: Optional[np.ndarray] = None,
    flank_dinuc_log_weights: Optional[np.ndarray] = None,
    interior_kmer4_log_weights: Optional[np.ndarray] = None,
    hp_log_weights: Optional[np.ndarray] = None,
    cgi_intervals_global: Optional[np.ndarray] = None,
    cgi_depletion_weight: float = 1.0,
    block_size: int = 250,
    device: str = "cpu",
    cache_dir: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build exact per-block maximum `M_b` of sequence model `W_base(p, s)` across a PackedGenome.

    For every global block `b = [b*B, min(total_length, (b+1)*B))`, computes:
        M_b = (1 + 1e-5) * max_{(p, s) in b, valid} W_base(p, s)
    using ONLY the reference genome sequence, sequence model weights, and optional
    public annotation intervals (`cgi_intervals_global`). Zero patient coordinates.

    Sampling block `b` with weight `dosage(b) * width_b * M_b`, then `(p, s)` uniformly
    inside `b`, and accepting with `W_base(p, s) / M_b` emits the EXACT target
    distribution `dosage(p) * W_base(p, s)` with high exact acceptance (~10-16%).
    """
    import time

    t0 = time.perf_counter()
    B = max(1, int(block_size))
    total_len = int(genome.total_length)
    n_blocks = (total_len + B - 1) // B

    has_end = w_end is not None and len(w_end) > 0
    k_end = 7 if (has_end and len(w_end) == N_END7) else (6 if (has_end and len(w_end) == N_END6) else 0)
    has_comp = w_comp is not None and np.asarray(w_comp).size > 0
    has_flank = flank_log_weights is not None and np.asarray(flank_log_weights).size > 0
    has_fdinuc = flank_dinuc_log_weights is not None and np.asarray(flank_dinuc_log_weights).size > 0
    has_ik4 = interior_kmer4_log_weights is not None and np.asarray(interior_kmer4_log_weights).size > 0
    has_hp = hp_log_weights is not None and np.asarray(hp_log_weights).size >= 2 and np.any(np.asarray(hp_log_weights) != 0.0)
    hp_w8 = float(np.asarray(hp_log_weights, dtype=np.float64).reshape(-1)[0]) if has_hp else 0.0
    hp_w12 = float(np.asarray(hp_log_weights, dtype=np.float64).reshape(-1)[1]) if has_hp else 0.0
    has_cgi = (
        cgi_intervals_global is not None
        and np.asarray(cgi_intervals_global).size > 0
        and abs(float(cgi_depletion_weight) - 1.0) > 1e-12
    )

    l_mono = int(np.asarray(flank_log_weights).shape[0]) if has_flank else 0
    l_din = (int(np.asarray(flank_dinuc_log_weights).shape[0]) + 1) if has_fdinuc else 0
    k_valid = max(50, l_mono, l_din, k_end)

    fp = _block_max_fingerprint(
        total_len, genome.n_contigs, B, w_end, w_comp, gc_min, gc_max, cpg_max,
        flank_log_weights, flank_dinuc_log_weights, cgi_intervals_global, cgi_depletion_weight,
        interior_kmer4_log_weights=interior_kmer4_log_weights,
        hp_log_weights=hp_log_weights,
    )
    if cache_dir is not None:
        cdir = Path(cache_dir)
        c_npy = cdir / f"block_max_{fp}.npy"
        c_json = cdir / f"block_max_{fp}.json"
        if c_npy.exists() and c_json.exists():
            import json

            bmax = np.load(c_npy).astype(np.float32)
            if len(bmax) == n_blocks:
                diag = json.loads(c_json.read_text(encoding="utf-8"))
                diag["loaded_from_cache"] = True
                return bmax, diag

    we_f32 = np.asarray(w_end, dtype=np.float32) if has_end else None
    wc_f32 = np.asarray(w_comp, dtype=np.float32) if has_comp else None
    beta_pad = np.zeros((k_valid, 5), dtype=np.float32)
    if has_flank:
        b_in = np.asarray(flank_log_weights, dtype=np.float32)
        beta_pad[: b_in.shape[0], :4] = b_in
        if k_end > 0:
            beta_pad[:k_end, :] = 0.0
    gamma_pad = np.zeros((max(1, k_valid - 1), 25), dtype=np.float32)
    if has_fdinuc:
        g_in = np.asarray(flank_dinuc_log_weights, dtype=np.float32)
        for a in range(4):
            for b in range(4):
                gamma_pad[: g_in.shape[0], a * 5 + b] = g_in[:, (a << 2) | b]
        if k_end > 1:
            gamma_pad[: k_end - 1, :] = 0.0

    psi_k4_f64 = np.asarray(interior_kmer4_log_weights, dtype=np.float64).reshape(256) if has_ik4 else None
    psi_k4_rc_f64 = psi_k4_f64[_KMER4_RC_LUT_NP] if psi_k4_f64 is not None else None
    cgi_starts_np = np.ascontiguousarray(cgi_intervals_global[:, 0], dtype=np.int64) if has_cgi else None
    cgi_ends_np = np.ascontiguousarray(cgi_intervals_global[:, 1], dtype=np.int64) if has_cgi else None

    block_max = np.zeros(n_blocks, dtype=np.float32)
    sum_w = 0.0
    sum_m_valid = 0.0

    use_gpu = isinstance(device, str) and device.startswith("cuda")
    if use_gpu:
        import torch

        dev = torch.device(device)
        we_t = torch.from_numpy(we_f32).to(dev) if we_f32 is not None else None
        wc_t = torch.from_numpy(wc_f32).to(dev) if wc_f32 is not None else None
        beta_t = torch.from_numpy(beta_pad).to(dev) if has_flank else None
        gamma_t = torch.from_numpy(gamma_pad).to(dev) if has_fdinuc else None
        psi_p_t = torch.from_numpy(psi_k4_f64).to(dev) if psi_k4_f64 is not None else None
        psi_m_t = torch.from_numpy(psi_k4_rc_f64).to(dev) if psi_k4_rc_f64 is not None else None
        comp_lut = torch.tensor([3, 2, 1, 0, 4], device=dev, dtype=torch.uint8)
        cgi_s_t = torch.from_numpy(cgi_starts_np).to(dev) if cgi_starts_np is not None else None
        cgi_e_t = torch.from_numpy(cgi_ends_np).to(dev) if cgi_ends_np is not None else None
        chunk_bp = 8_000_000

        with torch.inference_mode():
            for ci in range(genome.n_contigs):
                coff = int(genome.offsets[ci])
                clen = int(genome.lengths[ci])
                if clen < k_valid:
                    continue
                c_codes = torch.from_numpy(np.array(genome.codes[coff : coff + clen], dtype=np.uint8, copy=True)).to(dev)
                is_n = (c_codes >= 4).to(torch.int32)
                cs_n = torch.zeros(clen + 1, device=dev, dtype=torch.int32)
                torch.cumsum(is_n, dim=0, out=cs_n[1:])
                if has_comp:
                    is_gc = ((c_codes == 1) | (c_codes == 2)).to(torch.int32)
                    is_cpg = torch.zeros(clen, device=dev, dtype=torch.int32)
                    is_cpg[:-1] = ((c_codes[:-1] == 1) & (c_codes[1:] == 2)).to(torch.int32)
                    cs_gc = torch.zeros(clen + 1, device=dev, dtype=torch.int32)
                    cs_cpg = torch.zeros(clen + 1, device=dev, dtype=torch.int32)
                    torch.cumsum(is_gc, dim=0, out=cs_gc[1:])
                    torch.cumsum(is_cpg, dim=0, out=cs_cpg[1:])
                if has_ik4 and psi_p_t is not None and psi_m_t is not None:
                    c_cl = c_codes.clamp(max=3).to(torch.int64)
                    k4_all = (c_cl[:-3] << 6) | (c_cl[1:-2] << 4) | (c_cl[2:-1] << 2) | c_cl[3:]
                    ok4 = (cs_n[4:] - cs_n[:-4]) == 0
                    v_p = torch.where(ok4, psi_p_t[k4_all], torch.zeros(1, device=dev, dtype=torch.float64))
                    v_m = torch.where(ok4, psi_m_t[k4_all], torch.zeros(1, device=dev, dtype=torch.float64))
                    cs_k4_p = torch.zeros(clen + 1, device=dev, dtype=torch.float64)
                    cs_k4_m = torch.zeros(clen + 1, device=dev, dtype=torch.float64)
                    torch.cumsum(v_p, dim=0, out=cs_k4_p[1 : clen - 2])
                    torch.cumsum(v_m, dim=0, out=cs_k4_m[1 : clen - 2])
                    del c_cl, k4_all, ok4, v_p, v_m
                if has_hp:
                    same_g = ((c_codes[:-1] == c_codes[1:]) & (c_codes[:-1] < 4)).to(torch.int32)
                    cs_same = torch.zeros(clen, device=dev, dtype=torch.int32)
                    torch.cumsum(same_g, dim=0, out=cs_same[1:])
                    cs_hp8 = torch.zeros(clen + 1, device=dev, dtype=torch.int32)
                    cs_hp12 = torch.zeros(clen + 1, device=dev, dtype=torch.int32)
                    if clen >= 8:
                        torch.cumsum(((cs_same[7:] - cs_same[:-7]) == 7).to(torch.int32), dim=0, out=cs_hp8[1 : clen - 6])
                    if clen >= 12:
                        torch.cumsum(((cs_same[11:] - cs_same[:-11]) == 11).to(torch.int32), dim=0, out=cs_hp12[1 : clen - 10])
                    del same_g, cs_same

                w_plus = torch.zeros(clen, device=dev, dtype=torch.float32)
                w_minus = torch.zeros(clen, device=dev, dtype=torch.float32)

                for s0 in range(0, clen, chunk_bp):
                    e0 = min(clen, s0 + chunk_bp)
                    # + strand starts p in [s0, min(e0, clen - k_valid + 1))
                    ep = min(e0, clen - k_valid + 1)
                    if ep > s0:
                        p = torch.arange(s0, ep, device=dev, dtype=torch.long)
                        ok_p = (cs_n[p + k_valid] - cs_n[p]) == 0
                        if ok_p.any():
                            pv = p[ok_p]
                            w = torch.ones(pv.numel(), device=dev, dtype=torch.float32)
                            if we_t is not None:
                                ke = c_codes[pv].to(torch.int64)
                                for pos in range(1, k_end):
                                    ke = (ke << 2) | c_codes[pv + pos].to(torch.int64)
                                w = w * we_t[ke]
                            if wc_t is not None:
                                gb = (cs_gc[pv + 50] - cs_gc[pv]).clamp(gc_min, gc_max) - gc_min
                                cb = (cs_cpg[pv + 49] - cs_cpg[pv]).clamp(max=cpg_max)
                                w = w * wc_t[gb.long(), cb.long()]
                            if has_flank or has_fdinuc or has_ik4 or has_hp:
                                lf = torch.zeros(pv.numel(), device=dev, dtype=torch.float32)
                                if beta_t is not None:
                                    for j in range(k_end, l_mono):
                                        lf = lf + beta_t[j, c_codes[pv + j].long()]
                                if gamma_t is not None:
                                    for j in range(max(0, k_end - 1), l_din - 1):
                                        d_idx = c_codes[pv + j].long() * 5 + c_codes[pv + j + 1].long()
                                        lf = lf + gamma_t[j, d_idx]
                                if has_ik4:
                                    lf = lf + (cs_k4_p[pv + 47] - cs_k4_p[pv + k_end]).float()
                                if has_hp:
                                    if hp_w8 != 0.0:
                                        lf = lf + ((cs_hp8[pv + 43] - cs_hp8[pv]) > 0).to(torch.float32) * float(hp_w8)
                                    if hp_w12 != 0.0:
                                        lf = lf + ((cs_hp12[pv + 39] - cs_hp12[pv]) > 0).to(torch.float32) * float(hp_w12)
                                w = w * torch.exp(lf)
                            if has_cgi:
                                w = w * eval_cgi_mult_torch(pv + coff, cgi_s_t, cgi_e_t, cgi_depletion_weight)
                            w_plus[pv] = w

                    # - strand starts p in [max(s0, k_valid - 1), e0)
                    sm = max(s0, k_valid - 1)
                    if e0 > sm:
                        pm = torch.arange(sm, e0, device=dev, dtype=torch.long)
                        ok_m = (cs_n[pm + 1] - cs_n[pm - k_valid + 1]) == 0
                        if ok_m.any():
                            pv = pm[ok_m]
                            w = torch.ones(pv.numel(), device=dev, dtype=torch.float32)
                            if we_t is not None:
                                ke = comp_lut[c_codes[pv].long()].to(torch.int64)
                                for pos in range(1, k_end):
                                    ke = (ke << 2) | comp_lut[c_codes[pv - pos].long()].to(torch.int64)
                                w = w * we_t[ke]
                            if wc_t is not None:
                                gb = (cs_gc[pv + 1] - cs_gc[pv - 49]).clamp(gc_min, gc_max) - gc_min
                                cb = (cs_cpg[pv] - cs_cpg[pv - 49]).clamp(max=cpg_max)
                                w = w * wc_t[gb.long(), cb.long()]
                            if has_flank or has_fdinuc or has_ik4 or has_hp:
                                lf = torch.zeros(pv.numel(), device=dev, dtype=torch.float32)
                                if beta_t is not None:
                                    for j in range(k_end, l_mono):
                                        lf = lf + beta_t[j, comp_lut[c_codes[pv - j].long()].long()]
                                if gamma_t is not None:
                                    for j in range(max(0, k_end - 1), l_din - 1):
                                        b_a = comp_lut[c_codes[pv - j].long()].long()
                                        b_b = comp_lut[c_codes[pv - j - 1].long()].long()
                                        lf = lf + gamma_t[j, b_a * 5 + b_b]
                                if has_ik4:
                                    lf = lf + (cs_k4_m[pv - k_end - 2] - cs_k4_m[pv - 49]).float()
                                if has_hp:
                                    if hp_w8 != 0.0:
                                        lf = lf + ((cs_hp8[pv - 6] - cs_hp8[pv - 49]) > 0).to(torch.float32) * float(hp_w8)
                                    if hp_w12 != 0.0:
                                        lf = lf + ((cs_hp12[pv - 10] - cs_hp12[pv - 49]) > 0).to(torch.float32) * float(hp_w12)
                                w = w * torch.exp(lf)
                            if has_cgi:
                                w = w * eval_cgi_mult_torch(pv + coff, cgi_s_t, cgi_e_t, cgi_depletion_weight)
                            w_minus[pv] = w

                w_both = torch.maximum(w_plus, w_minus)
                sum_w += 0.5 * float(w_plus.double().sum().item() + w_minus.double().sum().item())

                # Reduce w_both into global blocks b = (coff + pos) // B via padded view
                b0 = coff // B
                b1 = (coff + clen - 1) // B + 1
                nb_c = b1 - b0
                pad_left = coff - b0 * B
                pad_right = b1 * B - (coff + clen)
                buf = torch.zeros(nb_c * B, device=dev, dtype=torch.float32)
                buf[pad_left : pad_left + clen] = w_both
                m_c = buf.view(nb_c, B).max(dim=1).values.cpu().numpy()
                block_max[b0:b1] = np.maximum(block_max[b0:b1], m_c)

                del c_codes, is_n, cs_n, w_plus, w_minus, w_both, buf
                if has_comp:
                    del is_gc, is_cpg, cs_gc, cs_cpg
                if has_ik4:
                    del cs_k4_p, cs_k4_m
                if has_hp:
                    del cs_hp8, cs_hp12
        torch.cuda.synchronize(dev)
    else:
        # Pure NumPy CPU path (exact match to GPU; fast on toy genomes & fallback on GRCh38)
        chunk_bp = 1_000_000
        for ci in range(genome.n_contigs):
            coff = int(genome.offsets[ci])
            clen = int(genome.lengths[ci])
            if clen < k_valid:
                continue
            c_codes = np.asarray(genome.codes[coff : coff + clen], dtype=np.uint8)
            cs_n = np.zeros(clen + 1, dtype=np.int32)
            np.cumsum((c_codes >= 4).astype(np.int32), out=cs_n[1:])
            if has_comp:
                cs_gc = np.zeros(clen + 1, dtype=np.int32)
                np.cumsum(((c_codes == 1) | (c_codes == 2)).astype(np.int32), out=cs_gc[1:])
                is_cpg = np.zeros(clen, dtype=np.int32)
                is_cpg[:-1] = ((c_codes[:-1] == 1) & (c_codes[1:] == 2)).astype(np.int32)
                cs_cpg = np.zeros(clen + 1, dtype=np.int32)
                np.cumsum(is_cpg, out=cs_cpg[1:])
            if has_ik4 and psi_k4_f64 is not None and psi_k4_rc_f64 is not None:
                c_cl = np.minimum(c_codes, 3).astype(np.int32)
                k4_all = (c_cl[:-3] << 6) | (c_cl[1:-2] << 4) | (c_cl[2:-1] << 2) | c_cl[3:]
                ok4 = (cs_n[4:] - cs_n[:-4]) == 0
                cs_k4_p = np.zeros(clen + 1, dtype=np.float64)
                cs_k4_m = np.zeros(clen + 1, dtype=np.float64)
                np.cumsum(np.where(ok4, psi_k4_f64[k4_all], 0.0), out=cs_k4_p[1 : clen - 2])
                np.cumsum(np.where(ok4, psi_k4_rc_f64[k4_all], 0.0), out=cs_k4_m[1 : clen - 2])
            if has_hp:
                same_g = ((c_codes[:-1] == c_codes[1:]) & (c_codes[:-1] < 4)).astype(np.int32)
                cs_same = np.zeros(clen, dtype=np.int32)
                np.cumsum(same_g, out=cs_same[1:])
                cs_hp8 = np.zeros(clen + 1, dtype=np.int32)
                cs_hp12 = np.zeros(clen + 1, dtype=np.int32)
                if clen >= 8:
                    np.cumsum(((cs_same[7:] - cs_same[:-7]) == 7).astype(np.int32), out=cs_hp8[1 : clen - 6])
                if clen >= 12:
                    np.cumsum(((cs_same[11:] - cs_same[:-11]) == 11).astype(np.int32), out=cs_hp12[1 : clen - 10])

            w_plus = np.zeros(clen, dtype=np.float32)
            w_minus = np.zeros(clen, dtype=np.float32)
            for s0 in range(0, clen, chunk_bp):
                e0 = min(clen, s0 + chunk_bp)
                ep = min(e0, clen - k_valid + 1)
                if ep > s0:
                    p = np.arange(s0, ep, dtype=np.int64)
                    ok_p = (cs_n[p + k_valid] - cs_n[p]) == 0
                    if ok_p.any():
                        pv = p[ok_p]
                        w = np.ones(len(pv), dtype=np.float32)
                        if we_f32 is not None:
                            ke = c_codes[pv].astype(np.int32)
                            for pos in range(1, k_end):
                                ke = (ke << 2) | c_codes[pv + pos].astype(np.int32)
                            w *= we_f32[ke]
                        if wc_f32 is not None:
                            gb = np.clip(cs_gc[pv + 50] - cs_gc[pv], gc_min, gc_max) - gc_min
                            cb = np.minimum(cs_cpg[pv + 49] - cs_cpg[pv], cpg_max)
                            w *= wc_f32[gb, cb]
                        if has_flank or has_fdinuc or has_ik4 or has_hp:
                            lf = np.zeros(len(pv), dtype=np.float32)
                            if has_flank:
                                for j in range(k_end, l_mono):
                                    lf += beta_pad[j, c_codes[pv + j]]
                            if has_fdinuc:
                                for j in range(max(0, k_end - 1), l_din - 1):
                                    lf += gamma_pad[j, c_codes[pv + j].astype(np.int32) * 5 + c_codes[pv + j + 1].astype(np.int32)]
                            if has_ik4:
                                lf += (cs_k4_p[pv + 47] - cs_k4_p[pv + k_end]).astype(np.float32)
                            if has_hp:
                                if hp_w8 != 0.0:
                                    lf += ((cs_hp8[pv + 43] - cs_hp8[pv]) > 0).astype(np.float32) * np.float32(hp_w8)
                                if hp_w12 != 0.0:
                                    lf += ((cs_hp12[pv + 39] - cs_hp12[pv]) > 0).astype(np.float32) * np.float32(hp_w12)
                            w *= np.exp(lf)
                        if has_cgi:
                            w *= eval_cgi_mult_np(pv + coff, cgi_starts_np, cgi_ends_np, cgi_depletion_weight).astype(np.float32)
                        w_plus[pv] = w

                sm = max(s0, k_valid - 1)
                if e0 > sm:
                    pm = np.arange(sm, e0, dtype=np.int64)
                    ok_m = (cs_n[pm + 1] - cs_n[pm - k_valid + 1]) == 0
                    if ok_m.any():
                        pv = pm[ok_m]
                        w = np.ones(len(pv), dtype=np.float32)
                        if we_f32 is not None:
                            ke = COMPLEMENT_LUT[c_codes[pv]].astype(np.int32)
                            for pos in range(1, k_end):
                                ke = (ke << 2) | COMPLEMENT_LUT[c_codes[pv - pos]].astype(np.int32)
                            w *= we_f32[ke]
                        if wc_f32 is not None:
                            gb = np.clip(cs_gc[pv + 1] - cs_gc[pv - 49], gc_min, gc_max) - gc_min
                            cb = np.minimum(cs_cpg[pv] - cs_cpg[pv - 49], cpg_max)
                            w *= wc_f32[gb, cb]
                        if has_flank or has_fdinuc or has_ik4 or has_hp:
                            lf = np.zeros(len(pv), dtype=np.float32)
                            if has_flank:
                                for j in range(k_end, l_mono):
                                    lf += beta_pad[j, COMPLEMENT_LUT[c_codes[pv - j]]]
                            if has_fdinuc:
                                for j in range(max(0, k_end - 1), l_din - 1):
                                    b_a = COMPLEMENT_LUT[c_codes[pv - j]].astype(np.int32)
                                    b_b = COMPLEMENT_LUT[c_codes[pv - j - 1]].astype(np.int32)
                                    lf += gamma_pad[j, b_a * 5 + b_b]
                            if has_ik4:
                                lf += (cs_k4_m[pv - k_end - 2] - cs_k4_m[pv - 49]).astype(np.float32)
                            if has_hp:
                                if hp_w8 != 0.0:
                                    lf += ((cs_hp8[pv - 6] - cs_hp8[pv - 49]) > 0).astype(np.float32) * np.float32(hp_w8)
                                if hp_w12 != 0.0:
                                    lf += ((cs_hp12[pv - 10] - cs_hp12[pv - 49]) > 0).astype(np.float32) * np.float32(hp_w12)
                            w *= np.exp(lf)
                        if has_cgi:
                            w *= eval_cgi_mult_np(pv + coff, cgi_starts_np, cgi_ends_np, cgi_depletion_weight).astype(np.float32)
                        w_minus[pv] = w

            w_both = np.maximum(w_plus, w_minus)
            sum_w += 0.5 * float(w_plus.astype(np.float64).sum() + w_minus.astype(np.float64).sum())
            b0 = coff // B
            b1 = (coff + clen - 1) // B + 1
            nb_c = b1 - b0
            pad_left = coff - b0 * B
            buf = np.zeros(nb_c * B, dtype=np.float32)
            buf[pad_left : pad_left + clen] = w_both
            m_c = buf.reshape(nb_c, B).max(axis=1)
            block_max[b0:b1] = np.maximum(block_max[b0:b1], m_c)

    # Float32 safety guard (1 + 1e-5) guarantees W_base / M_b <= 1.0 everywhere!
    block_max *= np.float32(1.0 + 1e-5)
    widths = np.full(n_blocks, B, dtype=np.float64)
    if n_blocks > 0:
        widths[-1] = float(total_len - (n_blocks - 1) * B)
    sum_m_valid = float(np.dot(block_max.astype(np.float64), widths))
    exact_acc = float(sum_w / max(sum_m_valid, 1e-30))
    w_max_genome = float(block_max.max()) if len(block_max) > 0 else 0.0

    diag: Dict[str, Any] = {
        "fingerprint": fp,
        "block_size": B,
        "n_blocks": n_blocks,
        "k_valid": k_valid,
        "w_max_genome": round(w_max_genome, 6),
        "exact_block_accept_rate": round(exact_acc, 6),
        "build_sec": round(time.perf_counter() - t0, 2),
        "loaded_from_cache": False,
    }
    if cache_dir is not None:
        import json

        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        tmp_npy = cdir / f"block_max_{fp}.{os.getpid()}.tmp.npy"
        np.save(tmp_npy, block_max)
        tmp_npy.replace(cdir / f"block_max_{fp}.npy")
        (cdir / f"block_max_{fp}.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    return block_max, diag


def build_pool_row_max(
    pool: np.ndarray,
    read_length: int,
    w_end: Optional[np.ndarray],
    w_comp: Optional[np.ndarray],
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    flank_log_weights: Optional[np.ndarray] = None,
    flank_dinuc_log_weights: Optional[np.ndarray] = None,
    interior_kmer4_log_weights: Optional[np.ndarray] = None,
    hp_log_weights: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Tuple[np.ndarray, float]:
    """Compute exact per-row maximum `M_row[n_rep]` over ALL directed SE windows in a 2D sequence pool.

    Returns `(row_max_f32[n_rep], exact_accept_rate_uniform_rows)`.
    """
    n_rep, l_rep = pool.shape
    rl = int(read_length)
    if n_rep == 0 or l_rep < rl:
        return np.zeros(n_rep, dtype=np.float32), 0.0

    has_end = w_end is not None and len(w_end) > 0
    k_end = 7 if (has_end and len(w_end) == N_END7) else (6 if (has_end and len(w_end) == N_END6) else 0)
    has_comp = w_comp is not None and np.asarray(w_comp).size > 0
    has_flank = flank_log_weights is not None and np.asarray(flank_log_weights).size > 0
    has_fdinuc = flank_dinuc_log_weights is not None and np.asarray(flank_dinuc_log_weights).size > 0
    has_ik4 = interior_kmer4_log_weights is not None and np.asarray(interior_kmer4_log_weights).size > 0
    has_hp = hp_log_weights is not None and np.asarray(hp_log_weights).size >= 2 and np.any(np.asarray(hp_log_weights) != 0.0)
    l_mono = int(np.asarray(flank_log_weights).shape[0]) if has_flank else 0
    l_din = (int(np.asarray(flank_dinuc_log_weights).shape[0]) + 1) if has_fdinuc else 0
    k_valid = min(rl, max(50, l_mono, l_din, k_end))
    max_off = l_rep - rl + 1

    we_f32 = np.asarray(w_end, dtype=np.float32) if has_end else None
    wc_f32 = np.asarray(w_comp, dtype=np.float32) if has_comp else None
    psi_k4_f32 = np.asarray(interior_kmer4_log_weights, dtype=np.float32).reshape(256) if has_ik4 else None
    hp_f32 = np.asarray(hp_log_weights, dtype=np.float32).reshape(2) if has_hp else None
    beta_pad = np.zeros((k_valid, 5), dtype=np.float32)
    if has_flank:
        b_in = np.asarray(flank_log_weights, dtype=np.float32)
        lim = min(k_valid, b_in.shape[0])
        beta_pad[:lim, :4] = b_in[:lim]
        if k_end > 0:
            beta_pad[:k_end, :] = 0.0
    gamma_pad = np.zeros((max(1, k_valid - 1), 25), dtype=np.float32)
    if has_fdinuc:
        g_in = np.asarray(flank_dinuc_log_weights, dtype=np.float32)
        lim = min(k_valid - 1, g_in.shape[0])
        for a in range(4):
            for b in range(4):
                gamma_pad[:lim, a * 5 + b] = g_in[:lim, (a << 2) | b]
        if k_end > 1:
            gamma_pad[: k_end - 1, :] = 0.0

    row_max = np.zeros(n_rep, dtype=np.float32)
    sum_w = 0.0
    use_gpu = isinstance(device, str) and device.startswith("cuda")
    if use_gpu:
        import torch

        dev = torch.device(device)
        pool_t = torch.from_numpy(np.ascontiguousarray(pool, dtype=np.uint8)).to(dev)
        we_t = torch.from_numpy(we_f32).to(dev) if we_f32 is not None else None
        wc_t = torch.from_numpy(wc_f32).to(dev) if wc_f32 is not None else None
        beta_t = torch.from_numpy(beta_pad).to(dev) if has_flank else None
        gamma_t = torch.from_numpy(gamma_pad).to(dev) if has_fdinuc else None
        psi_k4_t = torch.from_numpy(psi_k4_f32).to(dev) if psi_k4_f32 is not None else None
        hp_t = torch.from_numpy(hp_f32).to(dev) if hp_f32 is not None else None
        comp_lut = torch.tensor([3, 2, 1, 0, 4], device=dev, dtype=torch.uint8)
        r_k = torch.arange(k_valid, device=dev, dtype=torch.long)
        with torch.inference_mode():
            rm_t = torch.zeros(n_rep, device=dev, dtype=torch.float32)
            # Iterate over offsets (typically <= 200-400) vectorized across all n_rep rows!
            for off in range(max_off):
                x_p = pool_t[:, off : off + k_valid]
                x_m = comp_lut[pool_t[:, off + rl - 1 - r_k].long()]
                for xv in (x_p, x_m):
                    ok = (xv < 4).all(dim=1)
                    if not ok.any():
                        continue
                    xs = xv[ok]
                    w = torch.ones(xs.shape[0], device=dev, dtype=torch.float32)
                    if we_t is not None:
                        ke = xs[:, 0].to(torch.int64)
                        for pos in range(1, k_end):
                            ke = (ke << 2) | xs[:, pos].to(torch.int64)
                        w = w * we_t[ke]
                    if wc_t is not None:
                        x50 = xs[:, :50]
                        gb = ((x50 == 1) | (x50 == 2)).sum(dim=1).clamp(gc_min, gc_max) - gc_min
                        cb = ((x50[:, :-1] == 1) & (x50[:, 1:] == 2)).sum(dim=1).clamp(max=cpg_max)
                        w = w * wc_t[gb.long(), cb.long()]
                    if has_flank or has_fdinuc or has_ik4 or has_hp:
                        lf = torch.zeros(xs.shape[0], device=dev, dtype=torch.float32)
                        if beta_t is not None:
                            for j in range(k_end, min(k_valid, l_mono)):
                                lf = lf + beta_t[j, xs[:, j].long()]
                        if gamma_t is not None:
                            for j in range(max(0, k_end - 1), min(k_valid - 1, l_din - 1)):
                                lf = lf + gamma_t[j, xs[:, j].long() * 5 + xs[:, j + 1].long()]
                        if psi_k4_t is not None and k_valid >= k_end + 4:
                            lf = lf + eval_kmer4_logw_torch(xs, psi_k4_t, k_end=k_end)
                        if hp_t is not None:
                            lf = lf + eval_hp_logw_torch(xs, hp_t)
                        w = w * torch.exp(lf)
                    w_full = torch.zeros(n_rep, device=dev, dtype=torch.float32)
                    w_full[ok] = w
                    rm_t = torch.maximum(rm_t, w_full)
                    sum_w += 0.5 * float(w.double().sum().item())
            row_max = rm_t.cpu().numpy()
    else:
        r_k = np.arange(k_valid, dtype=np.int64)
        for off in range(max_off):
            x_p = pool[:, off : off + k_valid]
            x_m = COMPLEMENT_LUT[pool[:, off + rl - 1 - r_k]]
            for xv in (x_p, x_m):
                ok = (xv < 4).all(axis=1)
                if not ok.any():
                    continue
                xs = xv[ok]
                w = np.ones(len(xs), dtype=np.float32)
                if we_f32 is not None:
                    ke = xs[:, 0].astype(np.int32)
                    for pos in range(1, k_end):
                        ke = (ke << 2) | xs[:, pos].astype(np.int32)
                    w *= we_f32[ke]
                if wc_f32 is not None:
                    x50 = xs[:, :50]
                    gb = np.clip(((x50 == 1) | (x50 == 2)).sum(axis=1), gc_min, gc_max) - gc_min
                    cb = np.minimum(((x50[:, :-1] == 1) & (x50[:, 1:] == 2)).sum(axis=1), cpg_max)
                    w *= wc_f32[gb, cb]
                if has_flank or has_fdinuc or has_ik4 or has_hp:
                    lf = np.zeros(len(xs), dtype=np.float32)
                    if has_flank:
                        for j in range(k_end, min(k_valid, l_mono)):
                            lf += beta_pad[j, xs[:, j]]
                    if has_fdinuc:
                        for j in range(max(0, k_end - 1), min(k_valid - 1, l_din - 1)):
                            lf += gamma_pad[j, xs[:, j].astype(np.int32) * 5 + xs[:, j + 1].astype(np.int32)]
                    if psi_k4_f32 is not None and k_valid >= k_end + 4:
                        lf += eval_kmer4_logw_np(xs, psi_k4_f32, k_end=k_end).astype(np.float32)
                    if hp_f32 is not None:
                        lf += eval_hp_logw_np(xs, hp_f32).astype(np.float32)
                    w *= np.exp(lf)
                w_full = np.zeros(n_rep, dtype=np.float32)
                w_full[ok] = w
                row_max = np.maximum(row_max, w_full)
                sum_w += 0.5 * float(w.astype(np.float64).sum())

    row_max *= np.float32(1.0 + 1e-5)
    acc = float(sum_w / max(float(row_max.astype(np.float64).sum()) * max_off, 1e-30))
    return row_max, acc


def fit_joint_end7_comp_flank_table(
    real_end7_counts: np.ndarray,
    real_comp_counts: np.ndarray,
    real_posbase_counts: np.ndarray,
    proposal_samples_by_source: Mapping[str, Mapping[str, np.ndarray]],
    source_rates: Mapping[str, float],
    *,
    gc_min: int = 6,
    gc_max: int = 36,
    cpg_max: int = 2,
    pseudocount: float = 0.5,
    flank_l2: float = 0.0,
    flank_damping: float = 0.4,
    n_iters: int = 80,
    device: str = "cuda:0",
    real_dinuc_counts: Optional[np.ndarray] = None,
    fit_dinuc: bool = False,
    dinuc_l2: float = 0.0,
    real_interior_dinuc16: Optional[np.ndarray] = None,
    real_interior_kmer4: Optional[np.ndarray] = None,
    kmer4_l2: float = 5e-4,
    kmer4_damping: float = 0.4,
    kmer4_max_abs: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Joint GPU-accelerated mixture-aware IPF fitting `(w_end7, w_comp, flank_log_weights [, flank_dinuc])`.

    Each entry in `proposal_samples_by_source[src_name]` must provide:
      - `"k7"`: uint16/int32 `[N_s]` 7-mer indices `0..16383`
      - `"comp"`: uint8/int32 `[N_s]` flattened `GC x CpG` bin indices `0..n_comp-1`
      - `"flank"`: uint8 `[N_s, L_flank - 7]` bases at offsets `7..L_flank-1`
      - optional `"base_weight"`: float32 `[N_s]` importance / CGI / pileup weight (defaults to 1.0)
      - optional `"b6"`: uint8 `[N_s]` base at offset 6 (only needed if `fit_dinuc=True`)

    If `real_interior_dinuc16` (shape `(16,)`) is provided (and `fit_dinuc=False`), fits a
    shared 15-DOF interior dinucleotide log-potential across offsets `6..48` (tiled into
    `flank_dinuc_log_weights` of shape `(49, 16)`, zero on `0..5`) matching the exact 50-bp
    sliding-4-mer dinucleotide marginal jointly with `w_end7`, `w_comp`, and `flank_log_weights`.
    """
    import torch

    n_gc = int(gc_max) - int(gc_min) + 1
    n_cpg = int(cpg_max) + 1
    n_comp = n_gc * n_cpg

    re = np.asarray(real_end7_counts, dtype=np.float64)
    rc = np.asarray(real_comp_counts, dtype=np.float64).reshape(-1)
    rpb = np.asarray(real_posbase_counts, dtype=np.float64)
    if re.shape != (N_END7,):
        raise ValueError(f"real_end7_counts must have shape ({N_END7},), got {re.shape}")
    if rc.shape != (n_comp,):
        raise ValueError(f"real_comp_counts must have {n_comp} entries, got {real_comp_counts.shape}")
    if rpb.ndim != 2 or rpb.shape[1] != 4 or rpb.shape[0] < 8:
        raise ValueError(f"real_posbase_counts must have shape (L>=8, 4), got {rpb.shape}")
    l_flank = int(rpb.shape[0])
    n_fpos = l_flank - 7

    fit_int_dn16 = real_interior_dinuc16 is not None
    fit_int_k4 = real_interior_kmer4 is not None
    if fit_dinuc and fit_int_dn16:
        raise ValueError("Pass either fit_dinuc=True or real_interior_dinuc16, not both")
    if fit_dinuc:
        if real_dinuc_counts is None:
            raise ValueError("real_dinuc_counts is required when fit_dinuc=True")
        rdn = np.asarray(real_dinuc_counts, dtype=np.float64)
        if rdn.shape != (l_flank - 1, 16):
            raise ValueError(f"real_dinuc_counts must have shape {(l_flank - 1, 16)}, got {rdn.shape}")
    if fit_int_dn16:
        if l_flank < 50:
            raise ValueError(f"real_interior_dinuc16 requires l_flank >= 50, got {l_flank}")
        rdn16 = np.asarray(real_interior_dinuc16, dtype=np.float64)
        if rdn16.shape != (16,) or float(rdn16.sum()) <= 0.0:
            raise ValueError(f"real_interior_dinuc16 must be positive shape (16,), got {rdn16.shape}")
    if fit_int_k4:
        if l_flank < 50:
            raise ValueError(f"real_interior_kmer4 requires l_flank >= 50, got {l_flank}")
        rk4 = np.asarray(real_interior_kmer4, dtype=np.float64)
        if rk4.shape != (256,) or float(rk4.sum()) <= 0.0:
            raise ValueError(f"real_interior_kmer4 must be positive shape (256,), got {rk4.shape}")

    active: list[Tuple[str, float, Mapping[str, np.ndarray]]] = []
    for sname, sdict in proposal_samples_by_source.items():
        r_s = float(source_rates.get(sname, 0.0))
        if r_s > 0.0 and len(sdict["k7"]) > 0:
            active.append((sname, r_s, sdict))
    if not active:
        raise ValueError("No active proposal sources")
    r_tot = sum(r for _, r, _ in active)
    active = [(nm, r / r_tot, sd) for nm, r, sd in active]

    dev = torch.device(device if (isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    with torch.inference_mode():
        # Stage samples on device
        src_gpu = []
        pres_e_c = torch.zeros(N_END7, device=dev, dtype=torch.float64)
        pres_c_c = torch.zeros(n_comp, device=dev, dtype=torch.float64)
        for nm, r_s, sd in active:
            k7_t = torch.from_numpy(np.ascontiguousarray(sd["k7"], dtype=np.int32)).to(dev, dtype=torch.long)
            cb_t = torch.from_numpy(np.ascontiguousarray(sd["comp"], dtype=np.int32)).to(dev, dtype=torch.long)
            fl_t = torch.from_numpy(np.ascontiguousarray(sd["flank"][:, :n_fpos], dtype=np.uint8)).to(dev)
            if "base_weight" in sd and sd["base_weight"] is not None:
                bw_t = torch.from_numpy(np.ascontiguousarray(sd["base_weight"], dtype=np.float32)).to(dev)
            else:
                bw_t = torch.ones(k7_t.shape[0], device=dev, dtype=torch.float32)
            bw_t = bw_t / bw_t.double().sum().clamp(min=1e-30).float()
            pres_e_c += torch.bincount(k7_t, weights=bw_t.double(), minlength=N_END7)
            pres_c_c += torch.bincount(cb_t, weights=bw_t.double(), minlength=n_comp)
            b6_t = (
                torch.from_numpy(np.ascontiguousarray(sd["b6"], dtype=np.uint8)).to(dev)
                if (fit_dinuc and "b6" in sd and sd["b6"] is not None)
                else (k7_t & 3).to(torch.uint8)
            )
            src_gpu.append((nm, r_s, k7_t, cb_t, fl_t, bw_t, b6_t))

        pres_e_np = (pres_e_c.cpu().numpy() > 0.0)
        pres_c_np = (pres_c_c.cpu().numpy() > 0.0)
        n_pe = int(pres_e_np.sum())
        n_pc = int(pres_c_np.sum())

        alpha = float(pseudocount)
        pe_np = np.zeros(N_END7, dtype=np.float64)
        pe_np[pres_e_np] = (re[pres_e_np] + alpha) / (float(re[pres_e_np].sum()) + n_pe * alpha)
        pc_np = np.zeros(n_comp, dtype=np.float64)
        pc_np[pres_c_np] = (rc[pres_c_np] + alpha) / (float(rc[pres_c_np].sum()) + n_pc * alpha)
        pb_t_np = (rpb[7:l_flank] + alpha) / (rpb[7:l_flank].sum(axis=1, keepdims=True) + 4.0 * alpha)

        pe_t = torch.from_numpy(pe_np).to(dev)
        pc_t = torch.from_numpy(pc_np).to(dev)
        pb_tgt = torch.from_numpy(pb_t_np).to(dev)  # [n_fpos, 4]
        pres_e_t = torch.from_numpy(pres_e_np).to(dev)
        pres_c_t = torch.from_numpy(pres_c_np).to(dev)

        if fit_dinuc:
            dn_t_np = (rdn[6 : l_flank - 1] + alpha) / (rdn[6 : l_flank - 1].sum(axis=1, keepdims=True) + 16.0 * alpha)
            dn_tgt = torch.from_numpy(dn_t_np).to(dev)  # [n_fpos, 16] for pairs (6,7)..(L-2,L-1)

        if fit_int_dn16:
            dn16_tgt_np = rdn16 / float(rdn16.sum())
            dn16_tgt = torch.from_numpy(dn16_tgt_np).to(dev)
            gamma16_t = torch.zeros(16, device=dev, dtype=torch.float64)
            # Precompute exact uint8 [N_s, 16] interior dinuc counts (steps 6..48, 43 steps)
            # and 3x-scaled 141-slot kmer4-equivalent dinuc counts (steps 0..48) once per source!
            # Weights on steps 0..48: [1, 2, 3, ..., 3, 2, 1] (sums to 141 = 47 * 3).
            int_dn_list = []
            k4_dn_list = []
            step_p = 2_000_000
            end_shifts = (10, 8, 6, 4, 2, 0)
            end_mults = (1, 2, 3, 3, 3, 3)
            for _, _, k7_t, _, fl_t, _, b6_t in src_gpu:
                n_s = int(k7_t.shape[0])
                icnt = torch.zeros((n_s, 16), device=dev, dtype=torch.uint8)
                kcnt = torch.zeros((n_s, 16), device=dev, dtype=torch.uint8)
                for c0 in range(0, n_s, step_p):
                    c1 = min(n_s, c0 + step_p)
                    sk7 = k7_t[c0:c1]
                    sfl = fl_t[c0:c1, :43]  # offsets 7..49 (43 bases)
                    sb6 = b6_t[c0:c1]
                    prev_i = torch.cat([sb6.unsqueeze(1), sfl[:, :-1]], dim=1).long()
                    d_int = (prev_i << 2) | sfl.long()  # [m, 43] for pairs (6,7)..(48,49)
                    # Interior counts (steps 6..48, uniform weight 1)
                    for d_i in range(16):
                        m_int = (d_int == d_i)
                        icnt[c0:c1, d_i] = m_int.sum(dim=1).to(torch.uint8)
                        # Exact 141-slot kmer4-matched weight: steps 6..46 get 3, step 47 gets 2, step 48 gets 1
                        kw = (
                            m_int[:, :41].sum(dim=1) * 3
                            + m_int[:, 41].long() * 2
                            + m_int[:, 42].long()
                        )
                        for sh, mult in zip(end_shifts, end_mults):
                            kw = kw + (((sk7 >> sh) & 15) == d_i).long() * mult
                        kcnt[c0:c1, d_i] = kw.to(torch.uint8)
                int_dn_list.append(icnt)
                k4_dn_list.append(kcnt)
        else:
            gamma16_t = None
            int_dn_list = []
            k4_dn_list = []

        if fit_int_k4:
            k4_tgt_np = rk4 / float(rk4.sum())
            k4_tgt = torch.from_numpy(k4_tgt_np).to(dev)
            psi_k4_t = torch.zeros(256, device=dev, dtype=torch.float64)
            # Orthonormal basis of the exact 5-dim collinear subspace {1, n_A, n_C, n_G, n_cg} already
            # spanned by `flank_log_weights` (A/C/G/T) and `comp_gc_cpg_weights` (GC x CpG), preventing
            # gauge tug-of-war between `beta_flank`, `w_comp`, and `psi_k4`!
            _k4i = np.arange(256, dtype=np.int32)
            _b0, _b1, _b2, _b3 = (_k4i >> 6) & 3, (_k4i >> 4) & 3, (_k4i >> 2) & 3, _k4i & 3
            _na = ((_b0 == 0).astype(np.float64) + (_b1 == 0) + (_b2 == 0) + (_b3 == 0))
            _nc = ((_b0 == 1).astype(np.float64) + (_b1 == 1) + (_b2 == 1) + (_b3 == 1))
            _ng = ((_b0 == 2).astype(np.float64) + (_b1 == 2) + (_b2 == 2) + (_b3 == 2))
            _ncg = (((_b0 == 1) & (_b1 == 2)).astype(np.float64) + ((_b1 == 1) & (_b2 == 2))
                    + ((_b2 == 1) & (_b3 == 2)))
            _q_col, _ = np.linalg.qr(np.column_stack([np.ones(256, dtype=np.float64), _na, _nc, _ng, _ncg]))
            q_col_t = torch.from_numpy(_q_col.astype(np.float64)).to(dev)
            # Precompute uint8 [N_s, 40] interior 4-mers (offsets 7..46) & uint8 [N_s, 7] end/boundary 4-mers (0..6)
            k4_int_list = []
            k4_end_list = []
            step_k4 = 2_000_000
            sh7_t = torch.tensor([12, 10, 8, 6, 4, 2, 0], device=dev, dtype=torch.long)
            for _, _, k7_t, _, fl_t, _, _ in src_gpu:
                n_s = int(k7_t.shape[0])
                k_int = torch.empty((n_s, 40), device=dev, dtype=torch.uint8)
                k_end7 = torch.empty((n_s, 7), device=dev, dtype=torch.uint8)
                for c0 in range(0, n_s, step_k4):
                    c1 = min(n_s, c0 + step_k4)
                    sf = fl_t[c0:c1, :43].long()
                    ki = (sf[:, :-3] << 6) | (sf[:, 1:-2] << 4) | (sf[:, 2:-1] << 2) | sf[:, 3:]
                    k_int[c0:c1] = ki.to(torch.uint8)
                    x06 = (k7_t[c0:c1, None] >> sh7_t[None, :]) & 3
                    xb10 = torch.cat([x06, sf[:, :3]], dim=1)
                    ke7 = (xb10[:, :-3] << 6) | (xb10[:, 1:-2] << 4) | (xb10[:, 2:-1] << 2) | xb10[:, 3:]
                    k_end7[c0:c1] = ke7.to(torch.uint8)
                k4_int_list.append(k_int)
                k4_end_list.append(k_end7)
        else:
            k4_tgt = None
            psi_k4_t = None
            k4_int_list = []
            k4_end_list = []

        k4_l2_f = float(kmer4_l2)
        k4_damp_f = float(kmer4_damping)
        k4_max_f = float(kmer4_max_abs)

        we_t = torch.where(pres_e_t, torch.ones(N_END7, device=dev, dtype=torch.float64), torch.zeros(N_END7, device=dev, dtype=torch.float64))
        wc_t = torch.where(pres_c_t, torch.ones(n_comp, device=dev, dtype=torch.float64), torch.zeros(n_comp, device=dev, dtype=torch.float64))
        beta_t = torch.zeros((n_fpos, 4), device=dev, dtype=torch.float64)
        gamma_t = torch.zeros((n_fpos, 16), device=dev, dtype=torch.float64)

        pos_idx_t = torch.arange(n_fpos, device=dev, dtype=torch.long).unsqueeze(0)
        eps_t = torch.tensor(1e-30, device=dev, dtype=torch.float64)
        flank_l2_f = float(flank_l2)
        dinuc_l2_f = float(dinuc_l2)
        damp = float(flank_damping)

        def _accum_pb(fl_t, wn, mpb_out):
            n_s = int(fl_t.shape[0])
            step_c = 2_000_000
            for c0 in range(0, n_s, step_c):
                c1 = min(n_s, c0 + step_c)
                sub_f = fl_t[c0:c1]
                sub_w = wn[c0:c1]
                for b in range(4):
                    mpb_out[:, b] += (sub_f == b).double().T @ sub_w

        def _accum_dn(fl_t, b6_t, wn, mdn_out):
            n_s = int(fl_t.shape[0])
            step_c = 1_000_000
            for c0 in range(0, n_s, step_c):
                c1 = min(n_s, c0 + step_c)
                sub_f = fl_t[c0:c1]
                sub_b6 = b6_t[c0:c1]
                sub_w = wn[c0:c1]
                prev_all = torch.cat([sub_b6.unsqueeze(1), sub_f[:, :-1]], dim=1).long()
                d16 = (prev_all << 2) | sub_f.long()
                for d_i in range(16):
                    mdn_out[:, d_i] += (d16 == d_i).double().T @ sub_w

        def _compute_source_weights():
            w_list = []
            zs: Dict[str, float] = {}
            we_f = we_t.float()
            wc_f = wc_t.float()
            beta_f = beta_t.float()
            gamma_f = gamma_t.float() if fit_dinuc else None
            g16_f = gamma16_t.float() if (fit_int_dn16 and gamma16_t is not None) else None
            psi_f = psi_k4_t.float() if (fit_int_k4 and psi_k4_t is not None) else None
            step_c = 4_000_000
            for s_i, (nm, r_s, k7_t, cb_t, fl_t, bw_t, b6_t) in enumerate(src_gpu):
                n_s = int(k7_t.shape[0])
                w_eff = torch.empty(n_s, device=dev, dtype=torch.float64)
                icnt_s = int_dn_list[s_i] if fit_int_dn16 else None
                k4i_s = k4_int_list[s_i] if fit_int_k4 else None
                for c0 in range(0, n_s, step_c):
                    c1 = min(n_s, c0 + step_c)
                    sub_f = fl_t[c0:c1]
                    lf = beta_f[pos_idx_t, sub_f.long()].sum(dim=1)
                    if fit_dinuc and gamma_f is not None:
                        prev_all = torch.cat([b6_t[c0:c1].unsqueeze(1), sub_f[:, :-1]], dim=1).long()
                        d16 = (prev_all << 2) | sub_f.long()
                        lf = lf + gamma_f[pos_idx_t, d16].sum(dim=1)
                    elif fit_int_dn16 and g16_f is not None and icnt_s is not None:
                        lf = lf + icnt_s[c0:c1].float() @ g16_f
                    if fit_int_k4 and psi_f is not None and k4i_s is not None:
                        lf = lf + psi_f[k4i_s[c0:c1].long()].sum(dim=1)
                    w_raw = we_f[k7_t[c0:c1]] * wc_f[cb_t[c0:c1]] * torch.exp(lf)
                    w_eff[c0:c1] = (bw_t[c0:c1] * w_raw).double()
                z_s = float(w_eff.sum().item())
                zs[nm] = z_s
                if z_s > 0.0:
                    w_norm = w_eff * (r_s / z_s)
                else:
                    w_norm = torch.zeros_like(w_eff)
                w_list.append((nm, k7_t, cb_t, fl_t, b6_t, w_norm))
            return w_list, zs

        for _ in range(int(n_iters)):
            # 1. Update w_end7
            w_list, _ = _compute_source_weights()
            me_t = torch.zeros(N_END7, device=dev, dtype=torch.float64)
            for _, k7_t, _, _, _, wn in w_list:
                me_t += torch.bincount(k7_t, weights=wn, minlength=N_END7)
            me_t /= me_t.sum().clamp(min=1e-30)
            we_t = torch.where(pres_e_t & (me_t > 0.0), we_t * (pe_t / torch.maximum(me_t, eps_t)), torch.zeros_like(we_t))

            # 2. Update w_comp
            w_list, _ = _compute_source_weights()
            mc_t = torch.zeros(n_comp, device=dev, dtype=torch.float64)
            for _, _, cb_t, _, _, wn in w_list:
                mc_t += torch.bincount(cb_t, weights=wn, minlength=n_comp)
            mc_t /= mc_t.sum().clamp(min=1e-30)
            wc_t = torch.where(pres_c_t & (mc_t > 0.0), wc_t * (pc_t / torch.maximum(mc_t, eps_t)), torch.zeros_like(wc_t))

            # 3. Update flank mononucleotide beta[7..L-1, 4] (simultaneous damped coordinate step + L2 ridge)
            w_list, _ = _compute_source_weights()
            mpb = torch.zeros((n_fpos, 4), device=dev, dtype=torch.float64)
            for _, _, _, fl_t, _, wn in w_list:
                _accum_pb(fl_t, wn, mpb)
            mpb /= mpb.sum(dim=1, keepdim=True).clamp(min=1e-30)
            step_b = damp * torch.log(torch.maximum(pb_tgt, eps_t) / torch.maximum(mpb, eps_t))
            beta_t = beta_t + step_b
            if flank_l2_f > 0.0:
                beta_t = beta_t / (1.0 + flank_l2_f)
            beta_t = beta_t - beta_t.mean(dim=1, keepdim=True)

            # 4. Optional dinucleotide flank gamma[6..L-2, 16] OR shared 15-DOF interior 16-dinuc
            if fit_dinuc:
                w_list, _ = _compute_source_weights()
                mdn = torch.zeros((n_fpos, 16), device=dev, dtype=torch.float64)
                for _, _, _, fl_t, b6_t, wn in w_list:
                    _accum_dn(fl_t, b6_t, wn, mdn)
                mdn /= mdn.sum(dim=1, keepdim=True).clamp(min=1e-30)
                step_g = 0.5 * damp * torch.log(torch.maximum(dn_tgt, eps_t) / torch.maximum(mdn, eps_t))
                gamma_t = gamma_t + step_g
                if dinuc_l2_f > 0.0:
                    gamma_t = gamma_t / (1.0 + dinuc_l2_f)
                gamma_t = gamma_t - gamma_t.mean(dim=1, keepdim=True)
            elif fit_int_dn16 and gamma16_t is not None:
                w_list, _ = _compute_source_weights()
                mdn16 = torch.zeros(16, device=dev, dtype=torch.float64)
                for s_i, (_, _, _, _, _, wn) in enumerate(w_list):
                    kc = k4_dn_list[s_i]
                    n_s = int(kc.shape[0])
                    for c0 in range(0, n_s, 4_000_000):
                        c1 = min(n_s, c0 + 4_000_000)
                        mdn16 += kc[c0:c1].double().T @ wn[c0:c1]
                mdn16 /= mdn16.sum().clamp(min=1e-30)
                step_g16 = 0.25 * damp * torch.log(torch.maximum(dn16_tgt, eps_t) / torch.maximum(mdn16, eps_t))
                gamma16_t = gamma16_t + step_g16
                if dinuc_l2_f > 0.0:
                    gamma16_t = gamma16_t / (1.0 + dinuc_l2_f)
                gamma16_t = gamma16_t - gamma16_t.mean()

            # 5. Optional 256-dim interior 4-mer log-potential psi[256] across offsets 7..46 (40 slots)
            if fit_int_k4 and psi_k4_t is not None and k4_tgt is not None:
                w_list, _ = _compute_source_weights()
                mk4 = torch.zeros(256, device=dev, dtype=torch.float64)
                for s_i, (_, _, _, _, _, wn) in enumerate(w_list):
                    ki_s = k4_int_list[s_i]
                    ke_s = k4_end_list[s_i]
                    n_s = int(ki_s.shape[0])
                    for c0 in range(0, n_s, 1_000_000):
                        c1 = min(n_s, c0 + 1_000_000)
                        w_c = wn[c0:c1]
                        mk4 += torch.bincount(
                            ki_s[c0:c1].long().reshape(-1),
                            weights=w_c.unsqueeze(1).expand(-1, 40).reshape(-1),
                            minlength=256,
                        )
                        mk4 += torch.bincount(
                            ke_s[c0:c1].long().reshape(-1),
                            weights=w_c.unsqueeze(1).expand(-1, 7).reshape(-1),
                            minlength=256,
                        )
                mk4 /= mk4.sum().clamp(min=1e-30)
                step_k4_u = 0.25 * k4_damp_f * torch.log(torch.maximum(k4_tgt, eps_t) / torch.maximum(mk4, eps_t))
                psi_k4_t = psi_k4_t + step_k4_u
                if k4_l2_f > 0.0:
                    psi_k4_t = psi_k4_t / (1.0 + k4_l2_f)
                psi_k4_t = psi_k4_t - q_col_t @ (q_col_t.T @ psi_k4_t)
                if k4_max_f > 0.0:
                    psi_k4_t = torch.clamp(psi_k4_t, -k4_max_f, k4_max_f)
                    psi_k4_t = psi_k4_t - q_col_t @ (q_col_t.T @ psi_k4_t)

        # Final marginal diagnostics
        w_list, zs = _compute_source_weights()
        me_t = torch.zeros(N_END7, device=dev, dtype=torch.float64)
        mc_t = torch.zeros(n_comp, device=dev, dtype=torch.float64)
        mpb = torch.zeros((n_fpos, 4), device=dev, dtype=torch.float64)
        mdn16_f = torch.zeros(16, device=dev, dtype=torch.float64)
        for s_i, (_, k7_t, cb_t, fl_t, _, wn) in enumerate(w_list):
            me_t += torch.bincount(k7_t, weights=wn, minlength=N_END7)
            mc_t += torch.bincount(cb_t, weights=wn, minlength=n_comp)
            _accum_pb(fl_t, wn, mpb)
            if fit_int_dn16:
                kc = k4_dn_list[s_i]
                for c0 in range(0, int(kc.shape[0]), 4_000_000):
                    c1 = min(int(kc.shape[0]), c0 + 4_000_000)
                    mdn16_f += kc[c0:c1].double().T @ wn[c0:c1]
        me_t /= me_t.sum().clamp(min=1e-30)
        mc_t /= mc_t.sum().clamp(min=1e-30)
        mpb /= mpb.sum(dim=1, keepdim=True).clamp(min=1e-30)

        e7_l1 = float((me_t - pe_t).abs().sum().item())
        comp_l1 = float((mc_t - pc_t).abs().sum().item())
        pb_max_err = float((mpb - pb_tgt).abs().max().item())
        dn16_l1 = 0.0
        if fit_int_dn16:
            mdn16_f /= mdn16_f.sum().clamp(min=1e-30)
            dn16_l1 = float((mdn16_f - dn16_tgt).abs().sum().item())
        k4_l1 = 0.0
        if fit_int_k4 and psi_k4_t is not None and k4_tgt is not None:
            mk4_f = torch.zeros(256, device=dev, dtype=torch.float64)
            for s_i, (_, _, _, _, _, wn) in enumerate(w_list):
                ki_s = k4_int_list[s_i]
                ke_s = k4_end_list[s_i]
                n_s = int(ki_s.shape[0])
                for c0 in range(0, n_s, 1_000_000):
                    c1 = min(n_s, c0 + 1_000_000)
                    w_c = wn[c0:c1]
                    mk4_f += torch.bincount(
                        ki_s[c0:c1].long().reshape(-1),
                        weights=w_c.unsqueeze(1).expand(-1, 40).reshape(-1),
                        minlength=256,
                    )
                    mk4_f += torch.bincount(
                        ke_s[c0:c1].long().reshape(-1),
                        weights=w_c.unsqueeze(1).expand(-1, 7).reshape(-1),
                        minlength=256,
                    )
            mk4_f /= mk4_f.sum().clamp(min=1e-30)
            k4_l1 = float((mk4_f - k4_tgt).abs().sum().item())
            psi_k4_np = psi_k4_t.cpu().numpy()
        else:
            psi_k4_np = np.zeros(0, dtype=np.float64)

        we_np = we_t.cpu().numpy()
        wc_np = wc_t.cpu().numpy()
        beta_full = np.zeros((l_flank, 4), dtype=np.float64)
        beta_full[7:l_flank, :] = beta_t.cpu().numpy()
        if fit_dinuc:
            gamma_full = np.zeros((l_flank - 1, 16), dtype=np.float64)
            gamma_full[6 : l_flank - 1, :] = gamma_t.cpu().numpy()
        elif fit_int_dn16 and gamma16_t is not None:
            gamma_full = np.zeros((49, 16), dtype=np.float64)
            gamma_full[6:49, :] = gamma16_t.cpu().numpy()[None, :]
        else:
            gamma_full = np.zeros((0, 0), dtype=np.float64)

    # Canonical gauge normalization
    we_s = float(we_np[pres_e_np].mean())
    wc_s = float(wc_np[pres_c_np].mean())
    if we_s > 0.0:
        we_np /= we_s
        zs = {k: v / we_s for k, v in zs.items()}
    if wc_s > 0.0:
        wc_np /= wc_s
        zs = {k: v / wc_s for k, v in zs.items()}
    wc_2d = wc_np.reshape(n_gc, n_cpg)

    has_gamma_out = bool(fit_dinuc or fit_int_dn16)
    _, w_max_dp = compute_exact_combined_max(
        we_np, wc_2d, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
        flank_log_weights=beta_full,
        flank_dinuc_log_weights=gamma_full if has_gamma_out else None,
        interior_kmer4_log_weights=psi_k4_np if fit_int_k4 else None,
    )
    per_src_dp_acc = {nm: round(float(zs[nm] / w_max_dp), 6) for nm, _, _ in active}
    mix_dp_acc = sum(r_s * (zs[nm] / w_max_dp) for nm, r_s, _ in active)

    diag: Dict[str, Any] = {
        "n_end7_present": n_pe,
        "n_end7_total": N_END7,
        "n_comp_present": n_pc,
        "n_comp_total": n_comp,
        "l_flank": l_flank,
        "fit_dinuc": bool(fit_dinuc),
        "fit_interior_dinuc16": bool(fit_int_dn16),
        "fit_interior_kmer4": bool(fit_int_k4),
        "flank_l2": flank_l2_f,
        "gc_min": int(gc_min),
        "gc_max": int(gc_max),
        "cpg_max": int(cpg_max),
        "w_end7_max": round(float(we_np.max()), 6),
        "w_comp_max": round(float(wc_2d.max()), 6),
        "flank_beta_abs_max": round(float(np.abs(beta_full).max()), 6),
        "interior_dinuc16_abs_max": round(float(np.abs(gamma_full).max()), 6) if fit_int_dn16 else 0.0,
        "interior_kmer4_abs_max": round(float(np.abs(psi_k4_np).max()), 6) if fit_int_k4 else 0.0,
        "interior_kmer4_log_weights": psi_k4_np.tolist() if fit_int_k4 else [],
        "w_max_true_dp": round(float(w_max_dp), 6),
        "expected_dp_accept_rate_by_source": per_src_dp_acc,
        "expected_dp_accept_rate_mixture": round(float(mix_dp_acc), 6),
        "ipf_end7_l1_err": round(e7_l1, 8),
        "ipf_comp_l1_err": round(comp_l1, 8),
        "ipf_posbase_max_abs_err": round(pb_max_err, 8),
        "ipf_interior_dinuc16_l1_err": round(dn16_l1, 8),
        "ipf_interior_kmer4_l1_err": round(k4_l1, 8),
        "source_rates": {nm: round(r_s, 6) for nm, r_s, _ in active},
    }
    return we_np, wc_2d, beta_full, gamma_full, diag

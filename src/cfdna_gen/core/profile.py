"""
Fragmentomics & Sequencer Physics Profile for cfdna-gen v2.

Stores:
  - 861-dim exact exponential-family MaxEnt natural parameters `theta`:
      [0:256]   end4 (5' 4-mer cleavage preferences: DNASE1L3 CCCA, DFFB, DNASE1)
      [256:456] posbase (50 x 4 positional base weights capturing BOTH 0..15 cleavage
                and 16..49 10.4 bp histone minor/major-groove rotational wrapping!)
      [456:507] gc_hist (51-bin GC content envelope)
      [507:763] kmer4 (256 internal 4-mer chromatin/sequence composition tilt)
      [763:859] end_dinuc (6 x 16 cleavage-boundary dinucleotide interactions)
      [859:861] homopolymer indicators (hp >= 8, hp >= 12)
  - Fisher-Rao information-geometry cohort latent basis (theta_mean, basis_theta,
    sig_std, dup_mean, basis_dup) for realistic inter-sample cohort variance
  - Nucleosomal fragment-length ladders (maternal, fetal, ctDNA) with 10.4 bp
    sub-nucleosomal sawtooth peaks + 167 bp mononucleosome + 330 bp dinucleosome tail
  - Sequencer platform physics (NovaSeq 2x150, DNBSEQ 2x100, NextSeq 1x75, HiSeq 1x50):
    coupled Q-curves, Q-coupled error rates, Illumina GGC context error boost,
    adapter read-through, 2-color poly-G rate, and neutral instrument headers.

The default profile for the v2.6 engine is `v26_default` (NextSeq 75 biophysical
parameters plus the frozen v2.6 structural settings). `default_biophysical` remains
available as a legacy platform preset. Both are built from published biophysical
constants. The cohort-fitted research weights are not bundled.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

FEATURE_DIM = 861  # 256 + 200 + 51 + 256 + 96 + 2
TRUSEQ_ADAPTER = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC"
MGI_ADAPTER = "AAGTCGGAGGCCAAGCGGTCTTAGGAAGACAA"


def _encode_adapter(seq: str, read_len: int) -> np.ndarray:
    tmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    rep = (seq * ((read_len // len(seq)) + 2))[:read_len]
    return np.array([tmap[c] for c in rep], dtype=np.uint8)


def _gaussian_smooth_unit_var(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy 1D Gaussian smoothing preserving unit variance for white noise (reflect-padded)."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.shape[0]
    if n <= 1 or sigma <= 0.0:
        return x.copy()
    hw = int(math.ceil(4.0 * float(sigma)))
    if hw <= 0:
        return x.copy()
    kx = np.arange(-hw, hw + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / float(sigma)) ** 2)
    norm = float(np.sqrt(np.sum(ker * ker)))
    if norm > 0.0:
        ker /= norm
    mode = "reflect" if n > hw else "symmetric"
    padded = np.pad(x, hw, mode=mode)
    return np.convolve(padded, ker, mode="valid")


def _biophysical_length_ladder(
    mode: float,
    sigma: float,
    dinuc_weight: float,
    sawtooth_amp: float,
    right_shoulder: float = 0.14,
    min_len: int = 50,
    max_len: int = 520,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Published biophysical cfDNA length distribution:
      - Mononucleosome peak (167 bp maternal, ~145 bp fetal, ~138 bp ctDNA)
      - Sub-nucleosomal shoulder with 10.4 bp rotational sawtooth
      - Realistic right nucleosomal tail (~190-230 bp) + small dinucleosomal peak (~330 bp)
    """
    lv = np.arange(min_len, max_len + 1, dtype=np.int32)
    x = lv.astype(np.float64)
    left_sig = sigma * 1.12
    right_sig = sigma * 1.02
    mono = np.where(
        x <= mode,
        np.exp(-0.5 * ((x - mode) / left_sig) ** 2),
        np.exp(-0.5 * ((x - mode) / right_sig) ** 2),
    )
    # Realistic mononucleosome right-tail shoulder (linker protection 185-230 bp)
    r_tail = right_shoulder * np.exp(-0.5 * ((x - (mode + 26.0)) / 24.0) ** 2)
    # 10.4 bp sub-nucleosomal rotational sawtooth (canonical 143/133/122/112/101 peaks)
    sub_env = np.exp(-0.5 * ((x - 122.0) / 24.0) ** 2) * (x < 156.0)
    sawtooth = 1.0 + sawtooth_amp * sub_env * np.cos(2.0 * math.pi * (x - 143.0) / 10.4)
    # Realistic small dinucleosome & tiny trinucleosome tail (avoids BWA proper-pair cutoff distortion)
    dinuc = dinuc_weight * np.exp(-0.5 * ((x - 332.0) / 36.0) ** 2)
    trinuc = 0.05 * dinuc_weight * np.exp(-0.5 * ((x - 492.0) / 40.0) ** 2)
    w = np.maximum((mono + r_tail) * sawtooth + dinuc + trinuc, 1e-8)
    w /= w.sum()
    return lv, w.astype(np.float64)


_KMER4_ORTHO_Q5: Optional[np.ndarray] = None


def _get_kmer4_ortho_basis() -> np.ndarray:
    """Return cached `(256, 5)` orthonormal basis spanning `[1, n_A, n_C, n_G, n_cg]`."""
    global _KMER4_ORTHO_Q5
    if _KMER4_ORTHO_Q5 is None:
        k4i = np.arange(256, dtype=np.int32)
        b0, b1, b2, b3 = (k4i >> 6) & 3, (k4i >> 4) & 3, (k4i >> 2) & 3, k4i & 3
        n_a = ((b0 == 0).astype(np.float64) + (b1 == 0) + (b2 == 0) + (b3 == 0))
        n_c = ((b0 == 1).astype(np.float64) + (b1 == 1) + (b2 == 1) + (b3 == 1))
        n_g = ((b0 == 2).astype(np.float64) + (b1 == 2) + (b2 == 2) + (b3 == 2))
        n_cg = (((b0 == 1) & (b1 == 2)).astype(np.float64) + ((b1 == 1) & (b2 == 2)) + ((b2 == 1) & (b3 == 2)))
        B = np.column_stack([np.ones(256, dtype=np.float64), n_a, n_c, n_g, n_cg])
        q_k4, _ = np.linalg.qr(B)
        _KMER4_ORTHO_Q5 = q_k4
    return _KMER4_ORTHO_Q5


def _polyg_early_base_g50_odds(prof: "FragmentomicsProfile") -> float:
    """Base pure-G50 odds ``p0 / (1 - p0)`` when ``polyg_early_mode == 'scatter'``."""
    if str(getattr(prof, "polyg_early_mode", "prefix")) != "scatter":
        return 0.0
    probs = np.asarray(getattr(prof, "polyg_early_start_probs", np.zeros(0)), dtype=np.float64).reshape(-1)
    if len(probs) < 2:
        return 0.0
    probs = np.maximum(probs, 0.0)
    s = float(probs.sum())
    if s <= 0.0:
        return 0.0
    p0 = float(probs[0] / s)
    return float(p0 / max(1.0 - p0, 1e-6))


def _biophysical_theta() -> np.ndarray:
    """
    100% commercially clean biophysical natural parameters (861-dim) encoding:
      - DNASE1L3 5' CC/CCCA/CCTT/CCAG + CA/TG cleavage preference
      - DFFB purine/pyrimidine boundary preference
      - Phase-aligned 10.4 bp histone octamer WW (A/T) vs SS (G/C) rotational wrapping across pos 10..49
      - Physiological plasma GC envelope (~41.5% mean GC)
    """
    th = np.zeros(FEATURE_DIM, dtype=np.float32)

    # 1. end4 [0:256]: DNASE1L3 5'-CC / 5'-C enrichment balanced with TG/CA/TA plasma motifs
    # A=0, C=1, G=2, T=3
    pos0_w = np.array([-0.14, +0.36, -0.20, -0.02], dtype=np.float32)  # 5' C enriched, T moderate
    pos1_w = np.array([-0.04, +0.20, +0.02, -0.18], dtype=np.float32)  # C and G at pos1 (CC/TG/CG)
    pos2_w = np.array([+0.02, +0.06, -0.06, -0.02], dtype=np.float32)
    pos3_w = np.array([+0.06, -0.02, -0.04, +0.00], dtype=np.float32)
    for idx in range(256):
        b0 = (idx >> 6) & 3
        b1 = (idx >> 4) & 3
        b2 = (idx >> 2) & 3
        b3 = idx & 3
        val = pos0_w[b0] + pos1_w[b1] + pos2_w[b2] + pos3_w[b3]
        if b0 == 1 and b1 == 1:
            val += 0.22  # CC dinucleotide DNASE1L3 synergy
            if b2 == 1 and b3 == 0:
                val += 0.12  # CCCA canonical top plasma end motif
            elif b2 == 1 and b3 == 3:
                val += 0.10  # CCCT
            elif b2 == 3 and b3 == 3:
                val += 0.08  # CCTT
            elif b2 == 0 and b3 == 2:
                val += 0.06  # CCAG
        elif b0 == 3 and b1 == 2:
            val += 0.14  # TG cleavage motif
        elif b0 == 1 and b1 == 0:
            val += 0.10  # CA cleavage motif
        th[idx] = val
    th[0:256] -= th[0:256].mean()

    # 2. posbase [256:456] -> (50, 4): 0..9 cleavage boundary + phase-aligned 10.4 bp rotational wrapping across 10..49
    pb = np.zeros((50, 4), dtype=np.float32)
    for p, gc_bias in [(0, 0.16), (1, 0.10), (2, -0.06), (3, -0.02), (4, -0.04), (5, -0.04), (6, -0.08), (7, -0.08), (8, -0.04)]:
        pb[p, [1, 2]] = gc_bias
        pb[p, [0, 3]] = -gc_bias
    # Phase phi = 17.9 (7.5 mod 10.4) matches empirical human nucleosome rotational phasing across cohorts
    for p in range(10, 50):
        osc = 0.0095 * math.cos(2.0 * math.pi * (p - 17.9) / 10.4)
        pb[p, [1, 2]] = osc
        pb[p, [0, 3]] = -osc
    pb -= pb.mean(axis=1, keepdims=True)
    th[256:456] = pb.reshape(-1)

    # 3. gc_hist [456:507]: mild physiological plasma GC envelope around 41.5%
    gc_idx = np.arange(51, dtype=np.float32)
    gc_frac = gc_idx / 50.0
    th[456:507] = -2.8 * (gc_frac - 0.415) ** 2
    th[456:507] -= th[456:507].mean()

    # 4. end_dinuc [763:859] -> (6, 16): mild CC / TG / CA boundary coupling
    ed = np.zeros((6, 16), dtype=np.float32)
    ed[0, (1 << 2) | 1] = 0.14  # CC at (0,1)
    ed[0, (3 << 2) | 2] = 0.10  # TG at (0,1)
    ed[0, (1 << 2) | 0] = 0.08  # CA at (0,1)
    ed[1, (1 << 2) | 0] = 0.05  # CA at (1,2)
    ed[1, (1 << 2) | 3] = 0.05  # CT at (1,2)
    ed -= ed.mean(axis=1, keepdims=True)
    th[763:859] = ed.reshape(-1)

    return th


@dataclass
class FragmentomicsProfile:
    """Complete fragmentomics + sequencer physics profile (<5 MB on disk)."""

    name: str
    platform: str
    read_length: int
    paired: bool

    # Exponential-family fragmentomics natural parameters (861,)
    theta: np.ndarray
    e2_cap: float = 1.65
    symmetric_ends: bool = True  # Score BOTH 5' ends (R1 and R2) when paired=True

    # Fisher-Rao cohort latent model (inter-sample biological + technical variance)
    dup_mean: float = 0.0025
    sig_std: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    basis_theta: np.ndarray = field(default_factory=lambda: np.zeros((0, FEATURE_DIM), dtype=np.float32))
    basis_dup: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    # Fragment length ladders (with 10.4 bp sawtooth + dinucleosome tail)
    len_values: np.ndarray = field(default_factory=lambda: np.arange(50, 521, dtype=np.int32))
    len_w_maternal: np.ndarray = field(default_factory=lambda: np.ones(471, dtype=np.float64) / 471.0)
    len_w_fetal: np.ndarray = field(default_factory=lambda: np.ones(471, dtype=np.float64) / 471.0)
    len_w_ctdna: np.ndarray = field(default_factory=lambda: np.ones(471, dtype=np.float64) / 471.0)

    # Optional fetal/ctDNA end-motif log-shifts (256,)
    fetal_end4_shift: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float32))
    ctdna_end4_shift: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float32))

    # M1/M2 exact 5'-end acceptance weights:
    # - end7_weights: (16384,) = P_real(7mer 0..6) / P_proposal(7mer 0..6) [M2.0; takes precedence]
    # - end6_weights: (4096,)  = P_real(6mer 0..5) / P_proposal(6mer 0..5) [M1 backward-compatible]
    # - comp_gc_cpg_weights: (n_gc, n_cpg) exact GC-bin x CpG-count composition factor [M2.2]
    # Empty (size 0) disables the corresponding exact table.
    end6_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    end7_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    comp_gc_cpg_weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    comp_gc_min: int = 6
    comp_gc_max: int = 36
    comp_cpg_max: int = 2
    # M2.3 interior flank log-weights (L_flank, 4) over offsets 7..L_flank-1 (rows 0..6 zero)
    # and optional periodic dinucleotide log-weights (L_flank - 1, 16)
    flank_log_weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    flank_dinuc_log_weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    # M3.3 interior 4-mer log-weights (256,) summed across offsets 7..46 (40 interior sliding 4-mers)
    interior_kmer4_log_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    # M3.3 exact 2-scalar homopolymer log-weights `[w_hp8, w_hp12]` on bases 0..49
    hp_log_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    # M2.3c optional public-track NDR depletion (e.g. UCSC cpgIslandExt global [start, end) intervals)
    cgi_intervals_global: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    cgi_depletion_weight: float = 1.0
    # M2.3 exact precomputed genome-wide block-max proposal settings (0 disables block-max precompute)
    proposal_block_size: int = 250
    proposal_cache_dir: Optional[str] = None
    max_rejection_loops: Optional[int] = None

    # Coverage / aligner survival & regional 100kb bin coverage calibration
    chrom_survival_weights: Dict[str, float] = field(default_factory=dict)
    bin_size: int = 100_000
    bin_weights: Dict[str, np.ndarray] = field(default_factory=dict)
    bin_cov_basis: Dict[str, np.ndarray] = field(default_factory=dict)
    bin_cov_std: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    bin_cov_mode: str = "log"
    bin_mean_p: Dict[str, np.ndarray] = field(default_factory=dict)
    bin_resid_amp_1mb: Dict[str, np.ndarray] = field(default_factory=dict)
    bin_resid_amp_200k: Dict[str, np.ndarray] = field(default_factory=dict)
    bin_resid_fine_block_centered: bool = False
    chrom_resid_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    repeat_pool: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.uint8))
    repeat_pool_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    repeat_pool_rate: float = 0.0
    low_mapq_pool: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.uint8))
    low_mapq_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    low_mapq_rate: float = 0.0
    pileup_starts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    pileup_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    pileup_rate: float = 0.0
    female_chry_floor: float = 7.07e-5
    satellite_divergence_rate: float = 0.025

    # Sequencer physics (coupled Phred Q + Q-coupled context errors + indels + adapters + poly-G)
    q_mean_r1: np.ndarray = field(default_factory=lambda: np.full(150, 36.5, dtype=np.float32))
    q_mean_r2: np.ndarray = field(default_factory=lambda: np.full(150, 34.8, dtype=np.float32))
    q_sample_std: float = 0.15
    q_ar1_rho: float = 0.35
    q_noise_std: float = 2.0
    q_glitch_prob: float = 0.006
    err_scale_r1: float = 1.8
    err_scale_r2: float = 2.0
    ggc_error_boost: float = 2.5
    transition_prob: float = 0.28  # Illumina SBS errors are transversion-biased; germline SNPs remain Ti/Tv ~2.1
    # M3.0 context-dependent substitution error model (trinuc [64] x read cycle [rl] x alt CDF [64, 4])
    err_ctx_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    err_pos_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    err_ctx_sub_cdf: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    polyg_rate: float = 0.00005
    polyg_mode: str = "tail"  # "tail" = realistic low-Q 3' poly-G tail; "full" = legacy full-read G
    polyg_early_rate: float = 0.0  # NextSeq early-onset empty-cluster poly-G (cycles s..rl, s in 0..5)
    polyg_early_mode: str = "prefix"  # "prefix" (random 0..s-1 + G) or "scatter" (all-G + k scattered A/T errors in 0..49)
    polyg_early_start_probs: np.ndarray = field(
        default_factory=lambda: np.array([0.22, 0.48, 0.10, 0.09, 0.07, 0.04], dtype=np.float64)
    )
    germline_haploid_snp_rate: float = 0.000915  # ~0.14% diploid SNP density, Ti/Tv ~2.1
    germline_indel_rate: float = 0.00008
    seq_indel_rate: float = 0.00012
    unmapped_rate: float = 0.008
    softclip_3p_rate: float = 0.015
    adapter1: np.ndarray = field(default_factory=lambda: _encode_adapter(TRUSEQ_ADAPTER, 150))
    adapter2: np.ndarray = field(default_factory=lambda: _encode_adapter(TRUSEQ_ADAPTER, 150))
    header_prefix: str = "@LH001:1:1101:"
    license_note: str = "Biophysical model derived solely from published scientific constants (commercially clean)."

    # Sample-level QC / artifact latents (log-normal PSD model) & physical PCR cluster-size model (v2.4.0)
    qc_latent_names: List[str] = field(default_factory=list)
    qc_latent_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    qc_latent_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    pcr_cluster_zipf_alpha: float = 0.0
    pcr_cluster_max_size: int = 64

    # M3.1 / M3.2 Mean-preserving low-rank physical latent model (K <= 8 shared factors)
    phys_latent_k: int = 0
    phys_latent_r_clip: float = 3.5
    phys_latent_rad_scale: float = 1.0
    phys_latent_t_df: float = 0.0
    phys_latent_end4_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 256), dtype=np.float32))
    phys_latent_end4_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_ed_tail_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 16), dtype=np.float32))
    phys_latent_ed_tail_center: np.ndarray = field(default_factory=lambda: np.zeros((0, 16), dtype=np.float32))
    phys_latent_comp_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.float32))
    phys_latent_comp_center: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    phys_latent_flank_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 4), dtype=np.float32))
    phys_latent_flank_center: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    phys_latent_dinuc_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 16), dtype=np.float32))
    phys_latent_dinuc_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_kmer4_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 256), dtype=np.float32))
    phys_latent_kmer4_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_kmer4_ortho: bool = False
    phys_latent_hp_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    phys_latent_hp_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_end4_resid_sd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_ed_tail_resid_sd: np.ndarray = field(default_factory=lambda: np.zeros((0, 16), dtype=np.float32))
    phys_latent_comp_resid_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.float32))
    phys_latent_flank_resid_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 4), dtype=np.float32))
    phys_latent_kmer4_resid_sd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    phys_latent_gmm_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_gmm_means: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_gmm_stds: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_gmm_chol: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_ica_W: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_ica_w1: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_ica_mu: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_ica_sd: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_ica_z_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_ica_coord_clip: float = 0.0
    phys_latent_qc_names: List[str] = field(default_factory=list)
    phys_latent_qc_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_qc_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_qc_resid_sd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_sat_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    phys_latent_sat_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    phys_latent_sat_resid_sd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    repeat_pool_class_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))

    @classmethod
    def default_biophysical(
        cls,
        platform: str = "novaseq_pe150",
        read_length: Optional[int] = None,
        paired: Optional[bool] = None,
        *,
        warn: bool = True,
    ) -> "FragmentomicsProfile":
        """Legacy uncalibrated platform preset.

        Deprecated. Use :meth:`v26_default` with :class:`cfdna_gen.engine.FastCfDNAEngine`.
        """
        if warn:
            warnings.warn(
                "FragmentomicsProfile.default_biophysical is deprecated. "
                "It builds the legacy uncalibrated platform preset. "
                "Use FragmentomicsProfile.v26_default() with FastCfDNAEngine.",
                DeprecationWarning,
                stacklevel=2,
            )
        return cls._build_biophysical(platform=platform, read_length=read_length, paired=paired)

    @classmethod
    def v26_default(cls) -> "FragmentomicsProfile":
        """Profile used by the default v2.6 engine path.

        NextSeq 75 single-end biophysical parameters, plus the frozen v2.6
        structural settings that are profile fields (composition window,
        poly-G mode, proposal block size) copied from
        ``V26_M34_FROZEN_BASE_CONFIG``. Those constants are not refit here.

        This object does not contain the cohort-fitted weight file from the
        internal v2.6 research run. That file is not shipped: the fit used
        PRJNA400134, which is research-only. Pass ``FragmentomicsProfile.load``
        to use your own ``.npz`` profile. Sampling still accepts or rejects
        proposals against the weights on this profile, and does not call the
        autoregressive transformer.
        """
        from .calibrate import V26_M34_FROZEN_BASE_CONFIG

        cfg = V26_M34_FROZEN_BASE_CONFIG
        prof = cls._build_biophysical(platform="nextseq_se75")
        prof.name = "v26_default"
        prof.comp_gc_min = int(cfg["comp_gc_min"])
        prof.comp_gc_max = int(cfg["comp_gc_max"])
        prof.comp_cpg_max = int(cfg["comp_cpg_max"])
        prof.polyg_mode = str(cfg["polyg_mode"])
        prof.polyg_early_mode = str(cfg["polyg_early_mode"])
        prof.proposal_block_size = int(cfg["proposal_block_size"])
        return prof

    @classmethod
    def _build_biophysical(
        cls,
        platform: str = "novaseq_pe150",
        read_length: Optional[int] = None,
        paired: Optional[bool] = None,
    ) -> "FragmentomicsProfile":
        """
        Build a commercially clean biophysical cfDNA profile for any platform:
          - novaseq_pe150 (Illumina NovaSeq / NextSeq 2x150 PE, default)
          - dnbseq_pe100  (MGI DNBSEQ-T7 2x100 PE)
          - nextseq_se75  (Illumina NextSeq 500 1x75 SE)
          - hiseq_se50    (Illumina HiSeq 1x50 SE)
        """
        # (rl, is_pe, adapter, header, polyg, q1_top, q2_top, err1, err2, dup, unmap, softclip, q_samp_std, seq_indel)
        presets = {
            "novaseq_pe150": (150, True, TRUSEQ_ADAPTER, "@LH001:1:1101:", 0.00005, 36.2, 34.8, 1.8, 2.0, 0.0015, 0.012, 0.030, 0.35, 0.00025),
            "dnbseq_pe100": (100, True, MGI_ADAPTER, "@V35001:1:1101:", 0.00001, 37.2, 36.0, 1.5, 1.7, 0.0010, 0.010, 0.020, 0.25, 0.00020),
            "nextseq_se75": (75, False, TRUSEQ_ADAPTER, "@NB501:1:1101:", 0.00010, 35.8, 34.5, 1.8, 2.0, 0.0030, 0.010, 0.015, 0.25, 0.00015),
            "hiseq_se50": (50, False, TRUSEQ_ADAPTER, "@HS250:1:1101:", 0.0, 38.8, 37.5, 2.2, 2.4, 0.0030, 0.007, 0.012, 0.12, 0.00012),
        }
        if platform in presets:
            rl_def, is_pe, ad_seq, hdr, pg, q1_top, q2_top, er1, er2, dup_m, unmap_r, sc_r, q_sstd, s_ind = presets[platform]
            rl = rl_def if read_length is None else int(read_length)
            is_paired = is_pe if paired is None else bool(paired)
        else:
            rl = 150 if read_length is None else int(read_length)
            is_paired = True if paired is None else bool(paired)
            ad_seq, hdr, pg, q1_top, q2_top = TRUSEQ_ADAPTER, "@LH001:1:1101:", 0.00005, 36.2, 34.8
            er1, er2, dup_m, unmap_r, sc_r, q_sstd, s_ind = 1.8, 2.0, 0.0015, 0.012, 0.025, 0.30, 0.00020

        lv, lm = _biophysical_length_ladder(mode=167.0, sigma=16.5, dinuc_weight=0.004, sawtooth_amp=0.085, right_shoulder=0.14)
        _, lf = _biophysical_length_ladder(mode=145.0, sigma=15.0, dinuc_weight=0.002, sawtooth_amp=0.14, right_shoulder=0.08)
        _, lc = _biophysical_length_ladder(mode=138.0, sigma=16.0, dinuc_weight=0.002, sawtooth_amp=0.16, right_shoulder=0.06)

        c = np.arange(rl, dtype=np.float32)
        if platform == "hiseq_se50":
            q1 = (q1_top - 1.2 * (c / max(rl, 1)) ** 2.4 - 6.0 * np.exp(-c / 3.5)).astype(np.float32)
            q2 = (q2_top - 2.0 * (c / max(rl, 1)) ** 2.1 - 6.0 * np.exp(-c / 3.5)).astype(np.float32)
        else:
            q1 = (q1_top - 3.6 * (c / max(rl, 1)) ** 2.2 - 4.0 * np.exp(-c / 3.0)).astype(np.float32)
            q2 = (q2_top - 4.8 * (c / max(rl, 1)) ** 2.0 - 4.2 * np.exp(-c / 3.0)).astype(np.float32)

        # Mild biological fetal/ctDNA end-motif shifts (slightly higher diversity / DFFB A-end share in short ctDNA)
        fetal_shift = np.zeros(256, dtype=np.float32)
        ctdna_shift = np.zeros(256, dtype=np.float32)
        for idx in range(256):
            b0 = (idx >> 6) & 3
            b1 = (idx >> 4) & 3
            if b0 == 1 and b1 == 1:
                fetal_shift[idx] = -0.05
                ctdna_shift[idx] = -0.18  # reduced DNASE1L3 CC-ends in tumor ctDNA!
            elif b0 == 0:
                fetal_shift[idx] = +0.03
                ctdna_shift[idx] = +0.12  # increased DFFB A-ends in ctDNA!

        # Physiological cohort latent axes (GC slope scaled to match real inter-sample GC variance!)
        basis = np.zeros((3, FEATURE_DIM), dtype=np.float32)
        # Axis 0: mild GC bias slope
        basis[0, 456:507] = np.linspace(-0.20, 0.20, 51, dtype=np.float32)
        # Axis 1: DNASE1L3 CC-end activity variation
        for idx in range(256):
            if ((idx >> 6) & 3) == 1 and ((idx >> 4) & 3) == 1:
                basis[1, idx] = 0.08
            else:
                basis[1, idx] = -0.006
        # Axis 2: 10.4 bp rotational wrapping amplitude variation (phase-aligned to 17.9)
        pb_ax = np.zeros((50, 4), dtype=np.float32)
        for p in range(10, 50):
            v = 0.003 * math.cos(2.0 * math.pi * (p - 17.9) / 10.4)
            pb_ax[p, [1, 2]] = v
            pb_ax[p, [0, 3]] = -v
        basis[2, 256:456] = pb_ax.reshape(-1)
        sig_std = np.array([0.18, 0.35, 0.35], dtype=np.float64)
        basis_dup = np.array([0.0005, 0.0003, 0.0002], dtype=np.float64)

        return cls(
            name=f"biophysical_{platform}",
            platform=platform,
            read_length=rl,
            paired=is_paired,
            theta=_biophysical_theta(),
            e2_cap=1.65,
            symmetric_ends=True,
            dup_mean=dup_m,
            sig_std=sig_std,
            basis_theta=basis,
            basis_dup=basis_dup,
            len_values=lv,
            len_w_maternal=lm,
            len_w_fetal=lf,
            len_w_ctdna=lc,
            fetal_end4_shift=fetal_shift,
            ctdna_end4_shift=ctdna_shift,
            q_mean_r1=q1,
            q_mean_r2=q2,
            q_sample_std=q_sstd,
            err_scale_r1=er1,
            err_scale_r2=er2,
            transition_prob=0.28,
            polyg_rate=pg,
            polyg_mode="tail",
            seq_indel_rate=s_ind,
            unmapped_rate=unmap_r,
            softclip_3p_rate=sc_r,
            adapter1=_encode_adapter(ad_seq, rl),
            adapter2=_encode_adapter(ad_seq, rl),
            header_prefix=hdr,
        )

    def sample_cohort_theta(self, rng: np.random.Generator, enable_latents: bool = True) -> Tuple[np.ndarray, float]:
        """Draw sample-level (theta, dup_rate) from the Fisher-Rao cohort latent model."""
        if not enable_latents or len(self.sig_std) == 0:
            return self.theta.copy(), float(self.dup_mean)
        z = rng.normal(0.0, 1.0, size=len(self.sig_std))
        th = self.theta + ((z * self.sig_std).astype(np.float32) @ self.basis_theta)
        dup = float(np.clip(self.dup_mean + float((z * self.sig_std) @ self.basis_dup), 0.0, 0.15))
        return np.clip(th, -30.0, 30.0).astype(np.float32), dup

    def sample_qc_latents(self, rng: np.random.Generator, enable_latents: bool = True) -> Dict[str, Any]:
        """Draw sample-level QC / artifact scalars & depth from the log-normal QC latent model."""
        out: Dict[str, Any] = {
            "unmapped_rate": float(self.unmapped_rate),
            "softclip_3p_rate": float(self.softclip_3p_rate),
            "repeat_pool_rate": float(self.repeat_pool_rate),
            "low_mapq_rate": float(self.low_mapq_rate),
            "pileup_rate": float(self.pileup_rate),
            "polyg_rate": float(self.polyg_rate),
            "polyg_early_rate": float(self.polyg_early_rate),
            "err_scale_r1": float(self.err_scale_r1),
            "err_scale_r2": float(self.err_scale_r2),
            "seq_indel_rate": float(self.seq_indel_rate),
            "dup_mean": float(self.dup_mean),
            "target_fragments": None,
        }
        M = len(self.qc_latent_names)
        if (
            not enable_latents
            or M == 0
            or self.qc_latent_cov.shape != (M, M)
            or len(self.qc_latent_mean) != M
        ):
            return out

        C = np.asarray(self.qc_latent_cov, dtype=np.float64)
        w, q = np.linalg.eigh(0.5 * (C + C.T))
        L = q * np.sqrt(np.maximum(w, 0.0))
        z_draw = np.clip(rng.normal(0.0, 1.0, size=M), -2.2, 2.2)
        log_v = np.asarray(self.qc_latent_mean, dtype=np.float64) + L @ z_draw

        bounds = {
            "unmapped_rate": (0.0, 0.25),
            "softclip_3p_rate": (0.0, 0.35),
            "repeat_pool_rate": (0.0, 0.25),
            "low_mapq_rate": (0.0, 0.30),
            "pileup_rate": (0.0, 0.08),
            "polyg_rate": (0.0, 0.15),
            "polyg_early_rate": (0.0, 0.05),
            "polyg_early_g50_odds": (0.05, 50.0),
            "err_scale_r1": (0.05, 15.0),
            "err_scale_r2": (0.05, 15.0),
            "seq_indel_rate": (0.0, 0.01),
            "dup_mean": (0.0, 0.25),
        }
        for name, val in zip(self.qc_latent_names, log_v):
            v_clamped = float(np.clip(float(val), -50.0, 50.0))
            exp_val = math.exp(v_clamped)
            if name == "log_depth":
                out["target_fragments"] = int(np.clip(round(exp_val), 50_000, 200_000_000))
            elif name in bounds:
                lo, hi = bounds[name]
                out[name] = float(np.clip(exp_val, lo, hi))
        return out

    def _assemble_physical_latents(
        self,
        z: np.ndarray,
        *,
        eps_end4: Optional[np.ndarray] = None,
        eps_ed: Optional[np.ndarray] = None,
        eps_comp: Optional[np.ndarray] = None,
        eps_flank: Optional[np.ndarray] = None,
        eps_k4: Optional[np.ndarray] = None,
        eps_qc: Optional[np.ndarray] = None,
        eps_sat: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Assemble physical latent tilts and QC/pool dicts from `z` and optional residual draws."""
        k = int(getattr(self, "phys_latent_k", 0))

        # 1. 7-mer end cleavage log-tilt (end4 [0..3] + ed_tail [pos 3, 4, 5])
        delta_end7: Optional[np.ndarray] = None
        has_e4 = self.phys_latent_end4_basis.shape == (k, 256)
        has_ed = self.phys_latent_ed_tail_basis.shape == (k, 3, 16)
        if has_e4 or has_ed:
            d_e4 = (
                (z @ self.phys_latent_end4_basis.astype(np.float64))
                - (self.phys_latent_end4_center.astype(np.float64) if len(self.phys_latent_end4_center) == 256 else 0.0)
                if has_e4
                else np.zeros(256, dtype=np.float64)
            )
            d_ed = (
                np.tensordot(z, self.phys_latent_ed_tail_basis.astype(np.float64), axes=([0], [0]))
                - (
                    self.phys_latent_ed_tail_center.astype(np.float64)
                    if self.phys_latent_ed_tail_center.shape == (3, 16)
                    else 0.0
                )
                if has_ed
                else np.zeros((3, 16), dtype=np.float64)
            )
            if eps_end4 is not None:
                d_e4 = d_e4 + eps_end4 * self.phys_latent_end4_resid_sd.astype(np.float64)
            if eps_ed is not None:
                d_ed = d_ed + eps_ed * self.phys_latent_ed_tail_resid_sd.astype(np.float64)
            k7_idx = np.arange(16384, dtype=np.int32)
            delta_end7 = (
                d_e4[k7_idx >> 6]
                + d_ed[0, (k7_idx >> 4) & 15]
                + d_ed[1, (k7_idx >> 2) & 15]
                + d_ed[2, k7_idx & 15]
            ).astype(np.float64)

        # 2. Smooth GC x CpG composition log-tilt
        delta_comp: Optional[np.ndarray] = None
        if self.phys_latent_comp_basis.ndim == 3 and self.phys_latent_comp_basis.shape[0] == k and self.phys_latent_comp_basis.size > 0:
            delta_comp = np.tensordot(z, self.phys_latent_comp_basis.astype(np.float64), axes=([0], [0]))
            if eps_comp is not None:
                delta_comp = delta_comp + np.tensordot(
                    eps_comp, self.phys_latent_comp_resid_basis.astype(np.float64), axes=([0], [0])
                )
            if self.phys_latent_comp_center.shape == delta_comp.shape:
                delta_comp = delta_comp - self.phys_latent_comp_center.astype(np.float64)

        # 3. Smooth interior flank mono log-tilt (pos 7..L-1)
        delta_flank: Optional[np.ndarray] = None
        if self.phys_latent_flank_basis.ndim == 3 and self.phys_latent_flank_basis.shape[0] == k and self.phys_latent_flank_basis.size > 0:
            delta_flank = np.tensordot(z, self.phys_latent_flank_basis.astype(np.float64), axes=([0], [0]))
            if eps_flank is not None:
                delta_flank = delta_flank + np.tensordot(
                    eps_flank, self.phys_latent_flank_resid_basis.astype(np.float64), axes=([0], [0])
                )
            if self.phys_latent_flank_center.shape == delta_flank.shape:
                delta_flank = delta_flank - self.phys_latent_flank_center.astype(np.float64)

        # 4. Interior 16-dinucleotide log-tilt (CG=0, tiled across 6..48) & optional 256-kmer4 log-tilt (7..46)
        delta_dinuc: Optional[np.ndarray] = None
        if self.phys_latent_dinuc_basis.shape == (k, 16):
            delta_dinuc = z @ self.phys_latent_dinuc_basis.astype(np.float64)
            if len(self.phys_latent_dinuc_center) == 16:
                delta_dinuc = delta_dinuc - self.phys_latent_dinuc_center.astype(np.float64)
        delta_kmer4: Optional[np.ndarray] = None
        if self.phys_latent_kmer4_basis.shape == (k, 256):
            use_ortho_k4 = bool(getattr(self, "phys_latent_kmer4_ortho", False))
            q_k4 = _get_kmer4_ortho_basis() if use_ortho_k4 else None
            delta_kmer4 = z @ self.phys_latent_kmer4_basis.astype(np.float64)
            if eps_k4 is not None:
                dk4_r = eps_k4 * self.phys_latent_kmer4_resid_sd.astype(np.float64)
                if q_k4 is not None:
                    dk4_r = dk4_r - (dk4_r @ q_k4) @ q_k4.T
                else:
                    dk4_r = dk4_r - float(dk4_r.mean())
                delta_kmer4 = delta_kmer4 + dk4_r
            if len(self.phys_latent_kmer4_center) == 256:
                delta_kmer4 = delta_kmer4 - self.phys_latent_kmer4_center.astype(np.float64)
            if q_k4 is not None:
                delta_kmer4 = delta_kmer4 - (delta_kmer4 @ q_k4) @ q_k4.T
        delta_hp: Optional[np.ndarray] = None
        if self.phys_latent_hp_basis.shape == (k, 2):
            delta_hp = z @ self.phys_latent_hp_basis.astype(np.float64)
            if len(self.phys_latent_hp_center) == 2:
                delta_hp = delta_hp - self.phys_latent_hp_center.astype(np.float64)

        # 5. Coupled mean-preserving QC / error / quality / depth scalars
        qc_out: Dict[str, Any] = {
            "unmapped_rate": float(self.unmapped_rate),
            "softclip_3p_rate": float(self.softclip_3p_rate),
            "repeat_pool_rate": float(self.repeat_pool_rate),
            "low_mapq_rate": float(self.low_mapq_rate),
            "pileup_rate": float(self.pileup_rate),
            "polyg_rate": float(self.polyg_rate),
            "polyg_early_rate": float(self.polyg_early_rate),
            "err_scale_r1": float(self.err_scale_r1),
            "err_scale_r2": float(self.err_scale_r2),
            "seq_indel_rate": float(self.seq_indel_rate),
            "dup_mean": float(self.dup_mean),
            "q_delta_r1": 0.0,
            "q_delta_r2": 0.0,
            "target_fragments": None,
        }
        if "polyg_early_g50_odds" in self.phys_latent_qc_names:
            base_g50_odds = _polyg_early_base_g50_odds(self)
            if base_g50_odds > 0.0:
                qc_out["polyg_early_g50_odds"] = base_g50_odds
        bounds = {
            "unmapped_rate": (0.0, 0.25),
            "softclip_3p_rate": (0.0, 0.35),
            "repeat_pool_rate": (0.0, 0.25),
            "low_mapq_rate": (0.0, 0.30),
            "pileup_rate": (0.0, 0.08),
            "polyg_rate": (0.0, 0.15),
            "polyg_early_rate": (0.0, 0.05),
            "polyg_early_g50_odds": (0.05, 50.0),
            "err_scale_r1": (0.05, 15.0),
            "err_scale_r2": (0.05, 15.0),
            "seq_indel_rate": (0.0, 0.01),
            "dup_mean": (0.0, 0.25),
        }
        m_qc = len(self.phys_latent_qc_names)
        if m_qc > 0 and self.phys_latent_qc_basis.shape == (k, m_qc):
            raw_qc = z @ self.phys_latent_qc_basis.astype(np.float64)
            if eps_qc is not None:
                raw_qc = raw_qc + eps_qc * self.phys_latent_qc_resid_sd.astype(np.float64)
            ctr_qc = (
                self.phys_latent_qc_center.astype(np.float64)
                if len(self.phys_latent_qc_center) == m_qc
                else np.zeros(m_qc, dtype=np.float64)
            )
            for j_q, name in enumerate(self.phys_latent_qc_names):
                val = float(raw_qc[j_q] - ctr_qc[j_q])
                if name == "q_delta_r1":
                    qc_out["q_delta_r1"] = float(np.clip(val, -4.0, 4.0))
                    qc_out["q_delta_r2"] = qc_out["q_delta_r1"]
                elif name == "log_depth":
                    qc_out["target_fragments"] = int(np.clip(round(math.exp(np.clip(val, 8.0, 22.0))), 50_000, 200_000_000))
                elif name in bounds:
                    base_r = float(qc_out.get(name, 0.0))
                    if base_r > 0.0:
                        lo, hi = bounds[name]
                        qc_out[name] = float(np.clip(base_r * math.exp(np.clip(val, -6.0, 6.0)), lo, hi))
                    if name == "err_scale_r1" and "err_scale_r2" not in self.phys_latent_qc_names:
                        qc_out["err_scale_r2"] = qc_out["err_scale_r1"]

        # 6. Coupled per-class satellite pool weights (HSAT2, HSAT3, alpha, beta, other_sat)
        repeat_weights_sample: Optional[np.ndarray] = None
        if (
            self.phys_latent_sat_basis.ndim == 2
            and self.phys_latent_sat_basis.shape[0] == k
            and self.phys_latent_sat_basis.shape[1] > 0
            and len(self.repeat_pool_class_ids) == len(self.repeat_pool_weights)
            and len(self.repeat_pool_weights) > 0
        ):
            n_cls = int(self.phys_latent_sat_basis.shape[1])
            d_sat = z @ self.phys_latent_sat_basis.astype(np.float64)
            if eps_sat is not None:
                d_sat = d_sat + eps_sat * self.phys_latent_sat_resid_sd.astype(np.float64)
            if len(self.phys_latent_sat_center) == n_cls:
                d_sat = d_sat - self.phys_latent_sat_center.astype(np.float64)
            mult_cls = np.exp(np.clip(d_sat, -2.5, 2.5))
            cids = np.clip(self.repeat_pool_class_ids.astype(np.int64), 0, n_cls - 1)
            w_new = np.asarray(self.repeat_pool_weights, dtype=np.float64) * mult_cls[cids]
            ws = float(w_new.sum())
            if ws > 0.0:
                repeat_weights_sample = w_new / ws

        return {
            "z": z,
            "delta_end7": delta_end7,
            "delta_comp": delta_comp,
            "delta_flank": delta_flank,
            "delta_dinuc": delta_dinuc,
            "delta_kmer4": delta_kmer4,
            "delta_hp": delta_hp,
            "qc_latents": qc_out,
            "repeat_pool_weights": repeat_weights_sample,
        }

    def sample_physical_latents(
        self, rng: np.random.Generator, enable_latents: bool = True, z_override: Optional[np.ndarray] = None
    ) -> Optional[Dict[str, Any]]:
        """Draw one shared K-factor (K <= 8) mean-preserving physical latent sample.

        Uses radially-truncated symmetric Gaussian `z` (`p(-z) == p(z)`, `Cov(z) == I_K`)
        driving per-sample end-motif cleavage, smooth GCxCpG bias curve, flank phasing,
        interior dinucleotide, QC/error/pool rates, and satellite class shares jointly,
        with exact Jensen-centering offsets so `E_z[block_mean(z)] == base_mean`.
        Returns ``None`` when ``not enable_latents`` or ``phys_latent_k <= 0``.
        """
        k = int(getattr(self, "phys_latent_k", 0))
        if not enable_latents or k <= 0:
            return None

        if z_override is not None:
            z = np.asarray(z_override, dtype=np.float64).reshape(k)
        else:
            ica_W = np.asarray(getattr(self, "phys_latent_ica_W", np.zeros((0, 0))), dtype=np.float64)
            ica_w0 = np.asarray(getattr(self, "phys_latent_ica_w1", np.zeros(0)), dtype=np.float64)
            ica_mu = np.asarray(getattr(self, "phys_latent_ica_mu", np.zeros((0, 0))), dtype=np.float64)
            ica_sd = np.asarray(getattr(self, "phys_latent_ica_sd", np.zeros((0, 0))), dtype=np.float64)
            ica_z_mean = np.asarray(getattr(self, "phys_latent_ica_z_mean", np.zeros(0)), dtype=np.float64)
            coord_clip = float(getattr(self, "phys_latent_ica_coord_clip", 0.0))
            has_ica = (
                ica_W.shape == (k, k)
                and ica_w0.shape == (k,)
                and ica_mu.shape == (k, 2)
                and ica_sd.shape == (k, 2)
            )
            r_clip = float(getattr(self, "phys_latent_r_clip", 3.5))
            rad_scale = float(getattr(self, "phys_latent_rad_scale", 1.0))
            if has_ica:
                u_sel = rng.random(k)
                g_n = rng.normal(0.0, 1.0, size=k)
                c_idx = (u_sel >= ica_w0).astype(np.int64)
                k_idx = np.arange(k)
                s = ica_mu[k_idx, c_idx] + ica_sd[k_idx, c_idx] * g_n
                if coord_clip > 0.0:
                    s = np.clip(s, -coord_clip, coord_clip)
                z_raw = s @ ica_W
                if r_clip > 0.0:
                    norm = float(np.linalg.norm(z_raw))
                    if norm > r_clip:
                        z_raw = z_raw * (r_clip / norm)
                if len(ica_z_mean) == k:
                    z_raw = z_raw - ica_z_mean
                z = z_raw * rad_scale
            else:
                gw = np.asarray(getattr(self, "phys_latent_gmm_weights", np.zeros(0)), dtype=np.float64)
                gm = np.asarray(getattr(self, "phys_latent_gmm_means", np.zeros((0, 0))), dtype=np.float64)
                gs = np.asarray(getattr(self, "phys_latent_gmm_stds", np.zeros((0, 0))), dtype=np.float64)
                gc = np.asarray(getattr(self, "phys_latent_gmm_chol", np.zeros((0, 0))), dtype=np.float64)
                t_df = float(getattr(self, "phys_latent_t_df", 0.0))
                if len(gw) >= 2 and gm.shape == (len(gw), k) and (gc.shape == (k, k) or gs.shape == (len(gw), k)):
                    cdf_g = np.cumsum(gw / max(float(gw.sum()), 1e-12))
                    cdf_g[-1] = 1.0
                    c_idx = int(np.searchsorted(cdf_g, rng.random(), side="right"))
                    c_idx = min(c_idx, len(gw) - 1)
                    g = rng.normal(0.0, 1.0, size=k)
                    if t_df > 2.0:
                        g = g * math.sqrt((t_df - 2.0) / float(rng.chisquare(t_df)))
                    if gc.shape == (k, k):
                        z_raw = gm[c_idx] + gc @ g
                    else:
                        z_raw = gm[c_idx] + g * gs[c_idx]
                else:
                    g = rng.normal(0.0, 1.0, size=k)
                    if t_df > 2.0:
                        g = g * math.sqrt((t_df - 2.0) / float(rng.chisquare(t_df)))
                    z_raw = g
                if r_clip > 0.0:
                    norm = float(np.linalg.norm(z_raw))
                    if norm > r_clip:
                        z_raw = z_raw * (r_clip / norm)
                z = z_raw * rad_scale

        eps_end4 = eps_ed = eps_comp = eps_flank = eps_k4 = eps_qc = eps_sat = None
        if z_override is None:
            has_e4 = self.phys_latent_end4_basis.shape == (k, 256)
            has_ed = self.phys_latent_ed_tail_basis.shape == (k, 3, 16)
            if has_e4 or has_ed:
                if len(self.phys_latent_end4_resid_sd) == 256 and np.any(self.phys_latent_end4_resid_sd > 0.0):
                    eps_end4 = np.clip(rng.normal(0.0, 1.0, size=256), -2.0, 2.0)
                if self.phys_latent_ed_tail_resid_sd.shape == (3, 16) and np.any(self.phys_latent_ed_tail_resid_sd > 0.0):
                    eps_ed = np.clip(rng.normal(0.0, 1.0, size=(3, 16)), -2.0, 2.0)
            if self.phys_latent_comp_basis.ndim == 3 and self.phys_latent_comp_basis.shape[0] == k and self.phys_latent_comp_basis.size > 0:
                if (
                    self.phys_latent_comp_resid_basis.ndim == 3
                    and self.phys_latent_comp_resid_basis.shape[0] > 0
                    and self.phys_latent_comp_resid_basis.shape[1:] == self.phys_latent_comp_basis.shape[1:]
                ):
                    eps_comp = np.clip(rng.normal(0.0, 1.0, size=self.phys_latent_comp_resid_basis.shape[0]), -2.0, 2.0)
            if self.phys_latent_flank_basis.ndim == 3 and self.phys_latent_flank_basis.shape[0] == k and self.phys_latent_flank_basis.size > 0:
                if (
                    self.phys_latent_flank_resid_basis.ndim == 3
                    and self.phys_latent_flank_resid_basis.shape[0] > 0
                    and self.phys_latent_flank_resid_basis.shape[1:] == self.phys_latent_flank_basis.shape[1:]
                ):
                    eps_flank = np.clip(rng.normal(0.0, 1.0, size=self.phys_latent_flank_resid_basis.shape[0]), -2.0, 2.0)
            if self.phys_latent_kmer4_basis.shape == (k, 256):
                if len(self.phys_latent_kmer4_resid_sd) == 256 and np.any(self.phys_latent_kmer4_resid_sd > 0.0):
                    eps_k4 = np.clip(rng.normal(0.0, 1.0, size=256), -2.0, 2.0)
            m_qc = len(self.phys_latent_qc_names)
            if m_qc > 0 and self.phys_latent_qc_basis.shape == (k, m_qc):
                if len(self.phys_latent_qc_resid_sd) == m_qc and np.any(self.phys_latent_qc_resid_sd > 0.0):
                    eps_qc = np.clip(rng.normal(0.0, 1.0, size=m_qc), -2.5, 2.5)
            if (
                self.phys_latent_sat_basis.ndim == 2
                and self.phys_latent_sat_basis.shape[0] == k
                and self.phys_latent_sat_basis.shape[1] > 0
                and len(self.repeat_pool_class_ids) == len(self.repeat_pool_weights)
                and len(self.repeat_pool_weights) > 0
            ):
                n_cls = int(self.phys_latent_sat_basis.shape[1])
                if len(self.phys_latent_sat_resid_sd) == n_cls and np.any(self.phys_latent_sat_resid_sd > 0.0):
                    eps_sat = np.clip(rng.normal(0.0, 1.0, size=n_cls), -2.5, 2.5)

        return self._assemble_physical_latents(
            z,
            eps_end4=eps_end4,
            eps_ed=eps_ed,
            eps_comp=eps_comp,
            eps_flank=eps_flank,
            eps_k4=eps_k4,
            eps_qc=eps_qc,
            eps_sat=eps_sat,
        )

    def sample_physical_latents_antithetic_pairs(
        self, n_pairs: int, seed: int = 0
    ) -> List[Dict[str, Any]]:
        """Draw `2 * n_pairs` exact antithetic `phys_tilts` dicts matching `sample_physical_latents()` in law."""
        k = int(getattr(self, "phys_latent_k", 0))
        if n_pairs <= 0 or k <= 0:
            return []

        rng_z = np.random.default_rng(int(seed) + k * 149)
        r_clip = float(getattr(self, "phys_latent_r_clip", 3.5))
        rad_scale = float(getattr(self, "phys_latent_rad_scale", 1.0))

        ica_W = np.asarray(getattr(self, "phys_latent_ica_W", np.zeros((0, 0))), dtype=np.float64)
        ica_w0 = np.asarray(getattr(self, "phys_latent_ica_w1", np.zeros(0)), dtype=np.float64)
        ica_mu = np.asarray(getattr(self, "phys_latent_ica_mu", np.zeros((0, 0))), dtype=np.float64)
        ica_sd = np.asarray(getattr(self, "phys_latent_ica_sd", np.zeros((0, 0))), dtype=np.float64)
        ica_z_mean = np.asarray(getattr(self, "phys_latent_ica_z_mean", np.zeros(0)), dtype=np.float64)
        coord_clip = float(getattr(self, "phys_latent_ica_coord_clip", 0.0))
        has_ica = (
            ica_W.shape == (k, k)
            and ica_w0.shape == (k,)
            and ica_mu.shape == (k, 2)
            and ica_sd.shape == (k, 2)
        )

        gw = np.asarray(getattr(self, "phys_latent_gmm_weights", np.zeros(0)), dtype=np.float64)
        gm = np.asarray(getattr(self, "phys_latent_gmm_means", np.zeros((0, 0))), dtype=np.float64)
        gs = np.asarray(getattr(self, "phys_latent_gmm_stds", np.zeros((0, 0))), dtype=np.float64)
        gc = np.asarray(getattr(self, "phys_latent_gmm_chol", np.zeros((0, 0))), dtype=np.float64)
        has_gmm = len(gw) >= 2 and gm.shape == (len(gw), k) and (gc.shape == (k, k) or gs.shape == (len(gw), k))

        t_df = float(getattr(self, "phys_latent_t_df", 0.0))
        Z_qmc = np.empty((2 * n_pairs, k), dtype=np.float64)
        if has_ica:
            S_qmc = np.empty((2 * n_pairs, k), dtype=np.float64)
            for r in range(k):
                n0 = int(np.clip(round(float(ica_w0[r]) * float(n_pairs)), 0, n_pairs))
                c_arr = np.empty(n_pairs, dtype=np.int64)
                c_arr[:n0] = 0
                c_arr[n0:] = 1
                rng_z.shuffle(c_arr)
                g_r = rng_z.normal(0.0, 1.0, size=n_pairs)
                mu_r = ica_mu[r, c_arr]
                sd_r = ica_sd[r, c_arr]
                s_plus = mu_r + sd_r * g_r
                s_minus = mu_r - sd_r * g_r
                if coord_clip > 0.0:
                    s_plus = np.clip(s_plus, -coord_clip, coord_clip)
                    s_minus = np.clip(s_minus, -coord_clip, coord_clip)
                S_qmc[0::2, r] = s_plus
                S_qmc[1::2, r] = s_minus
            Z_qmc = S_qmc @ ica_W
        elif has_gmm:
            w = gw / max(float(gw.sum()), 1e-12)
            counts = np.maximum(1, np.rint(w * float(n_pairs)).astype(np.int64))
            diff = int(n_pairs) - int(counts.sum())
            if diff != 0:
                counts[int(np.argmax(counts))] += diff
            use_chol = gc.shape == (k, k)
            off = 0
            for ci, nc_raw in enumerate(counts):
                nc = int(nc_raw)
                if nc <= 0:
                    continue
                u = rng_z.normal(0.0, 1.0, size=(nc, k))
                if t_df > 2.0:
                    s_t = np.sqrt((t_df - 2.0) / rng_z.chisquare(t_df, size=nc))
                    u = u * s_t[:, None]
                du = u @ gc.T if use_chol else u * gs[ci][None, :]
                Z_qmc[2 * off : 2 * (off + nc) : 2] = gm[ci][None, :] + du
                Z_qmc[2 * off + 1 : 2 * (off + nc) : 2] = gm[ci][None, :] - du
                off += nc
        else:
            u = rng_z.normal(0.0, 1.0, size=(n_pairs, k))
            if t_df > 2.0:
                s_t = np.sqrt((t_df - 2.0) / rng_z.chisquare(t_df, size=n_pairs))
                u = u * s_t[:, None]
            Z_qmc[0::2] = u
            Z_qmc[1::2] = -u

        if r_clip > 0.0:
            norms = np.linalg.norm(Z_qmc, axis=1)
            mask = norms > r_clip
            if mask.any():
                Z_qmc[mask] *= (r_clip / norms[mask])[:, None]
        if has_ica and len(ica_z_mean) == k:
            Z_qmc -= ica_z_mean[None, :]
        Z_qmc *= rad_scale
        Z_qmc -= Z_qmc.mean(axis=0, keepdims=True)

        rng_r = np.random.default_rng(int(seed) + 1337)
        has_e4 = self.phys_latent_end4_basis.shape == (k, 256)
        has_ed = self.phys_latent_ed_tail_basis.shape == (k, 3, 16)
        eps_e4_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, 256)), -2.0, 2.0)
            if (has_e4 or has_ed) and len(self.phys_latent_end4_resid_sd) == 256 and np.any(self.phys_latent_end4_resid_sd > 0.0)
            else None
        )
        eps_ed_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, 3, 16)), -2.0, 2.0)
            if (has_e4 or has_ed) and self.phys_latent_ed_tail_resid_sd.shape == (3, 16) and np.any(self.phys_latent_ed_tail_resid_sd > 0.0)
            else None
        )
        eps_c_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, self.phys_latent_comp_resid_basis.shape[0])), -2.0, 2.0)
            if self.phys_latent_comp_basis.ndim == 3
            and self.phys_latent_comp_basis.shape[0] == k
            and self.phys_latent_comp_basis.size > 0
            and self.phys_latent_comp_resid_basis.ndim == 3
            and self.phys_latent_comp_resid_basis.shape[0] > 0
            and self.phys_latent_comp_resid_basis.shape[1:] == self.phys_latent_comp_basis.shape[1:]
            else None
        )
        eps_f_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, self.phys_latent_flank_resid_basis.shape[0])), -2.0, 2.0)
            if self.phys_latent_flank_basis.ndim == 3
            and self.phys_latent_flank_basis.shape[0] == k
            and self.phys_latent_flank_basis.size > 0
            and self.phys_latent_flank_resid_basis.ndim == 3
            and self.phys_latent_flank_resid_basis.shape[0] > 0
            and self.phys_latent_flank_resid_basis.shape[1:] == self.phys_latent_flank_basis.shape[1:]
            else None
        )
        eps_k4_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, 256)), -2.0, 2.0)
            if self.phys_latent_kmer4_basis.shape == (k, 256)
            and len(self.phys_latent_kmer4_resid_sd) == 256
            and np.any(self.phys_latent_kmer4_resid_sd > 0.0)
            else None
        )
        m_qc = len(self.phys_latent_qc_names)
        eps_qc_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, m_qc)), -2.5, 2.5)
            if m_qc > 0
            and self.phys_latent_qc_basis.shape == (k, m_qc)
            and len(self.phys_latent_qc_resid_sd) == m_qc
            and np.any(self.phys_latent_qc_resid_sd > 0.0)
            else None
        )
        has_sat = (
            self.phys_latent_sat_basis.ndim == 2
            and self.phys_latent_sat_basis.shape[0] == k
            and self.phys_latent_sat_basis.shape[1] > 0
            and len(self.repeat_pool_class_ids) == len(self.repeat_pool_weights)
            and len(self.repeat_pool_weights) > 0
        )
        n_cls = int(self.phys_latent_sat_basis.shape[1]) if has_sat else 0
        eps_sat_arr = (
            np.clip(rng_r.normal(0.0, 1.0, size=(n_pairs, n_cls)), -2.5, 2.5)
            if has_sat and len(self.phys_latent_sat_resid_sd) == n_cls and np.any(self.phys_latent_sat_resid_sd > 0.0)
            else None
        )

        out: List[Dict[str, Any]] = []
        for p_idx in range(n_pairs):
            for sgn, m_idx in ((1.0, 2 * p_idx), (-1.0, 2 * p_idx + 1)):
                out.append(
                    self._assemble_physical_latents(
                        Z_qmc[m_idx],
                        eps_end4=(sgn * eps_e4_arr[p_idx]) if eps_e4_arr is not None else None,
                        eps_ed=(sgn * eps_ed_arr[p_idx]) if eps_ed_arr is not None else None,
                        eps_comp=(sgn * eps_c_arr[p_idx]) if eps_c_arr is not None else None,
                        eps_flank=(sgn * eps_f_arr[p_idx]) if eps_f_arr is not None else None,
                        eps_k4=(sgn * eps_k4_arr[p_idx]) if eps_k4_arr is not None else None,
                        eps_qc=(sgn * eps_qc_arr[p_idx]) if eps_qc_arr is not None else None,
                        eps_sat=(sgn * eps_sat_arr[p_idx]) if eps_sat_arr is not None else None,
                    )
                )
        return out

    def sample_bin_scales(self, rng: np.random.Generator, enable_latents: bool = True) -> Optional[Dict[str, np.ndarray]]:
        """Draw sample-level regional 100kb bin coverage weights modulated by cohort coverage PCs."""
        if not self.bin_weights:
            return None
        if self.bin_cov_mode == "tdata":
            if not enable_latents:
                return {
                    cname: np.clip(np.asarray(base_w, dtype=np.float64), 0.0, 20.0).astype(np.float64)
                    for cname, base_w in self.bin_weights.items()
                }
            auto_slices = []
            mp_parts = []
            off = 0
            for ci in range(22):
                cname = str(ci + 1)
                if cname in self.bin_weights and cname in self.bin_mean_p:
                    bw_c = np.asarray(self.bin_weights[cname], dtype=np.float64)
                    mp_c = np.asarray(self.bin_mean_p[cname], dtype=np.float64)
                    nb = min(len(bw_c), len(mp_c))
                    if nb <= 0:
                        continue
                    auto_slices.append((ci, cname, off, off + nb))
                    mp_parts.append(mp_c[:nb])
                    off += nb
            if off == 0:
                return {
                    cname: np.clip(np.asarray(base_w, dtype=np.float64), 0.0, 20.0).astype(np.float64)
                    for cname, base_w in self.bin_weights.items()
                }
            n_auto = off
            mean_p = np.concatenate(mp_parts).astype(np.float64)
            mp_sum = float(mean_p.sum())
            if mp_sum > 0.0:
                mean_p /= mp_sum
            pos_mp = mean_p[mean_p > 0.0]
            med_mp = float(np.median(pos_mp)) if len(pos_mp) > 0 else 0.0
            good = mean_p > (0.05 * med_mp)

            k_std = len(self.bin_cov_std)
            k_basis = 0
            if k_std > 0 and self.bin_cov_basis:
                avail_k = [
                    np.asarray(self.bin_cov_basis[cname]).shape[0]
                    for _, cname, _, _ in auto_slices
                    if cname in self.bin_cov_basis and np.asarray(self.bin_cov_basis[cname]).ndim == 2
                ]
                if avail_k:
                    k_basis = min(k_std, min(avail_k))
            if k_basis > 0:
                basis = np.zeros((k_basis, n_auto), dtype=np.float64)
                for _, cname, b0, b1 in auto_slices:
                    if cname in self.bin_cov_basis:
                        b_c = np.asarray(self.bin_cov_basis[cname], dtype=np.float64)
                        basis[:, b0:b1] = b_c[:k_basis, : (b1 - b0)]
                delta_p = (rng.normal(0.0, 1.0, size=k_basis) * np.asarray(self.bin_cov_std[:k_basis], dtype=np.float64)) @ basis
                if np.any(basis != 0.0):
                    Q, _ = np.linalg.qr(basis.T)
                    basis_orth = Q.T
                else:
                    basis_orth = np.zeros((0, n_auto), dtype=np.float64)
            else:
                delta_p = np.zeros(n_auto, dtype=np.float64)
                basis_orth = np.zeros((0, n_auto), dtype=np.float64)

            resid_log = np.zeros(n_auto, dtype=np.float64)
            for _, cname, b0, b1 in auto_slices:
                nb = b1 - b0
                has_1m = cname in self.bin_resid_amp_1mb
                has_200k = cname in self.bin_resid_amp_200k
                if has_1m or has_200k:
                    amp1m = np.asarray(self.bin_resid_amp_1mb[cname], dtype=np.float64)[:nb] if has_1m else np.zeros(nb, dtype=np.float64)
                    amp200k = np.asarray(self.bin_resid_amp_200k[cname], dtype=np.float64)[:nb] if has_200k else np.zeros(nb, dtype=np.float64)
                    w1m = _gaussian_smooth_unit_var(rng.normal(0.0, 1.0, size=nb), 10.0)
                    mp_c = np.where(good[b0:b1], mean_p[b0:b1], 0.0)
                    if self.bin_resid_fine_block_centered:
                        w_fine = rng.normal(0.0, 1.0, size=nb)
                        fine_loc = amp200k * w_fine
                        sqrt_10_9 = math.sqrt(10.0 / 9.0)
                        for j0 in range(0, nb, 10):
                            j1 = min(nb, j0 + 10)
                            mp_blk = mp_c[j0:j1]
                            mp_blk_sum = float(mp_blk.sum())
                            n_good_blk = int((mp_blk > 0.0).sum())
                            if mp_blk_sum > 0.0 and n_good_blk >= 2:
                                blk = fine_loc[j0:j1] * sqrt_10_9
                                blk = blk - float((mp_blk * blk).sum() / mp_blk_sum)
                                fine_loc[j0:j1] = blk
                            else:
                                fine_loc[j0:j1] = 0.0
                        loc = amp1m * w1m + fine_loc
                    else:
                        w200k = _gaussian_smooth_unit_var(rng.normal(0.0, 1.0, size=nb), 2.0)
                        loc = amp1m * w1m + amp200k * w200k
                    mp_c_sum = float(mp_c.sum())
                    if mp_c_sum > 0.0:
                        loc -= float((mp_c * loc).sum() / mp_c_sum)
                    resid_log[b0:b1] += loc

            if self.chrom_resid_cov.shape == (22, 22) and np.any(self.chrom_resid_cov):
                C = np.asarray(self.chrom_resid_cov, dtype=np.float64)
                w, q = np.linalg.eigh(0.5 * (C + C.T))
                L = q * np.sqrt(np.maximum(w, 0.0))
                chr_eps = L @ rng.normal(0.0, 1.0, size=22)
                for ci, _, b0, b1 in auto_slices:
                    resid_log[b0:b1] += float(chr_eps[ci])

            delta_p_res = mean_p * resid_log
            if len(basis_orth) > 0:
                delta_p_res = delta_p_res - (delta_p_res @ basis_orth.T) @ basis_orth

            log_mod = np.zeros(n_auto, dtype=np.float64)
            pos = good & (mean_p > 0.0)
            if pos.any():
                log_mod[pos] = np.clip((delta_p[pos] + delta_p_res[pos]) / mean_p[pos], -1.5, 1.5)
            scale_auto = np.exp(log_mod)

            out: Dict[str, np.ndarray] = {}
            auto_map = {cname: (b0, b1) for _, cname, b0, b1 in auto_slices}
            for cname, base_w in self.bin_weights.items():
                w = np.asarray(base_w, dtype=np.float64)
                if cname in auto_map:
                    b0, b1 = auto_map[cname]
                    nb = b1 - b0
                    w_mod = w.copy()
                    w_mod[:nb] = w[:nb] * scale_auto[b0:b1]
                    out[cname] = np.clip(w_mod, 0.0, 20.0).astype(np.float64)
                else:
                    out[cname] = np.clip(w, 0.0, 20.0).astype(np.float64)
            return out

        z_cov = None
        if enable_latents and len(self.bin_cov_std) > 0 and self.bin_cov_basis:
            z_cov = rng.normal(0.0, 1.0, size=len(self.bin_cov_std)) * self.bin_cov_std
        out_log: Dict[str, np.ndarray] = {}
        for cname, base_w in self.bin_weights.items():
            w = np.asarray(base_w, dtype=np.float64)
            if z_cov is not None and cname in self.bin_cov_basis:
                basis = np.asarray(self.bin_cov_basis[cname], dtype=np.float64)
                k = min(len(z_cov), basis.shape[0])
                if k > 0:
                    log_shift = np.clip(z_cov[:k] @ basis[:k], -1.2, 1.2)
                    w = w * np.exp(log_shift)
            out_log[cname] = np.clip(w, 0.0, 8.0).astype(np.float64)
        return out_log

    def save(self, prefix: Union[str, Path]) -> Tuple[Path, Path]:
        """Save profile as compact `<prefix>.npz` + `<prefix>.json`."""
        p = Path(prefix)
        npz_path = p if p.suffix == ".npz" else Path(f"{p}.npz")
        json_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "theta": self.theta.astype(np.float32),
            "sig_std": self.sig_std.astype(np.float64),
            "basis_theta": self.basis_theta.astype(np.float32),
            "basis_dup": self.basis_dup.astype(np.float64),
            "len_values": self.len_values.astype(np.int32),
            "len_w_maternal": self.len_w_maternal.astype(np.float64),
            "len_w_fetal": self.len_w_fetal.astype(np.float64),
            "len_w_ctdna": self.len_w_ctdna.astype(np.float64),
            "fetal_end4_shift": self.fetal_end4_shift.astype(np.float32),
            "ctdna_end4_shift": self.ctdna_end4_shift.astype(np.float32),
            "end6_weights": np.asarray(self.end6_weights, dtype=np.float64),
            "end7_weights": np.asarray(self.end7_weights, dtype=np.float64),
            "comp_gc_cpg_weights": np.asarray(self.comp_gc_cpg_weights, dtype=np.float64),
            "flank_log_weights": np.asarray(self.flank_log_weights, dtype=np.float64),
            "flank_dinuc_log_weights": np.asarray(self.flank_dinuc_log_weights, dtype=np.float64),
            "interior_kmer4_log_weights": np.asarray(self.interior_kmer4_log_weights, dtype=np.float64),
            "hp_log_weights": np.asarray(self.hp_log_weights, dtype=np.float64),
            "cgi_intervals_global": np.asarray(self.cgi_intervals_global, dtype=np.int64),
            "q_mean_r1": self.q_mean_r1.astype(np.float32),
            "q_mean_r2": self.q_mean_r2.astype(np.float32),
            "err_ctx_rate": np.asarray(self.err_ctx_rate, dtype=np.float32),
            "err_pos_rate": np.asarray(self.err_pos_rate, dtype=np.float32),
            "err_ctx_sub_cdf": np.asarray(self.err_ctx_sub_cdf, dtype=np.float32),
            "polyg_early_start_probs": np.asarray(self.polyg_early_start_probs, dtype=np.float64),
            "adapter1": self.adapter1.astype(np.uint8),
            "adapter2": self.adapter2.astype(np.uint8),
            "bin_cov_std": self.bin_cov_std.astype(np.float64),
            "chrom_resid_cov": np.asarray(self.chrom_resid_cov, dtype=np.float64),
            "repeat_pool": np.asarray(self.repeat_pool, dtype=np.uint8),
            "repeat_pool_weights": np.asarray(self.repeat_pool_weights, dtype=np.float64),
            "low_mapq_pool": np.asarray(self.low_mapq_pool, dtype=np.uint8),
            "low_mapq_weights": np.asarray(self.low_mapq_weights, dtype=np.float64),
            "pileup_starts": np.asarray(self.pileup_starts, dtype=np.int64),
            "pileup_weights": np.asarray(self.pileup_weights, dtype=np.float64),
            "qc_latent_mean": np.asarray(self.qc_latent_mean, dtype=np.float64),
            "qc_latent_cov": np.asarray(self.qc_latent_cov, dtype=np.float64),
            "phys_latent_end4_basis": np.asarray(self.phys_latent_end4_basis, dtype=np.float32),
            "phys_latent_end4_center": np.asarray(self.phys_latent_end4_center, dtype=np.float32),
            "phys_latent_ed_tail_basis": np.asarray(self.phys_latent_ed_tail_basis, dtype=np.float32),
            "phys_latent_ed_tail_center": np.asarray(self.phys_latent_ed_tail_center, dtype=np.float32),
            "phys_latent_comp_basis": np.asarray(self.phys_latent_comp_basis, dtype=np.float32),
            "phys_latent_comp_center": np.asarray(self.phys_latent_comp_center, dtype=np.float32),
            "phys_latent_flank_basis": np.asarray(self.phys_latent_flank_basis, dtype=np.float32),
            "phys_latent_flank_center": np.asarray(self.phys_latent_flank_center, dtype=np.float32),
            "phys_latent_dinuc_basis": np.asarray(self.phys_latent_dinuc_basis, dtype=np.float32),
            "phys_latent_dinuc_center": np.asarray(self.phys_latent_dinuc_center, dtype=np.float32),
            "phys_latent_kmer4_basis": np.asarray(self.phys_latent_kmer4_basis, dtype=np.float32),
            "phys_latent_kmer4_center": np.asarray(self.phys_latent_kmer4_center, dtype=np.float32),
            "phys_latent_hp_basis": np.asarray(self.phys_latent_hp_basis, dtype=np.float32),
            "phys_latent_hp_center": np.asarray(self.phys_latent_hp_center, dtype=np.float32),
            "phys_latent_end4_resid_sd": np.asarray(self.phys_latent_end4_resid_sd, dtype=np.float32),
            "phys_latent_ed_tail_resid_sd": np.asarray(self.phys_latent_ed_tail_resid_sd, dtype=np.float32),
            "phys_latent_comp_resid_basis": np.asarray(self.phys_latent_comp_resid_basis, dtype=np.float32),
            "phys_latent_flank_resid_basis": np.asarray(self.phys_latent_flank_resid_basis, dtype=np.float32),
            "phys_latent_kmer4_resid_sd": np.asarray(self.phys_latent_kmer4_resid_sd, dtype=np.float32),
            "phys_latent_gmm_weights": np.asarray(self.phys_latent_gmm_weights, dtype=np.float64),
            "phys_latent_gmm_means": np.asarray(self.phys_latent_gmm_means, dtype=np.float64),
            "phys_latent_gmm_stds": np.asarray(self.phys_latent_gmm_stds, dtype=np.float64),
            "phys_latent_gmm_chol": np.asarray(self.phys_latent_gmm_chol, dtype=np.float64),
            "phys_latent_ica_W": np.asarray(self.phys_latent_ica_W, dtype=np.float64),
            "phys_latent_ica_w1": np.asarray(self.phys_latent_ica_w1, dtype=np.float64),
            "phys_latent_ica_mu": np.asarray(self.phys_latent_ica_mu, dtype=np.float64),
            "phys_latent_ica_sd": np.asarray(self.phys_latent_ica_sd, dtype=np.float64),
            "phys_latent_ica_z_mean": np.asarray(self.phys_latent_ica_z_mean, dtype=np.float64),
            "phys_latent_qc_basis": np.asarray(self.phys_latent_qc_basis, dtype=np.float64),
            "phys_latent_qc_center": np.asarray(self.phys_latent_qc_center, dtype=np.float64),
            "phys_latent_qc_resid_sd": np.asarray(self.phys_latent_qc_resid_sd, dtype=np.float64),
            "phys_latent_sat_basis": np.asarray(self.phys_latent_sat_basis, dtype=np.float64),
            "phys_latent_sat_center": np.asarray(self.phys_latent_sat_center, dtype=np.float64),
            "phys_latent_sat_resid_sd": np.asarray(self.phys_latent_sat_resid_sd, dtype=np.float64),
            "repeat_pool_class_ids": np.asarray(self.repeat_pool_class_ids, dtype=np.uint8),
        }
        bin_contigs = sorted((self.bin_weights or {}).keys())
        tdata_contigs = sorted(
            set(self.bin_mean_p.keys()) | set(self.bin_resid_amp_1mb.keys()) | set(self.bin_resid_amp_200k.keys())
        )
        for cname in bin_contigs:
            arrays[f"bin_w_{cname}"] = np.asarray(self.bin_weights[cname], dtype=np.float32)
            if cname in self.bin_cov_basis:
                arrays[f"bin_b_{cname}"] = np.asarray(self.bin_cov_basis[cname], dtype=np.float32)
        for cname in sorted(set(bin_contigs) | set(tdata_contigs)):
            if cname in self.bin_mean_p:
                arrays[f"bin_mp_{cname}"] = np.asarray(self.bin_mean_p[cname], dtype=np.float64)
            if cname in self.bin_resid_amp_1mb:
                arrays[f"bin_r1m_{cname}"] = np.asarray(self.bin_resid_amp_1mb[cname], dtype=np.float32)
            if cname in self.bin_resid_amp_200k:
                arrays[f"bin_r200k_{cname}"] = np.asarray(self.bin_resid_amp_200k[cname], dtype=np.float32)
        np.savez_compressed(npz_path, **arrays)
        meta: Dict[str, Any] = {
            "format": 2,
            "name": self.name,
            "platform": self.platform,
            "read_length": int(self.read_length),
            "paired": bool(self.paired),
            "e2_cap": float(self.e2_cap),
            "symmetric_ends": bool(self.symmetric_ends),
            "dup_mean": float(self.dup_mean),
            "chrom_survival_weights": {k: float(v) for k, v in self.chrom_survival_weights.items()},
            "bin_size": int(self.bin_size),
            "bin_contigs": bin_contigs,
            "tdata_contigs": tdata_contigs,
            "bin_cov_mode": str(self.bin_cov_mode),
            "bin_resid_fine_block_centered": bool(self.bin_resid_fine_block_centered),
            "repeat_pool_rate": float(self.repeat_pool_rate),
            "low_mapq_rate": float(self.low_mapq_rate),
            "pileup_rate": float(self.pileup_rate),
            "female_chry_floor": float(self.female_chry_floor),
            "satellite_divergence_rate": float(self.satellite_divergence_rate),
            "q_sample_std": float(self.q_sample_std),
            "q_ar1_rho": float(self.q_ar1_rho),
            "q_noise_std": float(self.q_noise_std),
            "q_glitch_prob": float(self.q_glitch_prob),
            "err_scale_r1": float(self.err_scale_r1),
            "err_scale_r2": float(self.err_scale_r2),
            "ggc_error_boost": float(self.ggc_error_boost),
            "transition_prob": float(self.transition_prob),
            "polyg_rate": float(self.polyg_rate),
            "polyg_mode": str(self.polyg_mode),
            "polyg_early_rate": float(self.polyg_early_rate),
            "polyg_early_mode": str(self.polyg_early_mode),
            "germline_haploid_snp_rate": float(self.germline_haploid_snp_rate),
            "germline_indel_rate": float(self.germline_indel_rate),
            "seq_indel_rate": float(self.seq_indel_rate),
            "unmapped_rate": float(self.unmapped_rate),
            "softclip_3p_rate": float(self.softclip_3p_rate),
            "header_prefix": self.header_prefix,
            "license_note": self.license_note,
            "qc_latent_names": list(self.qc_latent_names),
            "pcr_cluster_zipf_alpha": float(self.pcr_cluster_zipf_alpha),
            "pcr_cluster_max_size": int(self.pcr_cluster_max_size),
            "phys_latent_k": int(self.phys_latent_k),
            "phys_latent_r_clip": float(self.phys_latent_r_clip),
            "phys_latent_rad_scale": float(self.phys_latent_rad_scale),
            "phys_latent_t_df": float(self.phys_latent_t_df),
            "phys_latent_ica_coord_clip": float(self.phys_latent_ica_coord_clip),
            "phys_latent_kmer4_ortho": bool(self.phys_latent_kmer4_ortho),
            "phys_latent_qc_names": list(self.phys_latent_qc_names),
            "comp_gc_min": int(self.comp_gc_min),
            "comp_gc_max": int(self.comp_gc_max),
            "comp_cpg_max": int(self.comp_cpg_max),
            "cgi_depletion_weight": float(self.cgi_depletion_weight),
            "proposal_block_size": int(self.proposal_block_size),
            "proposal_cache_dir": (
                None if self.proposal_cache_dir is None else str(self.proposal_cache_dir)
            ),
            "max_rejection_loops": (
                None if self.max_rejection_loops is None else int(self.max_rejection_loops)
            ),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, prefix: Union[str, Path]) -> "FragmentomicsProfile":
        """Load a v2 FragmentomicsProfile from `<prefix>.npz` + `<prefix>.json`."""
        p = Path(prefix)
        npz_path = p if p.suffix == ".npz" else Path(f"{p}.npz")
        json_path = npz_path.with_suffix(".json")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        arrs = np.load(npz_path)
        bin_weights: Dict[str, np.ndarray] = {}
        bin_cov_basis: Dict[str, np.ndarray] = {}
        bin_mean_p: Dict[str, np.ndarray] = {}
        bin_resid_amp_1mb: Dict[str, np.ndarray] = {}
        bin_resid_amp_200k: Dict[str, np.ndarray] = {}
        for cname in meta.get("bin_contigs", []):
            wk = f"bin_w_{cname}"
            if wk in arrs.files:
                bin_weights[cname] = arrs[wk].astype(np.float32)
            bk = f"bin_b_{cname}"
            if bk in arrs.files:
                bin_cov_basis[cname] = arrs[bk].astype(np.float32)
        for cname in sorted(set(meta.get("bin_contigs", [])) | set(meta.get("tdata_contigs", []))):
            mpk = f"bin_mp_{cname}"
            if mpk in arrs.files:
                bin_mean_p[cname] = arrs[mpk].astype(np.float64)
            r1k = f"bin_r1m_{cname}"
            if r1k in arrs.files:
                bin_resid_amp_1mb[cname] = arrs[r1k].astype(np.float64)
            r2k = f"bin_r200k_{cname}"
            if r2k in arrs.files:
                bin_resid_amp_200k[cname] = arrs[r2k].astype(np.float64)
        bin_cov_std = arrs["bin_cov_std"].astype(np.float64) if "bin_cov_std" in arrs.files else np.zeros(0, dtype=np.float64)
        chrom_resid_cov = (
            arrs["chrom_resid_cov"].astype(np.float64)
            if "chrom_resid_cov" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        repeat_pool = (
            arrs["repeat_pool"].astype(np.uint8)
            if "repeat_pool" in arrs.files
            else np.zeros((0, 0), dtype=np.uint8)
        )
        repeat_pool_weights = (
            arrs["repeat_pool_weights"].astype(np.float64)
            if "repeat_pool_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        low_mapq_pool = (
            arrs["low_mapq_pool"].astype(np.uint8)
            if "low_mapq_pool" in arrs.files
            else np.zeros((0, 0), dtype=np.uint8)
        )
        low_mapq_weights = (
            arrs["low_mapq_weights"].astype(np.float64)
            if "low_mapq_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        pileup_starts = (
            arrs["pileup_starts"].astype(np.int64)
            if "pileup_starts" in arrs.files
            else np.zeros(0, dtype=np.int64)
        )
        pileup_weights = (
            arrs["pileup_weights"].astype(np.float64)
            if "pileup_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        qc_latent_mean = (
            arrs["qc_latent_mean"].astype(np.float64)
            if "qc_latent_mean" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        qc_latent_cov = (
            arrs["qc_latent_cov"].astype(np.float64)
            if "qc_latent_cov" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        end6_weights = (
            arrs["end6_weights"].astype(np.float64)
            if "end6_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        end7_weights = (
            arrs["end7_weights"].astype(np.float64)
            if "end7_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        comp_gc_cpg_weights = (
            arrs["comp_gc_cpg_weights"].astype(np.float64)
            if "comp_gc_cpg_weights" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        flank_log_weights = (
            arrs["flank_log_weights"].astype(np.float64)
            if "flank_log_weights" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        flank_dinuc_log_weights = (
            arrs["flank_dinuc_log_weights"].astype(np.float64)
            if "flank_dinuc_log_weights" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        interior_kmer4_log_weights = (
            arrs["interior_kmer4_log_weights"].astype(np.float64)
            if "interior_kmer4_log_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        hp_log_weights = (
            arrs["hp_log_weights"].astype(np.float64)
            if "hp_log_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        cgi_intervals_global = (
            arrs["cgi_intervals_global"].astype(np.int64)
            if "cgi_intervals_global" in arrs.files
            else np.zeros((0, 2), dtype=np.int64)
        )
        err_ctx_rate = (
            arrs["err_ctx_rate"].astype(np.float32)
            if "err_ctx_rate" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        err_pos_rate = (
            arrs["err_pos_rate"].astype(np.float32)
            if "err_pos_rate" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        err_ctx_sub_cdf = (
            arrs["err_ctx_sub_cdf"].astype(np.float32)
            if "err_ctx_sub_cdf" in arrs.files
            else np.zeros((0, 4), dtype=np.float32)
        )
        phys_latent_end4_basis = (
            arrs["phys_latent_end4_basis"].astype(np.float32)
            if "phys_latent_end4_basis" in arrs.files
            else np.zeros((0, 256), dtype=np.float32)
        )
        phys_latent_end4_center = (
            arrs["phys_latent_end4_center"].astype(np.float32)
            if "phys_latent_end4_center" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_ed_tail_basis = (
            arrs["phys_latent_ed_tail_basis"].astype(np.float32)
            if "phys_latent_ed_tail_basis" in arrs.files
            else np.zeros((0, 3, 16), dtype=np.float32)
        )
        phys_latent_ed_tail_center = (
            arrs["phys_latent_ed_tail_center"].astype(np.float32)
            if "phys_latent_ed_tail_center" in arrs.files
            else np.zeros((0, 16), dtype=np.float32)
        )
        phys_latent_comp_basis = (
            arrs["phys_latent_comp_basis"].astype(np.float32)
            if "phys_latent_comp_basis" in arrs.files
            else np.zeros((0, 0, 0), dtype=np.float32)
        )
        phys_latent_comp_center = (
            arrs["phys_latent_comp_center"].astype(np.float32)
            if "phys_latent_comp_center" in arrs.files
            else np.zeros((0, 0), dtype=np.float32)
        )
        phys_latent_flank_basis = (
            arrs["phys_latent_flank_basis"].astype(np.float32)
            if "phys_latent_flank_basis" in arrs.files
            else np.zeros((0, 0, 4), dtype=np.float32)
        )
        phys_latent_flank_center = (
            arrs["phys_latent_flank_center"].astype(np.float32)
            if "phys_latent_flank_center" in arrs.files
            else np.zeros((0, 4), dtype=np.float32)
        )
        phys_latent_dinuc_basis = (
            arrs["phys_latent_dinuc_basis"].astype(np.float32)
            if "phys_latent_dinuc_basis" in arrs.files
            else np.zeros((0, 16), dtype=np.float32)
        )
        phys_latent_dinuc_center = (
            arrs["phys_latent_dinuc_center"].astype(np.float32)
            if "phys_latent_dinuc_center" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_kmer4_basis = (
            arrs["phys_latent_kmer4_basis"].astype(np.float32)
            if "phys_latent_kmer4_basis" in arrs.files
            else np.zeros((0, 0), dtype=np.float32)
        )
        phys_latent_kmer4_center = (
            arrs["phys_latent_kmer4_center"].astype(np.float32)
            if "phys_latent_kmer4_center" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_hp_basis = (
            arrs["phys_latent_hp_basis"].astype(np.float32)
            if "phys_latent_hp_basis" in arrs.files
            else np.zeros((0, 2), dtype=np.float32)
        )
        phys_latent_hp_center = (
            arrs["phys_latent_hp_center"].astype(np.float32)
            if "phys_latent_hp_center" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_end4_resid_sd = (
            arrs["phys_latent_end4_resid_sd"].astype(np.float32)
            if "phys_latent_end4_resid_sd" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_ed_tail_resid_sd = (
            arrs["phys_latent_ed_tail_resid_sd"].astype(np.float32)
            if "phys_latent_ed_tail_resid_sd" in arrs.files
            else np.zeros((0, 16), dtype=np.float32)
        )
        phys_latent_comp_resid_basis = (
            arrs["phys_latent_comp_resid_basis"].astype(np.float32)
            if "phys_latent_comp_resid_basis" in arrs.files
            else np.zeros((0, 0, 0), dtype=np.float32)
        )
        phys_latent_flank_resid_basis = (
            arrs["phys_latent_flank_resid_basis"].astype(np.float32)
            if "phys_latent_flank_resid_basis" in arrs.files
            else np.zeros((0, 0, 4), dtype=np.float32)
        )
        phys_latent_kmer4_resid_sd = (
            arrs["phys_latent_kmer4_resid_sd"].astype(np.float32)
            if "phys_latent_kmer4_resid_sd" in arrs.files
            else np.zeros(0, dtype=np.float32)
        )
        phys_latent_gmm_weights = (
            arrs["phys_latent_gmm_weights"].astype(np.float64)
            if "phys_latent_gmm_weights" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_gmm_means = (
            arrs["phys_latent_gmm_means"].astype(np.float64)
            if "phys_latent_gmm_means" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_gmm_stds = (
            arrs["phys_latent_gmm_stds"].astype(np.float64)
            if "phys_latent_gmm_stds" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_gmm_chol = (
            arrs["phys_latent_gmm_chol"].astype(np.float64)
            if "phys_latent_gmm_chol" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_ica_W = (
            arrs["phys_latent_ica_W"].astype(np.float64)
            if "phys_latent_ica_W" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_ica_w1 = (
            arrs["phys_latent_ica_w1"].astype(np.float64)
            if "phys_latent_ica_w1" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_ica_mu = (
            arrs["phys_latent_ica_mu"].astype(np.float64)
            if "phys_latent_ica_mu" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_ica_sd = (
            arrs["phys_latent_ica_sd"].astype(np.float64)
            if "phys_latent_ica_sd" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_ica_z_mean = (
            arrs["phys_latent_ica_z_mean"].astype(np.float64)
            if "phys_latent_ica_z_mean" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_qc_basis = (
            arrs["phys_latent_qc_basis"].astype(np.float64)
            if "phys_latent_qc_basis" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_qc_center = (
            arrs["phys_latent_qc_center"].astype(np.float64)
            if "phys_latent_qc_center" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_qc_resid_sd = (
            arrs["phys_latent_qc_resid_sd"].astype(np.float64)
            if "phys_latent_qc_resid_sd" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_sat_basis = (
            arrs["phys_latent_sat_basis"].astype(np.float64)
            if "phys_latent_sat_basis" in arrs.files
            else np.zeros((0, 0), dtype=np.float64)
        )
        phys_latent_sat_center = (
            arrs["phys_latent_sat_center"].astype(np.float64)
            if "phys_latent_sat_center" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        phys_latent_sat_resid_sd = (
            arrs["phys_latent_sat_resid_sd"].astype(np.float64)
            if "phys_latent_sat_resid_sd" in arrs.files
            else np.zeros(0, dtype=np.float64)
        )
        repeat_pool_class_ids = (
            arrs["repeat_pool_class_ids"].astype(np.uint8)
            if "repeat_pool_class_ids" in arrs.files
            else np.zeros(0, dtype=np.uint8)
        )
        polyg_early_start_probs = (
            arrs["polyg_early_start_probs"].astype(np.float64)
            if "polyg_early_start_probs" in arrs.files
            else np.array([0.22, 0.48, 0.10, 0.09, 0.07, 0.04], dtype=np.float64)
        )
        return cls(
            name=meta["name"],
            platform=meta["platform"],
            read_length=int(meta["read_length"]),
            paired=bool(meta["paired"]),
            theta=arrs["theta"].astype(np.float32),
            e2_cap=float(meta.get("e2_cap", 1.85)),
            symmetric_ends=bool(meta.get("symmetric_ends", True)),
            dup_mean=float(meta.get("dup_mean", 0.0025)),
            sig_std=arrs["sig_std"].astype(np.float64),
            basis_theta=arrs["basis_theta"].astype(np.float32),
            basis_dup=arrs["basis_dup"].astype(np.float64),
            len_values=arrs["len_values"].astype(np.int32),
            len_w_maternal=arrs["len_w_maternal"].astype(np.float64),
            len_w_fetal=arrs["len_w_fetal"].astype(np.float64),
            len_w_ctdna=arrs["len_w_ctdna"].astype(np.float64),
            fetal_end4_shift=arrs["fetal_end4_shift"].astype(np.float32),
            ctdna_end4_shift=arrs["ctdna_end4_shift"].astype(np.float32),
            end6_weights=end6_weights,
            end7_weights=end7_weights,
            comp_gc_cpg_weights=comp_gc_cpg_weights,
            comp_gc_min=int(meta.get("comp_gc_min", 6)),
            comp_gc_max=int(meta.get("comp_gc_max", 36)),
            comp_cpg_max=int(meta.get("comp_cpg_max", 2)),
            flank_log_weights=flank_log_weights,
            flank_dinuc_log_weights=flank_dinuc_log_weights,
            interior_kmer4_log_weights=interior_kmer4_log_weights,
            hp_log_weights=hp_log_weights,
            cgi_intervals_global=cgi_intervals_global,
            cgi_depletion_weight=float(meta.get("cgi_depletion_weight", 1.0)),
            proposal_block_size=int(meta.get("proposal_block_size", 250)),
            proposal_cache_dir=meta.get("proposal_cache_dir", None),
            max_rejection_loops=(
                None
                if meta.get("max_rejection_loops") is None
                else int(meta["max_rejection_loops"])
            ),
            chrom_survival_weights=meta.get("chrom_survival_weights", {}),
            bin_size=int(meta.get("bin_size", 100_000)),
            bin_weights=bin_weights,
            bin_cov_basis=bin_cov_basis,
            bin_cov_std=bin_cov_std,
            bin_cov_mode=str(meta.get("bin_cov_mode", "log")),
            bin_mean_p=bin_mean_p,
            bin_resid_amp_1mb=bin_resid_amp_1mb,
            bin_resid_amp_200k=bin_resid_amp_200k,
            bin_resid_fine_block_centered=bool(meta.get("bin_resid_fine_block_centered", False)),
            chrom_resid_cov=chrom_resid_cov,
            repeat_pool=repeat_pool,
            repeat_pool_weights=repeat_pool_weights,
            repeat_pool_rate=float(meta.get("repeat_pool_rate", 0.0)),
            low_mapq_pool=low_mapq_pool,
            low_mapq_weights=low_mapq_weights,
            low_mapq_rate=float(meta.get("low_mapq_rate", 0.0)),
            pileup_starts=pileup_starts,
            pileup_weights=pileup_weights,
            pileup_rate=float(meta.get("pileup_rate", 0.0)),
            female_chry_floor=float(meta.get("female_chry_floor", 7.07e-5)),
            satellite_divergence_rate=float(meta.get("satellite_divergence_rate", 0.025)),
            q_mean_r1=arrs["q_mean_r1"].astype(np.float32),
            q_mean_r2=arrs["q_mean_r2"].astype(np.float32),
            q_sample_std=float(meta.get("q_sample_std", 0.0)),
            q_ar1_rho=float(meta.get("q_ar1_rho", 0.35)),
            q_noise_std=float(meta.get("q_noise_std", 2.0)),
            q_glitch_prob=float(meta.get("q_glitch_prob", 0.006)),
            err_scale_r1=float(meta.get("err_scale_r1", 1.0)),
            err_scale_r2=float(meta.get("err_scale_r2", 1.15)),
            ggc_error_boost=float(meta.get("ggc_error_boost", 2.5)),
            transition_prob=float(meta.get("transition_prob", 0.28)),
            err_ctx_rate=err_ctx_rate,
            err_pos_rate=err_pos_rate,
            err_ctx_sub_cdf=err_ctx_sub_cdf,
            polyg_rate=float(meta.get("polyg_rate", 0.00005)),
            polyg_mode=str(meta.get("polyg_mode", "tail")),
            polyg_early_rate=float(meta.get("polyg_early_rate", 0.0)),
            polyg_early_mode=str(meta.get("polyg_early_mode", "prefix")),
            polyg_early_start_probs=polyg_early_start_probs,
            germline_haploid_snp_rate=float(meta.get("germline_haploid_snp_rate", 0.000915)),
            germline_indel_rate=float(meta.get("germline_indel_rate", 0.00008)),
            seq_indel_rate=float(meta.get("seq_indel_rate", 0.0)),
            unmapped_rate=float(meta.get("unmapped_rate", 0.0)),
            softclip_3p_rate=float(meta.get("softclip_3p_rate", 0.0)),
            adapter1=arrs["adapter1"].astype(np.uint8),
            adapter2=arrs["adapter2"].astype(np.uint8),
            header_prefix=meta.get("header_prefix", "@LH001:1:1101:"),
            license_note=meta.get("license_note", ""),
            qc_latent_names=[str(x) for x in meta.get("qc_latent_names", [])],
            qc_latent_mean=qc_latent_mean,
            qc_latent_cov=qc_latent_cov,
            pcr_cluster_zipf_alpha=float(meta.get("pcr_cluster_zipf_alpha", 0.0)),
            pcr_cluster_max_size=int(meta.get("pcr_cluster_max_size", 64)),
            phys_latent_k=int(meta.get("phys_latent_k", 0)),
            phys_latent_r_clip=float(meta.get("phys_latent_r_clip", 3.5)),
            phys_latent_rad_scale=float(meta.get("phys_latent_rad_scale", 1.0)),
            phys_latent_t_df=float(meta.get("phys_latent_t_df", 0.0)),
            phys_latent_end4_basis=phys_latent_end4_basis,
            phys_latent_end4_center=phys_latent_end4_center,
            phys_latent_ed_tail_basis=phys_latent_ed_tail_basis,
            phys_latent_ed_tail_center=phys_latent_ed_tail_center,
            phys_latent_comp_basis=phys_latent_comp_basis,
            phys_latent_comp_center=phys_latent_comp_center,
            phys_latent_flank_basis=phys_latent_flank_basis,
            phys_latent_flank_center=phys_latent_flank_center,
            phys_latent_dinuc_basis=phys_latent_dinuc_basis,
            phys_latent_dinuc_center=phys_latent_dinuc_center,
            phys_latent_kmer4_basis=phys_latent_kmer4_basis,
            phys_latent_kmer4_center=phys_latent_kmer4_center,
            phys_latent_kmer4_ortho=bool(meta.get("phys_latent_kmer4_ortho", False)),
            phys_latent_hp_basis=phys_latent_hp_basis,
            phys_latent_hp_center=phys_latent_hp_center,
            phys_latent_end4_resid_sd=phys_latent_end4_resid_sd,
            phys_latent_ed_tail_resid_sd=phys_latent_ed_tail_resid_sd,
            phys_latent_comp_resid_basis=phys_latent_comp_resid_basis,
            phys_latent_flank_resid_basis=phys_latent_flank_resid_basis,
            phys_latent_kmer4_resid_sd=phys_latent_kmer4_resid_sd,
            phys_latent_gmm_weights=phys_latent_gmm_weights,
            phys_latent_gmm_means=phys_latent_gmm_means,
            phys_latent_gmm_stds=phys_latent_gmm_stds,
            phys_latent_gmm_chol=phys_latent_gmm_chol,
            phys_latent_ica_W=phys_latent_ica_W,
            phys_latent_ica_w1=phys_latent_ica_w1,
            phys_latent_ica_mu=phys_latent_ica_mu,
            phys_latent_ica_sd=phys_latent_ica_sd,
            phys_latent_ica_z_mean=phys_latent_ica_z_mean,
            phys_latent_ica_coord_clip=float(meta.get("phys_latent_ica_coord_clip", 0.0)),
            phys_latent_qc_names=[str(x) for x in meta.get("phys_latent_qc_names", [])],
            phys_latent_qc_basis=phys_latent_qc_basis,
            phys_latent_qc_center=phys_latent_qc_center,
            phys_latent_qc_resid_sd=phys_latent_qc_resid_sd,
            phys_latent_sat_basis=phys_latent_sat_basis,
            phys_latent_sat_center=phys_latent_sat_center,
            phys_latent_sat_resid_sd=phys_latent_sat_resid_sd,
            repeat_pool_class_ids=repeat_pool_class_ids,
        )

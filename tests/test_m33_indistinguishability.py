"""Unit tests for v2.6 Milestone M3.3 indistinguishability upgrades:
- Exact-accepted early-onset NextSeq poly-G (`prefix` and `scatter` modes, CPU + CUDA, 0 unscored)
- Exact 256-dim `interior_kmer4_log_weights` + 5-dim `{1, n_A, n_C, n_G, n_cg}` gauge projection
- Exact 2-scalar `hp_log_weights` (`hp8`, `hp12`) CPU/GPU `build_genome_block_max` parity
- Tight isolated-SNP Stratum-1 bound + fused 2-stage early-exit `B=0` vs `B=64` exact parity
- Physical latents with `delta_kmer4`, `delta_hp`, `GMM(2)`, `qc_resid_sd`, `sat_resid_sd`,
  exact Jensen centering, and `.save()` / `.load()` round-trip.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen import (
    N_END7,
    ConditionHooks,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    build_genome_block_max,
    fit_joint_end7_comp_flank_table,
    fit_physical_latent_model,
)
from cfdna_gen.end_model import eval_flank_logw_np, eval_kmer4_logw_np, viterbi_max_kmer4_np
from cfdna_gen.engine import (
    _build_exact_acceptance_spec,
    _eval_exact_weight_np,
    _eval_tilt_mult_np,
    _viterbi_max_delta_flank_ik4_np,
    _viterbi_max_delta_flank_np,
)

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_hp_genome(seed: int = 3301, length: int = 120_000) -> PackedGenome:
    rng = np.random.default_rng(seed)
    seq = rng.integers(0, 4, size=length, dtype=np.uint8)
    for pos in range(400, length - 400, 300):
        seq[pos : pos + (13 if pos % 600 == 0 else 9)] = int(rng.integers(0, 4))
    return PackedGenome(
        codes=seq,
        names=["1"],
        lengths=np.array([length], dtype=np.int64),
        offsets=np.array([0], dtype=np.int64),
    )


def _clean_m33_profile(rng: np.random.Generator) -> FragmentomicsProfile:
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75", read_length=75, paired=False)
    prof.theta = np.zeros_like(prof.theta)
    prof.e2_cap = 0.0
    prof.comp_gc_min, prof.comp_gc_max, prof.comp_cpg_max = 0, 47, 5
    prof.end7_weights = rng.uniform(0.6, 1.6, size=N_END7)
    prof.comp_gc_cpg_weights = rng.uniform(0.65, 1.5, size=(48, 6))
    prof.flank_log_weights = np.zeros((75, 4), dtype=np.float64)
    prof.flank_log_weights[7:50] = rng.normal(0.0, 0.02, size=(43, 4))
    prof.interior_kmer4_log_weights = rng.normal(0.0, 0.012, size=256)
    prof.interior_kmer4_log_weights -= prof.interior_kmer4_log_weights.mean()
    prof.hp_log_weights = np.array([0.30, -0.40], dtype=np.float64)
    prof.unmapped_rate = 0.0
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_rate = 0.0
    prof.pileup_rate = 0.0
    prof.polyg_rate = 0.0
    prof.polyg_early_rate = 0.0
    prof.seq_indel_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.err_scale_r1 = 0.0
    prof.err_scale_r2 = 0.0
    prof.dup_mean = 0.0
    prof.germline_haploid_snp_rate = 0.0
    prof.germline_indel_rate = 0.0
    prof.bin_weights = {}
    return prof


@pytest.mark.parametrize("mode", ["prefix", "scatter"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_polyg_early_exact_acceptance(mode: str, backend: str) -> None:
    """Both `prefix` and `scatter` early-onset poly-G modes pass exact acceptance with 0 unscored reads."""
    rng = np.random.default_rng(3302)
    genome = _make_hp_genome(seed=3302, length=60_000)
    prof = _clean_m33_profile(rng)
    prof.proposal_block_size = 0
    prof.polyg_early_rate = 0.02
    prof.polyg_early_mode = mode
    if mode == "scatter":
        acc_spec = _build_exact_acceptance_spec(prof, contributor=None, delta_t_end4=None, phys_tilts=None)
        kv = min(prof.read_length, acc_spec.k_valid)
        mean_w = np.ones(3, dtype=np.float64)
        for k_err in range(3):
            cand = np.full((1024, kv), 2, dtype=np.uint8)
            if k_err > 0:
                pos_k = np.argpartition(rng.random((1024, 50)), k_err - 1, axis=1)[:, :k_err]
                cand[np.arange(1024)[:, None], pos_k] = np.where(rng.random((1024, k_err)) < 0.5, 0, 3).astype(np.uint8)
            mean_w[k_err] = max(float(_eval_exact_weight_np(cand, acc_spec).mean()), 1e-12)
        raw_p = np.array([0.60, 0.30, 0.10]) / mean_w
        prof.polyg_early_start_probs = raw_p / raw_p.sum()
    else:
        prof.polyg_early_start_probs = np.array([0.5, 0.3, 0.2], dtype=np.float64)

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0")
    out = eng.generate_fast_features(
        30_000, hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10), seed=3303, enable_latents=False, max_reads=30_000
    )
    assert out["n_unscored_reads"] == 0
    g48, g49, g50 = out["feat862"][456 + 48], out["feat862"][456 + 49], out["feat862"][456 + 50]
    tot = g48 + g49 + g50
    assert tot > 0.010
    if mode == "scatter":
        assert abs(g50 / tot - 0.60) < 0.08
        assert abs(g49 / tot - 0.30) < 0.08
        assert abs(g48 / tot - 0.10) < 0.05


def test_interior_kmer4_and_hp_block_max_cpu_gpu_parity() -> None:
    """`build_genome_block_max` with `interior_kmer4` + `hp_log_weights` matches bit-close across CPU & CUDA."""
    rng = np.random.default_rng(3304)
    genome = _make_hp_genome(seed=3304, length=100_000)
    prof = _clean_m33_profile(rng)

    bm_cpu, d_cpu = build_genome_block_max(
        genome, prof.end7_weights, prof.comp_gc_cpg_weights,
        gc_min=0, gc_max=47, cpg_max=5,
        flank_log_weights=prof.flank_log_weights,
        interior_kmer4_log_weights=prof.interior_kmer4_log_weights,
        hp_log_weights=prof.hp_log_weights,
        block_size=64, device="cpu",
    )
    assert d_cpu["exact_block_accept_rate"] > 0.05
    if torch.cuda.is_available():
        bm_gpu, d_gpu = build_genome_block_max(
            genome, prof.end7_weights, prof.comp_gc_cpg_weights,
            gc_min=0, gc_max=47, cpg_max=5,
            flank_log_weights=prof.flank_log_weights,
            interior_kmer4_log_weights=prof.interior_kmer4_log_weights,
            hp_log_weights=prof.hp_log_weights,
            block_size=64, device="cuda:0",
        )
        assert float(np.max(np.abs(bm_cpu - bm_gpu))) < 1e-4
        assert abs(d_cpu["exact_block_accept_rate"] - d_gpu["exact_block_accept_rate"]) < 1e-4


@pytest.mark.parametrize("backend", _BACKENDS)
def test_fused_early_exit_and_tight_snp_exact_parity(backend: str) -> None:
    """`B=0` vs `B=64` (2-stratum tight isolated-SNP + fused early-exit) has zero bias on hp8/hp12/end4."""
    rng = np.random.default_rng(3305)
    genome = _make_hp_genome(seed=3305, length=100_000)
    prof = _clean_m33_profile(rng)
    prof.germline_haploid_snp_rate = 0.002
    prof.phys_latent_k = 3
    prof.phys_latent_r_clip = 3.2
    prof.phys_latent_rad_scale = 1.02
    prof.phys_latent_end4_basis = rng.normal(0.0, 0.05, size=(3, 256)).astype(np.float32)
    prof.phys_latent_end4_center = np.zeros(256, dtype=np.float32)
    prof.phys_latent_comp_basis = rng.normal(0.0, 0.03, size=(3, 48, 6)).astype(np.float32)
    prof.phys_latent_comp_center = np.zeros((48, 6), dtype=np.float32)
    prof.phys_latent_flank_basis = rng.normal(0.0, 0.01, size=(3, 75, 4)).astype(np.float32)
    prof.phys_latent_flank_basis[:, :7] = 0.0
    prof.phys_latent_flank_center = np.zeros((75, 4), dtype=np.float32)
    prof.phys_latent_kmer4_basis = rng.normal(0.0, 0.004, size=(3, 256)).astype(np.float32)
    prof.phys_latent_kmer4_basis -= prof.phys_latent_kmer4_basis.mean(axis=1, keepdims=True)
    prof.phys_latent_kmer4_center = np.zeros(256, dtype=np.float32)
    prof.phys_latent_hp_basis = np.array([[0.20, -0.25], [-0.15, 0.20], [0.10, 0.15]], dtype=np.float32)
    prof.phys_latent_hp_center = np.zeros(2, dtype=np.float32)
    prof.phys_latent_gmm_weights = np.array([0.65, 0.35], dtype=np.float64)
    prof.phys_latent_gmm_means = np.array([[-0.35, 0.1, -0.2], [0.65, -0.185714, 0.371429]], dtype=np.float64)
    prof.phys_latent_gmm_stds = np.array([[0.85, 0.9, 0.85], [1.05, 1.0, 0.95]], dtype=np.float64)

    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    n_reads = 80_000
    p0, p64 = copy.deepcopy(prof), copy.deepcopy(prof)
    p0.proposal_block_size = 0
    p64.proposal_block_size = 64
    f0 = FastCfDNAEngine(genome=genome, profile=p0, backend=backend, device="cuda:0").generate_fast_features(
        n_reads, hooks=hooks, seed=3306, enable_latents=True, max_reads=n_reads
    )
    f64 = FastCfDNAEngine(genome=genome, profile=p64, backend=backend, device="cuda:0").generate_fast_features(
        n_reads, hooks=hooks, seed=3306, enable_latents=True, max_reads=n_reads
    )
    assert f0["n_unscored_reads"] == 0 and f64["n_unscored_reads"] == 0
    v0, v64 = f0["feat862"], f64["feat862"]
    se_hp = np.sqrt((v0[859:861] * (1.0 - v0[859:861]) + v64[859:861] * (1.0 - v64[859:861])) / n_reads)
    z_hp = (v0[859:861] - v64[859:861]) / np.maximum(se_hp, 1e-9)
    se_e4 = np.sqrt((v0[:256] * (1.0 - v0[:256]) + v64[:256] * (1.0 - v64[:256])) / n_reads)
    rms_e4 = float(np.sqrt(np.mean(((v0[:256] - v64[:256]) / np.maximum(se_e4, 1e-9)) ** 2)))
    assert abs(z_hp[0]) < 3.5 and abs(z_hp[1]) < 3.5 and rms_e4 < 1.35


def test_5dim_orthogonal_kmer4_gauge_projection() -> None:
    """`fit_joint_end7_comp_flank_table` projects `psi_k4` strictly orthogonal to `{1, n_A, n_C, n_G, n_cg}`."""
    rng = np.random.default_rng(3307)
    n = 40_000
    x50 = rng.integers(0, 4, size=(n, 50), dtype=np.uint8)
    xi = x50.astype(np.int32)
    k7 = (xi[:, 0] << 12) | (xi[:, 1] << 10) | (xi[:, 2] << 8) | (xi[:, 3] << 6) | (xi[:, 4] << 4) | (xi[:, 5] << 2) | xi[:, 6]
    gb = np.clip(((x50 == 1) | (x50 == 2)).sum(axis=1), 10, 40) - 10
    cb = np.minimum(((x50[:, :-1] == 1) & (x50[:, 1:] == 2)).sum(axis=1), 4)
    comp = (gb * 5 + cb).astype(np.int32)
    samples = {"genomic": {"k7": k7, "comp": comp, "flank": x50[:, 7:50]}}

    real_e7 = np.bincount(k7, minlength=N_END7).astype(np.float64) + 1.0
    real_comp = np.bincount(comp, minlength=31 * 5).reshape(31, 5).astype(np.float64) + 1.0
    real_pb = np.full((50, 4), float(n) / 4.0, dtype=np.float64)
    real_k4 = rng.uniform(0.85, 1.15, size=256)
    real_k4 /= real_k4.sum()

    _, _, _, _, diag = fit_joint_end7_comp_flank_table(
        real_e7, real_comp, real_pb, samples, {"genomic": 1.0},
        gc_min=10, gc_max=40, cpg_max=4, n_iters=15, device="cpu",
        real_interior_kmer4=real_k4, kmer4_l2=1e-4, kmer4_damping=0.5, kmer4_max_abs=0.04,
    )
    psi = np.asarray(diag["interior_kmer4_log_weights"], dtype=np.float64)
    assert psi.shape == (256,)
    k4i = np.arange(256, dtype=np.int32)
    b0, b1, b2, b3 = (k4i >> 6) & 3, (k4i >> 4) & 3, (k4i >> 2) & 3, k4i & 3
    na = (b0 == 0).astype(float) + (b1 == 0) + (b2 == 0) + (b3 == 0)
    nc = (b0 == 1).astype(float) + (b1 == 1) + (b2 == 1) + (b3 == 1)
    ng = (b0 == 2).astype(float) + (b1 == 2) + (b2 == 2) + (b3 == 2)
    ncg = ((b0 == 1) & (b1 == 2)).astype(float) + ((b1 == 1) & (b2 == 2)) + ((b2 == 1) & (b3 == 2))
    for v in (np.ones(256), na, nc, ng, ncg):
        assert abs(float(np.dot(psi, v))) < 1e-6


def test_gmm2_hp_kmer4_latents_fit_and_roundtrip(tmp_path: Path) -> None:
    """`fit_physical_latent_model` with `GMM(2)` + `kmer4` + `hp` + `qc_resid` + `sat_resid` fits, centers, and round-trips."""
    rng = np.random.default_rng(3308)
    prof = _clean_m33_profile(rng)
    prof.polyg_early_rate = 0.0004
    prof.polyg_early_mode = "scatter"
    prof.dup_mean = 0.003
    prof.repeat_pool = rng.integers(0, 4, size=(20, 100), dtype=np.uint8)
    prof.repeat_pool_weights = np.full(20, 0.05, dtype=np.float64)
    prof.repeat_pool_rate = 0.02
    cids = np.repeat(np.arange(4, dtype=np.uint8), 5)

    n_base = 8_000
    base_x50 = rng.integers(0, 4, size=(n_base, 50), dtype=np.uint8)
    base_x50[:1000, 10:22] = 0  # inject hp8 & hp12 reads
    base_w = np.full(n_base, 1.0 / n_base, dtype=np.float64)

    n_tr = 20
    feat = np.zeros((n_tr, 862), dtype=np.float64)
    comp = np.zeros((n_tr, 48, 6), dtype=np.float64)
    # Two-subpopulation synthetic cohort so GMM(2) has non-trivial structure
    for i in range(n_tr):
        shift = 0.08 if i < 10 else -0.08
        e4 = np.clip(1.0 / 256.0 + rng.normal(shift * 0.001, 0.0005, size=256), 1e-5, 1.0)
        feat[i, 0:256] = e4 / e4.sum()
        pb = np.clip(0.25 + rng.normal(0.0, 0.008, size=(50, 4)), 0.05, 0.9)
        pb /= pb.sum(axis=1, keepdims=True)
        feat[i, 256:456] = pb.reshape(-1)
        gc_h = np.exp(-0.5 * ((np.arange(51) - (20.5 + shift * 5.0)) / 5.0) ** 2)
        feat[i, 456:507] = gc_h / gc_h.sum()
        c_i = gc_h[:48, None] * np.array([0.65, 0.25, 0.07, 0.02, 0.008, 0.002])[None, :]
        comp[i] = c_i / c_i.sum()
        k4 = np.clip(1.0 / 256.0 + rng.normal(0.0, 0.0003, size=256), 1e-5, 1.0)
        feat[i, 507:763] = k4 / k4.sum()
        ed = np.clip(1.0 / 16.0 + rng.normal(0.0, 0.004, size=(6, 16)), 1e-4, 1.0)
        ed /= ed.sum(axis=1, keepdims=True)
        feat[i, 763:859] = ed.reshape(-1)
        feat[i, 859] = float(np.clip(0.12 + 0.02 * shift + rng.normal(0.0, 0.01), 0.01, 0.5))
        feat[i, 860] = float(np.clip(0.02 + 0.005 * shift + rng.normal(0.0, 0.003), 0.001, 0.2))
        feat[i, 861] = float(np.clip(0.015 + rng.normal(0.0, 0.002), 0.001, 0.1))

    train_qc = {
        "dup_mean": np.clip(0.003 * np.exp(rng.normal(0.0, 0.2, size=n_tr)), 1e-4, 0.05),
        "polyg_early_rate": np.clip(0.0004 * np.exp(rng.normal(0.0, 0.3, size=n_tr)), 1e-5, 0.01),
    }
    sat_tr = np.clip(np.array([0.4, 0.3, 0.2, 0.1])[None, :] * np.exp(rng.normal(0.0, 0.15, size=(n_tr, 4))), 1e-4, 1.0)
    sat_tr /= sat_tr.sum(axis=1, keepdims=True)

    fitted, diag = fit_physical_latent_model(
        prof,
        train_feat862=feat,
        train_comp_gc_cpg=comp,
        base_x50=base_x50,
        base_w=base_w,
        train_qc=train_qc,
        train_sat_shares=sat_tr,
        repeat_pool_class_ids=cids,
        k_factors=4,
        shrinkage=0.10,
        qc_resid_names=("dup_mean", "polyg_early_rate"),
        proportional_ridge=True,
        fit_kmer4_latents=True,
        kmer4_ridge_rel=1.2,
        fit_hp_latents=True,
        fit_sat_resid=True,
        fit_gmm_components=2,
        gmm_reg_covar=0.15,
        n_jensen_pairs=64,
        n_jensen_iters=12,
        n_jensen_reads=4_000,
        device="cpu",
        seed=3309,
    )
    assert fitted.phys_latent_k == 4
    assert fitted.phys_latent_kmer4_basis.shape == (4, 256)
    assert fitted.phys_latent_hp_basis.shape == (4, 2)
    assert fitted.phys_latent_gmm_weights.shape == (2,)
    assert fitted.phys_latent_gmm_means.shape == (2, 4)
    assert fitted.phys_latent_gmm_stds.shape == (2, 4)
    # Exact analytical E[z] == 0 and Var(z_r) == 1 of the unclipped GMM
    gw, gm, gs = fitted.phys_latent_gmm_weights, fitted.phys_latent_gmm_means, fitted.phys_latent_gmm_stds
    assert np.allclose((gw[:, None] * gm).sum(axis=0), 0.0, atol=1e-10)
    assert np.allclose((gw[:, None] * (gs ** 2 + gm ** 2)).sum(axis=0), 1.0, atol=1e-10)
    assert diag["jensen_k4_l1_start_end"][-1] < diag["jensen_k4_l1_start_end"][0]

    pref = tmp_path / "m33_roundtrip"
    fitted.save(pref)
    loaded = FragmentomicsProfile.load(pref)
    assert loaded.polyg_early_mode == "scatter"
    assert np.allclose(loaded.hp_log_weights, fitted.hp_log_weights)
    assert np.allclose(loaded.interior_kmer4_log_weights, fitted.interior_kmer4_log_weights)
    assert np.allclose(loaded.phys_latent_kmer4_basis, fitted.phys_latent_kmer4_basis)
    assert np.allclose(loaded.phys_latent_hp_basis, fitted.phys_latent_hp_basis)
    assert np.allclose(loaded.phys_latent_gmm_means, fitted.phys_latent_gmm_means)
    assert np.allclose(loaded.phys_latent_gmm_stds, fitted.phys_latent_gmm_stds)
    assert np.allclose(loaded.phys_latent_qc_resid_sd, fitted.phys_latent_qc_resid_sd)
    assert np.allclose(loaded.phys_latent_sat_resid_sd, fitted.phys_latent_sat_resid_sd)


def test_joint_flank_ik4_dp_and_reachable_comp_exactness() -> None:
    """Joint 64-state (flank+kmer4) DP is strictly tighter than separate bounds and 100% exact; impossible (gc,cpg) excluded."""
    rng = np.random.default_rng(3310)
    df = rng.normal(0.0, 0.04, size=(75, 4))
    df[:7] = 0.0
    dk4 = rng.normal(0.0, 0.015, size=256)
    dk4 -= dk4.mean()
    jmax = _viterbi_max_delta_flank_ik4_np(df, None, dk4, k_end=7)
    sep_max = _viterbi_max_delta_flank_np(df, None, k_end=7) + viterbi_max_kmer4_np(dk4, n_steps=40)
    assert jmax <= sep_max + 1e-12

    x_rand = rng.integers(0, 4, size=(25_000, 75), dtype=np.uint8)
    x_per = np.vstack([
        np.full((4, 75), np.arange(4, dtype=np.uint8)[:, None]),
        np.tile(np.array([1, 2], dtype=np.uint8), (1, 38))[:, :75],
    ])
    x_all = np.vstack([x_rand, x_per])
    lw = eval_flank_logw_np(x_all, df, None, k_end=7) + eval_kmer4_logw_np(x_all, dk4, k_end=7)
    assert float(lw.max()) <= jmax + 1e-11

    # Impossible (gc=0, cpg=5) cell spike (+5.0) must NOT penalize reachable cells in `r_comp_lut`!
    prof = _clean_m33_profile(rng)
    dc = np.zeros((48, 6), dtype=np.float64)
    dc[0, 5] = 5.0  # combinatorially impossible (0 G/C cannot have 5 CpG!)
    dc[20, 1] = 0.1
    spec = _build_exact_acceptance_spec(prof, phys_tilts={"delta_comp": dc, "delta_flank": df, "delta_kmer4": dk4})
    assert spec is not None and spec.r_comp_lut is not None
    assert abs(float(spec.r_comp_lut[20, 1]) - 1.0) < 1e-12
    assert float(spec.r_comp_lut[0, 5]) == 0.0
    m = _eval_tilt_mult_np(x_all, spec)
    assert float(m.max()) <= 1.0 + 1e-11
    assert float(m.min()) >= 0.0


def test_seq_resid_comp_interaction_fit_and_roundtrip(tmp_path: Path) -> None:
    """`fit_physical_latent_model` with `fit_comp_interaction` + `fit_seq_resid` fits, protects homopolymers, and round-trips."""
    rng = np.random.default_rng(3311)
    prof = _clean_m33_profile(rng)
    n_base = 6_000
    base_x50 = rng.integers(0, 4, size=(n_base, 50), dtype=np.uint8)
    base_w = np.full(n_base, 1.0 / n_base, dtype=np.float64)

    n_tr = 20
    feat = np.zeros((n_tr, 862), dtype=np.float64)
    comp = np.zeros((n_tr, 48, 6), dtype=np.float64)
    for i in range(n_tr):
        e4 = np.clip(1.0 / 256.0 + rng.normal(0.0, 0.0005, size=256), 1e-5, 1.0)
        feat[i, 0:256] = e4 / e4.sum()
        pb = np.clip(0.25 + rng.normal(0.0, 0.008, size=(50, 4)), 0.05, 0.9)
        pb /= pb.sum(axis=1, keepdims=True)
        feat[i, 256:456] = pb.reshape(-1)
        gc_h = np.exp(-0.5 * ((np.arange(51) - (20.5 + rng.normal(0.0, 0.8))) / 5.0) ** 2)
        feat[i, 456:507] = gc_h / gc_h.sum()
        c_i = gc_h[:48, None] * np.array([0.65, 0.25, 0.07, 0.02, 0.008, 0.002])[None, :]
        comp[i] = c_i / c_i.sum()
        k4 = np.clip(1.0 / 256.0 + rng.normal(0.0, 0.0003, size=256), 1e-5, 1.0)
        feat[i, 507:763] = k4 / k4.sum()
        ed = np.clip(1.0 / 16.0 + rng.normal(0.0, 0.004, size=(6, 16)), 1e-4, 1.0)
        ed /= ed.sum(axis=1, keepdims=True)
        feat[i, 763:859] = ed.reshape(-1)
        feat[i, 859:862] = [0.10, 0.02, 0.015]

    fitted, diag = fit_physical_latent_model(
        prof,
        train_feat862=feat,
        train_comp_gc_cpg=comp,
        base_x50=base_x50,
        base_w=base_w,
        k_factors=4,
        shrinkage=0.10,
        proportional_ridge=True,
        end4_ridge_floor=1.5e-5,
        fit_kmer4_latents=True,
        kmer4_ridge_rel=0.35,
        kmer4_ridge_floor=0.006,
        fit_hp_latents=True,
        fit_comp_interaction=True,
        fit_seq_resid=True,
        seq_resid_scale=0.90,
        fit_gmm_components=2,
        gmm_reg_covar=0.20,
        gmm_min_weight=0.18,
        n_jensen_pairs=32,
        n_jensen_iters=10,
        n_jensen_reads=3_000,
        device="cpu",
        seed=3312,
    )
    assert fitted.phys_latent_end4_resid_sd.shape == (256,)
    assert fitted.phys_latent_ed_tail_resid_sd.shape == (3, 16)
    assert fitted.phys_latent_kmer4_resid_sd.shape == (256,)
    assert np.all(fitted.phys_latent_kmer4_resid_sd[[0, 85, 170, 255]] == 0.0)
    assert float(fitted.phys_latent_gmm_weights.min()) >= 0.10
    assert diag["trace_comp"] == 1.0

    pref = tmp_path / "m33_seq_resid_rt"
    fitted.save(pref)
    loaded = FragmentomicsProfile.load(pref)
    assert np.allclose(loaded.phys_latent_end4_resid_sd, fitted.phys_latent_end4_resid_sd)
    assert np.allclose(loaded.phys_latent_ed_tail_resid_sd, fitted.phys_latent_ed_tail_resid_sd)
    assert np.allclose(loaded.phys_latent_comp_resid_basis, fitted.phys_latent_comp_resid_basis)
    assert np.allclose(loaded.phys_latent_flank_resid_basis, fitted.phys_latent_flank_resid_basis)
    assert np.allclose(loaded.phys_latent_kmer4_resid_sd, fitted.phys_latent_kmer4_resid_sd)

    pt = loaded.sample_physical_latents(np.random.default_rng(3313), enable_latents=True)
    assert pt is not None
    spec = _build_exact_acceptance_spec(loaded, phys_tilts=pt)
    assert spec is not None
    x_chk = rng.integers(0, 4, size=(2_000, 75), dtype=np.uint8)
    m = _eval_tilt_mult_np(x_chk, spec)
    assert float(m.max()) <= 1.0 + 1e-11


def test_tied_gmm2_and_end_log_score_roundtrip(tmp_path: Path) -> None:
    """Tied-covariance GMM(2) analytically satisfies E[z]==0 and Cov(z)==I_K and round-trips `phys_latent_gmm_chol`."""
    rng = np.random.default_rng(3314)
    prof = _clean_m33_profile(rng)
    n_base = 6_000
    base_x50 = rng.integers(0, 4, size=(n_base, 50), dtype=np.uint8)
    base_w = np.full(n_base, 1.0 / n_base, dtype=np.float64)

    n_tr = 20
    feat = np.zeros((n_tr, 862), dtype=np.float64)
    comp = np.zeros((n_tr, 48, 6), dtype=np.float64)
    # Bimodal cohort (16 majority + 4 minority on CG** end motifs)
    cg_mask = np.array([((i >> 6) == 1) and (((i >> 4) & 3) == 2) for i in range(256)])
    for i in range(n_tr):
        e4 = np.full(256, 1.0 / 256.0, dtype=np.float64)
        e4[cg_mask] *= (1.9 if i >= 16 else 0.85)
        e4 = np.clip(e4 + rng.normal(0.0, 0.0002, size=256), 1e-5, 1.0)
        feat[i, 0:256] = e4 / e4.sum()
        pb = np.clip(0.25 + rng.normal(0.0, 0.006, size=(50, 4)), 0.05, 0.9)
        pb /= pb.sum(axis=1, keepdims=True)
        feat[i, 256:456] = pb.reshape(-1)
        gc_h = np.exp(-0.5 * ((np.arange(51) - 20.5) / 5.0) ** 2)
        feat[i, 456:507] = gc_h / gc_h.sum()
        c_i = gc_h[:48, None] * np.array([0.65, 0.25, 0.07, 0.02, 0.008, 0.002])[None, :]
        comp[i] = c_i / c_i.sum()
        k4 = np.clip(1.0 / 256.0 + rng.normal(0.0, 0.0002, size=256), 1e-5, 1.0)
        feat[i, 507:763] = k4 / k4.sum()
        ed = np.clip(1.0 / 16.0 + rng.normal(0.0, 0.003, size=(6, 16)), 1e-4, 1.0)
        ed /= ed.sum(axis=1, keepdims=True)
        feat[i, 763:859] = ed.reshape(-1)
        feat[i, 859:862] = [0.10, 0.02, 0.015]

    fitted, _ = fit_physical_latent_model(
        prof,
        train_feat862=feat,
        train_comp_gc_cpg=comp,
        base_x50=base_x50,
        base_w=base_w,
        k_factors=4,
        shrinkage=0.05,
        proportional_ridge=True,
        fit_kmer4_latents=True,
        fit_comp_interaction=True,
        use_end_log_score=True,
        fit_seq_resid=True,
        seq_resid_scale=0.70,
        fit_gmm_components=2,
        gmm_covariance_type="tied",
        gmm_reg_covar=0.05,
        gmm_min_weight=0.04,
        n_jensen_pairs=32,
        n_jensen_iters=10,
        n_jensen_reads=3_000,
        device="cpu",
        seed=3315,
    )
    gw = fitted.phys_latent_gmm_weights
    gm = fitted.phys_latent_gmm_means
    gc = fitted.phys_latent_gmm_chol
    assert gc.shape == (4, 4)
    assert np.allclose((gw[:, None] * gm).sum(axis=0), 0.0, atol=1e-10)
    C_tot = gc @ gc.T + sum(float(gw[ci]) * np.outer(gm[ci], gm[ci]) for ci in range(2))
    assert np.allclose(C_tot, np.eye(4), atol=1e-9)

    pref = tmp_path / "m33_tied_gmm_rt"
    fitted.save(pref)
    loaded = FragmentomicsProfile.load(pref)
    assert np.allclose(loaded.phys_latent_gmm_chol, gc)
    pt = loaded.sample_physical_latents(np.random.default_rng(3316), enable_latents=True)
    assert pt is not None and pt["z"].shape == (4,)

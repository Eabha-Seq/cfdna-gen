"""Regression tests for v2.6 M3.4 frozen M4 candidate preset (Exp 8, CAL_30)."""
from __future__ import annotations

import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

import cfdna_gen
from cfdna_gen import (
    N_END7,
    V26_M34_FROZEN_BASE_CONFIG,
    V26_M34_FROZEN_CANDIDATE_ID,
    V26_M34_FROZEN_LATENT_KWARGS,
    V26_M34_FROZEN_SOURCE_COMMIT,
    ConditionHooks,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    fit_physical_latent_model,
    get_v26_m34_frozen_config,
)

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_synthetic_genome(seed: int = 3410, length: int = 100_000) -> PackedGenome:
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


def _make_m34_synthetic_profile(rng: np.random.Generator, genome_len: int) -> FragmentomicsProfile:
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75", read_length=75, paired=False)
    prof.theta = np.zeros_like(prof.theta)
    prof.e2_cap = 0.0
    prof.comp_gc_min = int(V26_M34_FROZEN_BASE_CONFIG["comp_gc_min"])
    prof.comp_gc_max = int(V26_M34_FROZEN_BASE_CONFIG["comp_gc_max"])
    prof.comp_cpg_max = int(V26_M34_FROZEN_BASE_CONFIG["comp_cpg_max"])
    prof.end7_weights = rng.uniform(0.6, 1.6, size=N_END7)
    prof.comp_gc_cpg_weights = rng.uniform(0.65, 1.5, size=(48, 7))
    prof.flank_log_weights = np.zeros((75, 4), dtype=np.float64)
    prof.flank_log_weights[7:50] = rng.normal(0.0, 0.02, size=(43, 4))
    prof.interior_kmer4_log_weights = rng.normal(0.0, 0.012, size=256)
    prof.interior_kmer4_log_weights -= prof.interior_kmer4_log_weights.mean()
    prof.hp_log_weights = np.array([0.25, -0.30], dtype=np.float64)

    prof.repeat_pool = rng.integers(0, 4, size=(20, 100), dtype=np.uint8)
    prof.repeat_pool_weights = np.full(20, 0.05, dtype=np.float64)
    prof.repeat_pool_rate = 0.02
    prof.low_mapq_pool = rng.integers(0, 4, size=(20, 100), dtype=np.uint8)
    prof.low_mapq_weights = np.full(20, 0.05, dtype=np.float64)
    prof.low_mapq_rate = 0.015
    prof.unmapped_rate = 0.005
    prof.pileup_starts = np.linspace(500, genome_len - 500, 40, dtype=np.int64)
    prof.pileup_weights = np.full(40, 1.0 / 40.0, dtype=np.float64)
    prof.pileup_rate = 0.002
    prof.polyg_rate = 0.0003
    prof.polyg_mode = str(V26_M34_FROZEN_BASE_CONFIG["polyg_mode"])
    prof.polyg_early_rate = 0.0004
    prof.polyg_early_mode = str(V26_M34_FROZEN_BASE_CONFIG["polyg_early_mode"])
    prof.polyg_early_start_probs = np.array([0.60, 0.30, 0.10], dtype=np.float64)
    prof.dup_mean = 0.003
    prof.seq_indel_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.err_scale_r1 = 0.0
    prof.err_scale_r2 = 0.0
    prof.germline_haploid_snp_rate = 0.001
    prof.germline_indel_rate = 0.0
    prof.bin_weights = {}
    return prof


def test_v26_m34_frozen_contract_and_signature() -> None:
    """Every frozen latent kwarg matches `fit_physical_latent_model` signature and Exp 8 contract."""
    assert V26_M34_FROZEN_CANDIDATE_ID == "v26_m34_frozen_exp8"
    assert V26_M34_FROZEN_SOURCE_COMMIT == "dd5c6c7"

    # Re-exports on top-level package
    for sym in (
        "V26_M34_FROZEN_CANDIDATE_ID",
        "V26_M34_FROZEN_SOURCE_COMMIT",
        "V26_M34_FROZEN_BASE_CONFIG",
        "V26_M34_FROZEN_LATENT_KWARGS",
        "get_v26_m34_frozen_config",
    ):
        assert sym in cfdna_gen.__all__
        assert hasattr(cfdna_gen, sym)

    sig_params = set(inspect.signature(fit_physical_latent_model).parameters.keys())
    unknown_keys = set(V26_M34_FROZEN_LATENT_KWARGS.keys()) - sig_params
    assert not unknown_keys, f"Unknown kwargs in V26_M34_FROZEN_LATENT_KWARGS: {unknown_keys}"

    # Frozen Exp 8 contract checks
    assert V26_M34_FROZEN_BASE_CONFIG["comp_gc_min"] == 0
    assert V26_M34_FROZEN_BASE_CONFIG["comp_gc_max"] == 47
    assert V26_M34_FROZEN_BASE_CONFIG["comp_cpg_max"] == 6
    assert V26_M34_FROZEN_BASE_CONFIG["polyg_early_mode"] == "scatter"
    assert V26_M34_FROZEN_BASE_CONFIG["polyg_early_update"] == "additive_gc48_50"
    assert V26_M34_FROZEN_BASE_CONFIG["low_mapq_pool_size"] == 8192
    assert V26_M34_FROZEN_BASE_CONFIG["closed_loop_passes"] == 2
    assert V26_M34_FROZEN_BASE_CONFIG["closed_loop_probe_reads"] == 16_000_000
    assert V26_M34_FROZEN_BASE_CONFIG["dup_sd_scale"] == 0.72
    assert V26_M34_FROZEN_BASE_CONFIG["polyg_rel_cv_blend"] == (0.5, 0.5)
    assert V26_M34_FROZEN_BASE_CONFIG["interior_kmer4_ortho_dim"] == 5
    assert V26_M34_FROZEN_BASE_CONFIG["fit_hp_log_weights"] is True

    lk = V26_M34_FROZEN_LATENT_KWARGS
    assert lk["k_factors"] is None
    assert lk["shrinkage"] is None
    assert lk["k_grid"] == (6, 7, 8)
    assert lk["alpha_grid"] == (0.05, 0.10, 0.20, 0.35, 0.50)
    assert lk["noise_var_frac"] == 0.05
    assert lk["dispersion_scale"] == 0.98
    assert lk["qc_resid_names"] == (
        "polyg_early_rate",
        "dup_mean",
        "repeat_pool_rate",
        "unmapped_rate",
        "low_mapq_rate",
        "pileup_rate",
    )
    assert lk["proportional_ridge"] is True
    assert lk["end4_ridge_floor"] == 2.5e-5
    assert lk["fit_kmer4_latents"] is True
    assert lk["kmer4_ridge_rel"] == 1.0
    assert lk["kmer4_ridge_floor"] == 0.03
    assert lk["fit_hp_latents"] is True
    assert lk["fit_comp_interaction"] is True
    assert lk["use_end_log_score"] is True
    assert lk["nonlinear_eta_iters"] == 0
    assert lk["fit_seq_resid"] is True
    assert lk["seq_resid_scale"] == 0.75
    assert lk["interior_resid_scale"] == 0.35
    assert lk["fit_sat_resid"] is True
    assert lk["fit_gmm_components"] == 2
    assert lk["gmm_covariance_type"] == "tied"
    assert lk["gmm_reg_covar"] == 0.05
    assert lk["gmm_min_weight"] == 0.04
    assert lk["n_jensen_pairs"] == 512
    assert lk["n_jensen_iters"] == 24
    assert lk["n_jensen_reads"] == 400_000


def test_get_v26_m34_frozen_config_deep_copy_immutability() -> None:
    """Mutating the returned dict from `get_v26_m34_frozen_config()` never mutates module presets."""
    cfg1 = get_v26_m34_frozen_config()
    assert cfg1["candidate_id"] == V26_M34_FROZEN_CANDIDATE_ID
    assert cfg1["source_commit"] == V26_M34_FROZEN_SOURCE_COMMIT

    cfg1["base_config"]["dup_sd_scale"] = 999.0
    cfg1["base_config"]["comp_gc_max"] = 10
    cfg1["latent_kwargs"]["gmm_covariance_type"] = "diag"
    cfg1["latent_kwargs"]["n_jensen_pairs"] = 1

    cfg2 = get_v26_m34_frozen_config()
    assert cfg2["base_config"]["dup_sd_scale"] == 0.72
    assert cfg2["base_config"]["comp_gc_max"] == 47
    assert cfg2["latent_kwargs"]["gmm_covariance_type"] == "tied"
    assert cfg2["latent_kwargs"]["n_jensen_pairs"] == 512
    assert V26_M34_FROZEN_BASE_CONFIG["dup_sd_scale"] == 0.72
    assert V26_M34_FROZEN_LATENT_KWARGS["gmm_covariance_type"] == "tied"


def test_v26_m34_frozen_fit_roundtrip_and_cpu_cuda_exact_parity(tmp_path: Path) -> None:
    """End-to-end fit with frozen Exp 8 kwargs, save/load round-trip, 0 unscored, determinism, and B=0 vs B=64 parity."""
    rng = np.random.default_rng(3411)
    genome = _make_synthetic_genome(seed=3411, length=100_000)
    prof = _make_m34_synthetic_profile(rng, genome.total_length)
    cids = np.repeat(np.arange(4, dtype=np.uint8), 5)

    n_base = 6_000
    base_x50 = rng.integers(0, 4, size=(n_base, 50), dtype=np.uint8)
    base_x50[:800, 10:22] = 0  # ensure hp8 / hp12 support
    base_w = np.full(n_base, 1.0 / n_base, dtype=np.float64)

    n_tr = 20
    feat = np.zeros((n_tr, 862), dtype=np.float64)
    comp = np.zeros((n_tr, 48, 7), dtype=np.float64)
    cg_mask = np.array([((i >> 6) == 1) and (((i >> 4) & 3) == 2) for i in range(256)])
    cpg_w = np.array([0.65, 0.25, 0.065, 0.022, 0.008, 0.003, 0.002], dtype=np.float64)
    for i in range(n_tr):
        e4 = np.full(256, 1.0 / 256.0, dtype=np.float64)
        e4[cg_mask] *= 1.8 if i >= 16 else 0.85
        e4 = np.clip(e4 + rng.normal(0.0, 0.0002, size=256), 1e-5, 1.0)
        feat[i, 0:256] = e4 / e4.sum()
        pb = np.clip(0.25 + rng.normal(0.0, 0.006, size=(50, 4)), 0.05, 0.9)
        pb /= pb.sum(axis=1, keepdims=True)
        feat[i, 256:456] = pb.reshape(-1)
        gc_h = np.exp(-0.5 * ((np.arange(51) - (20.5 + rng.normal(0.0, 0.6))) / 5.0) ** 2)
        feat[i, 456:507] = gc_h / gc_h.sum()
        c_i = gc_h[:48, None] * cpg_w[None, :]
        comp[i] = c_i / c_i.sum()
        k4 = np.clip(1.0 / 256.0 + rng.normal(0.0, 0.0002, size=256), 1e-5, 1.0)
        feat[i, 507:763] = k4 / k4.sum()
        ed = np.clip(1.0 / 16.0 + rng.normal(0.0, 0.003, size=(6, 16)), 1e-4, 1.0)
        ed /= ed.sum(axis=1, keepdims=True)
        feat[i, 763:859] = ed.reshape(-1)
        feat[i, 859] = float(np.clip(0.11 + rng.normal(0.0, 0.01), 0.01, 0.5))
        feat[i, 860] = float(np.clip(0.02 + rng.normal(0.0, 0.003), 0.001, 0.2))
        feat[i, 861] = float(np.clip(0.015 + rng.normal(0.0, 0.002), 0.001, 0.1))

    train_qc = {
        "dup_mean": np.clip(0.003 * np.exp(rng.normal(0.0, 0.20, size=n_tr)), 1e-4, 0.05),
        "polyg_early_rate": np.clip(0.0004 * np.exp(rng.normal(0.0, 0.25, size=n_tr)), 1e-5, 0.01),
        "repeat_pool_rate": np.clip(0.02 * np.exp(rng.normal(0.0, 0.15, size=n_tr)), 1e-4, 0.10),
        "unmapped_rate": np.clip(0.005 * np.exp(rng.normal(0.0, 0.15, size=n_tr)), 1e-4, 0.05),
        "low_mapq_rate": np.clip(0.015 * np.exp(rng.normal(0.0, 0.15, size=n_tr)), 1e-4, 0.08),
        "pileup_rate": np.clip(0.002 * np.exp(rng.normal(0.0, 0.15, size=n_tr)), 1e-4, 0.02),
    }
    sat_tr = np.clip(np.array([0.4, 0.3, 0.2, 0.1])[None, :] * np.exp(rng.normal(0.0, 0.15, size=(n_tr, 4))), 1e-4, 1.0)
    sat_tr /= sat_tr.sum(axis=1, keepdims=True)

    fit_kwargs = {
        **copy.deepcopy(V26_M34_FROZEN_LATENT_KWARGS),
        "k_grid": (2,),
        "n_jensen_pairs": 16,
        "n_jensen_iters": 4,
        "n_jensen_reads": 4000,
    }
    fitted, diag = fit_physical_latent_model(
        prof,
        train_feat862=feat,
        train_comp_gc_cpg=comp,
        base_x50=base_x50,
        base_w=base_w,
        train_qc=train_qc,
        train_sat_shares=sat_tr,
        repeat_pool_class_ids=cids,
        device="cpu",
        seed=3412,
        **fit_kwargs,
    )
    assert fitted.phys_latent_k == 2
    assert fitted.phys_latent_gmm_weights.shape == (2,)
    assert fitted.phys_latent_gmm_chol.shape == (2, 2)
    assert fitted.phys_latent_kmer4_resid_sd.shape == (256,)
    assert fitted.phys_latent_end4_resid_sd.shape == (256,)
    assert diag["k_factors"] == 2

    pref = tmp_path / "m34_frozen_rt"
    fitted.save(pref)
    loaded = FragmentomicsProfile.load(pref)
    assert loaded.comp_cpg_max == 6
    assert loaded.polyg_early_mode == "scatter"
    assert np.allclose(loaded.phys_latent_gmm_chol, fitted.phys_latent_gmm_chol)
    assert np.allclose(loaded.phys_latent_end4_resid_sd, fitted.phys_latent_end4_resid_sd)
    assert np.allclose(loaded.phys_latent_kmer4_resid_sd, fitted.phys_latent_kmer4_resid_sd)

    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    n_reads = 40_000
    for backend in _BACKENDS:
        p0, p64 = copy.deepcopy(loaded), copy.deepcopy(loaded)
        p0.proposal_block_size = 0
        p64.proposal_block_size = 64

        eng0 = FastCfDNAEngine(genome=genome, profile=p0, backend=backend, device="cuda:0")
        out0_a = eng0.generate_fast_features(
            n_reads, hooks=hooks, seed=3413, enable_latents=True, max_reads=n_reads
        )
        out0_b = eng0.generate_fast_features(
            n_reads, hooks=hooks, seed=3413, enable_latents=True, max_reads=n_reads
        )
        assert out0_a["n_unscored_reads"] == 0
        assert out0_b["n_unscored_reads"] == 0
        assert np.array_equal(out0_a["feat862"], out0_b["feat862"])

        eng64 = FastCfDNAEngine(genome=genome, profile=p64, backend=backend, device="cuda:0")
        out64 = eng64.generate_fast_features(
            n_reads, hooks=hooks, seed=3413, enable_latents=True, max_reads=n_reads
        )
        assert out64["n_unscored_reads"] == 0

        v0, v64 = out0_a["feat862"], out64["feat862"]
        se_hp = np.sqrt((v0[859:861] * (1.0 - v0[859:861]) + v64[859:861] * (1.0 - v64[859:861])) / n_reads)
        z_hp = (v0[859:861] - v64[859:861]) / np.maximum(se_hp, 1e-9)
        se_e4 = np.sqrt((v0[:256] * (1.0 - v0[:256]) + v64[:256] * (1.0 - v64[:256])) / n_reads)
        rms_e4 = float(np.sqrt(np.mean(((v0[:256] - v64[:256]) / np.maximum(se_e4, 1e-9)) ** 2)))
        assert abs(z_hp[0]) < 3.5 and abs(z_hp[1]) < 3.5 and rms_e4 < 1.35

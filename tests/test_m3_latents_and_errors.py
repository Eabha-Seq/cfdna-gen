"""Unit tests for M3: pre-acceptance germline SNPs, trinucleotide x cycle context error model,
mean-preserving centred physical latents (expectation check), and low-rank latent distribution."""

from __future__ import annotations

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
    compute_comp_bin_index,
    encode_end7,
    fit_context_error_model,
    fit_physical_latent_model,
    select_physical_latent_hyperparams_cv,
)
from cfdna_gen.engine import _build_exact_acceptance_spec, _eval_exact_weight_np, _eval_tilt_mult_np
from cfdna_gen.fast_features import read_fastq_prefix_codes

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_toy_genome(seed: int = 3001, total_bp: int = 160_000) -> PackedGenome:
    rng = np.random.default_rng(seed)
    n1 = total_bp // 2
    n2 = total_bp - n1
    codes = np.empty(total_bp, dtype=np.uint8)
    codes[:n1] = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=n1, p=[0.28, 0.22, 0.22, 0.28])
    codes[n1:] = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=n2, p=[0.23, 0.27, 0.27, 0.23])
    return PackedGenome(
        codes=codes,
        names=["1", "2"],
        lengths=np.array([n1, n2], dtype=np.int64),
        offsets=np.array([0, n1], dtype=np.int64),
    )


def _clean_se_profile(read_length: int = 75) -> FragmentomicsProfile:
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75", read_length=read_length, paired=False)
    prof.theta = np.zeros_like(prof.theta)
    prof.fetal_end4_shift = np.zeros_like(prof.fetal_end4_shift)
    prof.ctdna_end4_shift = np.zeros_like(prof.ctdna_end4_shift)
    prof.e2_cap = 0.0
    prof.dup_mean = 0.0
    prof.err_scale_r1 = 0.0
    prof.err_scale_r2 = 0.0
    prof.germline_haploid_snp_rate = 0.0
    prof.germline_indel_rate = 0.0
    prof.seq_indel_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_rate = 0.0
    prof.pileup_rate = 0.0
    prof.unmapped_rate = 0.0
    prof.polyg_rate = 0.0
    prof.bin_weights = {}
    prof.proposal_block_size = 0
    return prof


@pytest.mark.parametrize("backend", _BACKENDS)
def test_pre_acceptance_snps_scored_and_block_max_equiv(backend: str) -> None:
    """Germline SNPs must be scored BEFORE acceptance (both B=0 and B=64 2-stratum exact block-max)."""
    genome = _make_toy_genome(seed=3010, total_bp=120_000)
    gc_min, gc_max, cpg_max = 10, 38, 4
    n_gc = gc_max - gc_min + 1
    n_cpg = cpg_max + 1

    # Strong CpG depletion (0.12^cpg) + base-0 'A' end enrichment so pre- vs post-acceptance SNPs differ starkly
    k7 = np.arange(N_END7, dtype=np.int32)
    b0 = (k7 >> 12) & 3
    w_end7 = np.where(b0 == 0, 2.2, 0.7).astype(np.float64)
    w_end7 /= w_end7.mean()
    w_comp = np.zeros((n_gc, n_cpg), dtype=np.float64)
    for c in range(n_cpg):
        w_comp[:, c] = 0.12 ** c
    w_comp /= w_comp.mean()
    flank = np.zeros((61, 4), dtype=np.float64)
    flank[7:15, 3] = 0.08
    flank[7:15] -= flank[7:15].mean(axis=1, keepdims=True)

    cpg_rates = {}
    a0_rates = {}
    for bsz in (0, 64):
        prof = _clean_se_profile(read_length=75)
        prof.end7_weights = w_end7
        prof.comp_gc_cpg_weights = w_comp
        prof.comp_gc_min = gc_min
        prof.comp_gc_max = gc_max
        prof.comp_cpg_max = cpg_max
        prof.flank_log_weights = flank
        prof.proposal_block_size = bsz
        prof.germline_haploid_snp_rate = 0.035  # ~83% of 50bp reads carry >=1 germline SNP!

        eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
        out = eng.generate_fast_features(
            30_000,
            hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
            seed=3015 + bsz,
            enable_latents=False,
            max_reads=30_000,
        )
        assert out["n_unscored_reads"] == 0
        f = out["feat862"]
        # CG dinuc fraction implied by kmer4
        k4 = f[507:763]
        cg = 0.0
        for i in range(256):
            bs = ((i >> 6) & 3, (i >> 4) & 3, (i >> 2) & 3, i & 3)
            cg += k4[i] * sum(1 for a, b in zip(bs[:-1], bs[1:]) if a == 1 and b == 2) / 3.0
        cpg_rates[bsz] = cg
        a0_rates[bsz] = float(f[256 + 0])  # pos0_A

    # B=0 (direct pre-acc SNPs) and B=64 (exact 2-stratum block-max) must match tightly!
    assert abs(cpg_rates[64] - cpg_rates[0]) < 0.0025
    assert abs(a0_rates[64] - a0_rates[0]) < 0.015
    # With 0.12^cpg scored PRE-acceptance, observed CG dinuc must remain strongly depleted (< 0.015,
    # whereas post-acceptance 3.5% SNPs would inflate CG by > +0.015 above the clean ~0.007 floor!)
    assert cpg_rates[64] < 0.015
    # Base-0 'A' must stay strongly enriched (~0.52) even with 3.5% SNP rate at pos 0
    assert a0_rates[64] > 0.45


@pytest.mark.parametrize("backend", _BACKENDS)
def test_context_error_model_fit_and_generation(tmp_path: Path, backend: str) -> None:
    """Trinucleotide x cycle context error model must match configured rates, cycles, and Ti/Tv on CPU & CUDA."""
    rl = 75
    rng = np.random.default_rng(3020)
    # Build synthetic HQ mismatch spectrum:
    # - GGC (ctx = 2*16 + 2*4 + 1 = 41) has 6x baseline error rate
    # - AAA (ctx = 0) has 0.25x baseline error rate
    # - 92% transversions (very low Ti/Tv ~0.09)
    # - cycle 0 has 4x higher error rate than cycles 1..74
    base_tot = 1_000_000.0
    ti = [2, 3, 0, 1]
    tv1 = [1, 0, 3, 2]
    tv2 = [3, 2, 1, 0]

    tri_all = np.zeros((64, 4), dtype=np.float64)
    tri_loq = np.zeros((64, 4), dtype=np.float64)
    for t in range(64):
        cur = (t >> 2) & 3
        mult = 6.0 if t == 41 else (0.25 if t == 0 else 1.0)
        r = 0.004 * mult
        mm = base_tot * r
        tri_all[t, cur] = base_tot - mm
        tri_all[t, ti[cur]] = mm * 0.08
        tri_all[t, tv1[cur]] = mm * 0.46
        tri_all[t, tv2[cur]] = mm * 0.46
        # Put 100% of mismatches in Q<30 for clean test calibration
        tri_loq[t] = tri_all[t].copy()
        tri_loq[t, cur] = base_tot * 0.05

    pos_all = np.zeros((rl, 4, 4), dtype=np.float64)
    pos_loq = np.zeros((rl, 4, 4), dtype=np.float64)
    for p in range(rl):
        rm = 0.016 if p == 0 else 0.004
        for b in range(4):
            pos_all[p, b, b] = 250_000.0 * (1.0 - rm)
            pos_all[p, b, ti[b]] = 250_000.0 * rm * 0.08
            pos_all[p, b, tv1[b]] = 250_000.0 * rm * 0.46
            pos_all[p, b, tv2[b]] = 250_000.0 * rm * 0.46
            pos_loq[p, b] = pos_all[p, b].copy()
            pos_loq[p, b, b] = 12_500.0

    prof = _clean_se_profile(read_length=rl)
    ecr, epr, ecdf, escale, diag = fit_context_error_model(
        tri_loq, pos_loq, pos_all, prof.q_mean_r1[:rl],
        tri_obs_all=tri_all,
        q_noise_std=prof.q_noise_std,
        q_ar1_rho=prof.q_ar1_rho,
        q_glitch_prob=prof.q_glitch_prob,
    )
    assert ecr[41] / ecr[0] > 15.0  # GGC vs AAA (~24x)
    assert epr[0] > epr[20] * 1.5
    assert diag["seqerr_ti_tv"] < 0.15

    # Round-trip save/load check for context error tables
    prof.err_ctx_rate = ecr
    prof.err_pos_rate = epr
    prof.err_ctx_sub_cdf = ecdf
    prof.err_scale_r1 = escale
    pref = tmp_path / "ctx_err_prof"
    prof.save(pref)
    prof_rt = FragmentomicsProfile.load(pref)
    np.testing.assert_allclose(prof_rt.err_ctx_rate, ecr, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.err_pos_rate, epr, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.err_ctx_sub_cdf, ecdf, rtol=1e-6)

    # Generate 25,000 reads with truth sidecar and verify empirical mismatch spectrum!
    genome = _make_toy_genome(seed=3021, total_bp=120_000)
    eng = FastCfDNAEngine(genome=genome, profile=prof_rt, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
    odir = tmp_path / f"err_{backend}"
    res = eng.generate_fastq(
        25_000, odir, sample_id="err",
        hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
        seed=3025, write_truth=True, enable_latents=False, compress=False, workers=1,
    )
    x_obs, _ = read_fastq_prefix_codes(res.r1_path, k=rl, max_reads=25_000)
    # Reconstruct exact reference sequences from truth sidecar
    comp_lut = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    lines = res.truth_path.read_text(encoding="utf-8").splitlines()[1:]
    assert len(lines) == len(x_obs)
    x_ref = np.empty_like(x_obs)
    offs = np.arange(rl, dtype=np.int64)
    for i, ln in enumerate(lines):
        _, ch, pos0_s, fl_s, st_s, _ = ln.split("\t")
        gp = genome.global_pos(ch, int(pos0_s))
        fl_i = int(fl_s)
        if st_s == "+":
            idx = np.clip(gp + offs, 0, genome.total_length - 1)
            x_ref[i] = genome.codes[idx]
        else:
            p5 = gp + fl_i - 1
            idx = np.clip(p5 - offs, 0, genome.total_length - 1)
            x_ref[i] = comp_lut[genome.codes[idx]]

    mm = (x_obs != x_ref) & (x_ref < 4) & (x_obs < 4)
    # Cycle 0 error rate must exceed interior cycle 20 error rate
    r_c0 = float(mm[:, 0].mean())
    r_c20 = float(mm[:, 20].mean())
    assert r_c0 > r_c20 * 2.0, f"Expected cycle 0 error {r_c0:.5f} >> cycle 20 {r_c20:.5f}"

    # Trinucleotide context error rates (interior positions 1..rl-2)
    prv = x_ref[:, :-2].astype(np.int32)
    cur = x_ref[:, 1:-1].astype(np.int32)
    nxt = x_ref[:, 2:].astype(np.int32)
    ctx = (prv << 4) | (cur << 2) | nxt
    mm_int = mm[:, 1:-1]
    r_ggc = float(mm_int[ctx == 41].mean())
    r_aaa = float(mm_int[ctx == 0].mean())
    assert r_ggc > r_aaa * 8.0, f"Expected GGC error {r_ggc:.5f} >> AAA error {r_aaa:.5f}"

    # Ti/Tv ratio must be strongly transversion-dominated (< 0.25)
    ti_lut = np.array([2, 3, 0, 1, 4], dtype=np.uint8)
    n_ti = int((mm & (x_obs == ti_lut[x_ref])).sum())
    n_tv = int(mm.sum()) - n_ti
    assert (n_ti / max(n_tv, 1)) < 0.25


def _build_toy_physical_latent_profile(genome: PackedGenome, seed: int = 3030):
    """Build a compact toy base profile + synthetic 24-sample cohort with coupled GC/end/QC variance."""
    rng = np.random.default_rng(seed)
    gc_min, gc_max, cpg_max = 10, 38, 4
    n_gc, n_cpg = gc_max - gc_min + 1, cpg_max + 1

    prof = _clean_se_profile(read_length=75)
    prof.end7_weights = np.exp(rng.normal(0.0, 0.12, size=N_END7))
    prof.end7_weights /= prof.end7_weights.mean()
    prof.comp_gc_cpg_weights = np.exp(rng.normal(0.0, 0.08, size=(n_gc, n_cpg)))
    prof.comp_gc_cpg_weights /= prof.comp_gc_cpg_weights.mean()
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max
    fl = np.zeros((61, 4), dtype=np.float64)
    fl[7:50, 0] = 0.02
    fl[7:50, 3] = 0.02
    fl[7:50] -= fl[7:50].mean(axis=1, keepdims=True)
    prof.flank_log_weights = fl
    prof.proposal_block_size = 64
    prof.repeat_pool_rate = 0.025
    prof.unmapped_rate = 0.010
    prof.err_scale_r1 = 1.5
    prof.err_scale_r2 = 1.5
    prof.dup_mean = 0.012
    # Build tiny 200-row synthetic repeat pool across 4 classes
    prof.repeat_pool = rng.integers(0, 4, size=(200, 120), dtype=np.uint8)
    prof.repeat_pool_weights = np.full(200, 1.0 / 200.0, dtype=np.float64)
    rep_cids = np.repeat(np.arange(4, dtype=np.uint8), 50)

    # Sample 40k base-accepted reads directly from genome
    n_base = 40_000
    p5 = rng.integers(600, genome.total_length - 600, size=n_base)
    offs = np.arange(50, dtype=np.int64)[None, :]
    x50 = genome.codes[p5[:, None] + offs].copy()
    w0 = np.ones(n_base, dtype=np.float64) / n_base

    # Construct 24 synthetic cohort samples with 3 coupled physical latent factors (GC slope, CC-end, QC/sat)
    n_tr = 24
    Z_true = rng.normal(0.0, 1.0, size=(n_tr, 3))
    gc_v = ((x50 == 1) | (x50 == 2)).sum(axis=1)
    gc_b = np.clip(gc_v, gc_min, gc_max) - gc_min
    cpg_b = np.minimum(((x50[:, :-1] == 1) & (x50[:, 1:] == 2)).sum(axis=1), cpg_max)
    e4 = (x50[:, 0].astype(np.int32) << 6) | (x50[:, 1].astype(np.int32) << 4) | (x50[:, 2].astype(np.int32) << 2) | x50[:, 3].astype(np.int32)
    is_cc = ((x50[:, 0] == 1) & (x50[:, 1] == 1)).astype(np.float64)
    is_a0 = (x50[:, 0] == 0).astype(np.float64)
    k4_all = (x50[:, :-3].astype(np.int32) << 6) | (x50[:, 1:-2].astype(np.int32) << 4) | (x50[:, 2:-1].astype(np.int32) << 2) | x50[:, 3:].astype(np.int32)

    e4_load1 = rng.normal(0.0, 0.16, size=256)
    e4_load2 = rng.normal(0.0, 0.12, size=256)
    e4_load1 -= e4_load1.mean()
    e4_load2 -= e4_load2.mean()
    feat_tr = np.zeros((n_tr, 862), dtype=np.float64)
    comp_tr = np.zeros((n_tr, n_gc, n_cpg), dtype=np.float64)
    for s in range(n_tr):
        lw = (
            0.045 * Z_true[s, 0] * (gc_v - 25.0)
            + Z_true[s, 1] * (0.14 * is_cc + e4_load1[e4])
            + Z_true[s, 2] * (0.10 * is_a0 + e4_load2[e4])
        )
        ws = np.exp(lw - lw.max())
        ws /= ws.sum()
        feat_tr[s, 0:256] = np.bincount(e4, weights=ws, minlength=256)
        for p in range(50):
            feat_tr[s, 256 + p * 4 : 256 + (p + 1) * 4] = np.bincount(x50[:, p], weights=ws, minlength=4)
        feat_tr[s, 456:507] = np.bincount(gc_v, weights=ws, minlength=51)
        feat_tr[s, 507:763] = np.bincount(k4_all.reshape(-1), weights=np.repeat(ws / 47.0, 47), minlength=256)
        for p in range(6):
            d = (x50[:, p].astype(np.int32) << 2) | x50[:, p + 1].astype(np.int32)
            feat_tr[s, 763 + p * 16 : 763 + (p + 1) * 16] = np.bincount(d, weights=ws, minlength=16)
        np.add.at(comp_tr[s], (gc_b, cpg_b), ws)

    train_qc = {
        "repeat_pool_rate": prof.repeat_pool_rate * np.exp(0.22 * Z_true[:, 0] + rng.normal(0, 0.05, n_tr)),
        "unmapped_rate": prof.unmapped_rate * np.exp(0.30 * Z_true[:, 1] + rng.normal(0, 0.05, n_tr)),
        "err_scale_r1": prof.err_scale_r1 * np.exp(0.18 * Z_true[:, 2] + rng.normal(0, 0.04, n_tr)),
        "dup_mean": prof.dup_mean * np.exp(0.15 * Z_true[:, 0] + rng.normal(0, 0.04, n_tr)),
    }
    sat_4 = np.exp(np.column_stack([0.2 * Z_true[:, 0], -0.2 * Z_true[:, 0], 0.15 * Z_true[:, 1], -0.15 * Z_true[:, 1]]))
    sat_4 /= sat_4.sum(axis=1, keepdims=True)
    return prof, feat_tr, comp_tr, x50, w0, train_qc, sat_4, rep_cids


@pytest.mark.parametrize("backend", _BACKENDS)
def test_physical_latents_mean_preservation_expectation(backend: str) -> None:
    """Centered physical latents must preserve E_z[block_mean(z)] == base_mean while adding realistic spread."""
    genome = _make_toy_genome(seed=3031, total_bp=120_000)
    prof_base, feat_tr, comp_tr, x50, w0, train_qc, sat_4, rep_cids = _build_toy_physical_latent_profile(genome, seed=3031)
    dev = "cuda:0" if backend == "cuda" else "cpu"

    prof_lat, diag = fit_physical_latent_model(
        prof_base,
        train_feat862=feat_tr,
        train_comp_gc_cpg=comp_tr,
        base_x50=x50,
        base_w=w0,
        train_qc=train_qc,
        train_sat_shares=sat_4,
        repeat_pool_class_ids=rep_cids,
        k_factors=3,
        shrinkage=0.05,
        n_jensen_pairs=128,
        n_jensen_iters=6,
        n_jensen_reads=20_000,
        device=dev,
        seed=3032,
    )
    assert 1 <= prof_lat.phys_latent_k <= 8
    assert diag["jensen_end4_l1_start_end"][-1] < 2e-4
    assert diag["jensen_comp_l1_start_end"][-1] < 2e-4
    # Verify exact MC expectation preservation of QC scalars (including repeat_pool_rate!)
    rng_mc = np.random.default_rng(3033)
    draws = [prof_lat.sample_physical_latents(rng_mc, enable_latents=True)["qc_latents"] for _ in range(3000)]
    for qname, base_v in [
        ("repeat_pool_rate", prof_base.repeat_pool_rate),
        ("unmapped_rate", prof_base.unmapped_rate),
        ("err_scale_r1", prof_base.err_scale_r1),
        ("dup_mean", prof_base.dup_mean),
    ]:
        mc_mean = float(np.mean([d[qname] for d in draws]))
        assert abs(mc_mean - base_v) / base_v < 0.025, f"{qname}: MC mean {mc_mean:.6f} drifted from base {base_v:.6f}"
    # Legacy qc_latent_mean must also be centered on prof_base.repeat_pool_rate
    assert "repeat_pool_rate" in prof_lat.qc_latent_names
    idx_rep = prof_lat.qc_latent_names.index("repeat_pool_rate")
    assert abs(np.exp(prof_lat.qc_latent_mean[idx_rep]) - prof_base.repeat_pool_rate) / prof_base.repeat_pool_rate < 0.05

    # Generate 28 samples x 15,000 reads with latents OFF vs ON and check expectation & spread!
    eng = FastCfDNAEngine(genome=genome, profile=prof_lat, backend=backend, device=dev)
    f_off = []
    f_on = []
    for i in range(28):
        o0 = eng.generate_fast_features(
            15_000, hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
            seed=30400 + i, enable_latents=False, max_reads=15_000,
        )
        o1 = eng.generate_fast_features(
            15_000, hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
            seed=30500 + i, enable_latents=True, max_reads=15_000,
        )
        assert o0["n_unscored_reads"] == 0 and o1["n_unscored_reads"] == 0
        f_off.append(o0["feat862"])
        f_on.append(o1["feat862"])
    M_off = np.asarray(f_off)
    M_on = np.asarray(f_on)
    sd_tr = np.maximum(feat_tr.std(axis=0, ddof=1), 1e-12)

    # Latents ON must preserve block means closely (within Monte Carlo SE ~1/sqrt(28) ~0.19 SD)
    for bname, sl in [("end4", slice(0, 256)), ("posbase", slice(256, 456)), ("gc_hist", slice(456, 507)), ("end_dinuc", slice(763, 859))]:
        act = sd_tr[sl] > 1e-10
        shift_med = float(np.median(np.abs(M_on[:, sl].mean(0) - M_off[:, sl].mean(0))[act] / sd_tr[sl][act]))
        assert shift_med < 0.25, f"{backend} {bname}: latON mean shifted by {shift_med:.3f} SD vs latOFF"

    # Latents ON must substantially increase between-sample SD on GC & posbase!
    sd_gc_off = float(np.median(M_off[:, 456 + 15 : 456 + 35].std(axis=0, ddof=1)))
    sd_gc_on = float(np.median(M_on[:, 456 + 15 : 456 + 35].std(axis=0, ddof=1)))
    assert sd_gc_on > sd_gc_off * 1.4, f"{backend}: expected latON GC SD ({sd_gc_on:.5f}) >> latOFF ({sd_gc_off:.5f})"


def test_physical_latent_distribution_cv_covariance_and_roundtrip(tmp_path: Path) -> None:
    """Verify in-fold CV selector (K <= 8), isotropic Cov(z)==I_K, B=0 vs B=64 tilt parity, and save/load round-trip."""
    genome = _make_toy_genome(seed=3041, total_bp=120_000)
    prof_base, feat_tr, comp_tr, x50, w0, train_qc, sat_4, rep_cids = _build_toy_physical_latent_profile(genome, seed=3041)

    # 1. In-fold CV selection strictly returns 1 <= K <= 8 and valid shrinkage alpha
    rng_cv = np.random.default_rng(3042)
    Z_synth = rng_cv.normal(0.0, 1.0, size=(30, 4)) @ rng_cv.normal(0.0, 1.0, size=(4, 25)) + rng_cv.normal(0.0, 0.05, size=(30, 25))
    k_sel, a_sel, cv_d = select_physical_latent_hyperparams_cv(Z_synth, k_grid=(2, 3, 4, 5, 6), n_splits=5, seed=3042)
    assert 1 <= k_sel <= 8
    assert 0.0 <= a_sel < 1.0
    assert k_sel in (3, 4, 5)  # true rank is 4

    # 2. Fit physical latent model with auto CV selection & test save/load round-trip
    prof_lat, diag = fit_physical_latent_model(
        prof_base,
        train_feat862=feat_tr,
        train_comp_gc_cpg=comp_tr,
        base_x50=x50,
        base_w=w0,
        train_qc=train_qc,
        train_sat_shares=sat_4,
        repeat_pool_class_ids=rep_cids,
        k_factors=None,
        shrinkage=None,
        n_jensen_pairs=64,
        n_jensen_iters=4,
        n_jensen_reads=15_000,
        device="cpu",
        seed=3043,
    )
    assert 1 <= prof_lat.phys_latent_k <= 8
    assert diag["jensen_end4_l1_start_end"][-1] < 1e-3
    assert diag["jensen_comp_l1_start_end"][-1] < 1e-3
    assert diag["in_fold_cv"] is not None

    pref = tmp_path / "phys_lat_prof"
    prof_lat.save(pref)
    prof_rt = FragmentomicsProfile.load(pref)
    assert prof_rt.phys_latent_k == prof_lat.phys_latent_k
    np.testing.assert_allclose(prof_rt.phys_latent_end4_basis, prof_lat.phys_latent_end4_basis, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.phys_latent_comp_basis, prof_lat.phys_latent_comp_basis, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.phys_latent_flank_basis, prof_lat.phys_latent_flank_basis, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.phys_latent_dinuc_basis, prof_lat.phys_latent_dinuc_basis, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.phys_latent_qc_basis, prof_lat.phys_latent_qc_basis, rtol=1e-6)
    np.testing.assert_allclose(prof_rt.phys_latent_qc_center, prof_lat.phys_latent_qc_center, rtol=1e-6)
    np.testing.assert_array_equal(prof_rt.repeat_pool_class_ids, prof_lat.repeat_pool_class_ids)

    # 3. Verify sampled z has exact mean ~0 and Cov(z) ~ I_K
    rng_z = np.random.default_rng(3044)
    K = prof_rt.phys_latent_k
    Z_draws = np.array([prof_rt.sample_physical_latents(rng_z, enable_latents=True)["z"] for _ in range(8000)])
    np.testing.assert_allclose(Z_draws.mean(axis=0), np.zeros(K), atol=0.04)
    np.testing.assert_allclose(np.cov(Z_draws, rowvar=False), np.eye(K), atol=0.06)

    # 4. Verify exact algebraic identity: W_base(x) * tilt_mult(x) == const * W_tilted(x) for fixed z!
    tilts = prof_rt.sample_physical_latents(np.random.default_rng(3045), enable_latents=True)
    spec = _build_exact_acceptance_spec(prof_rt, contributor=None, phys_tilts=tilts)
    assert spec is not None and spec.has_phys_tilt
    x_rand = np.random.default_rng(3046).integers(0, 4, size=(2000, 61), dtype=np.uint8)
    w_tilted = _eval_exact_weight_np(x_rand, spec, use_base_end=False)
    w_base = _eval_exact_weight_np(x_rand, spec, use_base_end=True)
    t_mult = _eval_tilt_mult_np(x_rand, spec)
    assert float(t_mult.max()) <= 1.0 + 1e-12
    assert float(t_mult.min()) > 0.0
    ratios = (w_base * t_mult) / np.maximum(w_tilted, 1e-30)
    np.testing.assert_allclose(ratios / ratios[0], np.ones_like(ratios), rtol=1e-5)

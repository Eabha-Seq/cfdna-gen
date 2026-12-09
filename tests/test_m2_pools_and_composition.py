"""Unit tests for M2: 7-mer end table, pools under exact acceptance, and combined GC x CpG composition."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from cfdna_gen import (
    N_END6,
    N_END7,
    ConditionHooks,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    build_pool_end7_comp_joint,
    build_proposal_end7_counts,
    compute_comp_bin_index,
    compute_exact_combined_max,
    encode_end7,
    extract_sequences_end7_comp_joint,
    extract_sequences_end7_counts,
    fit_end7_table,
    fit_joint_end7_comp_table,
)
from cfdna_gen.engine import COMPLEMENT_LUT, _ExactDosageSampler
from cfdna_gen.fast_features import read_fastq_prefix_codes

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_toy_genome(seed: int = 2602) -> PackedGenome:
    """Toy genome with GC gradient across contigs so proposal != uniform and GCxCpG spans bins."""
    rng = np.random.default_rng(seed)
    names = ["1", "2", "3"]
    lengths = np.array([350_000, 300_000, 250_000], dtype=np.int64)
    offsets = np.array([0, 350_000, 650_000], dtype=np.int64)
    codes = np.empty(int(lengths.sum()), dtype=np.uint8)
    probs_by_c = [
        [0.33, 0.17, 0.17, 0.33],  # AT-rich chr1 (~34% GC)
        [0.27, 0.23, 0.23, 0.27],  # mid chr2 (~46% GC)
        [0.21, 0.29, 0.29, 0.21],  # GC-rich chr3 (~58% GC)
    ]
    for off, clen, probs in zip(offsets, lengths, probs_by_c):
        codes[off : off + clen] = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=clen, p=probs)
    return PackedGenome(codes=codes, names=names, lengths=lengths, offsets=offsets)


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
    return prof


def _grouped_chi2(obs: np.ndarray, p_exp: np.ndarray) -> tuple[float, float, int]:
    exp = p_exp * float(obs.sum())
    keep = exp >= 5.0
    o_vec = obs[keep].astype(np.float64)
    e_vec = exp[keep].astype(np.float64)
    if not keep.all():
        o_vec = np.append(o_vec, float(obs[~keep].sum()))
        e_vec = np.append(e_vec, float(exp[~keep].sum()))
    stat, pval = chisquare(o_vec, f_exp=e_vec)
    return float(stat), float(pval), len(o_vec) - 1


def _exact_toy_proposal_end7_comp(
    eng: FastCfDNAEngine, hooks: ConditionHooks, gc_min: int = 10, gc_max: int = 36, cpg_max: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical (16384, n_comp) joint proposal distribution on an N-free toy genome."""
    n_gc = gc_max - gc_min + 1
    n_cpg = cpg_max + 1
    n_comp = n_gc * n_cpg
    contribs = eng._prepare_maternal_carriers(hooks)
    tot_frac = sum(float(c.fraction) for c in contribs)
    bin_scales = eng.profile.sample_bin_scales(np.random.default_rng(0), enable_latents=False)
    codes = eng.genome.codes
    offs50 = np.arange(50, dtype=np.int64)[None, :]
    joint = np.zeros((N_END7, n_comp), dtype=np.float64)

    for c in contribs:
        dosage = _ExactDosageSampler(
            eng.genome, c, eng.profile, female_chry_floor=eng.profile.female_chry_floor, bin_scale_by_contig=bin_scales
        )
        w = dosage.cdf.copy()
        w[1:] -= dosage.cdf[:-1]
        for iv_idx in range(len(dosage.starts)):
            s = int(dosage.starts[iv_idx])
            e = int(dosage.ends[iv_idx])
            n_pos = e - s
            if n_pos <= 0 or w[iv_idx] <= 0.0:
                continue
            pos = np.arange(s, e, dtype=np.int64)
            wt = (float(c.fraction) / tot_frac) * float(w[iv_idx]) / (2.0 * n_pos)
            # Chunk over positions to keep memory tiny
            for p0 in range(0, n_pos, 100_000):
                ps = pos[p0 : p0 + 100_000]
                for sign in (+1, -1):
                    idx = ps[:, None] + sign * offs50
                    x = codes[idx] if sign == 1 else COMPLEMENT_LUT[codes[idx]]
                    k7 = encode_end7(x[:, :7]).astype(np.int64)
                    _, _, cb = compute_comp_bin_index(x, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
                    joint += (
                        np.bincount(k7 * n_comp + cb.astype(np.int64), minlength=N_END7 * n_comp)
                        .reshape(N_END7, n_comp)
                        .astype(np.float64)
                        * wt
                    )
    joint /= joint.sum()
    return joint, joint.sum(axis=1)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m2_zero_unscored_reads_with_all_pools_on(tmp_path, backend):
    """With ALL pools/artifacts ON (repeat, low_mapq, pileup, unmapped, poly-G), ZERO unscored or forbidden reads."""
    genome = _make_toy_genome(seed=2610)
    rng = np.random.default_rng(707)
    prof = _clean_se_profile(read_length=75)

    # Strict forbidden-motif & forbidden-composition masks:
    # 1) Forbid ALL 7-mers starting with A (0) or G (2) -> only C (1) or T (3) allowed at pos 0
    w7 = np.zeros(N_END7, dtype=np.float64)
    for k7 in range(N_END7):
        if ((k7 >> 12) & 3) in (1, 3):
            w7[k7] = 1.0 + 0.5 * ((k7 & 3) == 1)
    # 2) Forbid gc <= 16 (rows 0..10 for gc_min=6) in comp_gc_cpg_weights
    gc_min, gc_max, cpg_max = 6, 36, 2
    wc = np.ones((gc_max - gc_min + 1, cpg_max + 1), dtype=np.float64)
    wc[: 17 - gc_min, :] = 0.0  # forbid gc_50 <= 16!

    prof.end7_weights = w7
    prof.comp_gc_cpg_weights = wc
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max

    # Enable ALL pools & artifacts simultaneously at heavy rates!
    prof.repeat_pool = rng.integers(0, 4, size=(256, 200), dtype=np.uint8)
    prof.repeat_pool_weights = np.ones(256, dtype=np.float64) / 256.0
    prof.repeat_pool_rate = 0.20
    prof.satellite_divergence_rate = 0.04

    prof.low_mapq_pool = rng.integers(0, 4, size=(256, 200), dtype=np.uint8)
    prof.low_mapq_weights = np.ones(256, dtype=np.float64) / 256.0
    prof.low_mapq_rate = 0.20

    prof.unmapped_rate = 0.15
    prof.polyg_rate = 0.08
    prof.polyg_mode = "tail"

    # Pileup starts across valid coordinates on chr1..3 (mixture of allowed & forbidden starts!)
    prof.pileup_starts = rng.integers(1_000, genome.total_length - 1_000, size=200, dtype=np.int64)
    prof.pileup_weights = np.ones(200, dtype=np.float64) / 200.0
    prof.pileup_rate = 0.15

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)
    res = eng.generate_fastq(
        n_fragments=25_000,
        output_dir=tmp_path / f"m2_pools_{backend}",
        sample_id="all_pools",
        seed=91,
        write_truth=False,
        enable_latents=False,
        workers=1,
        compress=False,
    )
    assert res.stats["n_unscored_reads"] == 0

    codes, n_seen = read_fastq_prefix_codes(res.r1_path, k=50)
    assert n_seen == 25_000
    assert len(codes) == 25_000
    assert (codes < 4).all()

    k7_obs = encode_end7(codes[:, :7])
    gb_obs, cb_obs, _ = compute_comp_bin_index(codes, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    n_forbid_end = int(np.sum(w7[k7_obs] == 0.0))
    n_forbid_comp = int(np.sum(wc[gb_obs, cb_obs] == 0.0))
    assert n_forbid_end == 0, f"[{backend}] Found {n_forbid_end} forbidden 7-mer reads with pools ON!"
    assert n_forbid_comp == 0, f"[{backend}] Found {n_forbid_comp} forbidden GCxCpG reads with pools ON!"
    assert np.all((codes[:, 0] == 1) | (codes[:, 0] == 3))
    assert int(((codes == 1) | (codes == 2)).sum(axis=1).min()) >= 17

    # Also verify loud RuntimeError when polyg_mode="full" has zero acceptance weight (G forbidden at pos 0!)
    prof_pg = _clean_se_profile(read_length=75)
    prof_pg.end7_weights = w7
    prof_pg.polyg_mode = "full"
    prof_pg.polyg_rate = 0.50
    with pytest.raises(RuntimeError, match="zero acceptance weight"):
        FastCfDNAEngine(genome=genome, profile=prof_pg, backend=backend).generate_fastq(
            2_000, tmp_path / f"pg_fail_{backend}", seed=92, write_truth=False, enable_latents=False, workers=1, compress=False
        )

    # Verify loud RuntimeError when ALL pileup_starts have zero acceptance weight!
    prof_pil = _clean_se_profile(read_length=75)
    prof_pil.end7_weights = w7
    # Find coordinates where BOTH + and - reads start with A (0) or G (2)
    bad_ps = []
    for pos_c in range(1000, 50_000):
        b_plus = int(genome.codes[pos_c])
        b_minus = int(COMPLEMENT_LUT[genome.codes[pos_c + 74]])
        if b_plus in (0, 2) and b_minus in (0, 2):
            bad_ps.append(pos_c)
            if len(bad_ps) >= 16:
                break
    prof_pil.pileup_starts = np.array(bad_ps, dtype=np.int64)
    prof_pil.pileup_weights = np.ones(len(bad_ps), dtype=np.float64) / len(bad_ps)
    prof_pil.pileup_rate = 0.50
    with pytest.raises(RuntimeError, match="pileup_starts have zero acceptance weight"):
        FastCfDNAEngine(genome=genome, profile=prof_pil, backend=backend).generate_fastq(
            2_000, tmp_path / f"pil_fail_{backend}", seed=93, write_truth=False, enable_latents=False, workers=1, compress=False
        )

    # Verify loud RuntimeError when repeat_pool exhausts loop budget!
    prof_rep_fail = _clean_se_profile(read_length=75)
    w_only_aaaaaaa = np.zeros(N_END7, dtype=np.float64)
    w_only_aaaaaaa[0] = 1.0  # AAAAAAA only
    prof_rep_fail.end7_weights = w_only_aaaaaaa
    prof_rep_fail.repeat_pool = np.full((64, 200), 1, dtype=np.uint8)  # All C -> 0% acceptance!
    prof_rep_fail.repeat_pool_weights = np.ones(64, dtype=np.float64) / 64.0
    prof_rep_fail.repeat_pool_rate = 0.50
    prof_rep_fail.max_rejection_loops = 2
    # Wait: genomic also needs AAAAAAA -> let genomic succeed by only making repeat_pool fail!
    # Use a 7-mer present in genome (all C/T allowed) EXCEPT repeat_pool is all A (forbidden)!
    prof_rep_fail.end7_weights = w7
    prof_rep_fail.repeat_pool = np.full((64, 200), 0, dtype=np.uint8)  # All A -> + is A, - is T -> wait - is T!
    # Make repeat_pool alternating A/G only? Wait RC(G)=C! Make repeat_pool N (code 4) -> 0 N-free!
    prof_rep_fail.repeat_pool = np.full((64, 200), 4, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="exhausted loop budget"):
        FastCfDNAEngine(genome=genome, profile=prof_rep_fail, backend=backend).generate_fastq(
            2_000, tmp_path / f"rep_fail_{backend}", seed=94, write_truth=False, enable_latents=False, workers=1, compress=False
        )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m2_end7_chi_square_on_toy_genome(backend):
    """Exact 7-mer acceptance w/max(w) recovers target 16,384 7-mer & all 6 end_dinuc positions on toy genome."""
    genome = _make_toy_genome(seed=2620)
    prof = _clean_se_profile()
    prof.bin_size = 50_000
    prof.bin_weights = {
        "1": np.array([2.5, 0.4, 1.8, 0.5, 1.3, 2.0, 0.8], dtype=np.float32),
        "2": np.array([0.6, 2.2, 1.0, 1.6, 0.5, 1.4], dtype=np.float32),
        "3": np.array([1.9, 0.4, 1.5, 1.1, 0.7], dtype=np.float32),
    }
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    eng_prop = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")

    _, p_prop_e7 = _exact_toy_proposal_end7_comp(eng_prop, hooks)
    assert int((p_prop_e7 > 0).sum()) == N_END7

    # Verify build_proposal_end7_counts matches exact analytical proposal measure
    if backend == "cpu":
        prop7 = build_proposal_end7_counts(eng_prop, hooks=hooks, n_proposals=2_000_000, seed=200, enable_latents=False)
        stat_p, p_p, dof_p = _grouped_chi2(prop7, p_prop_e7)
        assert p_p > 0.01, f"7-mer proposal != exact engine measure: stat={stat_p:.1f}, dof={dof_p}, p={p_p:.4g}"

    # Strongly non-uniform 7-mer target + 12x spiked tail motifs (no quantile cap!)
    rng_t = np.random.default_rng(2621)
    log_tilt = np.clip(rng_t.normal(0.0, 0.40, size=N_END7), -1.1, 1.1)
    spike_idx = np.array([5440, 5452, 5488, 5376], dtype=np.int64)
    log_tilt[spike_idx] = 2.4
    p_target = p_prop_e7 * np.exp(log_tilt)
    p_target /= p_target.sum()

    w7, diag = fit_end7_table(p_target * 1e9, p_prop_e7 * 1e9, pseudocount=0.0)
    assert diag["n_contexts_present"] == N_END7
    assert diag["expected_exact_accept_rate"] > 0.04

    prof.end7_weights = w7
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)
    n_draw = 300_000
    res = eng.generate_fragments(n_draw, hooks=hooks, seed=2622, enable_latents=False)
    r1 = res["r1_codes"]
    obs7 = extract_sequences_end7_counts(r1, k_valid=50)
    assert int(obs7.sum()) == n_draw

    stat_all, p_all, dof_all = _grouped_chi2(obs7, p_target)
    assert p_all > 0.01, f"[{backend}] 7-mer chi2 failed: stat={stat_all:.1f}, dof={dof_all}, p={p_all:.4g}"
    assert abs(stat_all / dof_all - 1.0) < 0.08

    # Check spiked tail motifs undistorted
    for idx_s in spike_idx:
        obs_f = obs7[idx_s] / float(n_draw)
        exp_f = p_target[idx_s]
        se = np.sqrt(exp_f * (1.0 - exp_f) / n_draw)
        assert abs(obs_f - exp_f) < 4.0 * se

    # Verify ALL 6 end_dinuc positions (pos 0..5, INCLUDING pos 5 = bases 5..6!) match target!
    ks = np.arange(N_END7, dtype=np.int32)
    for pos_i in range(6):
        shift_hi = 2 * (6 - pos_i)
        shift_lo = 2 * (5 - pos_i)
        d16 = (((ks >> shift_hi) & 3) << 2) | ((ks >> shift_lo) & 3)
        exp_d = np.bincount(d16, weights=p_target, minlength=16)
        obs_d = np.bincount(d16, weights=obs7, minlength=16)
        stat_d, p_d, dof_d = _grouped_chi2(obs_d, exp_d)
        assert p_d > 0.01, f"[{backend}] end_dinuc pos {pos_i} failed: stat={stat_d:.1f}, dof={dof_d}, p={p_d:.4g}"


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m2_combined_end7_and_gc_cpg_exact_acceptance(backend):
    """Single combined weight (w_end7 * w_comp) / W_max_true recovers BOTH 7-mer & GCxCpG marginals exactly."""
    genome = _make_toy_genome(seed=2630)
    prof = _clean_se_profile()
    gc_min, gc_max, cpg_max = 10, 36, 2
    n_gc = gc_max - gc_min + 1
    n_cpg = cpg_max + 1
    n_comp = n_gc * n_cpg

    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    eng_prop = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")
    q_joint, p_prop_e7 = _exact_toy_proposal_end7_comp(eng_prop, hooks, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    p_prop_comp = q_joint.sum(axis=0).reshape(n_gc, n_cpg)

    # Verify combinatorial W_max_true strictly dominates EVERY possible (k7, gb, cb) in the genome!
    rng_t = np.random.default_rng(2631)
    tilt_e = np.exp(np.clip(rng_t.normal(0.0, 0.30, size=N_END7), -0.9, 0.9))
    # Strong GC tilt (prefer lower GC) + CpG depletion tilt (prefer lower CpG)
    g_vals = np.arange(gc_min, gc_max + 1, dtype=np.float64)[:, None]
    c_vals = np.arange(0, cpg_max + 1, dtype=np.float64)[None, :]
    tilt_c = np.exp(-0.04 * (g_vals - 22.0) - 0.25 * c_vals)

    p_target_e7 = p_prop_e7 * tilt_e
    p_target_e7 /= p_target_e7.sum()
    p_target_comp = p_prop_comp * tilt_c
    p_target_comp /= p_target_comp.sum()

    w7, wc_2d, diag = fit_joint_end7_comp_table(
        p_target_e7 * 1e9,
        p_target_comp * 1e9,
        q_joint * 1e9,
        gc_min=gc_min,
        gc_max=gc_max,
        cpg_max=cpg_max,
        pseudocount=0.0,
        n_iters=40,
    )
    assert diag["ipf_end7_l1_err"] < 1e-8
    assert diag["ipf_comp_l1_err"] < 1e-8
    m_comp, w_max_true = compute_exact_combined_max(w7, wc_2d, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    assert m_comp is not None and w_max_true > 0.0

    prof.end7_weights = w7
    prof.comp_gc_cpg_weights = wc_2d
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)
    n_draw = 200_000
    res = eng.generate_fragments(n_draw, hooks=hooks, seed=2632, enable_latents=False)
    r1 = res["r1_codes"]
    _, obs_e7, obs_comp = extract_sequences_end7_comp_joint(
        r1, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max, k_valid=50
    )
    assert int(obs_e7.sum()) == n_draw

    # Verify exact combined upper bound holds for every emitted read
    k7_obs = encode_end7(r1[:, :7])
    gb_obs, cb_obs, _ = compute_comp_bin_index(r1, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    assert float((w7[k7_obs] * wc_2d[gb_obs, cb_obs]).max()) <= w_max_true + 1e-12

    # 1. Chi-square on full 16,384 7-mer marginal!
    stat_e, p_e, dof_e = _grouped_chi2(obs_e7, p_target_e7)
    assert p_e > 0.01, f"[{backend}] Combined 7-mer marginal chi2 failed: stat={stat_e:.1f}, dof={dof_e}, p={p_e:.4g}"

    # 2. Chi-square on full GC x CpG composition marginal!
    stat_c, p_c, dof_c = _grouped_chi2(obs_comp.ravel(), p_target_comp.ravel())
    assert p_c > 0.01, f"[{backend}] Combined GCxCpG marginal chi2 failed: stat={stat_c:.1f}, dof={dof_c}, p={p_c:.4g}"


def test_m2_mixture_ipf_with_pools_active_zero_unscored():
    """Mixture-aware IPF with repeat_pool + unmapped ON recovers end4 & GCxCpG with zero unscored reads."""
    genome = _make_toy_genome(seed=2640)
    rng = np.random.default_rng(2641)
    prof = _clean_se_profile()
    gc_min, gc_max, cpg_max = 10, 36, 2
    n_gc, n_cpg = gc_max - gc_min + 1, cpg_max + 1

    # Add strongly GC-skewed repeat pool + unmapped reads (would corrupt ends/GC if unscored!)
    prof.repeat_pool = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=(512, 200), p=[0.18, 0.32, 0.32, 0.18])
    prof.repeat_pool_weights = np.ones(512, dtype=np.float64) / 512.0
    prof.repeat_pool_rate = 0.15
    prof.unmapped_rate = 0.10

    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    eng_p = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")
    q_gen, _ = _exact_toy_proposal_end7_comp(eng_p, hooks, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    q_rep = build_pool_end7_comp_joint(eng_p, "repeat_pool", n_proposals=600_000, seed=11, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    q_unm = build_pool_end7_comp_joint(eng_p, "unmapped", n_proposals=600_000, seed=12, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)

    # Target: distinct from both genome and biased repeat_pool
    p_e7_t = q_gen.sum(axis=1) * np.exp(np.clip(rng.normal(0.0, 0.25, size=N_END7), -0.8, 0.8))
    p_e7_t /= p_e7_t.sum()
    p_c_t = q_gen.sum(axis=0).reshape(n_gc, n_cpg) * np.exp(-0.03 * (np.arange(gc_min, gc_max + 1)[:, None] - 22.0))
    p_c_t /= p_c_t.sum()

    w7, wc_2d, diag = fit_joint_end7_comp_table(
        p_e7_t * 1e9,
        p_c_t * 1e9,
        {"genomic": q_gen * 1e9, "repeat_pool": q_rep, "unmapped": q_unm},
        {"genomic": 0.75, "repeat_pool": 0.15, "unmapped": 0.10},
        gc_min=gc_min,
        gc_max=gc_max,
        cpg_max=cpg_max,
        pseudocount=0.0,
        n_iters=40,
    )
    assert diag["ipf_end7_l1_err"] < 1e-7
    assert diag["ipf_comp_l1_err"] < 1e-7

    prof.end7_weights = w7
    prof.comp_gc_cpg_weights = wc_2d
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")
    ff = eng.generate_fast_features(150_000, hooks=hooks, seed=2642, enable_latents=False, max_reads=150_000)
    assert ff["n_unscored_reads"] == 0
    fv = ff["feat862"]
    # Compare rendered end4 (256) and gc_hist[gc_min+1..gc_max-1] against exact targets!
    p_e4_t = p_e7_t.reshape(256, 64).sum(axis=1)
    assert float(np.max(np.abs(fv[0:256] - p_e4_t))) < 0.0012
    p_gc_t = p_c_t.sum(axis=1)
    assert float(np.max(np.abs(fv[456 + gc_min + 1 : 456 + gc_max] - p_gc_t[1:-1]))) < 0.003


def test_m2_profile_roundtrip_and_fetal_end4_shift(tmp_path):
    """Profile saves/loads end7_weights & comp_gc_cpg_weights and applies fetal_end4_shift without bit-shift bug."""
    prof = _clean_se_profile()
    prof.end7_weights = np.linspace(0.2, 4.0, N_END7, dtype=np.float64)
    prof.comp_gc_cpg_weights = np.linspace(0.5, 1.8, 31 * 3, dtype=np.float64).reshape(31, 3)
    prof.comp_gc_min = 6
    prof.comp_gc_max = 36
    prof.comp_cpg_max = 2
    npz_p, _ = prof.save(tmp_path / "m2_prof")
    loaded = FragmentomicsProfile.load(npz_p)
    np.testing.assert_allclose(loaded.end7_weights, prof.end7_weights, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(loaded.comp_gc_cpg_weights, prof.comp_gc_cpg_weights, atol=0.0, rtol=0.0)
    assert (loaded.comp_gc_min, loaded.comp_gc_max, loaded.comp_cpg_max) == (6, 36, 2)

    # Verify fetal_end4_shift works cleanly on BOTH end6_weights (>>4) and end7_weights (>>6) without IndexError!
    genome = _make_toy_genome(seed=2650)
    hooks = ConditionHooks.euploid(fetal_sex="M", fetal_fraction=0.25)
    for use7 in (False, True):
        p_f = _clean_se_profile()
        p_f.fetal_end4_shift = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
        if use7:
            p_f.end7_weights = np.ones(N_END7, dtype=np.float64)
        else:
            p_f.end6_weights = np.ones(N_END6, dtype=np.float64)
        res = FastCfDNAEngine(genome=genome, profile=p_f, backend="cpu").generate_fragments(
            2_000, hooks=hooks, seed=2651, enable_latents=False
        )
        assert len(res["r1_codes"]) == 2_000

    # Verify degenerate 1-bin comp (gc_min=0, gc_max=0, cpg_max=0) clamps properly in compute_exact_combined_max
    w7_deg = np.linspace(0.5, 9.0, N_END7, dtype=np.float64)
    m_deg, w_deg = compute_exact_combined_max(w7_deg, np.array([[1.0]]), gc_min=0, gc_max=0, cpg_max=0)
    assert m_deg is not None and np.all(m_deg == 1.0)
    assert abs(w_deg - 9.0) < 1e-12

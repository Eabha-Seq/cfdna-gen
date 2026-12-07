"""Unit tests for M1 exact 6-mer end model, read-centric SE sampling, and zero unscored reads."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

from cfdna_gen import (
    N_END6,
    ConditionHooks,
    EpigeneticShift,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    build_proposal_end6_counts,
    encode_end6,
    extract_sequences_end6_counts,
    fit_end6_table,
)


def _make_toy_genome(seed: int = 2026) -> PackedGenome:
    """Toy genome with non-uniform GC across contigs (so dosage proposal != uniform)."""
    rng = np.random.default_rng(seed)
    names = ["1", "2", "3"]
    lengths = np.array([300_000, 250_000, 200_000], dtype=np.int64)
    offsets = np.array([0, 300_000, 550_000], dtype=np.int64)
    codes = np.empty(int(lengths.sum()), dtype=np.uint8)
    probs_by_c = [
        [0.32, 0.18, 0.18, 0.32],  # AT-rich chr1
        [0.25, 0.25, 0.25, 0.25],  # balanced chr2
        [0.20, 0.30, 0.30, 0.20],  # GC-rich chr3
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


def _exact_toy_proposal_end6(eng: FastCfDNAEngine, hooks: ConditionHooks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytical 6-mer proposal probability (pooled, +, -) under the engine's dosage sampler."""
    from cfdna_gen.engine import COMPLEMENT_LUT, _ExactDosageSampler

    contribs = eng._prepare_maternal_carriers(hooks)
    # Toy genome has no N bases; exact proposal mixes contributors by fraction and strand 50/50.
    p_plus = np.zeros(N_END6, dtype=np.float64)
    p_minus = np.zeros(N_END6, dtype=np.float64)
    codes = eng.genome.codes
    offs6 = np.arange(6, dtype=np.int64)[None, :]
    tot_frac = sum(float(c.fraction) for c in contribs)
    bin_scales = eng.profile.sample_bin_scales(np.random.default_rng(0), enable_latents=False)
    for c in contribs:
        dosage = _ExactDosageSampler(
            eng.genome,
            c,
            eng.profile,
            female_chry_floor=eng.profile.female_chry_floor,
            bin_scale_by_contig=bin_scales,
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
            weight_each = (float(c.fraction) / tot_frac) * float(w[iv_idx]) / float(n_pos)
            # + strand: codes[p5 + 0..5]
            b_plus = codes[pos[:, None] + offs6]
            k_plus = encode_end6(b_plus)
            p_plus += np.bincount(k_plus, minlength=N_END6).astype(np.float64) * weight_each
            # - strand: COMPLEMENT_LUT[codes[p5 - 0..5]]
            b_minus = COMPLEMENT_LUT[codes[pos[:, None] - offs6]]
            k_minus = encode_end6(b_minus)
            p_minus += np.bincount(k_minus, minlength=N_END6).astype(np.float64) * weight_each
    p_plus /= p_plus.sum()
    p_minus /= p_minus.sum()
    p_pooled = 0.5 * (p_plus + p_minus)
    return p_pooled, p_plus, p_minus


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m1_chi_square_accepted_ctx_freqs_vs_target_on_toy_genome(backend):
    """Exact acceptance w/max(w) recovers target 6-mer freqs on a non-uniform toy genome (both strands)."""
    genome = _make_toy_genome(seed=2026)
    prof = _clean_se_profile()
    # Non-uniform bin weights so engine's dosage proposal != uniform genome windows
    prof.bin_size = 50_000
    prof.bin_weights = {
        "1": np.array([3.0, 0.5, 2.0, 0.2, 1.5, 1.0], dtype=np.float32),
        "2": np.array([0.4, 2.5, 1.0, 1.8, 0.6], dtype=np.float32),
        "3": np.array([2.2, 0.3, 1.7, 0.9], dtype=np.float32),
    }

    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    eng_prop = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")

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

    # 1. Verify build_proposal_end6_counts matches the exact analytical proposal measure of the engine!
    p_prop_exact, p_prop_plus, p_prop_minus = _exact_toy_proposal_end6(eng_prop, hooks)
    prop_counts = build_proposal_end6_counts(
        eng_prop, hooks=hooks, n_proposals=2_000_000, seed=100, enable_latents=False
    )
    assert int((prop_counts > 0).sum()) == N_END6
    stat_prop, p_prop_chi, dof_prop = _grouped_chi2(prop_counts, p_prop_exact)
    assert p_prop_chi > 0.01, f"Proposal table != exact engine measure: stat={stat_prop:.1f}, dof={dof_prop}, p={p_prop_chi:.4g}"

    # 2. Define a strongly non-uniform target over 6-mers (includes 11x spiked tail motifs!)
    rng_t = np.random.default_rng(77)
    log_tilt = rng_t.normal(0.0, 0.45, size=N_END6)
    log_tilt = np.clip(log_tilt, -1.2, 1.2)
    # Spike top 4 motifs (testing that true max w/max(w) does NOT clip tails like a 0.9995 quantile cap!)
    spike_idx = np.array([1360, 1363, 1375, 1344], dtype=np.int64)  # CCCA.. family
    log_tilt[spike_idx] = 2.4
    p_target = p_prop_exact * np.exp(log_tilt)
    p_target /= p_target.sum()

    # 3. Fit exact 6-mer table against exact proposal -> pure 1-sample chi2 on 250k accepted draws!
    w6_exact, diag = fit_end6_table(p_target * 1e9, p_prop_exact * 1e9, pseudocount=0.0)
    assert diag["n_contexts_present"] == N_END6
    assert diag["expected_exact_accept_rate"] > 0.05

    prof.end6_weights = w6_exact
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)
    n_draw = 250_000
    res = eng.generate_fragments(n_draw, hooks=hooks, seed=2027, enable_latents=False)
    r1 = res["r1_codes"]
    st = res["strands"]

    obs_all = extract_sequences_end6_counts(r1, k_valid=50)
    obs_plus = extract_sequences_end6_counts(r1[st], k_valid=50)
    obs_minus = extract_sequences_end6_counts(r1[~st], k_valid=50)
    assert int(obs_all.sum()) == n_draw

    stat_all, p_all, dof_all = _grouped_chi2(obs_all, p_target)
    assert p_all > 0.01, f"[{backend}] 6-mer chi2 failed overall: stat={stat_all:.1f}, dof={dof_all}, p={p_all:.4g}"
    assert abs(stat_all / dof_all - 1.0) < 0.08

    # Verify exact match on the spiked tail motifs (a 0.9995 quantile cap would crush these!)
    for idx_s in spike_idx:
        obs_f = obs_all[idx_s] / float(obs_all.sum())
        exp_f = p_target[idx_s]
        se = np.sqrt(exp_f * (1.0 - exp_f) / obs_all.sum())
        assert abs(obs_f - exp_f) < 4.0 * se, f"[{backend}] Spike motif {idx_s} distorted: obs={obs_f:.6f}, exp={exp_f:.6f}"

    # Verify BOTH + and - strands independently match their exact strand-conditional 6-mer target
    # (`p_prop_strand * w6`, normalized — accounting for finite-genome strand asymmetry on a 750 kb toy genome)!
    p_exp_plus = (p_prop_plus * w6_exact)
    p_exp_plus /= p_exp_plus.sum()
    p_exp_minus = (p_prop_minus * w6_exact)
    p_exp_minus /= p_exp_minus.sum()
    for label, obs_s, p_exp_s in [("plus", obs_plus, p_exp_plus), ("minus", obs_minus, p_exp_minus)]:
        stat_s, p_s, dof_s = _grouped_chi2(obs_s, p_exp_s)
        assert p_s > 0.01, f"[{backend}] {label}-strand 6-mer chi2 failed: stat={stat_s:.1f}, dof={dof_s}, p={p_s:.4g}"

    # 4. Also verify end-to-end empirical fit_end6_table(target, build_proposal_end6_counts) on 40k draws
    # (N/M = 40k / 2M = 0.02 so empirical proposal noise is negligible).
    w6_emp, _ = fit_end6_table(p_target * 1e9, prop_counts, pseudocount=0.0)
    prof_emp = _clean_se_profile()
    prof_emp.bin_size = prof.bin_size
    prof_emp.bin_weights = prof.bin_weights
    prof_emp.end6_weights = w6_emp
    res_emp = FastCfDNAEngine(genome=genome, profile=prof_emp, backend=backend).generate_fragments(
        40_000, hooks=hooks, seed=2028, enable_latents=False
    )
    obs_emp = extract_sequences_end6_counts(res_emp["r1_codes"], k_valid=50)
    stat_emp, p_emp, dof_emp = _grouped_chi2(obs_emp, p_target)
    assert p_emp > 0.01, f"[{backend}] Empirical proposal 6-mer chi2 failed: stat={stat_emp:.1f}, dof={dof_emp}, p={p_emp:.4g}"


def test_m1_stage2_dp_true_max_dominates_random_strings():
    """Exact coupled DP Stage-2 supremum strictly dominates every 50-mer and beats naive sum."""
    rng = np.random.default_rng(1234)
    t_pb = rng.normal(0.0, 0.08, size=(50, 4))
    t_gc = rng.normal(0.0, 0.6, size=51)
    t_k4 = rng.normal(0.0, 0.5, size=256)
    t_ed = rng.normal(0.0, 0.25, size=(6, 16))
    t_hp = np.array([0.3, -0.4], dtype=np.float64)

    d_idx6 = np.arange(6, dtype=np.int64)[None, :]
    p_idx50 = np.arange(50, dtype=np.int64)[None, :]
    xl = rng.integers(0, 4, size=(20_000, 50), dtype=np.uint8)
    xr = rng.integers(0, 4, size=(20_000, 50), dtype=np.uint8)

    # Non-symmetric SE/PE
    has_s2, cap_se = FastCfDNAEngine._stage2_true_max(t_pb, t_gc, t_k4, t_ed, t_hp, use_sym=False)
    assert has_s2
    e2_se = FastCfDNAEngine._score_stage2_np(xl, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
    assert float(e2_se.max()) <= cap_se
    naive_se = float(t_pb.max(axis=1).sum() + t_ed.max(axis=1).sum() + t_gc.max() + t_k4.max() + max(0.0, t_hp[0]))
    assert cap_se < naive_se - 0.5

    # Symmetric PE
    has_sym, cap_sym = FastCfDNAEngine._stage2_true_max(t_pb, t_gc, t_k4, t_ed, t_hp, use_sym=True)
    assert has_sym
    e2_sym = FastCfDNAEngine._score_stage2_sym_np(xl, xr, t_pb, t_gc, t_k4, t_ed, t_hp, d_idx6, p_idx50)
    assert float(e2_sym.max()) <= cap_sym
    naive_sym = float(2.0 * (t_pb.max(axis=1).sum() + t_ed.max(axis=1).sum()) + t_gc.max() + t_k4.max() + max(0.0, t_hp[0]))
    assert cap_sym < naive_sym - 1.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m1_zero_unscored_reads_and_fail_loudly_on_loop_budget(backend):
    """Zero forbidden/unscored reads ever emitted; hitting loop budget raises RuntimeError loudly."""
    genome = _make_toy_genome(seed=303)
    prof = _clean_se_profile()

    # 1. Strict zero-weight mask: forbid all 6-mers starting with A (0) or G (2)
    w6 = np.zeros(N_END6, dtype=np.float64)
    for k6 in range(N_END6):
        b0 = (k6 >> 10) & 3
        if b0 in (1, 3):  # Only C or T allowed at position 0
            w6[k6] = 1.0
    prof.end6_weights = w6

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)
    res = eng.generate_fragments(30_000, seed=55, enable_latents=False)
    r1 = res["r1_codes"]
    k6_obs = encode_end6(r1[:, :6])
    # ZERO unscored reads: every single accepted read must have positive weight!
    assert int(np.sum(w6[k6_obs] == 0.0)) == 0
    assert np.all((r1[:, 0] == 1) | (r1[:, 0] == 3))

    # 2. Force loop budget exhaustion (only 1 rare 6-mer allowed, max_rejection_loops=1) -> MUST fail loudly!
    prof_fail = _clean_se_profile()
    w_rare = np.zeros(N_END6, dtype=np.float64)
    w_rare[0] = 1.0  # Only 'AAAAAA' (~1/4096)
    prof_fail.end6_weights = w_rare
    prof_fail.max_rejection_loops = 1
    eng_fail = FastCfDNAEngine(genome=genome, profile=prof_fail, backend=backend)
    with pytest.raises(RuntimeError, match="exhausted loop budget"):
        eng_fail.generate_fragments(100_000, seed=56, enable_latents=False)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m1_read_centric_se_minus_strand_5p_invariant_to_length(backend):
    """In read-centric SE mode, changing fragment length distribution must not move minus-strand 5' ends."""
    genome = _make_toy_genome(seed=404)
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.0)  # Single contributor for 1:1 seed check

    # Profile A: all fragments 85 bp; Profile B: all fragments 310 bp
    prof_short = _clean_se_profile()
    prof_short.len_values = np.array([85], dtype=np.int32)
    prof_short.len_w_maternal = np.array([1.0], dtype=np.float64)
    prof_short.len_w_fetal = np.array([1.0], dtype=np.float64)
    prof_short.end6_weights = np.linspace(0.5, 2.0, N_END6, dtype=np.float64)

    prof_long = _clean_se_profile()
    prof_long.len_values = np.array([310], dtype=np.int32)
    prof_long.len_w_maternal = np.array([1.0], dtype=np.float64)
    prof_long.len_w_fetal = np.array([1.0], dtype=np.float64)
    prof_long.end6_weights = prof_short.end6_weights.copy()

    res_s = FastCfDNAEngine(genome=genome, profile=prof_short, backend=backend).generate_fragments(
        10_000, hooks=hooks, seed=909, enable_latents=False
    )
    res_l = FastCfDNAEngine(genome=genome, profile=prof_long, backend=backend).generate_fragments(
        10_000, hooks=hooks, seed=909, enable_latents=False
    )

    assert np.all(res_s["lengths"] == 85)
    assert np.all(res_l["lengths"] == 310)
    assert np.array_equal(res_s["strands"], res_l["strands"])
    # Exact 5' cut-site coordinate p5 = gpos (plus) or gpos + fl - 1 (minus) MUST be bit-for-bit identical!
    p5_s = np.where(res_s["strands"], res_s["gpos"], res_s["gpos"] + res_s["lengths"] - 1)
    p5_l = np.where(res_l["strands"], res_l["gpos"], res_l["gpos"] + res_l["lengths"] - 1)
    assert np.array_equal(p5_s, p5_l)
    # Rendered 5' 75-bp read sequences MUST be bit-for-bit identical on BOTH + and - strands!
    assert np.array_equal(res_s["r1_codes"], res_l["r1_codes"])

    # Also verify generate_fragments(..., fragment_lengths=...) override preserves 5' ends in SE mode
    res_ov = FastCfDNAEngine(genome=genome, profile=prof_short, backend=backend).generate_fragments(
        10_000, hooks=hooks, seed=909, enable_latents=False, fragment_lengths=220
    )
    p5_ov = np.where(res_ov["strands"], res_ov["gpos"], res_ov["gpos"] + res_ov["lengths"] - 1)
    assert np.array_equal(p5_s, p5_ov)
    assert np.array_equal(res_s["r1_codes"], res_ov["r1_codes"])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_m1_epigenetic_length_shift_does_not_move_5p_end(backend):
    """Epigenetic length shift after acceptance must change length without moving 5' end on either strand."""
    genome = _make_toy_genome(seed=505)
    prof = _clean_se_profile()
    prof.len_values = np.array([167], dtype=np.int32)
    prof.len_w_maternal = np.array([1.0], dtype=np.float64)
    prof.len_w_fetal = np.array([1.0], dtype=np.float64)
    prof.end6_weights = np.linspace(0.5, 2.5, N_END6, dtype=np.float64)
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend)

    hooks_base = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.0)
    hooks_neg = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.0)
    hooks_neg.contributors[0].epigenetic_shifts.append(
        EpigeneticShift(chrom="1", start=10_000, end=280_000, length_shift_bp=-35.0)
    )
    hooks_pos = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.0)
    hooks_pos.contributors[0].epigenetic_shifts.append(
        EpigeneticShift(chrom="1", start=10_000, end=280_000, length_shift_bp=+45.0)
    )

    r0 = eng.generate_fragments(12_000, hooks=hooks_base, seed=808, enable_latents=False)
    rn = eng.generate_fragments(12_000, hooks=hooks_neg, seed=808, enable_latents=False)
    rp = eng.generate_fragments(12_000, hooks=hooks_pos, seed=808, enable_latents=False)

    p5_0 = np.where(r0["strands"], r0["gpos"], r0["gpos"] + r0["lengths"] - 1)
    p5_n = np.where(rn["strands"], rn["gpos"], rn["gpos"] + rn["lengths"] - 1)
    p5_p = np.where(rp["strands"], rp["gpos"], rp["gpos"] + rp["lengths"] - 1)

    gs = genome.global_pos("1", 10_000)
    ge = genome.global_pos("1", 280_000)
    in_roi = (p5_0 >= gs) & (p5_0 < ge)
    assert int((in_roi & r0["strands"]).sum()) > 1000
    assert int((in_roi & (~r0["strands"])).sum()) > 1000

    # Lengths actually shifted inside the ROI on BOTH strands
    assert np.all(rn["lengths"][in_roi] == 132)
    assert np.all(rp["lengths"][in_roi] == 212)
    assert np.all(rn["lengths"][~in_roi] == 167)

    # 5' ends and rendered 5' reads are 100% BIT-FOR-BIT UNMOVED on BOTH + and - strands!
    assert np.array_equal(p5_0, p5_n)
    assert np.array_equal(p5_0, p5_p)
    assert np.array_equal(r0["r1_codes"], rn["r1_codes"])
    assert np.array_equal(r0["r1_codes"], rp["r1_codes"])


def test_m1_profile_end6_weights_save_load_roundtrip(tmp_path):
    prof = _clean_se_profile()
    prof.end6_weights = np.linspace(0.1, 3.5, N_END6, dtype=np.float64)
    prof.max_rejection_loops = 42
    npz_p, _ = prof.save(tmp_path / "m1_prof")
    loaded = FragmentomicsProfile.load(npz_p)
    assert loaded.end6_weights.shape == (N_END6,)
    np.testing.assert_allclose(loaded.end6_weights, prof.end6_weights, atol=0.0, rtol=0.0)
    assert loaded.max_rejection_loops == 42

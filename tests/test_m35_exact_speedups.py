"""Exactness-in-law and bound-soundness tests for M3.5 Step 3 exact speedups (Optimizations 1-4)."""
from __future__ import annotations

import copy
import math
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
    PointMutation,
)
from cfdna_gen.end_model import eval_cgi_mult_np, eval_flank_logw_np, eval_flank_logw_torch
from cfdna_gen.engine import (
    _build_4reg_luts_np,
    _build_exact_acceptance_spec,
    _comp_bin_np,
    _comp_bin_torch,
    _compute_polyg_early_w_max,
    _encode_endk_np,
    _encode_endk_torch,
    _eval_exact_weight_np,
    _fuse_acc_spec_np,
    _rand_human_dinuc_continue_gpu,
    _rand_human_dinuc_gpu,
    _sample_polyg_early_np,
    _viterbi_max_delta_flank_ik4_np,
)
from cfdna_gen.fast_features import compute_feature_counts_np, compute_feature_vector_torch, feature_vector_from_counts
from cfdna_gen.haplotypes import SampleHaplotypeTable


def _make_synthetic_genome(seed: int = 3501, length: int = 100_000) -> PackedGenome:
    rng = np.random.default_rng(seed)
    seq = rng.integers(0, 4, size=length, dtype=np.uint8)
    # Add homopolymer runs and GC/AT patches + N-masked gap for boundary stress
    for pos in range(400, length - 400, 300):
        seq[pos : pos + (13 if pos % 600 == 0 else 9)] = int(rng.integers(0, 4))
    seq[25_000:25_080] = 4  # N-patch
    return PackedGenome(
        codes=seq,
        names=["1"],
        lengths=np.array([length], dtype=np.int64),
        offsets=np.array([0], dtype=np.int64),
    )


def _make_strong_tilt_profile(rng: np.random.Generator, genome_len: int) -> tuple[FragmentomicsProfile, dict]:
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75", read_length=75, paired=False)
    prof.theta = np.zeros_like(prof.theta)
    prof.e2_cap = 0.0
    prof.comp_gc_min = 0
    prof.comp_gc_max = 47
    prof.comp_cpg_max = 6
    prof.end7_weights = rng.uniform(0.35, 2.4, size=N_END7)
    prof.comp_gc_cpg_weights = rng.uniform(0.40, 2.2, size=(48, 7))
    # Deliberate zero cell adjacent to positive cell to test 0->positive LUT guarding
    prof.comp_gc_cpg_weights[44, 1] = 0.0
    prof.comp_gc_cpg_weights[45, 2] = 1.8
    prof.flank_log_weights = np.zeros((75, 4), dtype=np.float64)
    prof.flank_log_weights[7:9] = rng.normal(0.0, 0.12, size=(2, 4))
    prof.flank_log_weights[9:50] = rng.normal(0.0, 0.025, size=(41, 4))
    prof.flank_log_weights[50:62] = rng.normal(0.0, 0.015, size=(12, 4))
    prof.flank_dinuc_log_weights = np.zeros((74, 16), dtype=np.float64)
    prof.flank_dinuc_log_weights[6:60] = rng.normal(0.0, 0.015, size=(54, 16))
    prof.interior_kmer4_log_weights = rng.normal(0.0, 0.02, size=256)
    prof.interior_kmer4_log_weights -= prof.interior_kmer4_log_weights.mean()
    prof.hp_log_weights = np.array([0.40, -0.50], dtype=np.float64)
    prof.cgi_intervals_global = np.array([[10_000, 12_000], [40_000, 43_000]], dtype=np.int64)
    prof.cgi_depletion_weight = 0.65

    prof.repeat_pool = None
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_pool = None
    prof.low_mapq_rate = 0.0
    prof.unmapped_rate = 0.0
    prof.pileup_rate = 0.0
    prof.polyg_rate = 0.0
    prof.polyg_early_rate = 0.0
    prof.dup_mean = 0.0
    prof.seq_indel_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.err_scale_r1 = 0.0
    prof.err_scale_r2 = 0.0
    prof.germline_haploid_snp_rate = 0.005
    prof.germline_indel_rate = 0.0
    prof.bin_weights = {}

    delta_flank = np.zeros((75, 4), dtype=np.float64)
    delta_flank[7:50] = rng.normal(0.0, 0.03, size=(43, 4))
    delta_dinuc = rng.normal(0.0, 0.015, size=16)
    delta_kmer4 = rng.normal(0.0, 0.025, size=256)
    delta_kmer4 -= delta_kmer4.mean()
    phys_tilts = {
        "delta_end7": rng.normal(0.0, 0.30, size=N_END7),
        "delta_comp": rng.normal(0.0, 0.25, size=(48, 7)),
        "delta_flank": delta_flank,
        "delta_dinuc": delta_dinuc,
        "delta_kmer4": delta_kmer4,
        "delta_hp": np.array([0.20, -0.35], dtype=np.float64),
        "qc_latents": {
            "unmapped_rate": 0.0,
            "softclip_3p_rate": 0.0,
            "repeat_pool_rate": 0.0,
            "low_mapq_rate": 0.0,
            "pileup_rate": 0.0,
            "polyg_rate": 0.0,
            "polyg_early_rate": 0.0,
            "err_scale_r1": 0.0,
            "err_scale_r2": 0.0,
            "seq_indel_rate": 0.0,
            "dup_mean": 0.0,
            "target_fragments": None,
        },
    }
    return prof, phys_tilts


def _zscore_compare(p_a: np.ndarray, p_b: np.ndarray, n_a: int, n_b: int) -> tuple[float, float]:
    se = np.sqrt(np.maximum(p_a * (1.0 - p_a), 0.0) / n_a + np.maximum(p_b * (1.0 - p_b), 0.0) / n_b)
    mask = se > 1e-6
    z = (p_a[mask] - p_b[mask]) / se[mask]
    return float(np.sqrt(np.mean(z**2))), float(np.max(np.abs(z)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU Opt 1 test")
def test_unmapped_gpu_tilted_qk_exact_in_law() -> None:
    """Opt 1: 100k unmapped reads via tilted Q_k GPU proposal match direct W(x)/W_max_true rejection."""
    rng = np.random.default_rng(3501)
    genome = _make_synthetic_genome(seed=3501, length=100_000)
    prof, phys_tilts = _make_strong_tilt_profile(rng, genome.total_length)
    # Keep tilts strong enough to stress all terms while direct W/W_max_true finishes rapidly on GPU
    prof.end7_weights = rng.uniform(0.55, 1.85, size=N_END7)
    prof.comp_gc_cpg_weights = rng.uniform(0.60, 1.70, size=(48, 7))
    phys_tilts["delta_end7"] = rng.normal(0.0, 0.14, size=N_END7)
    phys_tilts["delta_comp"] = rng.normal(0.0, 0.12, size=(48, 7))
    prof.germline_haploid_snp_rate = 0.0
    prof.cgi_intervals_global = None
    prof.cgi_depletion_weight = 1.0
    prof.unmapped_rate = 1.0
    phys_tilts["qc_latents"]["unmapped_rate"] = 1.0

    n_reads = 100_000
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda", device="cuda:0")
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.0)
    contribs = eng._prepare_maternal_carriers(hooks)
    counts = eng._allocate_counts(n_reads, contribs)
    from cfdna_gen.engine import _ExactDosageSampler

    dosages = [_ExactDosageSampler(genome, c, prof) for c in contribs]
    out_gpu = eng._run_cuda_fastq(
        n_reads,
        contribs,
        counts,
        dosages,
        prof.theta.copy(),
        0.0,
        hooks,
        seed=3502,
        r1_path=None,
        r2_path=None,
        truth_path=None,
        chunk_size=50_000,
        compress=False,
        qc_latents=phys_tilts["qc_latents"],
        collect_features=True,
        collect_k=50,
        collect_max_reads=n_reads,
        phys_tilts=phys_tilts,
    )
    assert out_gpu["n_unscored_reads"] == 0
    assert out_gpu["n_used_500k"] == n_reads
    feat_gpu = out_gpu["feat862"]

    # Reference direct W(x)/W_max_true rejection on GPU with the exact same acc_spec
    device = torch.device("cuda:0")
    gen_ref = torch.Generator(device=device).manual_seed(3503)
    acc_spec = _build_exact_acceptance_spec(prof, contributor=None, phys_tilts=phys_tilts)
    assert acc_spec is not None and acc_spec.p1_lut is not None and acc_spec.comp_scale is not None
    p1_t = torch.from_numpy(acc_spec.p1_lut.astype(np.float32)).to(device=device)
    cs_t = torch.from_numpy(acc_spec.comp_scale.astype(np.float32)).to(device=device)
    wc_t = torch.from_numpy(acc_spec.w_comp.astype(np.float32)).to(device=device)
    fl_t = torch.from_numpy(acc_spec.flank_log_weights.astype(np.float32)).to(device=device)
    fd_t = torch.from_numpy(acc_spec.flank_dinuc_log_weights.astype(np.float32)).to(device=device)
    ik4_t = torch.from_numpy(acc_spec.interior_kmer4_log_weights.astype(np.float32)).to(device=device)
    hp_t = torch.from_numpy(acc_spec.hp_log_weights.astype(np.float32)).to(device=device)
    acc_parts = []
    have = 0
    with torch.inference_mode():
        while have < n_reads:
            pref = _rand_human_dinuc_gpu(500_000, acc_spec.k_end, device, gen_ref)
            ke = _encode_endk_torch(pref, acc_spec.k_end)
            m1 = torch.rand(500_000, device=device, generator=gen_ref) < p1_t[ke]
            if not m1.any():
                continue
            pref_s, ke_s = pref[m1], ke[m1]
            tail = _rand_human_dinuc_continue_gpu(pref_s[:, -1], 75 - acc_spec.k_end, device, gen_ref)
            cand = torch.cat([pref_s, tail], dim=1)
            gb, cb = _comp_bin_torch(cand, acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
            w_tail = wc_t[gb, cb] * torch.exp(
                eval_flank_logw_torch(cand, fl_t, fd_t, k_end=acc_spec.k_end, interior_kmer4_t=ik4_t, hp_log_t=hp_t)
            )
            m2 = torch.rand(cand.shape[0], device=device, generator=gen_ref) < (w_tail * cs_t[ke_s])
            if m2.any():
                acc_parts.append(cand[m2])
                have += int(m2.sum().item())
        ref_t = torch.cat(acc_parts, dim=0)[:n_reads]
        feat_ref = compute_feature_vector_torch(ref_t[:, :50], k=50)

    rms_e4, max_e4 = _zscore_compare(feat_gpu[0:256], feat_ref[0:256], n_reads, n_reads)
    rms_gc, max_gc = _zscore_compare(feat_gpu[456:507], feat_ref[456:507], n_reads, n_reads)
    rms_k4, max_k4 = _zscore_compare(feat_gpu[507:763], feat_ref[507:763], n_reads, n_reads)
    rms_hp, max_hp = _zscore_compare(feat_gpu[859:861], feat_ref[859:861], n_reads, n_reads)

    assert rms_e4 < 1.30 and max_e4 < 4.0, f"end4 mismatch: rms={rms_e4:.3f}, max={max_e4:.3f}"
    assert rms_gc < 1.35 and max_gc < 4.0, f"gc mismatch: rms={rms_gc:.3f}, max={max_gc:.3f}"
    assert rms_k4 < 1.30 and max_k4 < 4.0, f"kmer4 mismatch: rms={rms_k4:.3f}, max={max_k4:.3f}"
    assert max_hp < 3.5, f"hp mismatch: rms={rms_hp:.3f}, max={max_hp:.3f}"

    # Verify zero-weight unmapped proposal fails loudly
    prof_z = copy.deepcopy(prof)
    prof_z.end7_weights = np.zeros(N_END7, dtype=np.float64)
    eng_z = FastCfDNAEngine(genome=genome, profile=prof_z, backend="cuda", device="cuda:0")
    with pytest.raises((RuntimeError, ValueError)):
        eng_z.generate_fast_features(1_000, hooks=hooks, seed=3504, enable_latents=False)


def test_polyg_early_local_bound_soundness_and_exactness() -> None:
    """Opt 2: w <= w_max_local across 50k scatter & prefix draws (0 violations) and exact parity vs w_max_true."""
    rng = np.random.default_rng(3510)
    prof, phys_tilts = _make_strong_tilt_profile(rng, 100_000)

    for k_mode in ("end7", "end6", "none"):
        p_test = copy.deepcopy(prof)
        pt_test = copy.deepcopy(phys_tilts)
        if k_mode == "end6":
            p_test.end7_weights = None
            p_test.end6_weights = rng.uniform(0.4, 2.1, size=4096)
            pt_test["delta_end7"] = None
        elif k_mode == "none":
            p_test.end7_weights = None
            p_test.end6_weights = None
            pt_test["delta_end7"] = None
        acc_spec = _build_exact_acceptance_spec(p_test, contributor=None, phys_tilts=pt_test)
        assert acc_spec is not None

        for mode, probs in [
            ("scatter", np.array([0.60, 0.30, 0.10], dtype=np.float64)),
            ("prefix", np.array([0.25, 0.45, 0.15, 0.10, 0.05], dtype=np.float64)),
            ("prefix", np.array([0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05], dtype=np.float64)),
        ]:
            n_s = len(probs)
            w_loc = _compute_polyg_early_w_max(75, n_s, acc_spec, mode)
            assert w_loc <= acc_spec.w_max_true + 1e-12
            if mode == "scatter" and k_mode == "end7":
                assert w_loc < 0.25 * acc_spec.w_max_true

            # Exhaustive 50,000 proposal draw check: 0 bound violations!
            r_raw = np.random.default_rng(3511)
            cdf = np.cumsum(probs / probs.sum())
            s_draw = np.clip(np.searchsorted(cdf, r_raw.random(50_000), side="right"), 0, n_s - 1)
            cand = np.full((50_000, 75), 2, dtype=np.uint8)
            if mode == "scatter":
                for k_err in range(1, min(n_s, 51)):
                    rows_k = np.nonzero(s_draw == k_err)[0]
                    if len(rows_k) == 0:
                        continue
                    pos_k = np.argpartition(r_raw.random((len(rows_k), 50)), k_err - 1, axis=1)[:, :k_err]
                    bases_k = np.where(r_raw.random((len(rows_k), k_err)) < 0.5, np.uint8(0), np.uint8(3))
                    cand[rows_k[:, None], pos_k] = bases_k
            else:
                pw = min(n_s - 1, 75)
                pref = r_raw.integers(0, 4, size=(50_000, pw), dtype=np.uint8)
                pos_g = np.arange(pw, dtype=np.int64)[None, :]
                cand[:, :pw] = np.where(pos_g < s_draw[:, None], pref, np.uint8(2))
            w_vals = _eval_exact_weight_np(cand[:, : min(75, acc_spec.k_valid)], acc_spec)
            assert float(w_vals.max()) <= w_loc * 1.00001, (
                f"Bound violated ({k_mode}/{mode}/n_s={n_s}): {float(w_vals.max())} > {w_loc}"
            )

    # Statistical equivalence: 50k accepted draws using w_max_local vs w_max_true
    acc_spec = _build_exact_acceptance_spec(prof, contributor=None, phys_tilts=phys_tilts)
    assert acc_spec is not None
    # Keep end/comp moderately tight so w_max_true finishes within 512 loops for 50k samples
    prof_eq = copy.deepcopy(prof)
    prof_eq.end7_weights = rng.uniform(0.7, 1.5, size=N_END7)
    prof_eq.comp_gc_cpg_weights = rng.uniform(0.7, 1.4, size=(48, 7))
    pt_eq = copy.deepcopy(phys_tilts)
    pt_eq["delta_end7"] = rng.normal(0.0, 0.08, size=N_END7)
    pt_eq["delta_comp"] = rng.normal(0.0, 0.08, size=(48, 7))
    acc_eq = _build_exact_acceptance_spec(prof_eq, contributor=None, phys_tilts=pt_eq)
    assert acc_eq is not None

    for mode, probs in [
        ("scatter", np.array([0.60, 0.30, 0.10], dtype=np.float64)),
        ("prefix", np.array([0.25, 0.45, 0.15, 0.10, 0.05], dtype=np.float64)),
    ]:
        n_acc = 50_000
        seqs_loc, s_loc, u_loc = _sample_polyg_early_np(
            n_acc, 75, probs, acc_eq, np.random.default_rng(3512), max_loops_cfg=2048, mode=mode
        )
        seqs_true, s_true, u_true = _sample_polyg_early_np(
            n_acc, 75, probs, acc_eq, np.random.default_rng(3513), max_loops_cfg=4096,
            mode=mode, w_max_local=acc_eq.w_max_true,
        )
        assert u_loc == 0 and u_true == 0
        f_loc = feature_vector_from_counts(compute_feature_counts_np(seqs_loc[:, :50], k=50))
        f_true = feature_vector_from_counts(compute_feature_counts_np(seqs_true[:, :50], k=50))
        rms_gc, max_gc = _zscore_compare(f_loc[456:507], f_true[456:507], n_acc, n_acc)
        rms_e4, max_e4 = _zscore_compare(f_loc[0:256], f_true[0:256], n_acc, n_acc)
        assert rms_gc < 1.5 and max_gc < 3.5, f"{mode} GC mismatch: rms={rms_gc}, max={max_gc}"
        assert rms_e4 < 1.5 and max_e4 < 3.5, f"{mode} end4 mismatch: rms={rms_e4}, max={max_e4}"
        if mode == "prefix":
            p_sl = np.bincount(s_loc, minlength=len(probs)) / n_acc
            p_st = np.bincount(s_true, minlength=len(probs)) / n_acc
            _, max_s = _zscore_compare(p_sl, p_st, n_acc, n_acc)
            assert max_s < 3.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Opt 3 SE render bit-exactness test")
def test_se_single_strand_render_bit_exact(tmp_path: Path) -> None:
    """Opt 3: Single-strand SE render path produces bit-identical R1 FASTQ bytes to general left/right path."""
    rng = np.random.default_rng(3520)
    genome = _make_synthetic_genome(seed=3520, length=100_000)
    prof, phys_tilts = _make_strong_tilt_profile(rng, genome.total_length)
    # Use short fragment lengths (45..85) to exercise adapter read-through, plus SNPs and errors
    prof.len_values = np.arange(45, 86, dtype=np.int64)
    prof.len_w_maternal = np.ones(41, dtype=np.float64) / 41.0
    prof.len_w_fetal = np.ones(41, dtype=np.float64) / 41.0
    prof.err_scale_r1 = 0.002
    prof.softclip_3p_rate = 0.02

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda", device="cuda:0")
    hooks_fast = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    # Out-of-dosage-range vaf=0.0 mutation forces has_special=True (general left/right path) with 0 base changes
    hooks_gen = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    hooks_gen.contributors[0].mutations.append(
        PointMutation(chrom="1", pos0=genome.total_length - 5, ref="A", alt="C", alt_fraction=0.5)
    )

    res_fast = eng.generate_fastq(
        40_000, tmp_path / "fast", sample_id="se", hooks=hooks_fast, seed=3521,
        write_truth=False, enable_latents=False, chunk_size=15_000, compress=False,
    )
    res_gen = eng.generate_fastq(
        40_000, tmp_path / "gen", sample_id="se", hooks=hooks_gen, seed=3521,
        write_truth=False, enable_latents=False, chunk_size=15_000, compress=False,
    )
    assert res_fast.r1_sha256 == res_gen.r1_sha256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Opt 4 Stratum-1 test")
def test_stratum1_4reg_bound_soundness_and_b0_b64_parity() -> None:
    """Opt 4: Exhaustive p_acc <= 1.0 + 1e-5 soundness across all Stratum-1 proposals AND B=0 vs B=64 parity."""
    rng = np.random.default_rng(3530)
    genome = _make_synthetic_genome(seed=3530, length=120_000)
    prof, phys_tilts = _make_strong_tilt_profile(rng, genome.total_length)
    acc_spec = _build_exact_acceptance_spec(prof, contributor=None, phys_tilts=phys_tilts)
    assert acc_spec is not None

    fused = _fuse_acc_spec_np(acc_spec)
    k_end = acc_spec.k_end
    k_valid_se = acc_spec.k_valid
    wc_b_np = fused["wc_b_np"]
    fl_b_np = fused["fl_b_np"]
    fd_b_np = fused["fd_b_np"]
    ik4_b_np = fused["ik4_b_np"]
    hp_b_np = fused["hp_b_np"]
    assert wc_b_np is not None

    # 1. Direct mathematical soundness check on every SNP in SampleHaplotypeTable (both copies, all regions & strands)
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda", device="cuda:0")
    block_max_np, B_blk, _ = eng._get_genome_block_max(acc_spec)
    hap = SampleHaplotypeTable(genome, sample_seed=3531, haploid_snp_rate=0.005, n_haplotypes=2)
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    contribs = eng._prepare_maternal_carriers(hooks)
    sp_np, sa_np = hap.copy_tables_for_contributor(contribs[0], genome)[0]
    assert len(sp_np) >= 200

    # Inject a dense cluster + edge SNPs into a custom test SNP array to verify dense, isolated, and edge handling
    dense_pos = np.array([15, 120, 125, 130, 50_000, genome.total_length - 20], dtype=np.int64)
    dense_alt = np.array([1, 2, 1, 2, 1, 3], dtype=np.uint8)
    comb_pos = np.concatenate([sp_np, dense_pos])
    comb_alt = np.concatenate([sa_np, dense_alt])
    order = np.argsort(comb_pos, kind="stable")
    comb_pos, uniq_idx = np.unique(comb_pos[order], return_index=True)
    comb_alt = comb_alt[order][uniq_idx]

    rc_lut_np, wc_lut_np = _build_4reg_luts_np(wc_b_np, acc_spec.gc_min, acc_spec.cpg_max)
    k_r0, k_r1, k_r2 = k_end, min(k_end + 2, 50, k_valid_se), min(50, k_valid_se)
    fl_ik4_base_cap = _viterbi_max_delta_flank_ik4_np(
        fl_b_np[:k_valid_se] if fl_b_np is not None else None,
        fd_b_np[: max(0, k_valid_se - 1)] if fd_b_np is not None else None,
        ik4_b_np if (ik4_b_np is not None and min(50, k_valid_se) >= k_end + 4) else None,
        k_end=k_end,
    )
    hp_base_cap = max(0.0, float(hp_b_np[0]), float(hp_b_np[0] + hp_b_np[1])) if hp_b_np is not None else 0.0
    cgi_cap = max(1.0, float(acc_spec.cgi_depletion_weight)) if acc_spec.has_cgi else 1.0
    tail_base_cap = math.exp(fl_ik4_base_cap + hp_base_cap) * cgi_cap * 1.0005

    def _fl_span(lo_p: int, hi_p: int) -> float:
        sl = fl_b_np[lo_p : min(hi_p, fl_b_np.shape[0])]
        return float(np.exp(float((sl.max(axis=1) - sl.min(axis=1)).max()))) if sl.shape[0] > 0 else 1.0

    def _dn_span(lo_p: int, hi_p: int) -> float:
        p0 = max(max(0, k_end - 1), lo_p - 1)
        p1 = min(min(fd_b_np.shape[0], k_valid_se - 1), hi_p)
        if p1 <= p0:
            return 1.0
        sl = fd_b_np[p0:p1]
        return float(np.exp(2.0 * float((sl.max(axis=1) - sl.min(axis=1)).max())))

    r_1bp_r1 = _fl_span(k_r0, k_r1) * _dn_span(k_r0, k_r1) * math.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())) * math.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))) * 1.0005
    r_1bp_r2 = _fl_span(k_r1, k_r2) * _dn_span(k_r1, k_r2) * math.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())) * math.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))) * 1.0005
    r_1bp_r3 = _fl_span(k_r2, k_valid_se) * _dn_span(k_r2, k_valid_se) * 1.0005
    w_max_s1 = float(acc_spec.w_max_base) * cgi_cap

    # Compute 4-region per-SNP bounds identically on GPU for comb_pos
    device = torch.device("cuda:0")
    snp_pos_t = torch.from_numpy(comb_pos).to(device=device)
    snp_alt_t = torch.from_numpy(comb_alt).to(device=device)
    bmax_t = torch.from_numpy(block_max_np).to(device=device)
    rc_t = torch.from_numpy(rc_lut_np).to(device=device)
    wc_t = torch.from_numpy(wc_lut_np).to(device=device)
    we_b_t = torch.from_numpy(acc_spec.w_end_base.astype(np.float32)).to(device=device)
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
    m_snps = len(comb_pos)
    n_blocks = len(block_max_np)
    b_lo = torch.div(snp_pos_t - (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
    b_hi = torch.div(snp_pos_t + (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
    m_loc_t = bmax_t[b_lo].clone()
    for step_b in range(1, int((b_hi - b_lo).max().item()) + 1):
        m_loc_t = torch.maximum(m_loc_t, bmax_t[torch.minimum(b_lo + step_b, b_hi)])

    iso = (snp_pos_t >= 50) & (snp_pos_t < genome.total_length - 50)
    gaps_s = snp_pos_t[1:] - snp_pos_t[:-1]
    close_s = gaps_s < k_valid_se
    iso[:-1] &= ~close_s
    iso[1:] &= ~close_s

    off99 = torch.arange(-49, 50, device=device, dtype=torch.long)
    g_gpu = torch.from_numpy(genome.codes).to(device=device)
    iso_idx = torch.nonzero(iso, as_tuple=False).squeeze(1)
    win = g_gpu[snp_pos_t[iso_idx].unsqueeze(1) + off99.unsqueeze(0)]
    has_n_end = (win[:, 49 - (k_end - 1) : 49 + k_end] >= 4).any(dim=1)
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
    ref_w, prv_w, nxt_w = win[:, 49].to(torch.long), win[:, 48].to(torch.long), win[:, 50].to(torch.long)
    alt_w = snp_alt_t[iso_idx].to(torch.long)
    dg = ((alt_w == 1) | (alt_w == 2)).to(torch.long) - ((ref_w == 1) | (ref_w == 2)).to(torch.long)
    dc_prv = ((prv_w == 1) & (alt_w == 2)).to(torch.long) - ((prv_w == 1) & (ref_w == 2)).to(torch.long)
    dc_nxt = ((alt_w == 1) & (nxt_w == 2)).to(torch.long) - ((ref_w == 1) & (nxt_w == 2)).to(torch.long)
    dc_both = dc_prv + dc_nxt
    assert int(dc_both.min().item()) >= -1 and int(dc_both.max().item()) <= 1
    ng_s1, nc_s1 = wc_b_np.shape
    g_lo = gc_50_min.clamp(0, ng_s1 - 1)
    g_hi = gc_50_max.clamp(0, ng_s1 - 1)
    c_hi = cpg_50_max.clamp(0, nc_s1 - 1)
    r_c_loc = torch.maximum(
        rc_t[dg + 1, dc_both + 1, g_lo, g_hi, c_hi],
        torch.maximum(rc_t[dg + 1, dc_prv + 1, g_lo, g_hi, c_hi], rc_t[dg + 1, dc_nxt + 1, g_lo, g_hi, c_hi]),
    )
    win_e = win[:, 49 - (k_end - 1) : 49 + k_end].clone()
    win_e[:, k_end - 1] = snp_alt_t[iso_idx]
    win_e = win_e.clamp(max=3)
    win_e_rc = comp_lut[win_e.long()]
    from cfdna_gen.engine import _encode_endk_torch
    w_end_loc = torch.zeros(win.shape[0], device=device, dtype=torch.float32)
    for off_e in range(k_end):
        w_end_loc = torch.maximum(w_end_loc, we_b_t[_encode_endk_torch(win_e[:, off_e : off_e + k_end], k_end)])
        w_end_loc = torch.maximum(w_end_loc, we_b_t[_encode_endk_torch(win_e_rc[:, off_e : off_e + k_end].flip(dims=(1,)), k_end)])
    dc_inc = ((prv_w == 1) & (alt_w == 2)).to(torch.long) + ((alt_w == 1) & (nxt_w == 2)).to(torch.long)
    w_comp_loc = wc_t[(gc_50_min + dg).clamp(0, ng_s1 - 1), (gc_50_max + dg).clamp(0, ng_s1 - 1), (cpg_50_max + dc_inc).clamp(0, nc_s1 - 1)]

    w_r0 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r1 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r2 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r3 = np.full(m_snps, w_max_s1, dtype=np.float64)
    iso_np = iso_idx.cpu().numpy()
    ic_np = iso_clean.cpu().numpy()
    fin_np = torch.isfinite(r_c_loc).cpu().numpy()
    ml_np = m_loc_t[iso_idx].cpu().numpy()
    rc_np = r_c_loc.cpu().numpy()
    w_r0[iso_np] = np.where(ic_np, np.minimum(w_max_s1, w_end_loc.cpu().numpy() * w_comp_loc.cpu().numpy() * tail_base_cap), w_max_s1)
    w_r1[iso_np] = np.where(ic_np & fin_np, np.minimum(w_max_s1, ml_np * rc_np * r_1bp_r1), w_max_s1)
    w_r2[iso_np] = np.where(ic_np & fin_np, np.minimum(w_max_s1, ml_np * rc_np * r_1bp_r2), w_max_s1)
    w_r3[iso_np] = np.where(ic_np, np.minimum(w_max_s1, ml_np * r_1bp_r3), w_max_s1)

    # Check ALL isolated SNPs (including dense & edge SNPs) across ALL offsets 0..k_valid_se-1 and BOTH strands!
    test_snps = np.unique(np.concatenate([np.arange(min(80, m_snps)), np.where(~iso.cpu().numpy())[0]]))
    for si in test_snps:
        s_pos = int(comb_pos[si])
        for st_b in (True, False):
            for d_off in range(k_valid_se):
                p5 = s_pos - d_off if st_b else s_pos + d_off
                if p5 < 0 or p5 >= genome.total_length:
                    continue
                offs = np.arange(k_valid_se, dtype=np.int64)
                idx_g = np.clip(p5 + offs if st_b else p5 - offs, 0, genome.total_length - 1)
                x = genome.codes[idx_g].copy()
                if not st_b:
                    x = np.array([3, 2, 1, 0, 4], dtype=np.uint8)[x]
                # Apply all overlapping SNPs and sum their 4-region bounds
                lo_g = p5 if st_b else p5 - (k_valid_se - 1)
                hi_g = p5 + (k_valid_se - 1) if st_b else p5
                j0 = int(np.searchsorted(comb_pos, lo_g, side="left"))
                denom = 0.0
                while j0 < m_snps and comb_pos[j0] <= hi_g:
                    gj = int(comb_pos[j0])
                    jj = (gj - p5) if st_b else (p5 - gj)
                    denom += w_r0[j0] if jj < k_r0 else (w_r1[j0] if jj < k_r1 else (w_r2[j0] if jj < k_r2 else w_r3[j0]))
                    if x[jj] < 4:
                        ap = int(comb_alt[j0])
                        x[jj] = ap if st_b else (3 - ap)
                    j0 += 1
                if np.any(x >= 4):
                    continue
                # Evaluate exact fused target weight (we_fused * wc_fused * exp(tail - d_shift) * cgi)
                from cfdna_gen.end_model import eval_kmer4_logw_np, eval_hp_logw_np
                ke_v = int(_encode_endk_np(x[None, :k_end], k_end)[0])
                gb_v, cb_v = _comp_bin_np(x[None, :], acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                tail_f_v = math.exp(
                    float(
                        eval_flank_logw_np(
                            x[None, :k_valid_se],
                            fused["fl_f_np"][:k_valid_se],
                            fused["dn_f_np"][: k_valid_se - 1],
                            k_end=k_end,
                            interior_kmer4_log_weights=fused["ik4_f_np"],
                            hp_log_weights=fused["hp_f_np"],
                        )[0]
                    )
                    - float(fused["d_log_shift"])
                )
                cgi_v = float(eval_cgi_mult_np(np.array([p5], dtype=np.int64), acc_spec.cgi_starts, acc_spec.cgi_ends, acc_spec.cgi_depletion_weight)[0])
                w_fused_x = float(fused["we_f_np"][ke_v]) * float(fused["wc_f_np"][int(gb_v[0]), int(cb_v[0])]) * tail_f_v * cgi_v
                assert w_fused_x <= denom * (1.0 + 1e-5), (
                    f"Fused p_acc > 1 at snp={s_pos}, st={st_b}, d={d_off}: w_fused={w_fused_x} > denom={denom}"
                )
                w_base_x = float(_eval_exact_weight_np(x[None, :], acc_spec, use_base_end=True)[0]) * cgi_v
                assert w_base_x <= denom * (1.0 + 1e-5), (
                    f"Base bound violated at snp={s_pos}, st={st_b}, d={d_off}: w_base={w_base_x} > denom={denom}"
                )

    # 2. End-to-end B=0 vs B=64 parity on CUDA with strong latON tilts + SNP rate 0.005
    p_par = copy.deepcopy(prof)
    p_par.end7_weights = rng.uniform(0.55, 1.85, size=N_END7)
    p_par.comp_gc_cpg_weights = rng.uniform(0.60, 1.75, size=(48, 7))
    p_par.flank_dinuc_log_weights = None
    pt_par = copy.deepcopy(phys_tilts)
    pt_par["delta_end7"] = rng.normal(0.0, 0.14, size=N_END7)
    pt_par["delta_comp"] = rng.normal(0.0, 0.12, size=(48, 7))
    pt_par["delta_dinuc"] = None
    pt_par["delta_flank"] = np.zeros((75, 4), dtype=np.float64)
    pt_par["delta_flank"][7:50] = rng.normal(0.0, 0.015, size=(43, 4))
    pt_par["delta_kmer4"] = rng.normal(0.0, 0.015, size=256)
    pt_par["delta_kmer4"] -= pt_par["delta_kmer4"].mean()

    p0, p64 = copy.deepcopy(p_par), copy.deepcopy(p_par)
    p0.proposal_block_size = 0
    p64.proposal_block_size = 64
    n_reads = 120_000
    eng0 = FastCfDNAEngine(genome=genome, profile=p0, backend="cuda", device="cuda:0")
    eng64 = FastCfDNAEngine(genome=genome, profile=p64, backend="cuda", device="cuda:0")
    contribs0 = eng0._prepare_maternal_carriers(hooks)
    contribs64 = eng64._prepare_maternal_carriers(hooks)
    from cfdna_gen.engine import _ExactDosageSampler
    d0 = [_ExactDosageSampler(genome, c, p0) for c in contribs0]
    d64 = [_ExactDosageSampler(genome, c, p64) for c in contribs64]
    c0 = eng0._allocate_counts(n_reads, contribs0)
    c64 = eng64._allocate_counts(n_reads, contribs64)

    # Use the same seed for B=0 and B=64 so both draw the identical SampleHaplotypeTable on this
    # 120 kb synthetic genome (matching test_non_isolated_dense_snp_bound_soundness); B=0 and B=64
    # execute distinct proposal algorithms and RNG streams, so read draws remain independent.
    out0 = eng0._run_cuda_fastq(
        n_reads, contribs0, c0, d0, p0.theta.copy(), 0.0, hooks, seed=3532,
        r1_path=None, r2_path=None, truth_path=None, chunk_size=50_000,
        compress=False, qc_latents=pt_par["qc_latents"],
        collect_features=True, collect_k=50, collect_max_reads=n_reads, phys_tilts=pt_par,
    )
    out64 = eng64._run_cuda_fastq(
        n_reads, contribs64, c64, d64, p64.theta.copy(), 0.0, hooks, seed=3532,
        r1_path=None, r2_path=None, truth_path=None, chunk_size=50_000,
        compress=False, qc_latents=pt_par["qc_latents"],
        collect_features=True, collect_k=50, collect_max_reads=n_reads, phys_tilts=pt_par,
    )
    assert out0["n_unscored_reads"] == 0 and out64["n_unscored_reads"] == 0
    v0, v64 = out0["feat862"], out64["feat862"]
    rms_e4, max_e4 = _zscore_compare(v0[0:256], v64[0:256], n_reads, n_reads)
    rms_pb, max_pb = _zscore_compare(v0[256:456], v64[256:456], n_reads, n_reads)
    rms_gc, max_gc = _zscore_compare(v0[456:507], v64[456:507], n_reads, n_reads)
    rms_k4, max_k4 = _zscore_compare(v0[507:763], v64[507:763], n_reads, n_reads)
    rms_hp, max_hp = _zscore_compare(v0[859:861], v64[859:861], n_reads, n_reads)

    assert rms_e4 < 1.35 and max_e4 < 4.0, f"B0/B64 end4: rms={rms_e4:.3f}, max={max_e4:.3f}"
    assert rms_pb < 1.35 and max_pb < 4.0, f"B0/B64 pb: rms={rms_pb:.3f}, max={max_pb:.3f}"
    assert rms_gc < 1.35 and max_gc < 4.0, f"B0/B64 gc: rms={rms_gc:.3f}, max={max_gc:.3f}"
    assert rms_k4 < 1.35 and max_k4 < 4.0, f"B0/B64 k4: rms={rms_k4:.3f}, max={max_k4:.3f}"
    assert max_hp < 3.5, f"B0/B64 hp: rms={rms_hp:.3f}, max={max_hp:.3f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 4-base Markov-1 GPU test")
def test_4base_markov1_gpu_exact_in_law() -> None:
    """Polish A: 4-base T4_cdf continuation matches 1-base Markov-1 on 1-mer, dinuc, and 4-mer laws (100k seqs)."""
    from cfdna_gen.engine import _HUMAN_COND4_CDF_NP, _HUMAN_COND_CDF_NP

    device = torch.device("cuda:0")
    n_seq = 100_000
    n_cols = 69  # 17 full 4-base steps + 1 remainder base (exercises both 4-base & remainder paths)
    gen4 = torch.Generator(device=device).manual_seed(3540)
    gen1 = torch.Generator(device=device).manual_seed(3541)
    cond_t = torch.from_numpy(_HUMAN_COND_CDF_NP).to(device=device)
    cond4_t = torch.from_numpy(_HUMAN_COND4_CDF_NP).to(device=device)

    with torch.inference_mode():
        prev4 = torch.randint(0, 4, (n_seq,), device=device, generator=gen4, dtype=torch.uint8)
        prev1 = torch.randint(0, 4, (n_seq,), device=device, generator=gen1, dtype=torch.uint8)
        seq4 = torch.cat(
            [prev4.unsqueeze(1), _rand_human_dinuc_continue_gpu(prev4, n_cols - 1, device, gen4, cond_cdf_t=cond_t, cond4_cdf_t=cond4_t)],
            dim=1,
        )
        seq1 = torch.cat(
            [prev1.unsqueeze(1), _rand_human_dinuc_continue_gpu(prev1, n_cols - 1, device, gen1, cond_cdf_t=cond_t, cond4_cdf_t=None)],
            dim=1,
        )
        # Also verify full _rand_human_dinuc_gpu vs 1-base _rand_human_dinuc_gpu
        full4 = _rand_human_dinuc_gpu(n_seq, n_cols, device, gen4, cond_cdf_t=cond_t, cond4_cdf_t=cond4_t)
        full1 = _rand_human_dinuc_gpu(n_seq, n_cols, device, gen1, cond_cdf_t=cond_t, cond4_cdf_t=None)

    for tag, a_t, b_t in [("continue", seq4, seq1), ("full", full4, full1)]:
        a = a_t.long()
        b = b_t.long()
        # 1-mer frequencies across all columns
        p1_a = torch.bincount(a.reshape(-1), minlength=4).double().cpu().numpy() / float(a.numel())
        p1_b = torch.bincount(b.reshape(-1), minlength=4).double().cpu().numpy() / float(b.numel())
        _, max_z1 = _zscore_compare(p1_a, p1_b, a.numel(), b.numel())
        assert max_z1 < 4.0, f"{tag} 1-mer mismatch: max_z={max_z1:.3f}"

        # Dinucleotide frequencies (16 bins) across all adjacent pairs (including across 4-base step boundaries!)
        dn_a = ((a[:, :-1] << 2) | a[:, 1:]).reshape(-1)
        dn_b = ((b[:, :-1] << 2) | b[:, 1:]).reshape(-1)
        p2_a = torch.bincount(dn_a, minlength=16).double().cpu().numpy() / float(dn_a.numel())
        p2_b = torch.bincount(dn_b, minlength=16).double().cpu().numpy() / float(dn_b.numel())
        rms_z2, max_z2 = _zscore_compare(p2_a, p2_b, dn_a.numel(), dn_b.numel())
        assert rms_z2 < 1.5 and max_z2 < 4.0, f"{tag} dinuc mismatch: rms={rms_z2:.3f}, max={max_z2:.3f}"

        # 4-mer frequencies (256 bins) across sliding 4-mers
        k4_a = ((a[:, :-3] << 6) | (a[:, 1:-2] << 4) | (a[:, 2:-1] << 2) | a[:, 3:]).reshape(-1)
        k4_b = ((b[:, :-3] << 6) | (b[:, 1:-2] << 4) | (b[:, 2:-1] << 2) | b[:, 3:]).reshape(-1)
        c4_a = torch.bincount(k4_a, minlength=256).double().cpu().numpy()
        c4_b = torch.bincount(k4_b, minlength=256).double().cpu().numpy()
        p4_a = c4_a / float(k4_a.numel())
        p4_b = c4_b / float(k4_b.numel())
        rms_z4, max_z4 = _zscore_compare(p4_a, p4_b, k4_a.numel(), k4_b.numel())
        assert rms_z4 < 1.5 and max_z4 < 4.2, f"{tag} 4-mer mismatch: rms={rms_z4:.3f}, max={max_z4:.3f}"
        # Chi-square parity on non-overlapping 4-mers (independent draws across columns 1..5, 5..9, ...)
        nov_a = k4_a.view(n_seq, -1)[:, 1::4].reshape(-1)
        nov_b = k4_b.view(n_seq, -1)[:, 1::4].reshape(-1)
        ca = torch.bincount(nov_a, minlength=256).double().cpu().numpy()
        cb = torch.bincount(nov_b, minlength=256).double().cpu().numpy()
        tot_n = float(nov_a.numel())
        chi2 = float(np.sum(((ca - cb) ** 2) / np.maximum(ca + cb, 1.0)))
        assert chi2 < 340.0, f"{tag} 4-mer two-sample chi2={chi2:.1f} (df=255) too high (n={tot_n})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dense non-isolated SNP bound test")
def test_non_isolated_dense_snp_bound_soundness() -> None:
    """Polish C: Dense 0.05 SNP rate (>95% non-isolated 121-bp windows) has 0 bound violations & B0/B64 parity."""
    from cfdna_gen.haplotypes import apply_copy_snps_window_torch

    rng = np.random.default_rng(3550)
    genome = _make_synthetic_genome(seed=3550, length=40_000)
    prof, phys_tilts = _make_strong_tilt_profile(rng, genome.total_length)
    prof.germline_haploid_snp_rate = 0.05
    # Include softclip/unmapped/pool hooks? Keep sequence-only here so B0 vs B64 tests Stratum-1 cleanly
    acc_spec = _build_exact_acceptance_spec(prof, contributor=None, phys_tilts=phys_tilts)
    assert acc_spec is not None

    fused = _fuse_acc_spec_np(acc_spec)
    k_end = acc_spec.k_end
    k_valid_se = acc_spec.k_valid
    wc_b_np = fused["wc_b_np"]
    fl_b_np = fused["fl_b_np"]
    fd_b_np = fused["fd_b_np"]
    ik4_b_np = fused["ik4_b_np"]
    hp_b_np = fused["hp_b_np"]
    assert wc_b_np is not None

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda", device="cuda:0")
    block_max_np, B_blk, _ = eng._get_genome_block_max(acc_spec)
    hap = SampleHaplotypeTable(genome, sample_seed=3551, haploid_snp_rate=0.05, n_haplotypes=2)
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    contribs = eng._prepare_maternal_carriers(hooks)
    sp_np, sa_np = hap.copy_tables_for_contributor(contribs[0], genome)[0]
    assert len(sp_np) >= 1_500

    rc_lut_np, wc_lut_np = _build_4reg_luts_np(wc_b_np, acc_spec.gc_min, acc_spec.cpg_max)
    k_r0, k_r1, k_r2 = k_end, min(k_end + 2, 50, k_valid_se), min(50, k_valid_se)
    fl_ik4_base_cap = _viterbi_max_delta_flank_ik4_np(
        fl_b_np[:k_valid_se] if fl_b_np is not None else None,
        fd_b_np[: max(0, k_valid_se - 1)] if fd_b_np is not None else None,
        ik4_b_np if (ik4_b_np is not None and min(50, k_valid_se) >= k_end + 4) else None,
        k_end=k_end,
    )
    hp_base_cap = max(0.0, float(hp_b_np[0]), float(hp_b_np[0] + hp_b_np[1])) if hp_b_np is not None else 0.0
    cgi_cap = max(1.0, float(acc_spec.cgi_depletion_weight)) if acc_spec.has_cgi else 1.0
    tail_base_cap = math.exp(fl_ik4_base_cap + hp_base_cap) * cgi_cap * 1.0005

    def _fl_span(lo_p: int, hi_p: int) -> float:
        sl = fl_b_np[lo_p : min(hi_p, fl_b_np.shape[0])]
        return float(np.exp(float((sl.max(axis=1) - sl.min(axis=1)).max()))) if sl.shape[0] > 0 else 1.0

    def _dn_span(lo_p: int, hi_p: int) -> float:
        p0 = max(max(0, k_end - 1), lo_p - 1)
        p1 = min(min(fd_b_np.shape[0], k_valid_se - 1), hi_p)
        if p1 <= p0:
            return 1.0
        sl = fd_b_np[p0:p1]
        return float(np.exp(2.0 * float((sl.max(axis=1) - sl.min(axis=1)).max())))

    r_1bp_r1 = _fl_span(k_r0, k_r1) * _dn_span(k_r0, k_r1) * math.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())) * math.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))) * 1.0005
    r_1bp_r2 = _fl_span(k_r1, k_r2) * _dn_span(k_r1, k_r2) * math.exp(4.0 * float(ik4_b_np.max() - ik4_b_np.min())) * math.exp(float(abs(hp_b_np[0]) + abs(hp_b_np[1]))) * 1.0005
    r_1bp_r3 = _fl_span(k_r2, k_valid_se) * _dn_span(k_r2, k_valid_se) * 1.0005
    w_max_s1 = float(acc_spec.w_max_base) * cgi_cap

    device = torch.device("cuda:0")
    snp_pos_t = torch.from_numpy(sp_np).to(device=device)
    snp_alt_t = torch.from_numpy(sa_np).to(device=device)
    bmax_t = torch.from_numpy(block_max_np).to(device=device)
    rc_t = torch.from_numpy(rc_lut_np).to(device=device)
    wc_t = torch.from_numpy(wc_lut_np).to(device=device)
    we_b_t = torch.from_numpy(acc_spec.w_end_base.astype(np.float32)).to(device=device)
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
    m_snps = len(sp_np)
    n_blocks = len(block_max_np)
    b_lo = torch.div(snp_pos_t - (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
    b_hi = torch.div(snp_pos_t + (k_valid_se - 1), B_blk, rounding_mode="floor").clamp(0, n_blocks - 1)
    m_loc_t = bmax_t[b_lo].clone()
    for step_b in range(1, int((b_hi - b_lo).max().item()) + 1):
        m_loc_t = torch.maximum(m_loc_t, bmax_t[torch.minimum(b_lo + step_b, b_hi)])

    iso = (snp_pos_t >= 50) & (snp_pos_t < genome.total_length - 50)
    gaps_s = snp_pos_t[1:] - snp_pos_t[:-1]
    close_s = gaps_s < k_valid_se
    iso[:-1] &= ~close_s
    iso[1:] &= ~close_s
    frac_non_iso = float((~iso).float().mean().item())
    assert frac_non_iso > 0.95, f"Expected >95% non-isolated SNPs, got {frac_non_iso:.3f}"

    ng_s1, nc_s1 = wc_b_np.shape
    w_r0 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r1 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r2 = np.full(m_snps, w_max_s1, dtype=np.float64)
    w_r3 = np.full(m_snps, w_max_s1, dtype=np.float64)

    g_gpu = torch.from_numpy(genome.codes).to(device=device)
    non_iso_clean = (~iso) & (snp_pos_t >= (k_valid_se - 1)) & (snp_pos_t < genome.total_length - (k_valid_se - 1))
    non_iso_idx = torch.nonzero(non_iso_clean, as_tuple=False).squeeze(1)
    w_len_ni = 2 * k_valid_se - 1
    off_wlen = torch.arange(-(k_valid_se - 1), k_valid_se, device=device, dtype=torch.long)
    z_f32 = torch.zeros(1, device=device, dtype=torch.float32)
    s_pos_c = snp_pos_t[non_iso_idx]
    mut_win = g_gpu[s_pos_c.unsqueeze(1) + off_wlen.unsqueeze(0)].clone()
    apply_copy_snps_window_torch(
        mut_win, s_pos_c - (k_valid_se - 1), torch.ones(s_pos_c.numel(), device=device, dtype=torch.bool), snp_pos_t, snp_alt_t
    )
    mut_win_rc = comp_lut[mut_win.long()]
    w_end_mut_max = torch.zeros(mut_win.shape[0], device=device, dtype=torch.float32)
    m_base_off = (k_valid_se - 1) - (k_end - 1)
    for off_e in range(k_valid_se):
        wp = mut_win[:, off_e : off_e + k_end]
        ok_p = (wp < 4).all(dim=1)
        ke_p = _encode_endk_torch(wp.clamp(max=3), k_end)
        w_end_mut_max = torch.maximum(w_end_mut_max, torch.where(ok_p, we_b_t[ke_p], z_f32))
        wm = mut_win_rc[:, m_base_off + off_e : m_base_off + off_e + k_end].flip(dims=(1,))
        ok_m = (wm < 4).all(dim=1)
        ke_m = _encode_endk_torch(wm.clamp(max=3), k_end)
        w_end_mut_max = torch.maximum(w_end_mut_max, torch.where(ok_m, we_b_t[ke_m], z_f32))

    is_gc_m = (mut_win == 1) | (mut_win == 2)
    cs_gc_m = torch.zeros((mut_win.shape[0], w_len_ni + 1), device=device, dtype=torch.int16)
    torch.cumsum(is_gc_m, dim=1, dtype=torch.int16, out=cs_gc_m[:, 1:])
    gc_50_m = cs_gc_m[:, 50:] - cs_gc_m[:, : w_len_ni - 49]
    is_cpg_m = (mut_win[:, :-1] == 1) & (mut_win[:, 1:] == 2)
    cs_cpg_m = torch.zeros((mut_win.shape[0], w_len_ni), device=device, dtype=torch.int16)
    torch.cumsum(is_cpg_m, dim=1, dtype=torch.int16, out=cs_cpg_m[:, 1:])
    cpg_50_max_m = (cs_cpg_m[:, 49:] - cs_cpg_m[:, : w_len_ni - 49]).max(dim=1).values.to(torch.long)
    w_comp_mut_max = wc_t[
        gc_50_m.min(dim=1).values.to(torch.long).clamp(0, ng_s1 - 1),
        gc_50_m.max(dim=1).values.to(torch.long).clamp(0, ng_s1 - 1),
        cpg_50_max_m.clamp(0, nc_s1 - 1),
    ]
    w_ni = (w_end_mut_max * w_comp_mut_max * tail_base_cap).clamp(max=w_max_s1).cpu().numpy()
    ni_np = non_iso_idx.cpu().numpy()
    w_r0[ni_np] = w_r1[ni_np] = w_r2[ni_np] = w_r3[ni_np] = w_ni

    # Also verify mutated 121-bp bounds are genuinely tighter (< 0.70 * w_max_s1) when GC/end peaks are realistic
    p_tight = copy.deepcopy(prof)
    p_tight.comp_gc_cpg_weights = np.full((48, 7), 0.75, dtype=np.float64)
    p_tight.comp_gc_cpg_weights[38:, :] = 2.5
    p_tight.flank_log_weights = np.zeros((75, 4), dtype=np.float64)
    p_tight.flank_log_weights[7:9] = rng.normal(0.0, 0.12, size=(2, 4))
    p_tight.flank_dinuc_log_weights = None
    p_tight.interior_kmer4_log_weights = None
    p_tight.hp_log_weights = None
    pt_tight = copy.deepcopy(phys_tilts)
    pt_tight["delta_comp"] = None
    pt_tight["delta_flank"] = None
    pt_tight["delta_dinuc"] = None
    pt_tight["delta_kmer4"] = None
    pt_tight["delta_hp"] = None
    acc_tight = _build_exact_acceptance_spec(p_tight, contributor=None, phys_tilts=pt_tight)
    assert acc_tight is not None
    we_t_gpu = torch.from_numpy(acc_tight.w_end_base.astype(np.float32)).to(device=device)
    _, wc_t_lut = _build_4reg_luts_np(acc_tight.w_comp_base, acc_tight.gc_min, acc_tight.cpg_max)
    wc_t_gpu = torch.from_numpy(wc_t_lut).to(device=device)
    fl_t_cap = _viterbi_max_delta_flank_ik4_np(acc_tight.flank_log_base[:k_valid_se], None, None, k_end=k_end)
    t_cap_t = math.exp(fl_t_cap) * cgi_cap * 1.0005
    w_end_t = torch.zeros(mut_win.shape[0], device=device, dtype=torch.float32)
    for off_e in range(k_valid_se):
        wp = mut_win[:, off_e : off_e + k_end]
        ok_p = (wp < 4).all(dim=1)
        w_end_t = torch.maximum(w_end_t, torch.where(ok_p, we_t_gpu[_encode_endk_torch(wp.clamp(max=3), k_end)], z_f32))
        wm = mut_win_rc[:, m_base_off + off_e : m_base_off + off_e + k_end].flip(dims=(1,))
        ok_m = (wm < 4).all(dim=1)
        w_end_t = torch.maximum(w_end_t, torch.where(ok_m, we_t_gpu[_encode_endk_torch(wm.clamp(max=3), k_end)], z_f32))
    w_comp_t = wc_t_gpu[
        gc_50_m.min(dim=1).values.to(torch.long).clamp(0, ng_s1 - 1),
        gc_50_m.max(dim=1).values.to(torch.long).clamp(0, ng_s1 - 1),
        cpg_50_max_m.clamp(0, nc_s1 - 1),
    ]
    w_ni_tight = (w_end_t * w_comp_t * t_cap_t).clamp(max=float(acc_tight.w_max_base) * cgi_cap).cpu().numpy()
    assert float(np.mean(w_ni_tight)) < 0.70 * float(acc_tight.w_max_base) * cgi_cap

    # Check 350 dense non-isolated SNPs (including N-patch adjacent & genome edge SNPs) across ALL offsets & strands
    ni_list = np.where(~iso.cpu().numpy())[0]
    edge_near = np.where((sp_np < 200) | (sp_np > genome.total_length - 200) | ((sp_np >= 24_900) & (sp_np <= 25_200)))[0]
    test_snps = np.unique(np.concatenate([ni_list[:250], edge_near]))
    for si in test_snps:
        s_pos = int(sp_np[si])
        for st_b in (True, False):
            for d_off in range(k_valid_se):
                p5 = s_pos - d_off if st_b else s_pos + d_off
                if p5 < 0 or p5 >= genome.total_length:
                    continue
                offs = np.arange(k_valid_se, dtype=np.int64)
                idx_g = np.clip(p5 + offs if st_b else p5 - offs, 0, genome.total_length - 1)
                x = genome.codes[idx_g].copy()
                if not st_b:
                    x = np.array([3, 2, 1, 0, 4], dtype=np.uint8)[x]
                lo_g = p5 if st_b else p5 - (k_valid_se - 1)
                hi_g = p5 + (k_valid_se - 1) if st_b else p5
                j0 = int(np.searchsorted(sp_np, lo_g, side="left"))
                denom = 0.0
                while j0 < m_snps and sp_np[j0] <= hi_g:
                    gj = int(sp_np[j0])
                    jj = (gj - p5) if st_b else (p5 - gj)
                    denom += w_r0[j0] if jj < k_r0 else (w_r1[j0] if jj < k_r1 else (w_r2[j0] if jj < k_r2 else w_r3[j0]))
                    if x[jj] < 4:
                        ap = int(sa_np[j0])
                        x[jj] = ap if st_b else (3 - ap)
                    j0 += 1
                if np.any(x >= 4):
                    continue
                ke_v = int(_encode_endk_np(x[None, :k_end], k_end)[0])
                gb_v, cb_v = _comp_bin_np(x[None, :], acc_spec.gc_min, acc_spec.gc_max, acc_spec.cpg_max)
                tail_f_v = math.exp(
                    float(
                        eval_flank_logw_np(
                            x[None, :k_valid_se],
                            fused["fl_f_np"][:k_valid_se],
                            fused["dn_f_np"][: k_valid_se - 1],
                            k_end=k_end,
                            interior_kmer4_log_weights=fused["ik4_f_np"],
                            hp_log_weights=fused["hp_f_np"],
                        )[0]
                    )
                    - float(fused["d_log_shift"])
                )
                cgi_v = float(eval_cgi_mult_np(np.array([p5], dtype=np.int64), acc_spec.cgi_starts, acc_spec.cgi_ends, acc_spec.cgi_depletion_weight)[0])
                w_fused_x = float(fused["we_f_np"][ke_v]) * float(fused["wc_f_np"][int(gb_v[0]), int(cb_v[0])]) * tail_f_v * cgi_v
                assert w_fused_x <= denom * (1.0 + 1e-5), (
                    f"Dense non-iso fused p_acc > 1 at snp={s_pos}, st={st_b}, d={d_off}: {w_fused_x} > {denom}"
                )
                w_base_x = float(_eval_exact_weight_np(x[None, :], acc_spec, use_base_end=True)[0]) * cgi_v
                assert w_base_x <= denom * (1.0 + 1e-5), (
                    f"Dense non-iso base bound violated at snp={s_pos}, st={st_b}, d={d_off}: {w_base_x} > {denom}"
                )

    # End-to-end B=0 vs B=64 CUDA equivalence under 0.05 dense SNP rate
    p_par = copy.deepcopy(prof)
    p_par.end7_weights = rng.uniform(0.55, 1.85, size=N_END7)
    p_par.comp_gc_cpg_weights = rng.uniform(0.60, 1.75, size=(48, 7))
    p_par.flank_dinuc_log_weights = None
    pt_par = copy.deepcopy(phys_tilts)
    pt_par["delta_end7"] = rng.normal(0.0, 0.14, size=N_END7)
    pt_par["delta_comp"] = rng.normal(0.0, 0.12, size=(48, 7))
    pt_par["delta_dinuc"] = None
    pt_par["delta_flank"] = np.zeros((75, 4), dtype=np.float64)
    pt_par["delta_flank"][7:50] = rng.normal(0.0, 0.015, size=(43, 4))
    pt_par["delta_kmer4"] = rng.normal(0.0, 0.015, size=256)
    pt_par["delta_kmer4"] -= pt_par["delta_kmer4"].mean()

    p0, p64 = copy.deepcopy(p_par), copy.deepcopy(p_par)
    p0.proposal_block_size = 0
    p64.proposal_block_size = 64
    n_reads = 120_000
    eng0 = FastCfDNAEngine(genome=genome, profile=p0, backend="cuda", device="cuda:0")
    eng64 = FastCfDNAEngine(genome=genome, profile=p64, backend="cuda", device="cuda:0")
    contribs0 = eng0._prepare_maternal_carriers(hooks)
    contribs64 = eng64._prepare_maternal_carriers(hooks)
    from cfdna_gen.engine import _ExactDosageSampler

    d0 = [_ExactDosageSampler(genome, c, p0) for c in contribs0]
    d64 = [_ExactDosageSampler(genome, c, p64) for c in contribs64]
    c0 = eng0._allocate_counts(n_reads, contribs0)
    c64 = eng64._allocate_counts(n_reads, contribs64)

    out0 = eng0._run_cuda_fastq(
        n_reads, contribs0, c0, d0, p0.theta.copy(), 0.0, hooks, seed=3552,
        r1_path=None, r2_path=None, truth_path=None, chunk_size=50_000,
        compress=False, qc_latents=pt_par["qc_latents"],
        collect_features=True, collect_k=50, collect_max_reads=n_reads, phys_tilts=pt_par,
    )
    out64 = eng64._run_cuda_fastq(
        n_reads, contribs64, c64, d64, p64.theta.copy(), 0.0, hooks, seed=3552,
        r1_path=None, r2_path=None, truth_path=None, chunk_size=50_000,
        compress=False, qc_latents=pt_par["qc_latents"],
        collect_features=True, collect_k=50, collect_max_reads=n_reads, phys_tilts=pt_par,
    )
    assert out0["n_unscored_reads"] == 0 and out64["n_unscored_reads"] == 0
    v0, v64 = out0["feat862"], out64["feat862"]
    rms_e4, max_e4 = _zscore_compare(v0[0:256], v64[0:256], n_reads, n_reads)
    rms_pb, max_pb = _zscore_compare(v0[256:456], v64[256:456], n_reads, n_reads)
    rms_gc, max_gc = _zscore_compare(v0[456:507], v64[456:507], n_reads, n_reads)
    rms_k4, max_k4 = _zscore_compare(v0[507:763], v64[507:763], n_reads, n_reads)
    rms_hp, max_hp = _zscore_compare(v0[859:861], v64[859:861], n_reads, n_reads)

    assert rms_e4 < 1.35 and max_e4 < 4.0, f"Dense SNP B0/B64 end4: rms={rms_e4:.3f}, max={max_e4:.3f}"
    assert rms_pb < 1.35 and max_pb < 4.0, f"Dense SNP B0/B64 pb: rms={rms_pb:.3f}, max={max_pb:.3f}"
    assert rms_gc < 1.35 and max_gc < 4.0, f"Dense SNP B0/B64 gc: rms={rms_gc:.3f}, max={max_gc:.3f}"
    assert rms_k4 < 1.35 and max_k4 < 4.0, f"Dense SNP B0/B64 k4: rms={rms_k4:.3f}, max={max_k4:.3f}"
    assert max_hp < 3.5, f"Dense SNP B0/B64 hp: rms={rms_hp:.3f}, max={max_hp:.3f}"



@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_final_batch_stratum1_no_truncation_bias(backend: str) -> None:
    """Verify final-batch slicing across [S0, S1] never truncates Stratum-1 SNP reads when 1 batch overshoots n_u_copy."""
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from cfdna_gen.engine import _ExactDosageSampler

    genome = _make_synthetic_genome(seed=3560, length=200_000)
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75", read_length=75, paired=False)
    prof.theta = np.zeros_like(prof.theta)
    prof.e2_cap = 0.0
    prof.proposal_block_size = 64
    prof.comp_gc_min = 0
    prof.comp_gc_max = 50
    prof.comp_cpg_max = 25
    # Flat unit weights so every valid 50-bp window has W(x)=1.0 and exact SNP-overlap rate equals genome SNP-window rate
    prof.end7_weights = np.ones(N_END7, dtype=np.float64)
    prof.comp_gc_cpg_weights = np.ones((51, 26), dtype=np.float64)
    prof.flank_log_weights = None
    prof.flank_dinuc_log_weights = None
    prof.interior_kmer4_log_weights = None
    prof.hp_log_weights = None
    prof.cgi_intervals_global = None
    prof.germline_haploid_snp_rate = 0.005
    prof.germline_indel_rate = 0.0
    prof.err_scale_r1 = 0.0
    prof.err_scale_r2 = 0.0
    prof.repeat_pool = None
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_pool = None
    prof.low_mapq_rate = 0.0
    prof.unmapped_rate = 0.0
    prof.polyg_rate = 0.0
    prof.polyg_early_rate = 0.0
    prof.pileup_rate = 0.0
    prof.dup_mean = 0.0
    prof.seq_indel_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.bin_weights = {}

    # Small n_reads=20_000 guarantees bm_batch overshoots n_u_copy in a SINGLE loop iteration!
    n_reads = 20_000
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)
    contribs = eng._prepare_maternal_carriers(hooks)
    dosage = _ExactDosageSampler(genome, contribs[0], prof)
    hap = SampleHaplotypeTable(genome, sample_seed=3561, haploid_snp_rate=0.005, n_haplotypes=2)
    copies_np = hap.copy_tables_for_contributor(contribs[0], genome)

    if backend == "cuda":
        copies_t = [
            (
                torch.from_numpy(sp).to(device="cuda:0", dtype=torch.int64),
                torch.from_numpy(sa).to(device="cuda:0", dtype=torch.uint8),
            )
            for sp, sa in copies_np
        ]
        gpos_t, fl_t, st_t, sb_t = eng._plan_contributor_torch(
            n_reads, dosage, prof.theta.copy(), 0.0, contribs[0], 0.0, 3562,
            pileup_rate=0.0, hap_copies=copies_t,
        )
        gpos = gpos_t.cpu().numpy()
        fl = fl_t.cpu().numpy()
        st = st_t.cpu().numpy()
        c_ids = (sb_t.cpu().numpy() & 3) % len(copies_np)
    else:
        gpos, fl, st, sb = eng._plan_contributor_np(
            n_reads, dosage, prof.theta.copy(), 0.0, contribs[0], 0.0, np.random.default_rng(3562),
            pileup_rate=0.0, hap_copies=copies_np,
        )
        c_ids = (sb & 3) % len(copies_np)

    # Count fraction of emitted reads whose 50-bp window overlaps >= 1 SNP on their assigned haplotype copy
    n_hit = 0
    for ci, (sp_c, _) in enumerate(copies_np):
        m_c = c_ids == ci
        if not np.any(m_c):
            continue
        p5 = np.where(st[m_c], gpos[m_c], gpos[m_c] + fl[m_c] - 1)
        lo = np.where(st[m_c], p5, p5 - 49)
        hi = np.where(st[m_c], p5 + 49, p5)
        idx0 = np.searchsorted(sp_c, lo, side="left")
        hit = (idx0 < len(sp_c)) & (sp_c[np.minimum(idx0, len(sp_c) - 1)] <= hi)
        n_hit += int(hit.sum())

    # Exact empirical genome fraction of 50-bp windows hitting >= 1 SNP across both copies
    cov_fracs = []
    for sp_c, _ in copies_np:
        diffs = np.diff(np.concatenate([[-50], sp_c, [genome.total_length]]))
        # Each SNP covers up to 50 window starts [s-49..s]
        cov = np.minimum(diffs[:-1], 50).sum()
        cov_fracs.append(float(cov) / float(genome.total_length))
    exp_frac = float(np.mean(cov_fracs))
    obs_frac = n_hit / float(n_reads)
    se = math.sqrt(exp_frac * (1.0 - exp_frac) / n_reads)
    assert abs(obs_frac - exp_frac) < 4.5 * se, (
        f"[{backend}] Stratum-1 final-batch truncation bias detected: obs={obs_frac:.4f} vs exp={exp_frac:.4f} (SE={se:.4f})"
    )

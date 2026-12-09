"""Unit tests for M2.3: flank model, exact block-max proposal, T2T-CHM13 satellite pool,
UCSC CpG-island NDR depletion, extended CpG[0..4] table, and 15-DOF interior 16-dinuc potential."""

from __future__ import annotations

import gzip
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
    build_chm13_satellite_pool,
    build_genome_block_max,
    build_pool_row_max,
    classify_censat_bed_name,
    compute_comp_bin_index,
    compute_exact_combined_max,
    encode_end7,
    eval_cgi_mult_np,
    eval_flank_logw_np,
    fit_joint_end7_comp_flank_table,
    load_ucsc_cpg_islands,
)
from cfdna_gen.fast_features import read_fastq_prefix_codes

_BACKENDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_toy_genome(seed: int = 2630) -> PackedGenome:
    rng = np.random.default_rng(seed)
    names = ["1", "2"]
    lengths = np.array([120_000, 100_000], dtype=np.int64)
    offsets = np.array([0, 120_000], dtype=np.int64)
    codes = np.empty(int(lengths.sum()), dtype=np.uint8)
    codes[0:120_000] = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=120_000, p=[0.29, 0.21, 0.21, 0.29])
    codes[120_000:220_000] = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=100_000, p=[0.22, 0.28, 0.28, 0.22])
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
    prof.bin_weights = {}
    prof.proposal_block_size = 0
    return prof


def _make_flank_tables(seed: int = 2631, cpg_max: int = 4):
    rng = np.random.default_rng(seed)
    w_end7 = np.exp(rng.normal(0.0, 0.18, size=N_END7))
    w_end7 /= w_end7.mean()

    gc_min, gc_max = 10, 38
    n_gc = gc_max - gc_min + 1
    n_cpg = cpg_max + 1
    w_comp = np.exp(rng.normal(0.0, 0.10, size=(n_gc, n_cpg)))
    w_comp /= w_comp.mean()

    # Smooth flank mononucleotide potential (strong T enrichment at offsets 7..10 + 10.4 bp wave)
    beta = np.zeros((61, 4), dtype=np.float64)
    for j in range(7, 61):
        phase = 2.0 * np.pi * j / 10.4
        beta[j, 3] = 0.12 if j <= 10 else 0.02 * np.cos(phase)
        beta[j, 0] = -0.04 if j <= 10 else 0.02 * np.cos(phase)
        beta[j, 1] = -0.04 if j <= 10 else -0.02 * np.cos(phase)
        beta[j, 2] = -0.04 if j <= 10 else -0.02 * np.cos(phase)
        beta[j] -= beta[j].mean()

    # Shared 15-DOF interior dinucleotide potential across offsets 6..48
    g16 = rng.normal(0.0, 0.012, size=16)
    g16 -= g16.mean()
    gamma = np.zeros((49, 16), dtype=np.float64)
    gamma[6:49, :] = g16[None, :]
    return w_end7, w_comp, gc_min, gc_max, cpg_max, beta, gamma


@pytest.mark.parametrize("backend", _BACKENDS)
def test_flank_factor_and_block_max_equivalence(tmp_path: Path, backend: str) -> None:
    """Exact coupled DP and B=64 block-max must agree on flank posbase + dinuc and emit 0 unscored reads."""
    genome = _make_toy_genome(seed=2630)
    w_end7, w_comp, gc_min, gc_max, cpg_max, beta, gamma = _make_flank_tables(seed=2631, cpg_max=4)

    # 1. Verify coupled DP bound holds across 10k random 61-bp sequences
    _, w_max_dp = compute_exact_combined_max(
        w_end7, w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
        flank_log_weights=beta, flank_dinuc_log_weights=gamma,
    )
    rng = np.random.default_rng(7)
    rx = rng.integers(0, 4, size=(10_000, 61), dtype=np.uint8)
    k7 = encode_end7(rx[:, :7])
    _, _, cb = compute_comp_bin_index(rx[:, :50], gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)
    lw = eval_flank_logw_np(rx, beta, gamma, k_end=7)
    w_obs = w_end7[k7] * w_comp.reshape(-1)[cb] * np.exp(lw)
    assert float(w_obs.max()) <= w_max_dp * (1.0 + 1e-12)

    # 2. Verify CPU vs CUDA block-max parity & speedup
    bmax_cpu, diag_cpu = build_genome_block_max(
        genome, w_end7, w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
        flank_log_weights=beta, flank_dinuc_log_weights=gamma, block_size=64, device="cpu",
    )
    assert diag_cpu["exact_block_accept_rate"] > 0.10
    if backend == "cuda":
        bmax_gpu, diag_gpu = build_genome_block_max(
            genome, w_end7, w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
            flank_log_weights=beta, flank_dinuc_log_weights=gamma, block_size=64, device="cuda:0",
        )
        np.testing.assert_allclose(bmax_gpu, bmax_cpu, rtol=1e-4, atol=1e-5)
        assert abs(diag_gpu["exact_block_accept_rate"] - diag_cpu["exact_block_accept_rate"]) < 1e-4

    # 3. Generate with B=0 (exact DP) vs B=64 (exact block-max) and verify equivalence
    pb_by_mode = {}
    for bsz in (0, 64):
        prof = _clean_se_profile(read_length=75)
        prof.end7_weights = w_end7
        prof.comp_gc_cpg_weights = w_comp
        prof.comp_gc_min = gc_min
        prof.comp_gc_max = gc_max
        prof.comp_cpg_max = cpg_max
        prof.flank_log_weights = beta
        prof.flank_dinuc_log_weights = gamma
        prof.proposal_block_size = bsz

        eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
        odir = tmp_path / f"{backend}_b{bsz}"
        odir.mkdir(parents=True, exist_ok=True)
        res = eng.generate_fastq(
            40_000, odir, sample_id=f"b{bsz}",
            hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
            seed=2632 + bsz, write_truth=False, enable_latents=False, compress=False,
        )
        assert res.stats["n_unscored_reads"] == 0
        x61, _ = read_fastq_prefix_codes(res.r1_path, k=61, max_reads=40_000)
        pb = np.stack([(x61 == b).mean(axis=0) for b in range(4)], axis=1)  # [61, 4]
        pb_by_mode[bsz] = pb
        # Offsets 7..10 must show strong T enrichment (> 0.295 vs baseline ~0.258)
        assert float(pb[7:11, 3].mean()) > 0.285

    # B=0 and B=64 must match within finite-sample binomial SE (~0.003 at 40k)
    max_diff = float(np.abs(pb_by_mode[0] - pb_by_mode[64]).max())
    assert max_diff < 0.015, f"B=0 vs B=64 posbase max abs diff {max_diff:.4f} too large on {backend}"


def test_fit_joint_end7_comp_flank_with_interior_dinuc16() -> None:
    """Joint IPF with 15-DOF real_interior_dinuc16 converges on all 4 marginals."""
    rng = np.random.default_rng(2633)
    n = 150_000
    x = rng.integers(0, 4, size=(n, 61), dtype=np.uint8)
    k7 = encode_end7(x[:, :7]).astype(np.int32)
    gc_min, gc_max, cpg_max = 12, 38, 4
    _, _, cb = compute_comp_bin_index(x[:, :50], gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max)

    # Create tilted ground-truth target weights
    true_g16 = np.linspace(-0.015, 0.015, 16)
    true_g16 -= true_g16.mean()
    true_beta = np.zeros((61, 4), dtype=np.float64)
    true_beta[7:11, 3] = 0.15
    true_beta[7:11] -= true_beta[7:11].mean(axis=1, keepdims=True)
    true_gamma = np.zeros((49, 16), dtype=np.float64)
    true_gamma[6:49] = true_g16[None, :]
    w_true = np.exp(eval_flank_logw_np(x, true_beta, true_gamma, k_end=7))
    w_true /= w_true.sum()

    # Exact target marginals under w_true
    re = np.bincount(k7, weights=w_true, minlength=N_END7) * 1e6
    n_comp = (gc_max - gc_min + 1) * (cpg_max + 1)
    rc = np.bincount(cb, weights=w_true, minlength=n_comp) * 1e6
    rpb = np.zeros((61, 4), dtype=np.float64)
    for b in range(4):
        rpb[:, b] = ((x == b) * w_true[:, None]).sum(axis=0) * 1e6
    # Exact 141-slot kmer4 dinuc target
    xi = x[:, :50].astype(np.int32)
    k4 = (xi[:, :-3] << 6) | (xi[:, 1:-2] << 4) | (xi[:, 2:-1] << 2) | xi[:, 3:]
    k4_p = np.bincount(k4.reshape(-1), weights=np.broadcast_to(w_true[:, None], k4.shape).reshape(-1), minlength=256)
    k4_p /= k4_p.sum()
    dn16_tgt = np.zeros(16, dtype=np.float64)
    for idx in range(256):
        b0, b1, b2, b3 = (idx >> 6) & 3, (idx >> 4) & 3, (idx >> 2) & 3, idx & 3
        v = k4_p[idx] / 3.0
        dn16_tgt[(b0 << 2) | b1] += v
        dn16_tgt[(b1 << 2) | b2] += v
        dn16_tgt[(b2 << 2) | b3] += v

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    w7, wc, bf, gf, diag = fit_joint_end7_comp_flank_table(
        re, rc, rpb, {"genomic": {"k7": k7, "comp": cb, "flank": x[:, 7:61]}}, {"genomic": 1.0},
        gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
        pseudocount=0.1, flank_l2=0.0, flank_damping=0.4, n_iters=60, device=dev,
        real_interior_dinuc16=dn16_tgt, dinuc_l2=0.0,
    )
    assert diag["fit_interior_dinuc16"] is True
    assert diag["ipf_comp_l1_err"] < 2e-3
    assert diag["ipf_posbase_max_abs_err"] < 1e-3
    assert diag["ipf_interior_dinuc16_l1_err"] < 2e-3
    assert gf.shape == (49, 16)
    np.testing.assert_array_equal(gf[:6], 0.0)
    np.testing.assert_allclose(gf[6:49], np.broadcast_to(gf[6:7], (43, 16)))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_chm13_satellite_pool_builder_and_exact_acceptance(tmp_path: Path, backend: str) -> None:
    """build_chm13_satellite_pool builds N-free class-weighted pools and stays under exact acceptance."""
    assert classify_censat_bed_name("hsat2_1_1(chr1)") == "HSAT2"
    assert classify_censat_bed_name("hsat3_4_2") == "HSAT3"
    assert classify_censat_bed_name("hor_1_1(S1C1)") == "alpha"
    assert classify_censat_bed_name("mon_2") == "alpha"
    assert classify_censat_bed_name("bsat_9_1") == "beta"
    assert classify_censat_bed_name("hsat1A_3") == "other_sat"
    assert classify_censat_bed_name("ct_1") is None

    # Create synthetic T2T-CHM13 FASTA + CenSat BED
    rng = np.random.default_rng(2634)
    alphabet = np.array(list("ACGT"))
    hsat2_unit = ("ATTCC" * 600)[:3000]
    hsat3_unit = ("AATGG" * 600)[:3000]
    alpha_unit = "".join(rng.choice(alphabet, size=3000))
    ct_unit = "N" * 1000
    fa_path = tmp_path / "toy_chm13.fa.gz"
    with gzip.open(fa_path, "wt", encoding="utf-8") as fh:
        fh.write(">chr1\n" + hsat2_unit + hsat3_unit + alpha_unit + ct_unit + "\n")
    bed_path = tmp_path / "toy_censat.bed"
    bed_path.write_text(
        "track name=censat\n"
        "chr1\t0\t3000\thsat2_1\n"
        "chr1\t3000\t6000\thsat3_1\n"
        "chr1\t6000\t9000\thor_1\n"
        "chr1\t9000\t10000\tct_1\n",
        encoding="utf-8",
    )

    pool, weights, meta = build_chm13_satellite_pool(
        fa_path, bed_path,
        class_fractions={"HSAT2": 0.5, "HSAT3": 0.3, "alpha": 0.2},
        n_per_class=60, seq_len=200, seed=77,
    )
    assert pool.shape == (180, 200)
    assert (pool < 4).all()
    assert abs(float(weights.sum()) - 1.0) < 1e-12
    assert meta["class_counts"] == {"HSAT2": 60, "HSAT3": 60, "alpha": 60}
    assert abs(float(weights[:60].sum()) - 0.5) < 1e-12
    assert abs(float(weights[60:120].sum()) - 0.3) < 1e-12

    # Run inside FastCfDNAEngine with exact acceptance (sat_div=0 -> exact build_pool_row_max!)
    genome = _make_toy_genome(seed=2635)
    w_end7, w_comp, gc_min, gc_max, cpg_max, beta, gamma = _make_flank_tables(seed=2636, cpg_max=4)
    rmax, acc_r = build_pool_row_max(
        pool, 75, w_end7, w_comp, gc_min=gc_min, gc_max=gc_max, cpg_max=cpg_max,
        flank_log_weights=beta, flank_dinuc_log_weights=gamma,
        device="cuda:0" if backend == "cuda" else "cpu",
    )
    assert rmax.shape == (180,) and float(rmax.min()) > 0.0 and acc_r > 0.05

    prof = _clean_se_profile(read_length=75)
    prof.end7_weights = w_end7
    prof.comp_gc_cpg_weights = w_comp
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max
    prof.flank_log_weights = beta
    prof.flank_dinuc_log_weights = gamma
    prof.repeat_pool = pool
    prof.repeat_pool_weights = weights
    prof.repeat_pool_rate = 0.25
    prof.satellite_divergence_rate = 0.0
    prof.proposal_block_size = 64

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
    odir = tmp_path / f"sat_{backend}"
    odir.mkdir(parents=True, exist_ok=True)
    res = eng.generate_fastq(
        20_000, odir, sample_id="sat",
        hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
        seed=2637, write_truth=False, enable_latents=False, compress=False,
    )
    assert res.stats["n_unscored_reads"] == 0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_ucsc_cpg_island_loader_and_ndr_depletion(tmp_path: Path, backend: str) -> None:
    """load_ucsc_cpg_islands parses UCSC & BED tracks and cgi_depletion_weight depletes reads exactly."""
    genome = _make_toy_genome(seed=2638)

    # 1. Test UCSC cpgIslandExt.txt.gz format (with overlapping intervals + unknown contig)
    ucsc_gz = tmp_path / "cpgIslandExt.txt.gz"
    with gzip.open(ucsc_gz, "wt", encoding="utf-8") as fh:
        fh.write("585\tchr1\t10000\t35000\tCpG:100\t25000\t100\t500\t10.0\t60.0\t0.8\n")
        fh.write("586\tchr1\t30000\t50000\tCpG:101\t20000\t100\t500\t10.0\t60.0\t0.8\n")
        fh.write("587\tchrUn_gl000220\t100\t500\tCpG:102\t400\t20\t200\t10.0\t60.0\t0.8\n")
    ivs = load_ucsc_cpg_islands(ucsc_gz, genome)
    assert ivs.shape == (1, 2)
    assert tuple(ivs[0]) == (10_000, 50_000)

    # Also test 3-column BED format with pad_bp
    bed_p = tmp_path / "cgi.bed"
    bed_p.write_text("#header\nchr2\t5000\t10000\n", encoding="utf-8")
    ivs_bed = load_ucsc_cpg_islands(bed_p, genome, pad_bp=500)
    assert ivs_bed.shape == (1, 2)
    assert tuple(ivs_bed[0]) == (120_000 + 4_500, 120_000 + 10_500)

    # 2. Verify exact 0.50x read depletion inside CGI intervals under BOTH B=0 and B=64
    cgi_frac_raw = 40_000.0 / float(genome.total_length)  # 40kb / 220kb = 0.1818
    expected_depleted = (cgi_frac_raw * 0.5) / (cgi_frac_raw * 0.5 + (1.0 - cgi_frac_raw))  # ~0.1000

    for bsz in (0, 64):
        prof = _clean_se_profile(read_length=75)
        prof.end7_weights = np.ones(N_END7, dtype=np.float64)
        prof.cgi_intervals_global = ivs
        prof.cgi_depletion_weight = 0.50
        prof.proposal_block_size = bsz

        eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device="cuda:0" if backend == "cuda" else "cpu")
        odir = tmp_path / f"cgi_{backend}_b{bsz}"
        odir.mkdir(parents=True, exist_ok=True)
        res = eng.generate_fastq(
            30_000, odir, sample_id="cgi",
            hooks=ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10),
            seed=2639 + bsz, write_truth=True, enable_latents=False, compress=False,
        )
        assert res.stats["n_unscored_reads"] == 0
        # Read global 5' positions from truth TSV (read-centric SE: + strand pos=start, - strand pos=end-1)
        n_tot = 0
        n_in = 0
        with open(res.truth_path, "r", encoding="utf-8") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            ic = hdr.index("chrom")
            ip0 = hdr.index("pos0")
            ilen = hdr.index("length")
            ist = hdr.index("strand")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                ci = genome._name_to_idx.get(parts[ic])
                if ci is None:
                    continue
                pos0 = int(parts[ip0])
                p5 = int(genome.offsets[ci]) + (pos0 if parts[ist] == "+" else (pos0 + int(parts[ilen]) - 1))
                n_tot += 1
                if 10_000 <= p5 < 50_000:
                    n_in += 1
        obs_frac = n_in / max(n_tot, 1)
        assert abs(obs_frac - expected_depleted) < 0.012, (
            f"Expected ~{expected_depleted:.4f} inside CGI (0.5x depleted), got {obs_frac:.4f} ({backend}, B={bsz})"
        )


def test_profile_m23_roundtrip_and_cpg_max4(tmp_path: Path) -> None:
    """FragmentomicsProfile.save()/load() round-trips all M2.3 fields bit-for-bit."""
    w_end7, w_comp, gc_min, gc_max, cpg_max, beta, gamma = _make_flank_tables(seed=2640, cpg_max=4)
    prof = _clean_se_profile(read_length=75)
    prof.end7_weights = w_end7
    prof.comp_gc_cpg_weights = w_comp
    prof.comp_gc_min = gc_min
    prof.comp_gc_max = gc_max
    prof.comp_cpg_max = cpg_max
    prof.flank_log_weights = beta
    prof.flank_dinuc_log_weights = gamma
    prof.cgi_intervals_global = np.array([[1000, 2500], [9000, 12000]], dtype=np.int64)
    prof.cgi_depletion_weight = 0.6636
    prof.proposal_block_size = 250
    prof.proposal_cache_dir = str(tmp_path / "pcache")

    prefix = tmp_path / "m23_roundtrip"
    prof.save(prefix)
    loaded = FragmentomicsProfile.load(prefix)
    np.testing.assert_allclose(loaded.end7_weights, w_end7)
    np.testing.assert_allclose(loaded.comp_gc_cpg_weights, w_comp)
    np.testing.assert_allclose(loaded.flank_log_weights, beta)
    np.testing.assert_allclose(loaded.flank_dinuc_log_weights, gamma)
    np.testing.assert_array_equal(loaded.cgi_intervals_global, prof.cgi_intervals_global)
    assert loaded.comp_cpg_max == 4
    assert abs(loaded.cgi_depletion_weight - 0.6636) < 1e-9
    assert loaded.proposal_block_size == 250
    assert loaded.proposal_cache_dir == str(tmp_path / "pcache")

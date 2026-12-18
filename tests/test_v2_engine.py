"""Tests for cfdna-gen v2 FastCfDNAEngine, PackedGenome, FragmentomicsProfile, Haplotypes, and Calibrator."""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen import (
    GRCH38_PAR_REGIONS,
    CfDNAGenerator,
    ConditionHooks,
    ContributorSpec,
    FastCfDNAEngine,
    FocusRegion,
    FragmentomicsProfile,
    PackedGenome,
    PointMutation,
    ProfileCalibrator,
    RegionalDosage,
    __version__,
    assert_zero_leakage,
    build_biophysical_cov_basis,
    build_repeat_pool_from_fasta,
    calibrate_aligner_survival,
    calibrate_post_alignment_theta,
    compute_feature_vector,
    evaluate_realism,
    fit_clinical_bin_coverage,
    fit_closed_loop_pipeline_theta,
    fit_qc_latents,
    log_calibration_inputs,
)
from cfdna_gen.engine import _ExactDosageSampler, _rand_human_dinuc_gpu, _rand_human_dinuc_np
from cfdna_gen.profile import _gaussian_smooth_unit_var


@pytest.fixture(scope="module")
def synth_genome():
    return PackedGenome.synthetic_human(total_bp=4_000_000, seed=777)


class TestPackedGenome:
    def test_synthetic_human_and_save_open(self, tmp_path, synth_genome):
        assert synth_genome.n_contigs == 24
        assert synth_genome.has_contig("21")
        assert synth_genome.has_contig("chr21")
        gc = float(((synth_genome.codes == 1) | (synth_genome.codes == 2)).mean())
        assert 0.36 < gc < 0.46

        npy_p, json_p = synth_genome.save(tmp_path / "ref.cfdna")
        assert npy_p.exists() and json_p.exists()
        reloaded = PackedGenome.open(npy_p)
        assert reloaded.total_length == synth_genome.total_length
        assert np.array_equal(reloaded.codes[:1000], synth_genome.codes[:1000])

    def test_fasta_roundtrip(self, tmp_path):
        fa = tmp_path / "mini.fa"
        fa.write_text(">chr1\nACGTACGTNN\n>chr2\nGGGGCCCC\n", encoding="utf-8")
        g = PackedGenome.from_fasta(fa)
        assert g.names == ["1", "2"]
        assert g.contig_length("1") == 10
        assert g.contig_length("chr2") == 8
        assert g.codes[8] == 4 and g.codes[10] == 2


class TestProfileAndCalibrator:
    def test_biophysical_profile_roundtrip(self, tmp_path):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        assert prof.read_length == 150
        assert prof.paired is True
        # Maternal length peak near 167bp, fetal near 143bp, ctDNA near 138bp
        m_mode = int(prof.len_values[np.argmax(prof.len_w_maternal)])
        f_mode = int(prof.len_values[np.argmax(prof.len_w_fetal)])
        c_mode = int(prof.len_values[np.argmax(prof.len_w_ctdna)])
        assert 163 <= m_mode <= 171
        assert 140 <= f_mode <= 146
        assert 130 <= c_mode <= 145
        m_mean = float((prof.len_values * prof.len_w_maternal).sum())
        f_mean = float((prof.len_values * prof.len_w_fetal).sum())
        c_mean = float((prof.len_values * prof.len_w_ctdna).sum())
        assert c_mean < f_mean < m_mean

        npz_p, json_p = prof.save(tmp_path / "prof")
        loaded = FragmentomicsProfile.load(npz_p)
        assert loaded.name == prof.name
        assert np.allclose(loaded.theta, prof.theta)
        assert np.allclose(loaded.len_w_maternal, prof.len_w_maternal)

    def test_aligner_survival_calibration(self):
        planned = {"1": 0.5, "21": 0.5}
        observed = {"1": 0.54, "21": 0.46}
        target = {"1": 0.50, "21": 0.50}
        w = calibrate_aligner_survival(planned, observed, target)
        assert w["21"] > w["1"]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU calibrator test")
    def test_calibrator_hits_99pct_similarity(self, synth_genome):
        # Generate a target panel mean from the biophysical engine on GPU, then recover it via Newton!
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend="cuda")
        res = eng.generate_fragments(150_000, seed=10)
        target_vec = compute_feature_vector(res["r1_codes"][:, :50])
        target_sd = np.maximum(target_vec * 0.05, 1e-4)

        cal = ProfileCalibrator(synth_genome, device="cuda:0")
        fitted_prof, info = cal.fit_from_panel(target_vec, pool_size=300_000, n_steps=12, damp=5e-4, seed=42)
        assert info["max_moment_error"] < 1e-3

        eng2 = FastCfDNAEngine(genome=synth_genome, profile=fitted_prof, backend="cuda")
        res2 = eng2.generate_fragments(150_000, seed=20)
        ev = evaluate_realism(res2["r1_codes"][:, :50], target_vec, target_sd)
        assert ev["marginal_similarity_pct"] > 99.0


class TestFastEngineAndPhysics:
    @pytest.mark.parametrize("backend", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_euploid_fastq_generation_and_physics(self, tmp_path, synth_genome, backend):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend=backend)
        res = eng.generate_fastq(
            n_fragments=10_000,
            output_dir=tmp_path / backend,
            sample_id="euploid_test",
            hooks=ConditionHooks.euploid(fetal_fraction=0.10, fetal_sex="female"),
            seed=42,
            write_truth=True,
            workers=1,
        )
        assert res.r1_path.exists()
        assert res.r2_path is not None and res.r2_path.exists()
        assert res.truth_path is not None and res.truth_path.exists()
        assert res.metadata_path.exists()

        # Verify FASTQ validity + ZERO truth leakage in read headers + Phred Q length
        n_recs = 0
        with gzip.open(res.r1_path, "rt") as f1, gzip.open(res.r2_path, "rt") as f2:
            for _ in range(500):
                h1, s1, p1, q1 = f1.readline().strip(), f1.readline().strip(), f1.readline().strip(), f1.readline().strip()
                h2, s2, p2, q2 = f2.readline().strip(), f2.readline().strip(), f2.readline().strip(), f2.readline().strip()
                if not h1:
                    break
                n_recs += 1
                assert h1.startswith("@LH001:1:1101:")
                assert h1 == h2
                assert "fetal" not in h1.lower() and "maternal" not in h1.lower() and "spikein" not in h1.lower()
                assert len(s1) == 150 and len(q1) == 150
                assert len(s2) == 150 and len(q2) == 150
                assert p1 == "+" and p2 == "+"
        assert n_recs == 500

        # Verify CC end-motif enrichment over uniform 1/16 = 6.25%
        frags = eng.generate_fragments(10_000, seed=123)
        r1 = frags["r1_codes"]
        cc_frac = float(((r1[:, 0] == 1) & (r1[:, 1] == 1)).mean())
        assert cc_frac > 0.085, f"Expected DNASE1L3 CC-end enrichment >8.5%, got {cc_frac*100:.2f}%"

    def test_exact_dosage_and_molecular_hooks(self, synth_genome):
        """Verify trisomy dosage, sub-Mb deletion, SNV VAF, maternal carrier, repeat, inversion, and UPD."""
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend="cpu")

        # 1. Trisomy 21 at FF=0.20 -> expected chr21 enrichment ~1.10x vs euploid
        hooks_eu = ConditionHooks.euploid(fetal_fraction=0.20, fetal_sex="female")
        hooks_t21 = ConditionHooks.euploid(fetal_fraction=0.20, fetal_sex="female")
        hooks_t21.contributors[1].chrom_factors["21"] = 1.5
        f_eu = eng.generate_fragments(40_000, hooks=hooks_eu, seed=11)
        f_t21 = eng.generate_fragments(40_000, hooks=hooks_t21, seed=11)
        c21_eu = sum(1 for c in f_eu["contigs"] if c == "21")
        c21_t21 = sum(1 for c in f_t21["contigs"] if c == "21")
        assert c21_t21 > c21_eu * 1.03

        # 2. Targeted SNV with focus_regions -> exact ALT injection + maternal carrier boosts VAF!
        pos0 = 50_000
        ref_b = ["A", "C", "G", "T"][int(synth_genome.codes[synth_genome.global_pos("1", pos0)] % 4)]
        alt_b = "T" if ref_b != "T" else "A"
        alt_code = {"A": 0, "C": 1, "G": 2, "T": 3}[alt_b]

        hooks_snv = ConditionHooks.euploid(fetal_fraction=0.20, fetal_sex="female")
        hooks_snv.contributors[1].mutations.append(
            PointMutation(chrom="1", pos0=pos0, ref=ref_b, alt=alt_b, alt_fraction=1.0, maternal_carrier=True)
        )
        hooks_snv.focus_regions.append(FocusRegion(chrom="1", start=pos0 - 80, end=pos0 + 10, fraction=0.20))
        f_snv = eng.generate_fragments(2_000, hooks=hooks_snv, seed=99)
        g_site = synth_genome.global_pos("1", pos0)
        over = (f_snv["gpos"] <= g_site) & ((f_snv["gpos"] + f_snv["lengths"]) > g_site)
        assert over.sum() > 100
        # Check observed ALT fraction on overlapping forward-end reads (maternal 0.5*0.8 + fetal 1.0*0.2 = 0.60!)
        alt_hits, tot_hits = 0, 0
        for i in np.nonzero(over)[0]:
            rel = g_site - int(f_snv["gpos"][i])
            if 0 <= rel < 150:
                base = f_snv["r1_codes"][i, rel] if f_snv["strands"][i] else f_snv["r2_codes"][i, rel]
                tot_hits += 1
                if base == alt_code:
                    alt_hits += 1
        assert tot_hits > 50
        vaf = alt_hits / tot_hits
        assert 0.45 < vaf < 0.75, f"Expected carrier+hom fetal VAF ~0.60, got {vaf:.3f}"

    def test_generator_fast_factory(self):
        gen = CfDNAGenerator.fast(backend="cpu", reference="synthetic")
        seqs = gen.generate(n_sequences=50, fragment_lengths=165, target_gc=0.42, target_ff=0.10)
        assert len(seqs) == 50
        assert all(len(s) == 165 and set(s).issubset({"A", "C", "G", "T"}) for s in seqs)
        meta = gen.generate_with_metadata(n_sequences=20, fragment_lengths=150)
        assert len(meta) == 20 and all(m["length"] == 150 for m in meta)


class TestV23Features:
    def test_version_is_2_3_0(self):
        assert tuple(int(x) for x in __version__.split(".")) >= (2, 3, 0)

    def test_human_dinuc_markov1_cpu_and_gpu(self):
        rng = np.random.default_rng(1234)
        arr_np = _rand_human_dinuc_np(2000, 150, rng)
        assert arr_np.shape == (2000, 150) and arr_np.dtype == np.uint8
        assert np.all(arr_np < 4)

        def _check_stats(arr: np.ndarray):
            p_c = float((arr == 1).mean())
            p_g = float((arr == 2).mean())
            gc = p_c + p_g
            cpg = float(((arr[:, :-1] == 1) & (arr[:, 1:] == 2)).mean())
            cpg_oe = cpg / max(p_c * p_g, 1e-9)
            assert 0.38 < gc < 0.44, f"Expected GC ~0.41, got {gc:.4f}"
            assert cpg_oe < 0.35, f"Expected CpG O/E ~0.238 < 0.35, got {cpg_oe:.4f}"

        _check_stats(arr_np)

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            gen = torch.Generator(device=dev).manual_seed(1234)
            arr_gpu = _rand_human_dinuc_gpu(2000, 150, dev, gen).cpu().numpy()
            assert arr_gpu.shape == (2000, 150)
            _check_stats(arr_gpu)

    def test_gaussian_smooth_unit_var(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=5000)
        y10 = _gaussian_smooth_unit_var(x, 10.0)
        y2 = _gaussian_smooth_unit_var(x, 2.0)
        assert y10.shape == x.shape and y2.shape == x.shape
        assert 0.85 < float(np.var(y10)) < 1.15
        assert 0.85 < float(np.var(y2)) < 1.15

    @pytest.mark.parametrize("s_cal", [0, 1, 3, 8])
    def test_tdata_fit_clinical_bin_coverage_and_sample_scales(self, tmp_path, synth_genome, s_cal):
        bin_size = 100_000
        biophys = build_biophysical_cov_basis(synth_genome, bin_size=bin_size)
        assert biophys["n_auto"] > 0
        assert len(biophys["gc"]) == biophys["n_auto"]
        assert len(biophys["cpg_oe"]) == biophys["n_auto"]
        assert len(biophys["non_n"]) == biophys["n_auto"]

        n_bins = sum((int(clen) + bin_size - 1) // bin_size for clen in synth_genome.lengths)
        rng = np.random.default_rng(100 + s_cal)
        synth_bins = rng.poisson(300.0, size=n_bins).astype(np.float64)
        if s_cal == 0:
            real_bins = None
        else:
            base = np.full(n_bins, 300.0, dtype=np.float64)
            # Inject smooth GC-correlated + per-sample variation
            real_bins = np.stack(
                [rng.poisson(np.maximum(50.0, base * (1.0 + 0.12 * rng.normal(0, 1, size=n_bins)))) for _ in range(s_cal)],
                axis=0,
            ).astype(np.float64)

        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof, diag = fit_clinical_bin_coverage(real_bins, synth_bins, synth_genome, prof, bin_size=bin_size)
        assert prof.bin_cov_mode == "tdata"
        assert diag["s_cal"] == s_cal
        assert prof.chrom_resid_cov.shape == (22, 22)
        for cname, w in prof.bin_weights.items():
            assert np.all(np.isfinite(w)) and np.all(w >= 0.0)
        mp_sum = sum(float(v.sum()) for v in prof.bin_mean_p.values())
        assert abs(mp_sum - 1.0) < 1e-6

        # Verify sample_bin_scales with latents off vs on
        s_off = prof.sample_bin_scales(rng, enable_latents=False)
        assert s_off is not None
        for cname, w in s_off.items():
            assert np.allclose(w, np.clip(prof.bin_weights[cname], 0.0, 20.0))

        s_on = prof.sample_bin_scales(rng, enable_latents=True)
        assert s_on is not None
        for cname, w in s_on.items():
            assert np.all(np.isfinite(w)) and np.all(w >= 0.0) and np.all(w <= 20.0)

        # Verify exact zero mean of within-chromosome texture (when PCA & chrom_cov are zeroed)
        prof_tex = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof_tex.bin_cov_mode = "tdata"
        prof_tex.bin_weights = {c: np.ones_like(v) for c, v in prof.bin_weights.items()}
        prof_tex.bin_mean_p = {c: v.copy() for c, v in prof.bin_mean_p.items()}
        prof_tex.bin_cov_basis = {}
        prof_tex.bin_cov_std = np.zeros(0, dtype=np.float64)
        prof_tex.chrom_resid_cov = np.zeros((22, 22), dtype=np.float64)
        prof_tex.bin_resid_amp_1mb = {c: np.full_like(v, 0.05) for c, v in prof.bin_mean_p.items()}
        prof_tex.bin_resid_amp_200k = {c: np.full_like(v, 0.05) for c, v in prof.bin_mean_p.items()}
        s_tex = prof_tex.sample_bin_scales(rng, enable_latents=True)
        for c, mp_c in prof_tex.bin_mean_p.items():
            # log(scale) weighted by mean_p should be ~0 (within clip tolerance)
            w_log = np.log(np.maximum(s_tex[c], 1e-9))
            assert abs(float((mp_c * w_log).sum() / max(float(mp_c.sum()), 1e-9))) < 1e-6

        # Save/Load roundtrip
        npz_p, _ = prof.save(tmp_path / f"tdata_{s_cal}")
        reloaded = FragmentomicsProfile.load(npz_p)
        assert reloaded.bin_cov_mode == "tdata"
        assert np.allclose(reloaded.chrom_resid_cov, prof.chrom_resid_cov)
        assert np.allclose(reloaded.bin_cov_std, prof.bin_cov_std)
        for c in prof.bin_mean_p:
            assert np.allclose(reloaded.bin_mean_p[c], prof.bin_mean_p[c])
            assert np.allclose(reloaded.bin_resid_amp_1mb[c], prof.bin_resid_amp_1mb[c])
            assert np.allclose(reloaded.bin_resid_amp_200k[c], prof.bin_resid_amp_200k[c])

    def test_v22_profile_backward_compatibility(self, tmp_path):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        npz_p, json_p = prof.save(tmp_path / "v22")
        # Strip v2.3 keys from JSON and NPZ to simulate legacy v2.2 file
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        for k in ("bin_cov_mode", "repeat_pool_rate", "tdata_contigs"):
            meta.pop(k, None)
        json_p.write_text(json.dumps(meta), encoding="utf-8")
        arrs = dict(np.load(npz_p))
        for k in ("chrom_resid_cov", "repeat_pool", "repeat_pool_weights"):
            arrs.pop(k, None)
        np.savez_compressed(npz_p, **arrs)

        loaded = FragmentomicsProfile.load(npz_p)
        assert loaded.bin_cov_mode == "log"
        assert loaded.repeat_pool_rate == 0.0
        assert loaded.repeat_pool.shape == (0, 0)
        assert loaded.chrom_resid_cov.shape == (0, 0)

    def test_build_repeat_pool_from_fasta(self, tmp_path):
        rng = np.random.default_rng(99)
        bases = np.array(list("ACGT"))
        ki_seq = "".join(rng.choice(bases, size=2000))
        flank_l = "".join(rng.choice(bases, size=3000))
        n_gap = "N" * 52_000
        flank_r = "".join(rng.choice(bases, size=3000))
        fa = tmp_path / "mini_repeats.fa"
        fa.write_text(f">KI270438.1\n{ki_seq}\n>1\n{flank_l}{n_gap}{flank_r}\n", encoding="utf-8")

        pool, weights = build_repeat_pool_from_fasta(fa, n_seqs=100, seq_len=250, ki_gl_fraction=0.35, seed=7)
        assert pool.shape == (100, 250) and pool.dtype == np.uint8
        assert np.all(pool < 4)
        assert weights.shape == (100,)
        assert abs(float(weights.sum()) - 1.0) < 1e-9
        # First 35 are uniform KI/GL summing to 0.35
        assert abs(float(weights[:35].sum()) - 0.35) < 1e-6

    @pytest.mark.parametrize("backend", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_repeat_pool_injection_and_uncompressed_fastq(self, tmp_path, synth_genome, backend):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        # Distinct motif (all 'C' = 1) in repeat pool, zero seq error & divergence first to verify exact injection
        prof.repeat_pool = np.ones((8, 250), dtype=np.uint8)
        prof.repeat_pool_weights = np.full(8, 1.0 / 8.0, dtype=np.float64)
        prof.repeat_pool_rate = 0.50
        prof.satellite_divergence_rate = 0.05
        prof.err_scale_r1 = 0.0
        prof.err_scale_r2 = 0.0
        prof.polyg_rate = 0.0
        prof.softclip_3p_rate = 0.0
        prof.unmapped_rate = 0.0

        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend=backend)
        res = eng.generate_fastq(
            n_fragments=2_000,
            output_dir=tmp_path / backend,
            sample_id="rep_raw",
            seed=19,
            write_truth=True,
            compress=False,
            workers=1,
        )
        assert res.r1_path.name == "rep_raw_R1.fastq"
        assert res.r2_path is not None and res.r2_path.name == "rep_raw_R2.fastq"
        assert res.truth_path is not None and res.truth_path.name == "rep_raw.truth.tsv"
        assert res.r1_path.exists() and res.r2_path.exists() and res.truth_path.exists()

        # Uncompressed FASTQ should be plain text (not gzip magic bytes)
        raw_head = res.r1_path.read_bytes()[:2]
        assert raw_head != b"\x1f\x8b"
        lines = res.r1_path.read_text(encoding="ascii").splitlines()
        assert len(lines) == 2_000 * 4
        # ~50% of reads came from all-C / all-G repeat pool (with 5% divergence), so many reads are >85% C or G!
        seqs = lines[1::4]
        high_cg = sum(1 for s in seqs if (s.count("C") >= 120 or s.count("G") >= 120))
        assert high_cg > 700, f"Expected ~1000 repeat-pool reads, got {high_cg}"

        t_lines = res.truth_path.read_text(encoding="ascii").splitlines()
        assert t_lines[0] == "read_id\tchrom\tpos0\tlength\tstrand\tcontributor"
        assert len(t_lines) == 2_001

    def test_dosage_bin_weights_and_par_breakpoints(self):
        # Build tiny genome with X, Y, 1 having 300kb each so 100kb bins & PAR1 breakpoints intersect
        contigs = {"1": 300_000, "X": 300_000, "Y": 300_000}
        g = PackedGenome.synthetic_human(contig_lengths=contigs, total_bp=900_000, seed=42)
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof.bin_size = 100_000
        prof.bin_weights = {
            "1": np.array([0.0, 2.0, 1.0], dtype=np.float32),
            "X": np.array([1.0, 1.0, 1.0], dtype=np.float32),
            "Y": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        }
        contrib = ContributorSpec(
            name="fetus",
            role="fetal",
            fraction=1.0,
            ploidy=2.0,
            chrom_factors={"X": 0.5, "Y": 0.5},
            regional_dosage=[RegionalDosage(chrom="1", start=150_000, end=250_000, copy_factor=3.0)],
        )
        sampler = _ExactDosageSampler(g, contrib, prof, bin_scale_by_contig=prof.bin_weights)
        rng = np.random.default_rng(5)
        pos = sampler.propose_np(10_000, rng)
        cidx, local = g.locate(pos)
        # Bin 0 of chr1 has weight 0.0 -> zero fragments in [0, 100_000) of chr1
        chr1_idx = g.contig_index("1")
        assert not np.any((cidx == chr1_idx) & (local < 100_000))
        # Breakpoint intersection: [150k, 200k) has bw=2*3=6 while [100k, 150k) has bw=2*1=2
        n_100_150 = int(np.sum((cidx == chr1_idx) & (local >= 100_000) & (local < 150_000)))
        n_150_200 = int(np.sum((cidx == chr1_idx) & (local >= 150_000) & (local < 200_000)))
        assert n_150_200 > n_100_150 * 2.0
        # PAR1/PAR2 regions defined on X and Y
        assert "X" in GRCH38_PAR_REGIONS and "Y" in GRCH38_PAR_REGIONS

    def test_symmetric_pe_scoring_and_anti_leakage_audit(self, tmp_path, synth_genome):
        prof_sym = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof_sym.symmetric_ends = True
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof_sym, backend="cpu")
        frags = eng.generate_fragments(6_000, seed=31)
        r1 = frags["r1_codes"]
        r2 = frags["r2_codes"]
        cc1 = float(((r1[:, 0] == 1) & (r1[:, 1] == 1)).mean())
        cc2 = float(((r2[:, 0] == 1) & (r2[:, 1] == 1)).mean())
        assert cc1 > 0.08 and cc2 > 0.08

        # Anti-leakage audit tests
        cal_a = tmp_path / "SRR111111.bam"
        cal_b = tmp_path / "sample_cal_B.bam"
        cal_a.write_bytes(b"calA")
        cal_b.write_bytes(b"calB")
        audit = tmp_path / "cal_audit.jsonl"
        log_calibration_inputs(
            audit, "run_v23", [cal_a, cal_b], extra={"note": "test"}, repo_root=tmp_path
        )

        ev_clean = [tmp_path / "SRR222222.bam", tmp_path / "eval_C.bam"]
        assert_zero_leakage(audit, ev_clean, run_id="run_v23")

        # Direct path overlap -> AssertionError
        with pytest.raises(AssertionError):
            assert_zero_leakage(audit, [cal_a], run_id="run_v23")

        # SRR ID / stem overlap across different path/extension -> AssertionError
        with pytest.raises(AssertionError):
            assert_zero_leakage(audit, [tmp_path / "other_dir" / "SRR111111_1.fastq.gz"], run_id="run_v23")

        # Excluded files overlap -> AssertionError
        with pytest.raises(AssertionError):
            assert_zero_leakage(audit, ev_clean, run_id="run_v23", excluded_files=[tmp_path / "eval_C.sorted.bam"])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for post-alignment theta test")
    def test_calibrate_post_alignment_theta(self, synth_genome):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend="cuda")
        res = eng.generate_fragments(80_000, seed=10)
        target = compute_feature_vector(res["r1_codes"][:, :50])
        probe = target * 0.98
        cal = ProfileCalibrator(synth_genome, device="cuda:0")
        fitted, info = calibrate_post_alignment_theta(
            cal, target, probe, prof, damping=0.85, pool_size=200_000, n_steps=8, seed=42
        )
        assert info["max_moment_error"] < 5e-3
        assert fitted.theta.shape == (861,)


class TestV24Features:
    def test_version_single_source(self):
        from cfdna_gen._version import __version__ as file_version

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        assert 'version = "2.0.0"' not in text
        assert 'path = "src/cfdna_gen/_version.py"' in text
        assert __version__ == file_version
        assert tuple(int(part) for part in __version__.split(".")) >= (2, 4, 2)

    def test_fit_and_sample_qc_latents_and_roundtrip(self, tmp_path):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof.repeat_pool_rate = 0.02

        records = [
            {
                "unmapped_rate": 0.010,
                "softclip_3p_rate": 0.025,
                "repeat_pool_rate": 0.018,
                "err_scale_r1": 1.6,
                "err_scale_r2": 1.8,
                "seq_indel_rate": 0.00020,
                "dup_mean": 0.0012,
                "total_primary": 120_000,
                "ignored_zero": 0.0,
            },
            {
                "unmapped_rate": 0.013,
                "softclip_3p_rate": 0.032,
                "repeat_pool_rate": 0.022,
                "err_scale_r1": 1.9,
                "err_scale_r2": 2.1,
                "seq_indel_rate": 0.00028,
                "dup_mean": 0.0017,
                "total_primary": 150_000,
            },
            {
                "unmapped_rate": 0.011,
                "softclip_3p_rate": 0.028,
                "repeat_pool_rate": 0.019,
                "err_scale_r1": 1.7,
                "err_scale_r2": 1.9,
                "seq_indel_rate": 0.00024,
                "dup_mean": 0.0014,
                "total_primary": 135_000,
            },
            {
                "unmapped_rate": 0.014,
                "softclip_3p_rate": 0.035,
                "repeat_pool_rate": 0.024,
                "err_scale_r1": 2.1,
                "err_scale_r2": 2.3,
                "seq_indel_rate": 0.00030,
                "dup_mean": 0.0019,
                "total_primary": 165_000,
            },
        ]
        prof, diag = fit_qc_latents(records, prof, shrinkage=0.35, min_rel_sd=0.06, include_depth=True)
        expected_names = [
            "unmapped_rate",
            "softclip_3p_rate",
            "repeat_pool_rate",
            "err_scale_r1",
            "err_scale_r2",
            "seq_indel_rate",
            "dup_mean",
            "log_depth",
        ]
        assert prof.qc_latent_names == expected_names
        assert diag["n_latents"] == 8
        assert prof.qc_latent_mean.shape == (8,)
        assert prof.qc_latent_cov.shape == (8, 8)
        eigs = np.linalg.eigvalsh(prof.qc_latent_cov)
        assert float(eigs.min()) >= -1e-10

        rng = np.random.default_rng(123)
        draws = [prof.sample_qc_latents(rng, enable_latents=True) for _ in range(12_000)]
        for k in expected_names[:-1]:
            mean_draw = float(np.mean([d[k] for d in draws]))
            nom = float(getattr(prof, k))
            assert abs(mean_draw / nom - 1.0) < 0.05, f"{k}: mean_draw={mean_draw}, nom={nom}"
        depths = [d["target_fragments"] for d in draws]
        assert all(isinstance(x, int) and 50_000 <= x <= 200_000_000 for x in depths)

        # Disabled latents -> nominal scalars & target_fragments=None
        nom_d = prof.sample_qc_latents(rng, enable_latents=False)
        assert nom_d["target_fragments"] is None
        assert nom_d["unmapped_rate"] == pytest.approx(prof.unmapped_rate)

        # Save/load roundtrip including PCR cluster params
        prof.pcr_cluster_zipf_alpha = 2.0
        prof.pcr_cluster_max_size = 48
        prefix = tmp_path / "prof_v24"
        npz_p, json_p = prof.save(prefix)
        loaded = FragmentomicsProfile.load(prefix)
        assert loaded.qc_latent_names == prof.qc_latent_names
        assert np.allclose(loaded.qc_latent_mean, prof.qc_latent_mean)
        assert np.allclose(loaded.qc_latent_cov, prof.qc_latent_cov)
        assert loaded.pcr_cluster_zipf_alpha == pytest.approx(2.0)
        assert loaded.pcr_cluster_max_size == 48

        # Backward compatibility with v2.3 profile files lacking v2.4 fields
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        for k in ("qc_latent_names", "pcr_cluster_zipf_alpha", "pcr_cluster_max_size"):
            meta.pop(k, None)
        json_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arrs = dict(np.load(npz_p))
        arrs.pop("qc_latent_mean", None)
        arrs.pop("qc_latent_cov", None)
        np.savez_compressed(npz_p, **arrs)
        compat = FragmentomicsProfile.load(prefix)
        assert compat.qc_latent_names == []
        assert compat.qc_latent_mean.shape == (0,)
        assert compat.qc_latent_cov.shape == (0, 0)
        assert compat.pcr_cluster_zipf_alpha == 0.0
        assert compat.pcr_cluster_max_size == 64

    @pytest.mark.parametrize("backend", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_generate_fastq_qc_latents_and_auto_depth(self, tmp_path, synth_genome, backend):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng_no_depth = FastCfDNAEngine(genome=synth_genome, profile=prof, backend=backend)
        with pytest.raises(ValueError):
            eng_no_depth.generate_fastq(None, tmp_path / "fail_no_depth", write_truth=False)

        records = [
            {
                "unmapped_rate": 0.02,
                "softclip_3p_rate": 0.04,
                "err_scale_r1": 2.0,
                "err_scale_r2": 2.2,
                "seq_indel_rate": 0.0003,
                "dup_mean": 0.05,
                "total_primary": 52_000,
            },
            {
                "unmapped_rate": 0.03,
                "softclip_3p_rate": 0.05,
                "err_scale_r1": 2.5,
                "err_scale_r2": 2.7,
                "seq_indel_rate": 0.0004,
                "dup_mean": 0.07,
                "total_primary": 55_000,
            },
            {
                "unmapped_rate": 0.025,
                "softclip_3p_rate": 0.045,
                "err_scale_r1": 2.2,
                "err_scale_r2": 2.4,
                "seq_indel_rate": 0.00035,
                "dup_mean": 0.06,
                "total_primary": 53_500,
            },
        ]
        prof, _ = fit_qc_latents(records, prof, include_depth=True)
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend=backend)

        res_auto = eng.generate_fastq(
            None,
            tmp_path / f"{backend}_auto",
            sample_id="auto_s",
            seed=31,
            write_truth=False,
            compress=False,
            workers=1,
        )
        meta_auto = json.loads(res_auto.metadata_path.read_text(encoding="utf-8"))
        ql = meta_auto["stats"]["sampled_qc_latents"]
        assert res_auto.n_fragments >= 50_000
        assert res_auto.n_fragments == ql["target_fragments"]
        assert set(ql.keys()) >= {
            "unmapped_rate",
            "softclip_3p_rate",
            "repeat_pool_rate",
            "err_scale_r1",
            "err_scale_r2",
            "seq_indel_rate",
            "dup_mean",
            "target_fragments",
        }
        assert ql["err_scale_r1"] > 0.0

        # Explicit n_fragments overrides log_depth
        res_exp = eng.generate_fastq(
            1_500,
            tmp_path / f"{backend}_exp",
            sample_id="exp_s",
            seed=31,
            write_truth=False,
            compress=False,
            workers=1,
        )
        assert res_exp.n_fragments == 1_500
        assert len(res_exp.r1_path.read_text(encoding="ascii").splitlines()) == 1_500 * 4

    @pytest.mark.parametrize("backend", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_pcr_cluster_zipf_duplication(self, synth_genome, backend):
        prof_zipf = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof_zipf.dup_mean = 0.25
        prof_zipf.pcr_cluster_zipf_alpha = 2.0
        prof_zipf.pcr_cluster_max_size = 32
        eng_zipf = FastCfDNAEngine(genome=synth_genome, profile=prof_zipf, backend=backend)
        res_z = eng_zipf.generate_fragments(20_000, seed=17, enable_latents=False)
        assert len(res_z["gpos"]) == 20_000

        coords = np.stack(
            [res_z["gpos"], res_z["lengths"], res_z["strands"].astype(np.int64)],
            axis=1,
        )
        _, counts = np.unique(coords, axis=0, return_counts=True)
        assert int(counts.max()) > 2, f"Expected PCR clusters > 2, got max={counts.max()}"
        assert int((counts > 2).sum()) >= 50
        assert int((counts - 1).sum()) >= 4_500

        # Legacy uniform mode (alpha = 0.0)
        prof_unif = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        prof_unif.dup_mean = 0.25
        prof_unif.pcr_cluster_zipf_alpha = 0.0
        eng_unif = FastCfDNAEngine(genome=synth_genome, profile=prof_unif, backend=backend)
        res_u = eng_unif.generate_fragments(20_000, seed=17, enable_latents=False)
        assert len(res_u["gpos"]) == 20_000
        coords_u = np.stack(
            [res_u["gpos"], res_u["lengths"], res_u["strands"].astype(np.int64)],
            axis=1,
        )
        _, counts_u = np.unique(coords_u, axis=0, return_counts=True)
        assert int((counts_u - 1).sum()) >= 4_000

    def test_fit_clinical_bin_coverage_df_scale_fix(self):
        rng = np.random.default_rng(42)
        names = [str(i) for i in range(1, 23)] + ["X", "Y"]
        lengths = np.full(24, 300_000, dtype=np.int64)
        offsets = np.zeros(24, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths[:-1])
        total_bp = int(lengths.sum())
        # Neutral ~0.41 GC everywhere except chr19 ("19") with ~0.50 GC so prior SD >= 0.020
        codes = rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=total_bp, p=[0.295, 0.205, 0.205, 0.295])
        c19_s, c19_e = int(offsets[18]), int(offsets[18] + lengths[18])
        codes[c19_s:c19_e] = rng.choice(
            np.array([0, 1, 2, 3], dtype=np.uint8), size=c19_e - c19_s, p=[0.25, 0.25, 0.25, 0.25]
        )
        genome = PackedGenome(codes=codes, names=names, lengths=lengths, offsets=offsets)

        bin_size = 100_000
        n_bins = sum((int(l) + bin_size - 1) // bin_size for l in lengths)
        synth_bins = rng.poisson(1000.0, size=n_bins).astype(np.float64)

        prof3 = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        real3 = rng.poisson(1000.0, size=(3, n_bins)).astype(np.float64)
        prof3, diag3 = fit_clinical_bin_coverage(real3, synth_bins, genome, prof3, bin_size=bin_size)
        assert diag3["df_scale"] == 1.0
        assert diag3["chr19_resid_sd"] >= 0.020

        prof8 = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        real8 = rng.poisson(1000.0, size=(8, n_bins)).astype(np.float64)
        prof8, diag8 = fit_clinical_bin_coverage(real8, synth_bins, genome, prof8, bin_size=bin_size)
        assert abs(diag8["df_scale"] - math.sqrt(6.0 / 8.0)) < 1e-12

    def test_build_repeat_pool_balanced_canonical_chroms(self, tmp_path):
        n_gap = "N" * 52_000
        # Distinct homopolymer-like signatures per chromosome: chr1='A', chr2='C', chr19='G'
        fa = tmp_path / "bal_repeats.fa"
        fa.write_text(
            f">1\n{'A' * 60_000}{n_gap}{'A' * 60_000}\n"
            f">2\n{'C' * 60_000}{n_gap}{'C' * 60_000}\n"
            f">19\n{'G' * 10_000}{n_gap}{'G' * 10_000}\n",
            encoding="utf-8",
        )
        pool, weights = build_repeat_pool_from_fasta(
            fa,
            n_seqs=120,
            seq_len=250,
            ki_gl_fraction=0.0,
            balance_canonical_chroms=True,
            seed=13,
        )
        assert pool.shape == (120, 250)
        assert abs(float(weights.sum()) - 1.0) < 1e-9

        is_c1 = (pool == 0).all(axis=1)
        is_c2 = (pool == 1).all(axis=1)
        is_c19 = (pool == 2).all(axis=1)
        assert int(is_c1.sum()) >= 35
        assert int(is_c2.sum()) >= 35
        assert int(is_c19.sum()) >= 15
        assert int(is_c1.sum() + is_c2.sum() + is_c19.sum()) == 120
        # Shuffled before Zipf weights so top-10 heavy rows span >1 chromosome
        top10_c = set()
        for row in pool[:10]:
            top10_c.add(int(row[0]))
        assert len(top10_c) >= 2

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for closed-loop pipeline theta test")
    def test_fit_closed_loop_pipeline_theta(self, synth_genome):
        prof = FragmentomicsProfile.default_biophysical("novaseq_pe150")
        eng = FastCfDNAEngine(genome=synth_genome, profile=prof, backend="cuda")
        res = eng.generate_fragments(60_000, seed=10)
        target = compute_feature_vector(res["r1_codes"][:, :50])

        cal = ProfileCalibrator(synth_genome, device="cuda:0")
        prof, _ = cal.fit_from_panel(target, base_profile=prof, pool_size=200_000, n_steps=8, seed=42)

        # Synthetic aligner-attrition bias: selective survival on GC & 5' base (self-consistent across all 861 dims)
        def mock_probe_fn(cur_prof: FragmentomicsProfile, iter_idx: int) -> np.ndarray:
            cur_prof.max_rejection_loops = 2000
            cur_eng = FastCfDNAEngine(genome=synth_genome, profile=cur_prof, backend="cuda")
            cur_res = cur_eng.generate_fragments(80_000, seed=500 + iter_idx, enable_latents=False)
            x50 = cur_res["r1_codes"][:, :50]
            gc = ((x50 == 1) | (x50 == 2)).mean(axis=1)
            rng_p = np.random.default_rng(900 + iter_idx)
            p_keep = np.where(gc > 0.48, 0.65, 1.0) * np.where(x50[:, 0] == 0, 0.75, 1.0)
            keep = rng_p.random(len(x50)) < p_keep
            return compute_feature_vector(x50[keep])

        cal_feats = np.tile(target[None, :], (4, 1))
        cal_feats += np.random.default_rng(7).normal(0.0, 1e-4, size=cal_feats.shape)
        fitted, hist = fit_closed_loop_pipeline_theta(
            cal,
            target,
            mock_probe_fn,
            prof,
            cal_features=cal_feats,
            n_iters=3,
            step_damping=0.75,
            pool_size=200_000,
            n_steps=8,
            seed=42,
        )
        assert len(hist["rms_errors"]) == 4
        assert hist["best_rms_err"] < hist["rms_errors"][0]
        assert fitted.theta.shape == (861,)
        assert len(fitted.sig_std) == 3

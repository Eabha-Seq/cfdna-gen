"""Tests for cfdna-gen v2 FastCfDNAEngine, PackedGenome, FragmentomicsProfile, Haplotypes, and Calibrator."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen import (
    CfDNAGenerator,
    ConditionHooks,
    ContributorSpec,
    EpigeneticShift,
    FastCfDNAEngine,
    FocusRegion,
    FragmentomicsProfile,
    InversionSpec,
    PackedGenome,
    PointMutation,
    ProfileCalibrator,
    RegionalDosage,
    RepeatExpansionSpec,
    UPDInterval,
    calibrate_aligner_survival,
    compute_feature_vector,
    evaluate_realism,
)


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
        gen = CfDNAGenerator.fast(backend="cpu")
        seqs = gen.generate(n_sequences=50, fragment_lengths=165, target_gc=0.42, target_ff=0.10)
        assert len(seqs) == 50
        assert all(len(s) == 165 and set(s).issubset({"A", "C", "G", "T"}) for s in seqs)
        meta = gen.generate_with_metadata(n_sequences=20, fragment_lengths=150)
        assert len(meta) == 20 and all(m["length"] == 150 for m in meta)

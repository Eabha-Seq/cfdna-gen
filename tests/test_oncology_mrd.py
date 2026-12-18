"""Unit and biophysical verification tests for Wave 2 Oncology ctDNA / MRD vertical.

Covers:
  - Commercially clean 50-gene GRCh38 panels (zero COSMIC license guardrail)
  - 3-contributor mixture (normal ~167 bp, tumor ctDNA ~143-148 bp, CHIP ~167 bp)
  - Vectorized somatic SNV and 1-30 bp indel overlay (exact realized VAF & R1/R2 integrity)
  - Paired inline duplex UMI tagging (3-6 bp + spacer, fgbio --strategy=Paired compatible)
  - Realistic PCR family size distributions (negbin & lognormal) with AB/BA + SSCS asymmetry
  - Pre-PCR DNA damage: 8-oxoG (G>T/C>A) and end-enriched deamination (C>T/G>A)
    retained on SSCS and suppressed on DCS to SEQC2 duplex floor (~1e-6 to 1e-5)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bench.core.audit import check_fastq_pair_no_leaks
from bench.mrd_v1.callers.base import MRDCallerInput
from bench.mrd_v1.callers.duplex_consensus_baseline import (
    PanelKmerIndex,
    call_sample_duplex_baseline,
)
from cfdna_gen.core.contributors import ContributorOverlayHook
from cfdna_gen.core.damage import DamageConfig, apply_pre_pcr_damage
from cfdna_gen.core.engine import FastCfDNAEngine
from cfdna_gen.core.genome import COMPLEMENT_LUT, GRCH38_CONTIG_LENGTHS, PackedGenome
from cfdna_gen.core.overlays.somatic import (
    MAX_SOMATIC_INDEL_BP,
    SomaticVariant,
    encode_acgt,
    inject_somatic_variants_molecules,
)
from cfdna_gen.core.umi import (
    DuplexUMIConfig,
    canonical_duplex_key,
    expand_duplex_pcr_reads,
    extract_inline_umi,
    sample_duplex_umis,
    sample_pcr_family_sizes,
)
from cfdna_gen.domains.oncology import (
    CHIP_HEMATOPOIETIC_MODE_BP,
    DEFAULT_CHIP_YAML,
    DEFAULT_PANEL_BED,
    DEFAULT_SOMATIC_TSV,
    NORMAL_HEMATOPOIETIC_MODE_BP,
    TUMOR_CTDNA_MODE_BP,
    OncologyMixtureConfig,
    OncologyMRDGenerator,
    assert_no_cosmic_text,
    build_oncology_hooks,
    build_synthetic_panel_genome,
    load_chip_confounders_yaml,
    load_mrd_panel_bed,
    load_somatic_variants_tsv,
    make_oncology_contributors,
    make_oncology_generator,
    make_oncology_length_ladders,
    make_oncology_profile,
)

# ---------------------------------------------------------------------------
# 1. Commercially Clean GRCh38 Panels & Zero-COSMIC Guardrail
# ---------------------------------------------------------------------------


def test_clean_grch38_panels_and_zero_cosmic_guardrail():
    panel = load_mrd_panel_bed(DEFAULT_PANEL_BED)
    assert panel.n_genes == 50
    assert len(panel.regions) >= 50
    for r in panel.regions:
        assert r.chrom in GRCH38_CONTIG_LENGTHS
        assert 0 <= r.start < r.end <= GRCH38_CONTIG_LENGTHS[r.chrom]

    som = load_somatic_variants_tsv(DEFAULT_SOMATIC_TSV, default_vaf=0.01)
    assert len(som) >= 15
    assert any(v.is_snv for v in som)
    assert any(v.variant_type == "DEL" and 1 <= v.abs_indel_size <= 30 for v in som)
    assert any(v.variant_type == "INS" and 1 <= v.abs_indel_size <= 30 for v in som)
    for v in som:
        assert any(r.contains(v.chrom, v.pos0, len(v.ref)) for r in panel.regions)

    chip, chip_meta = load_chip_confounders_yaml(DEFAULT_CHIP_YAML)
    chip_genes = {v.gene for v in chip}
    for required_gene in ("DNMT3A", "TET2", "ASXL1", "PPM1D", "TP53", "JAK2"):
        assert required_gene in chip_genes
    assert chip_meta["fragment_length_profile"]["shortened_like_ctdna"] is False
    assert chip_meta["fragment_length_profile"]["mode_bp"] == pytest.approx(167.0)
    for v in chip:
        assert 0.002 <= v.vaf <= 0.050
        assert any(r.contains(v.chrom, v.pos0, len(v.ref)) for r in panel.regions)

    # Zero-COSMIC guardrail rejects COSMIC IDs/attributions while allowing clean headers
    assert_no_cosmic_text("ClinVar / TCGA MC3 / SEQC2 — zero COSMIC data")
    for bad in ("COSM476", "COSV55497369", "Derived from COSMIC v98"):
        with pytest.raises(ValueError, match="COSMIC"):
            assert_no_cosmic_text(bad, label="unit_test")


# ---------------------------------------------------------------------------
# 2. 3-Contributor Mixture & CHIP Length = Hematopoietic (~167 bp vs ~145 bp)
# ---------------------------------------------------------------------------


def test_three_contributor_lengths_chip_matches_hematopoietic_not_ctdna():
    prof = make_oncology_profile()
    ladders = make_oncology_length_ladders(prof)
    lv = prof.len_values

    norm_mode = int(lv[int(np.argmax(ladders["normal_hematopoietic"]))])
    tum_mode = int(lv[int(np.argmax(ladders["tumor_ctdna"]))])
    chip_mode = int(lv[int(np.argmax(ladders["chip_hematopoietic"]))])

    assert 164 <= norm_mode <= 170
    assert 143 <= tum_mode <= 148
    assert chip_mode == norm_mode
    assert NORMAL_HEMATOPOIETIC_MODE_BP == 167.0
    assert 143.0 <= TUMOR_CTDNA_MODE_BP <= 148.0
    assert CHIP_HEMATOPOIETIC_MODE_BP == 167.0

    # Verify empirical generated molecule lengths across all 3 contributors
    gen, som_vars, chip_vars, _ = make_oncology_generator(synthetic=True)
    active_som = [v.with_vaf(0.05) for v in som_vars[:4]]
    active_chip = [v.with_vaf(0.04) for v in chip_vars[:4]]
    active_panel = gen.panel.regions_covering_variants(active_som + active_chip)
    mix = OncologyMixtureConfig(
        tumor_vaf=0.05,
        tumor_fraction=0.20,
        chip_fraction=0.20,
        somatic_variants=active_som,
        chip_variants=active_chip,
    )
    mol_data = gen.generate_molecules(mix, n_molecules=6_000, seed=101, active_panel=active_panel)
    fl = mol_data["ref_lengths"]
    cid = mol_data["contributor_ids"]

    norm_fl = fl[cid == 0]
    tum_fl = fl[cid == 1]
    chip_fl = fl[cid == 2]

    assert len(norm_fl) > 2_500 and len(tum_fl) > 900 and len(chip_fl) > 900
    # Tumor ctDNA is markedly shortened compared to normal (~20+ bp shorter)
    assert float(norm_fl.mean() - tum_fl.mean()) > 15.0
    assert float(np.mean(tum_fl < 150)) > 0.50
    # CHIP confounder has hematopoietic fragment length — NOT shortened like tumor ctDNA!
    assert abs(float(chip_fl.mean() - norm_fl.mean())) < 4.0
    assert float(chip_fl.mean() - tum_fl.mean()) > 15.0
    assert abs(float(np.mean(chip_fl < 150)) - float(np.mean(norm_fl < 150))) < 0.06


def test_oncology_hooks_plug_directly_into_wave0_fast_engine():
    panel = load_mrd_panel_bed()
    som = load_somatic_variants_tsv(default_vaf=0.05)[:2]
    chip, _ = load_chip_confounders_yaml()
    chip = [v.with_vaf(0.05) for v in chip[:2]]
    genome, proj_panel, proj_som, proj_chip = build_synthetic_panel_genome(panel, som, chip, seed=7)
    prof = make_oncology_profile(read_length=150, paired=True)

    mix = OncologyMixtureConfig(
        tumor_vaf=0.05,
        tumor_fraction=0.25,
        chip_fraction=0.25,
        somatic_variants=proj_som,
        chip_variants=proj_chip,
    )
    contribs = make_oncology_contributors(mix, prof, genome=genome, seed=11)
    assert len(contribs) == 3
    assert isinstance(contribs[1].haplotype_overlay, ContributorOverlayHook)
    assert isinstance(contribs[2].haplotype_overlay, ContributorOverlayHook)

    hooks = build_oncology_hooks(mix, prof, panel=proj_panel.regions_covering_variants(proj_som + proj_chip), genome=genome, seed=11)
    with FastCfDNAEngine(genome=genome, profile=prof, backend="cpu") as eng:
        frags = eng.generate_fragments(600, hooks=hooks, seed=11)
    cnames = np.array(frags["contributor_names"])
    lens = frags["lengths"]
    assert set(cnames.tolist()) == {"normal_hematopoietic", "tumor_ctdna", "chip_hematopoietic"}
    assert float(lens[cnames == "normal_hematopoietic"].mean()) - float(lens[cnames == "tumor_ctdna"].mean()) > 12.0
    assert abs(float(lens[cnames == "chip_hematopoietic"].mean()) - float(lens[cnames == "normal_hematopoietic"].mean())) < 8.0


# ---------------------------------------------------------------------------
# 3. Vectorized Somatic SNV & 1-30 bp Indel Overlay
# ---------------------------------------------------------------------------


def test_somatic_overlay_exact_vaf_snvs_and_1_to_30bp_indels():
    genome = PackedGenome.synthetic_human(contig_lengths={"1": 20_000}, seed=55)
    codes = np.array(genome.codes, dtype=np.uint8, copy=True)

    # Plant deterministic non-colliding REF sequences at 4 loci: SNV, 1bp ins, 15bp del, 30bp del
    v_snv = SomaticVariant("1", 2000, "C", "T", vaf=0.01, gene="KRAS", variant_id="V_SNV")
    v_ins1 = SomaticVariant("1", 5000, "G", "GT", vaf=0.02, gene="ASXL1", variant_id="V_INS1")
    v_del15 = SomaticVariant("1", 8000, "GGAATTAAGAGAAGCA", "G", vaf=0.05, gene="EGFR", variant_id="V_DEL15")
    v_del30 = SomaticVariant("1", 12000, "A" + "CGTACGTACG" * 3, "A", vaf=0.0001, gene="APC", variant_id="V_DEL30")

    for v in (v_snv, v_ins1, v_del15, v_del30):
        rc = encode_acgt(v.ref)
        codes[v.pos0 : v.pos0 + len(rc)] = rc
    genome.codes = codes

    # >30 bp indel must be rejected
    with pytest.raises(ValueError, match=str(MAX_SOMATIC_INDEL_BP)):
        SomaticVariant("1", 1000, "A", "A" + "C" * 31, vaf=0.01)

    # Construct 10,000 molecules covering the 30-bp del locus (testing exact 0.01% = 1e-4 VAF!)
    # plus 200 molecules covering each of the other 3 loci.
    gpos_list, fl_list, cid_list = [], [], []
    for locus_pos, n_tot, n_tum in ((2000, 200, 40), (5000, 200, 40), (8000, 200, 40), (12000, 10_000, 200)):
        gpos_list.append(np.full(n_tot, locus_pos - 60, dtype=np.int64))
        fl_list.append(np.full(n_tot, 150, dtype=np.int64))
        c = np.zeros(n_tot, dtype=np.int32)
        c[:n_tum] = 1
        cid_list.append(c)

    gpos = np.concatenate(gpos_list)
    fl = np.concatenate(fl_list)
    cid = np.concatenate(cid_list)
    col = np.arange(150, dtype=np.int64)[None, :]
    watson = genome.codes[gpos[:, None] + col].copy()

    res1 = inject_somatic_variants_molecules(
        watson,
        gpos,
        fl,
        cid,
        target_contributor_id=1,
        variants=[v_snv, v_ins1, v_del15, v_del30],
        genome=genome,
        seed=42,
        allocation_mode="exact",
        denominator="all",
    )
    res2 = inject_somatic_variants_molecules(
        watson,
        gpos,
        fl,
        cid,
        target_contributor_id=1,
        variants=[v_snv, v_ins1, v_del15, v_del30],
        genome=genome,
        seed=42,
        allocation_mode="exact",
        denominator="all",
    )
    # 100% deterministic
    assert np.array_equal(res1.watson_mol, res2.watson_mol)
    assert np.array_equal(res1.crick_on_ref_mol, res2.crick_on_ref_mol)
    assert np.array_equal(res1.eff_lengths, res2.eff_lengths)

    rec = {r.variant_id: r for r in res1.records}
    # Exact realized VAFs across SNV, 1-bp ins, 15-bp del, and 0.01% (1e-4) 30-bp del
    assert rec["V_SNV"].n_mutated == 2 and rec["V_SNV"].realized_vaf == pytest.approx(0.01)
    assert rec["V_INS1"].n_mutated == 4 and rec["V_INS1"].realized_vaf == pytest.approx(0.02)
    assert rec["V_DEL15"].n_mutated == 10 and rec["V_DEL15"].realized_vaf == pytest.approx(0.05)
    assert rec["V_DEL30"].n_mutated == 1 and rec["V_DEL30"].realized_vaf == pytest.approx(0.0001)

    # Verify exact effective lengths & exact Watson-Crick complementarity on every mutated molecule
    for vid, exp_len in (("V_SNV", 150), ("V_INS1", 151), ("V_DEL15", 135), ("V_DEL30", 120)):
        mut_idx = rec[vid].mutated_molecule_indices
        assert len(mut_idx) > 0
        assert np.all(cid[mut_idx] == 1)  # ONLY target contributor molecules mutated
        assert np.all(res1.eff_lengths[mut_idx] == exp_len)
        for i in mut_idx:
            L = int(res1.eff_lengths[i])
            assert np.array_equal(res1.crick_on_ref_mol[i, :L], COMPLEMENT_LUT[res1.watson_mol[i, :L]])
            # Verify flanking suffix beyond indel matches genome reference shifted cleanly
            if vid == "V_DEL15":
                expected_mol = np.concatenate([
                    genome.codes[7940:8000],
                    encode_acgt("G"),
                    genome.codes[8016:8090],
                ])
                assert np.array_equal(res1.watson_mol[i, :L], expected_mol)
            elif vid == "V_INS1":
                expected_mol = np.concatenate([
                    genome.codes[4940:5000],
                    encode_acgt("GT"),
                    genome.codes[5001:5090],
                ])
                assert np.array_equal(res1.watson_mol[i, :L], expected_mol)


# ---------------------------------------------------------------------------
# 4. Duplex UMI Pairing (fgbio --strategy=Paired) & PCR Family Tree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dist", ["negbin", "lognormal"])
@pytest.mark.parametrize("umi_len", [3, 4, 6])
def test_duplex_umi_pairing_and_pcr_family_tree(dist: str, umi_len: int):
    cfg = DuplexUMIConfig(
        umi_length=umi_len,
        spacer="AT",
        family_size_dist=dist,  # type: ignore[arg-type]
        mean_strand_family_size=2.5,
        strand_dispersion=1.2 if dist == "negbin" else 0.6,
        strand_asymmetry_alpha=1.5,
        pcr_error_rate=5.0e-4,
        early_pcr_error_rate=1.0e-4,
    )
    assert cfg.fgbio_read_structure == f"{umi_len}M2S+T"
    assert cfg.fgbio_paired_read_structure == (f"{umi_len}M2S+T", f"{umi_len}M2S+T")

    rng = np.random.default_rng(77)
    n_mol = 600
    ua, ub = sample_duplex_umis(n_mol, cfg, rng)
    assert ua.shape == (n_mol, umi_len) and ub.shape == (n_mol, umi_len)
    # Disallow palindromic equal pairs so AB/BA are unambiguous for fgbio Paired
    assert not np.any(np.all(ua == ub, axis=1))

    n_ab, n_ba = sample_pcr_family_sizes(n_mol, cfg, rng)
    assert np.all(n_ab + n_ba >= 1)
    # Both duplex (AB+BA) and single-strand (SSCS-only) families must occur naturally
    assert np.count_nonzero((n_ab >= 1) & (n_ba >= 1)) > 100
    assert np.count_nonzero((n_ab >= 1) ^ (n_ba >= 1)) > 50

    # Expand molecules and verify exact paired UMI swapping between AB (F1R2) and BA (F2R1)
    mol_len = 140
    watson = rng.integers(0, 4, size=(n_mol, mol_len), dtype=np.uint8)
    crick = COMPLEMENT_LUT[watson]
    eff_lens = np.full(n_mol, mol_len, dtype=np.int64)
    exp = expand_duplex_pcr_reads(
        watson,
        crick,
        eff_lens,
        cfg,
        read_length=150,
        rng=np.random.default_rng(88),
    )
    assert exp.n_reads == int(exp.n_ab.sum() + exp.n_ba.sum())
    assert exp.r1_codes.shape == (exp.n_reads, 150)
    assert exp.r2_codes.shape == (exp.n_reads, 150)
    assert exp.pcr_late_error_count > 0

    # Pick a duplex molecule with both AB and BA reads and verify canonical pairing
    dup_mol = int(np.nonzero((exp.n_ab >= 1) & (exp.n_ba >= 1))[0][0])
    ab_rows = np.nonzero((exp.mol_indices == dup_mol) & exp.is_ab)[0]
    ba_rows = np.nonzero((exp.mol_indices == dup_mol) & (~exp.is_ab))[0]
    from cfdna_gen.core.genome import CODE_TO_ASCII

    ab_r1 = CODE_TO_ASCII[exp.r1_codes[ab_rows[0]]].tobytes().decode("ascii")
    ab_r2 = CODE_TO_ASCII[exp.r2_codes[ab_rows[0]]].tobytes().decode("ascii")
    ba_r1 = CODE_TO_ASCII[exp.r1_codes[ba_rows[0]]].tobytes().decode("ascii")
    ba_r2 = CODE_TO_ASCII[exp.r2_codes[ba_rows[0]]].tobytes().decode("ascii")

    u_ab1, sp_ab1, _ = extract_inline_umi(ab_r1, umi_len, 2)
    u_ab2, sp_ab2, _ = extract_inline_umi(ab_r2, umi_len, 2)
    u_ba1, sp_ba1, _ = extract_inline_umi(ba_r1, umi_len, 2)
    u_ba2, sp_ba2, _ = extract_inline_umi(ba_r2, umi_len, 2)

    assert sp_ab1 == sp_ab2 == sp_ba1 == sp_ba2 == "AT"
    assert u_ab1 == u_ba2 and u_ab2 == u_ba1 and u_ab1 != u_ab2
    key_ab, tag_ab = canonical_duplex_key(u_ab1, u_ab2, is_f1r2=True)
    key_ba, tag_ba = canonical_duplex_key(u_ba1, u_ba2, is_f1r2=False)
    assert key_ab == key_ba
    assert tag_ab == "AB" and tag_ba == "BA"


# ---------------------------------------------------------------------------
# 5. Pre-PCR Damage: G>T / C>T Enrichment on SSCS vs. Suppression on DCS
# ---------------------------------------------------------------------------


def test_pre_pcr_damage_oxog_and_end_deamination_sscs_vs_dcs(tmp_path: Path):
    # Direct molecular-level verification of pre-PCR damage physics
    rng = np.random.default_rng(123)
    n_mol = 4_000
    L = 160
    watson = rng.integers(0, 4, size=(n_mol, L), dtype=np.uint8)
    crick = COMPLEMENT_LUT[watson]
    eff_lens = np.full(n_mol, L, dtype=np.int64)
    dmg_cfg = DamageConfig(
        oxog_rate=8.0e-4,
        deam_end_rate=5.0e-3,
        deam_interior_rate=2.0e-4,
        deam_end_decay_bp=4.0,
        duplex_floor_rate=3.0e-6,
    )
    w_d, c_d, stats = apply_pre_pcr_damage(watson, crick, eff_lens, dmg_cfg, rng)
    assert stats.watson_oxog_events > 20 and stats.crick_oxog_events > 20
    assert stats.watson_deam_events > 20 and stats.crick_deam_events > 20
    # End cytosine deamination must be strongly enriched vs interior (>3x)
    assert stats.deam_end_enrichment > 3.0
    # Almost all single-strand lesions must be discordant between Watson & Crick
    both_mut = (w_d != watson) & (c_d != crick)
    single_mut = (w_d != watson) ^ (c_d != crick)
    assert int(np.count_nonzero(single_mut)) > 100
    assert int(np.count_nonzero(both_mut)) <= 15

    # End-to-end FASTQ -> blinded Duplex Consensus verification (SSCS vs DCS)
    panel = load_mrd_panel_bed()
    som = load_somatic_variants_tsv()[:2]
    chip, _ = load_chip_confounders_yaml()
    genome, proj_panel, proj_som, _ = build_synthetic_panel_genome(panel, som, chip[:2], seed=99)
    sub_panel = proj_panel.regions_covering_variants(proj_som)

    # Use germline_snp_rate=0 to inspect pure error floor cleanly without polymorphism masking noise
    prof = make_oncology_profile(read_length=150, paired=True, germline_haploid_snp_rate=0.0)
    umi_cfg = DuplexUMIConfig(
        umi_length=4,
        spacer="AT",
        mean_strand_family_size=3.0,
        strand_asymmetry_alpha=3.0,
        pcr_error_rate=3.0e-4,
        early_pcr_error_rate=5.0e-5,
    )
    gen = OncologyMRDGenerator(
        genome=genome,
        panel=sub_panel,
        profile=prof,
        umi_config=umi_cfg,
        damage_config=DamageConfig(
            oxog_rate=6.0e-4,
            deam_end_rate=4.0e-3,
            deam_interior_rate=2.0e-4,
            deam_end_decay_bp=4.0,
            duplex_floor_rate=3.0e-6,
        ),
    )
    mix = OncologyMixtureConfig(tumor_vaf=0.0, somatic_variants=(), chip_variants=())
    res = gen.generate_fastq(mix, output_dir=tmp_path, sample_id="DMG1", n_molecules=3_000, seed=2026)

    # Zero-leakage check on emitted FASTQ pair
    leak = check_fastq_pair_no_leaks(res.r1_path, res.r2_path, sample_id="DMG1", expected_read_length=150)
    assert leak.passed is True

    # Run strictly label-blind duplex consensus caller to measure Raw vs SSCS vs DCS error floors
    idx = PanelKmerIndex(genome, sub_panel, k=19)
    pred = call_sample_duplex_baseline(
        MRDCallerInput(sample_id="DMG1", r1_path=res.r1_path, r2_path=res.r2_path),
        index=idx,
        candidate_variants=proj_som,
        umi_length=4,
        spacer_length=2,
    )
    bg = pred.background_error

    # Raw > SSCS >> DCS suppression hierarchy
    assert bg.raw_error_rate > bg.sscs_error_rate
    assert bg.sscs_error_rate > bg.dcs_error_rate * 10.0
    # SEQC2 duplex error floor (<= 2e-5)
    assert bg.dcs_error_rate < 2.0e-5
    # 8-oxoG G>T / C>A retained on SSCS and heavily suppressed on DCS
    assert bg.sscs_oxog_rate > 2.0e-4
    assert bg.dcs_oxog_rate < bg.sscs_oxog_rate * 0.1
    # End-repair C>T / G>A enriched at fragment ends on SSCS vs interior AND suppressed on DCS
    assert bg.sscs_deam_end_rate > bg.sscs_deam_interior_rate * 2.5
    assert bg.dcs_deam_end_rate < bg.sscs_deam_end_rate * 0.1

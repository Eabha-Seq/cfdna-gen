"""Unit, determinism, zero-leakage, CHIP-rejection, and report tests for MRD Bench v1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.core.audit import check_blinded_directory_no_leaks, check_header_line
from bench.core.checksums import verify_manifest_checksums
from bench.core.plan import ArmSpec, load_manifest, save_manifest
from bench.mrd_v1 import ID_PREFIX, PLAN_RNG_SEED
from bench.mrd_v1.callers import (
    MRDCallerInput,
    build_fgbio_mutect2_commands,
    parse_mutect2_vcf,
    run_duplex_consensus_baseline,
    run_fgbio_mutect2_caller,
)
from bench.mrd_v1.evaluate import evaluate_benchmark
from bench.mrd_v1.generate import generate_benchmark_dataset, verify_sample_determinism
from bench.mrd_v1.plan import SMOKE_CHIP_IDS, SMOKE_SOMATIC_IDS, build_manifest
from bench.mrd_v1.report import render_markdown_report, write_report
from cfdna_gen.core.overlays.somatic import SomaticVariant

# ---------------------------------------------------------------------------
# 1. Deterministic Manifest & 6 Benchmark Arms
# ---------------------------------------------------------------------------


def test_mrd_plan_manifest_arms_and_determinism(tmp_path: Path):
    m1 = build_manifest(mode="full_spec", created_at_utc="2026-12-18T00:00:00Z")
    m2 = build_manifest(mode="full_spec", created_at_utc="2026-12-18T00:00:00Z")
    assert m1.to_dict() == m2.to_dict()
    assert m1.plan_rng_seed == PLAN_RNG_SEED
    assert m1.id_prefix == ID_PREFIX

    arm_ids = [a.arm_id for a in m1.arms]
    assert arm_ids == [
        "neg_clean",
        "neg_chip_confounder",
        "mrd_vaf_100",
        "mrd_vaf_010",
        "mrd_vaf_005",
        "mrd_vaf_001",
    ]
    assert m1.counts["total_samples"] == 30
    assert len({s.sample_id for s in m1.samples}) == 30
    assert len({s.seed for s in m1.samples}) == 30
    assert all(s.sample_id.startswith("MB1-") for s in m1.samples)
    assert m1.generator["commercial_license_clean"] is True

    m_smoke = build_manifest(mode="smoke", created_at_utc="2026-12-18T00:00:00Z")
    assert m_smoke.counts["total_samples"] == 12
    assert [a.arm_id for a in m_smoke.arms] == arm_ids

    out = save_manifest(m_smoke, tmp_path / "manifest.json")
    loaded = load_manifest(out)
    assert loaded.to_dict() == m_smoke.to_dict()


# ---------------------------------------------------------------------------
# 2. Zero-Leakage, Dual SHA-256 Checksums, Determinism & CHIP Rejection E2E
# ---------------------------------------------------------------------------


def test_mrd_bench_end_to_end_blinding_determinism_and_chip_rejection(tmp_path: Path):
    mini_arms = [
        ArmSpec("neg_clean", "Clean Neg", "MRD_NEGATIVE", "neg_clean", "test", 1, "clean", 0.0, metadata={"tumor_vaf": 0.0, "has_chip": False}),
        ArmSpec("neg_chip_confounder", "CHIP Neg", "MRD_NEGATIVE", "neg_chip_confounder", "test", 1, "chip", 0.0, metadata={"tumor_vaf": 0.0, "has_chip": True}),
        ArmSpec("mrd_vaf_100", "MRD 1.0%", "MRD_POSITIVE", "mrd_vaf_100", "test", 1, "vaf1", 0.01, metadata={"tumor_vaf": 0.01, "has_chip": False}),
        ArmSpec("mrd_vaf_010", "MRD 0.1%", "MRD_POSITIVE", "mrd_vaf_010", "test", 1, "vaf01", 0.001, metadata={"tumor_vaf": 0.001, "has_chip": False}),
    ]
    manifest = build_manifest(
        mode="smoke",
        n_molecules=6_000,
        synthetic_genome=True,
        arms=mini_arms,
        created_at_utc="2026-12-18T00:00:00Z",
    )

    out_dir = tmp_path / "mrd_run"
    manifest, gen, som_cat, chip_cat, _ = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        synthetic=True,
    )

    # Zero-leakage audit & directory isolation
    assert manifest.leak_check_summary["all_passed"] is True
    assert manifest.leak_check_summary["samples_passed"] == 4
    assert manifest.leak_check_summary["blinded_dir_passed"] is True
    assert check_header_line("@LH001:1:1101:000000000") == []
    assert check_header_line("@LH001:1:1101:000000000 tumor_vaf_100")

    # Truth files exist ONLY in truth/, NEVER in blinded/
    for s in manifest.samples:
        assert (out_dir / "truth" / s.sample_id / f"{s.sample_id}.truth.tsv.gz").is_file()
        assert (out_dir / "truth" / s.sample_id / f"{s.sample_id}.metadata.json").is_file()
        blinded_files = sorted(p.name for p in (out_dir / "blinded" / s.sample_id).iterdir())
        assert blinded_files == [f"{s.sample_id}_R1.fastq.gz", f"{s.sample_id}_R2.fastq.gz"]

    # Dual SHA-256 checksums verify 100%
    chk = verify_manifest_checksums(manifest, work_root=out_dir, check_content_sha256=True)
    assert chk["ok"] is True
    assert chk["matched_digests"] == chk["checked_digests"]
    assert chk["checked_digests"] == 20  # 4 samples x (r1_gz, r2_gz, r1_raw, r2_raw, truth)

    # Byte-exact determinism check across independent runs
    det = verify_sample_determinism(
        manifest.samples[0],
        work_dir=tmp_path / "det",
        synthetic=True,
        n_molecules_override=1_500,
        smoke_subset=True,
    )
    assert det["byte_identical"] is True

    # Run strictly label-blind duplex consensus baseline caller
    cand_vars = [v for v in som_cat if v.variant_id in set(SMOKE_SOMATIC_IDS)] + [
        v for v in chip_cat if v.variant_id in set(SMOKE_CHIP_IDS)
    ]
    active_panel = gen.panel.regions_covering_variants(cand_vars, include_background_regions=2)
    caller_out = run_duplex_consensus_baseline(
        manifest,
        work_root=out_dir,
        genome=gen.genome,
        panel=active_panel,
        candidate_variants=cand_vars,
        output_path=out_dir / "callers" / "duplex_consensus_baseline_output.json",
    )
    assert caller_out.status == "completed"
    assert len(caller_out.predictions) == 4

    by_arm = {s.arm_id: s.sample_id for s in manifest.samples}
    pred_by_id = {p.sample_id: p for p in caller_out.predictions}

    # Clean negative control -> MRD_NEGATIVE
    p_clean = pred_by_id[by_arm["neg_clean"]]
    assert p_clean.mrd_call == "MRD_NEGATIVE"
    assert p_clean.n_somatic_calls == 0

    # CHIP confounder control -> 0% CHIP false-positive rate (canonical + TP53 length rejected!)
    p_chip = pred_by_id[by_arm["neg_chip_confounder"]]
    assert p_chip.mrd_call == "MRD_NEGATIVE"
    assert p_chip.n_somatic_calls == 0
    assert p_chip.n_chip_filtered >= 4

    # 1.0% VAF ctDNA -> MRD_POSITIVE, detects BOTH SNVs and indels!
    p_100 = pred_by_id[by_arm["mrd_vaf_100"]]
    assert p_100.mrd_call == "MRD_POSITIVE"
    assert p_100.n_somatic_calls >= 5
    called_types = {vc.variant_type for vc in p_100.variant_calls if vc.called_somatic}
    assert "SNV" in called_types
    assert ("DEL" in called_types) or ("INS" in called_types)

    # Evaluate & render Markdown report
    results = evaluate_benchmark(
        manifest,
        [caller_out],
        checksum_verification=chk,
        determinism_check=det,
        output_path=out_dir / "results.json",
    )
    cm = results["callers"]["duplex_consensus_baseline"]["chip_confounder_metrics"]
    assert cm["sample_fp_rate"] == pytest.approx(0.0)
    assert cm["variant_fp_rate"] == pytest.approx(0.0)
    bg = results["callers"]["duplex_consensus_baseline"]["background_error"]["all_samples"]
    assert bg["raw_error_rate"] > bg["sscs_error_rate"] > bg["dcs_error_rate"]

    md = render_markdown_report(manifest, results)
    for token in (
        "MRD Bench v1",
        "zero COSMIC",
        "neg_clean",
        "neg_chip_confounder",
        "mrd_vaf_100",
        "Raw Reads",
        "SSCS",
        "DCS",
        "Fragment-Length Separation",
        "Dual SHA-256",
    ):
        assert token in md

    rep_path = write_report(manifest, results, out_dir / "MRD_BENCH_V1.md")
    assert rep_path.is_file()
    assert json.loads((out_dir / "results.json").read_text(encoding="utf-8"))["determinism_check"]["byte_identical"] is True

    # Tampering check: planting a truth file into blinded/ must be caught
    (out_dir / "blinded" / by_arm["neg_clean"] / "leak.truth.tsv.gz").write_bytes(b"bad")
    assert check_blinded_directory_no_leaks(out_dir / "blinded").passed is False


# ---------------------------------------------------------------------------
# 3. Optional fgbio + Mutect2 Adapter Contract & VCF Parsing
# ---------------------------------------------------------------------------


def test_fgbio_mutect2_adapter_commands_vcf_parser_and_graceful_fallback(tmp_path: Path):
    inp = MRDCallerInput(
        sample_id="MB1-0001",
        r1_path=tmp_path / "MB1-0001_R1.fastq.gz",
        r2_path=tmp_path / "MB1-0001_R2.fastq.gz",
    )
    cmds = build_fgbio_mutect2_commands(
        inp,
        work_dir=tmp_path / "work",
        reference_fasta=tmp_path / "grch38.fa",
        panel_bed=tmp_path / "panel.bed",
    )
    joined = [" ".join(c) for c in cmds]
    assert any("FastqToBam" in c and "4M2S+T" in c for c in joined)
    assert any("GroupReadsByUmi" in c and "--strategy=Paired" in c for c in joined)
    assert any("CallDuplexConsensusReads" in c for c in joined)
    assert any("Mutect2" in c for c in joined)

    # Test Mutect2 VCF parsing & canonical CHIP filtering
    v_kras = SomaticVariant("12", 25245349, "C", "T", vaf=0.01, gene="KRAS", variant_id="SOM_KRAS_G12D")
    v_dnmt = SomaticVariant("2", 25234372, "C", "T", vaf=0.015, gene="DNMT3A", variant_id="CHIP_DNMT3A_R882H")
    vcf = tmp_path / "MB1-0001.mutect2.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tMB1-0001\n"
        "chr12\t25245350\t.\tC\tT\t.\tPASS\t.\tGT:AD:DP\t0/1:990,10:1000\n"
        "chr2\t25234373\t.\tC\tT\t.\tPASS\t.\tGT:AD:DP\t0/1:985,15:1000\n",
        encoding="utf-8",
    )
    calls = {c.variant_id: c for c in parse_mutect2_vcf(vcf, [v_kras, v_dnmt])}
    assert calls["SOM_KRAS_G12D"].called_somatic is True
    assert calls["SOM_KRAS_G12D"].dcs_vaf == pytest.approx(0.01)
    assert calls["CHIP_DNMT3A_R882H"].called_somatic is False
    assert calls["CHIP_DNMT3A_R882H"].filter_status == "CHIP_GENE_FILTERED"

    # Precomputed VCF directory scoring path
    manifest = build_manifest(
        mode="smoke",
        arms=[ArmSpec("mrd_vaf_100", "MRD", "MRD_POSITIVE", "mrd_vaf_100", "test", 1, "mrd", 0.01)],
    )
    manifest.samples[0].artifacts.r1_path = str(inp.r1_path)
    manifest.samples[0].artifacts.r2_path = str(inp.r2_path)
    out_pre = run_fgbio_mutect2_caller(
        manifest,
        work_root=tmp_path,
        candidate_variants=[v_kras, v_dnmt],
        precomputed_vcf_dir=tmp_path,
    )
    assert out_pre.status == "completed"
    assert len(out_pre.predictions) == 1
    assert out_pre.predictions[0].mrd_call == "MRD_POSITIVE"

    # Without binaries or reference FASTA, gracefully reports status='unavailable'
    out_unavail = run_fgbio_mutect2_caller(
        manifest,
        work_root=tmp_path,
        candidate_variants=[v_kras, v_dnmt],
        reference_fasta=None,
        panel_bed=None,
    )
    assert out_unavail.status == "unavailable"

"""Unit, caller accuracy, zero-leakage, determinism, and end-to-end tests for Transplant Bench v1."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from bench.core.audit import (
    check_blinded_directory_no_leaks,
    check_fastq_pair_no_leaks,
    check_header_line,
)
from bench.core.plan import ArmSpec, load_manifest, save_manifest
from bench.transplant_v1 import (
    ID_PREFIX,
    PLAN_RNG_SEED,
    TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
)
from bench.transplant_v1.callers import estimate_ddcfdna_em, run_em_ddcfdna_baseline
from bench.transplant_v1.callers.em_ddcfdna_baseline import _parse_samtools_pileup_bases
from bench.transplant_v1.evaluate import evaluate_benchmark
from bench.transplant_v1.generate import (
    generate_benchmark_dataset,
    verify_manifest_checksums,
    verify_sample_determinism,
)
from bench.transplant_v1.plan import build_manifest
from bench.transplant_v1.report import render_markdown_report
from cfdna_gen.domains.transplant import simulate_donor_recipient_genotypes


# ---------------------------------------------------------------------------
# 1. Deterministic Plan, Arms & Opaque Sample IDs
# ---------------------------------------------------------------------------


def test_transplant_plan_arms_and_determinism(tmp_path: Path):
    m1 = build_manifest(mode="full_spec", created_at_utc="2026-12-18T00:00:00Z")
    m2 = build_manifest(mode="full_spec", created_at_utc="2026-12-18T00:00:00Z")
    assert m1.to_dict() == m2.to_dict()
    assert m1.plan_rng_seed == PLAN_RNG_SEED
    assert m1.id_prefix == ID_PREFIX

    expected_arms = {
        "healthy_000": (0.0000, "unrelated"),
        "subclinical_015": (0.0015, "unrelated"),
        "borderline_050": (0.0050, "unrelated"),
        "rejection_100": (0.0100, "unrelated"),
        "rejection_300": (0.0300, "unrelated"),
        "related_ibd_100": (0.0100, "full_sibling"),
    }
    assert {a.arm_id for a in m1.arms} == set(expected_arms)
    for arm in m1.arms:
        exp_f, exp_rel = expected_arms[arm.arm_id]
        assert arm.fraction == pytest.approx(exp_f)
        assert arm.metadata["relatedness"] == exp_rel

    # Unique TB1-0001.. opaque IDs and unique RNG seeds
    ids = [s.sample_id for s in m1.samples]
    seeds = [s.seed for s in m1.samples]
    assert len(ids) == len(set(ids)) == 60
    assert len(seeds) == len(set(seeds)) == 60
    assert all(sid.startswith("TB1-") for sid in ids)

    # Shuffled order: sample IDs must not be grouped monotonically by arm
    arm_seq = [s.arm_id for s in m1.samples]
    assert arm_seq != sorted(arm_seq)

    # Roundtrip JSON serialization
    p = save_manifest(m1, tmp_path / "manifest.json")
    loaded = load_manifest(p)
    assert loaded.to_dict() == m1.to_dict()


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Header & Blinded Directory Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_header",
    [
        "@LH001:1:1101:000000001 donor",
        "@donor_1_1000_+_kidney",
        "@TB1_rejection_100:1:1101:000000001",
        "@LH001:1:1101:000000001 full_sibling",
        "@graft:1:1101:000000001",
    ],
)
def test_transplant_leak_audit_rejects_leaky_headers(bad_header: str):
    assert check_header_line(bad_header, forbidden_tokens=TRANSPLANT_EXTRA_FORBIDDEN_TOKENS)


def test_transplant_blinded_dir_audit_catches_truth_and_labels(tmp_path: Path):
    sdir = tmp_path / "blinded" / "TB1-0001"
    sdir.mkdir(parents=True)
    with gzip.open(sdir / "TB1-0001_R1.fastq.gz", "wt", encoding="ascii") as h:
        h.write("@LH001:1:1101:000000000\n" + "A" * 150 + "\n+\n" + "I" * 150 + "\n")
    with gzip.open(sdir / "TB1-0001_R2.fastq.gz", "wt", encoding="ascii") as h:
        h.write("@LH001:1:1101:000000000\n" + "T" * 150 + "\n+\n" + "I" * 150 + "\n")

    assert check_blinded_directory_no_leaks(
        tmp_path / "blinded",
        expected_sample_ids=["TB1-0001"],
        extra_forbidden_tokens=TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
    ).passed
    assert check_fastq_pair_no_leaks(
        sdir / "TB1-0001_R1.fastq.gz",
        sdir / "TB1-0001_R2.fastq.gz",
        sample_id="TB1-0001",
        extra_forbidden_tokens=TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
    ).passed

    # Drop a truth file inside blinded -> MUST fail
    (sdir / "TB1-0001.truth.tsv.gz").write_bytes(b"secret")
    res_bad = check_blinded_directory_no_leaks(
        tmp_path / "blinded",
        expected_sample_ids=["TB1-0001"],
        extra_forbidden_tokens=TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
    )
    assert not res_bad.passed


# ---------------------------------------------------------------------------
# 3. Donor-Free EM / ML dd-cfDNA Caller Calibration & IBD Stress Test
# ---------------------------------------------------------------------------


def _simulate_pileup(
    af: np.ndarray,
    dd_frac: float,
    relatedness: str,
    depth: int,
    eps: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    geno = simulate_donor_recipient_genotypes(af, relatedness=relatedness, seed=seed + 1)
    mu = (1.0 - dd_frac) * (geno.recipient_gt / 2.0) + dd_frac * (geno.donor_gt / 2.0)
    p_alt = mu * (1.0 - eps) + (1.0 - mu) * eps
    n_tot = rng.poisson(depth, size=len(af))
    n_other = rng.binomial(n_tot, min(2.0 * eps, 0.2))
    n_bi = np.maximum(0, n_tot - n_other)
    n_alt = rng.binomial(n_bi, np.clip(p_alt, 0.0, 1.0))
    n_ref = n_bi - n_alt
    return n_ref, n_alt, n_other


def test_em_ddcfdna_baseline_calibration_and_ibd_bias():
    rng = np.random.default_rng(2026)
    af = rng.uniform(0.40, 0.50, size=1_000)
    true_fracs = [0.0000, 0.0015, 0.0050, 0.0100, 0.0300, 0.0800]
    ests: list[float] = []

    for idx, f_true in enumerate(true_fracs):
        n_ref, n_alt, n_oth = _simulate_pileup(
            af, f_true, "unrelated", depth=500, eps=0.0001, seed=100 + idx
        )
        res = estimate_ddcfdna_em(n_ref, n_alt, af, n_other=n_oth)
        ests.append(res["estimated_dd_cfdna"])
        assert abs(res["estimated_dd_cfdna"] - f_true) < max(0.0012, 0.12 * f_true)
        if f_true == 0.0:
            assert res["estimated_dd_cfdna"] < 0.0005
            assert res["call_050"] == "negative" and res["call_100"] == "negative"
        elif f_true == 0.0015:
            assert res["lrt_statistic"] > 10.0
        elif f_true == 0.0100:
            assert res["call_050"] == "positive"
        elif f_true >= 0.0200:
            assert res["call_050"] == "positive" and res["call_100"] == "positive"

    # R^2 across clinical sweep should exceed 0.995
    yt = np.asarray(true_fracs)
    yp = np.asarray(ests)
    r2 = 1.0 - float(np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
    assert r2 > 0.995

    # Full-sibling donor at 1.00% should exhibit strong downward bias (~35%-65% underestimation)
    n_ref_s, n_alt_s, n_oth_s = _simulate_pileup(
        af, 0.0100, "full_sibling", depth=120, eps=0.0001, seed=777
    )
    res_sib = estimate_ddcfdna_em(n_ref_s, n_alt_s, af, n_other=n_oth_s)
    assert 0.0025 <= res_sib["estimated_dd_cfdna"] <= 0.0075


def test_samtools_pileup_string_parser():
    # Ref='A': 4 ref (.,.,), 2 alt G/g, 1 indel +2CT (skipped), 1 read-start ^]C, 1 end $
    a, c, g, t = _parse_samtools_pileup_bases("..,,G+2CTg^]C$", "A")
    assert (a, c, g, t) == (4, 1, 2, 0)


# ---------------------------------------------------------------------------
# 4. End-to-End Mini Benchmark: Generate -> Audit -> Checksums -> Determinism -> Call -> Evaluate -> Report
# ---------------------------------------------------------------------------


def test_transplant_bench_v1_end_to_end_pipeline(tmp_path: Path):
    mini_arms = [
        ArmSpec(
            arm_id="healthy_000",
            label="Healthy 0%",
            condition="healthy",
            generator_condition="transplant_kidney_unrelated",
            role="test",
            n_replicates=1,
            fraction=0.0000,
            target="kidney",
            metadata={"organ": "kidney", "relatedness": "unrelated", "dd_cfdna_fraction": 0.0000},
        ),
        ArmSpec(
            arm_id="rejection_100",
            label="Rejection 1%",
            condition="rejection",
            generator_condition="transplant_kidney_unrelated",
            role="test",
            n_replicates=1,
            fraction=0.0100,
            target="kidney",
            metadata={"organ": "kidney", "relatedness": "unrelated", "dd_cfdna_fraction": 0.0100},
        ),
        ArmSpec(
            arm_id="rejection_300",
            label="Rejection 3%",
            condition="rejection",
            generator_condition="transplant_kidney_unrelated",
            role="test",
            n_replicates=1,
            fraction=0.0300,
            target="kidney",
            metadata={"organ": "kidney", "relatedness": "unrelated", "dd_cfdna_fraction": 0.0300},
        ),
        ArmSpec(
            arm_id="related_ibd_100",
            label="Related IBD 1%",
            condition="rejection_related_ibd",
            generator_condition="transplant_kidney_full_sibling",
            role="test",
            n_replicates=1,
            fraction=0.0100,
            target="kidney",
            metadata={"organ": "kidney", "relatedness": "full_sibling", "dd_cfdna_fraction": 0.0100},
        ),
    ]
    manifest = build_manifest(
        mode="smoke",
        n_fragments=25_000,
        synthetic_genome=True,
        arms=mini_arms,
        created_at_utc="2026-12-18T00:00:00Z",
    )

    out_dir = tmp_path / "tb1_mini"
    generated = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        synthetic=True,
        backend="cpu",
        compute_qc=True,
    )

    # Zero label leaks & strict directory isolation
    assert generated.leak_check_summary["all_passed"] is True
    assert generated.leak_check_summary["samples_passed"] == 4
    assert generated.leak_check_summary["blinded_dir_passed"] is True

    # Dual SHA-256 checksum verification (100%)
    chk = verify_manifest_checksums(generated, work_root=out_dir, check_content_sha256=True)
    assert chk["ok"] is True
    assert chk["matched_digests"] == chk["checked_digests"] >= 20

    # Byte-exact determinism check
    first_pos = next(s for s in generated.samples if s.fraction > 0.0)
    det = verify_sample_determinism(
        first_pos,
        work_dir=tmp_path / "det",
        synthetic=True,
        backend="cpu",
        n_fragments_override=2_000,
    )
    assert det["byte_identical"] is True

    # Run strictly label-blind EM dd-cfDNA baseline caller
    caller_out = run_em_ddcfdna_baseline(
        generated,
        work_root=out_dir,
        output_path=out_dir / "callers" / "em_ddcfdna_baseline_output.json",
        input_mode="fastq_kmer",
        min_depth=5,
    )
    assert caller_out.status == "completed"
    assert len(caller_out.predictions) == 4

    # Evaluate & check metrics
    results = evaluate_benchmark(
        generated,
        [caller_out],
        output_path=out_dir / "results.json",
        checksum_verification=chk,
        determinism_check=det,
    )
    c_eval = results["callers"]["em_ddcfdna_baseline"]
    assert c_eval["regression_unrelated"]["r2"] > 0.90
    assert c_eval["threshold_100"]["negative_control_specificity"] == pytest.approx(1.0)

    by_arm = {row["arm_id"]: row for row in c_eval["by_arm"]}
    assert by_arm["healthy_000"]["estimated_dd_cfdna_mean"] < 0.0025
    assert by_arm["rejection_300"]["estimated_dd_cfdna_mean"] > 0.0200
    assert by_arm["related_ibd_100"]["estimated_dd_cfdna_mean"] < by_arm["rejection_100"]["estimated_dd_cfdna_mean"]

    # Biological QC: donor shortening and ~80% on-target capture
    qc = results["qc_summary"]
    assert qc["fragment_length"]["donor_shorter_than_recipient"] is True
    assert 0.72 <= qc["targeted_capture"]["on_target_rate_mean"] <= 0.88

    # Markdown report renders cleanly with all key sections
    md = render_markdown_report(generated, results)
    assert "Transplant Bench v1" in md
    assert "IBD-Relatedness Bias" in md
    assert "byte_identical=True" in md
    assert "Dual SHA-256" in md

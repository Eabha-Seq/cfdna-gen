"""Unit tests for the vertical-agnostic bench.core package."""

from __future__ import annotations

import gzip
from pathlib import Path
import random

import pytest

from bench.core.audit import (
    FORBIDDEN_BLINDED_SUFFIXES,
    GENERIC_LABEL_TOKENS,
    HEADER_RE,
    check_blinded_directory_no_leaks,
    check_fastq_pair_no_leaks,
    check_header_line,
)
from bench.core.checksums import (
    sha256_file,
    sha256_gzip_content,
    to_posix_rel,
    verify_manifest_checksums,
    verify_sample_determinism,
)
from bench.core.plan import (
    ArmSpec,
    Manifest,
    SampleArtifacts,
    SampleEntry,
    canonical_json_dumps,
    draw_unique_seeds,
    expand_and_shuffle_arms,
    load_manifest,
    save_manifest,
)
from bench.core.report import (
    fmt_ci,
    fmt_mean_sd,
    fmt_num,
    fmt_pct,
    fmt_range,
    fmt_rate_ci,
    render_markdown_table,
    render_ruo_banner,
    write_markdown_report,
)
from bench.core.stats import (
    build_confusion_matrix,
    clopper_pearson,
    compute_calibration_dispersion,
    finite_float,
    summarize_floats,
)


# ---------------------------------------------------------------------------
# 1. bench.core.plan
# ---------------------------------------------------------------------------


def test_expand_and_shuffle_arms_resume_cap_preserves_base_core():
    base_arms = [
        ArmSpec("ref_panel", "Null Ref", "null", "baseline", "reference_panel", 3, "ref", 0.0),
        ArmSpec("case_arm", "Case 5%", "case", "case_5pct", "test", 4, "case", 0.05, target="chr7"),
    ]
    expanded_arms = [
        ArmSpec("ref_panel", "Null Ref", "null", "baseline", "reference_panel", 6, "ref", 0.0),
        ArmSpec("case_arm", "Case 5%", "case", "case_5pct", "test", 4, "case", 0.05, target="chr7"),
    ]

    s_base = expand_and_shuffle_arms(
        base_arms,
        plan_rng_seed=999,
        id_prefix="TX1",
        n_fragments=10_000,
        base_cap_by_arm={"ref_panel": 3},
    )
    s_ext = expand_and_shuffle_arms(
        expanded_arms,
        plan_rng_seed=999,
        id_prefix="TX1",
        n_fragments=10_000,
        base_cap_by_arm={"ref_panel": 3},
    )

    assert len(s_base) == 7
    assert len(s_ext) == 10
    assert [s.sample_id for s in s_base] == [f"TX1-{i:04d}" for i in range(1, 8)]
    assert [s.sample_id for s in s_ext] == [f"TX1-{i:04d}" for i in range(1, 11)]

    # Base 7 slots must have identical assignments & RNG seeds.
    assert [s.to_dict() for s in s_base] == [s.to_dict() for s in s_ext[:7]]

    # Appended slots 8..10 must be ref_panel replicates 4..6 with unique seeds.
    for offset, entry in enumerate(s_ext[7:], start=4):
        assert entry.arm_id == "ref_panel"
        assert entry.role == "reference_panel"
        assert entry.replicate_index == offset
    assert len({s.seed for s in s_ext}) == 10


def test_draw_unique_seeds_respects_seen():
    rng = random.Random(42)
    first = draw_unique_seeds(rng, 25)
    second = draw_unique_seeds(rng, 25, seen=set(first))
    assert len(first) == 25
    assert len(second) == 25
    assert len(set(first) | set(second)) == 50
    assert all(1 <= s < (1 << 31) for s in first + second)


def test_manifest_roundtrip(tmp_path: Path):
    arms = [ArmSpec("ctrl", "Control", "ctrl", "ctrl", "test", 2)]
    samples = expand_and_shuffle_arms(arms, plan_rng_seed=7, id_prefix="GEN", n_fragments=500)
    manifest = Manifest(
        schema_version="cfdna.bench.test.v1",
        benchmark_version="1.0.0",
        run_mode="smoke",
        created_at_utc="2026-12-18T00:00:00Z",
        plan_rng_seed=7,
        id_prefix="GEN",
        generator={"engine": "FastCfDNAEngine"},
        arms=arms,
        counts={"total_samples": 2},
        leak_check_summary={"all_passed": False},
        samples=samples,
        notes=["vertical-agnostic test"],
    )
    path = save_manifest(manifest, tmp_path / "manifest.json")
    assert path.read_text(encoding="utf-8") == canonical_json_dumps(manifest.to_dict())
    loaded = load_manifest(path)
    assert loaded.to_dict() == manifest.to_dict()


# ---------------------------------------------------------------------------
# 2. bench.core.audit
# ---------------------------------------------------------------------------


def test_audit_header_and_fastq_pair(tmp_path: Path):
    assert HEADER_RE.match("@LH001:1:1101:000000001") is not None
    assert "trisomy" in GENERIC_LABEL_TOKENS
    assert ".truth.tsv.gz" in FORBIDDEN_BLINDED_SUFFIXES

    assert check_header_line("@LH001:1:1101:000000001") == []
    assert check_header_line("@LH001:1:1101:000000001 donor_spike")

    good_dir = tmp_path / "blinded" / "TX1-0001"
    good_dir.mkdir(parents=True)
    r1 = good_dir / "TX1-0001_R1.fastq.gz"
    r2 = good_dir / "TX1-0001_R2.fastq.gz"
    with gzip.open(r1, "wt") as h1, gzip.open(r2, "wt") as h2:
        for i in range(3):
            h1.write(f"@LH001:1:1101:{i:09d}\n{'A' * 50}\n+\n{'I' * 50}\n")
            h2.write(f"@LH001:1:1101:{i:09d}\n{'T' * 50}\n+\n{'I' * 50}\n")

    res = check_fastq_pair_no_leaks(r1, r2, sample_id="TX1-0001", expected_read_length=50)
    assert res.passed
    assert res.n_records_checked == 3

    dir_res = check_blinded_directory_no_leaks(
        tmp_path / "blinded",
        expected_sample_ids=["TX1-0001"],
    )
    assert dir_res.passed

    # Non-monotonic index must fail.
    bad_r1 = good_dir / "TX1-0001_bad_R1.fastq.gz"
    with gzip.open(bad_r1, "wt") as h:
        h.write(f"@LH001:1:1101:000000005\n{'A' * 50}\n+\n{'I' * 50}\n")
        h.write(f"@LH001:1:1101:000000002\n{'A' * 50}\n+\n{'I' * 50}\n")
    bad_res = check_fastq_pair_no_leaks(bad_r1, None, sample_id="TX1-0001", expected_read_length=50)
    assert not bad_res.passed
    assert any("non-increasing" in e for e in bad_res.errors)

    # Extra forbidden token in blinded dir fails.
    donor_dir = tmp_path / "blinded" / "TX1-0002"
    donor_dir.mkdir()
    (donor_dir / "TX1-0002_donor_R1.fastq.gz").write_bytes(b"x")
    dir_bad = check_blinded_directory_no_leaks(
        tmp_path / "blinded",
        extra_forbidden_tokens=["donor"],
    )
    assert not dir_bad.passed


# ---------------------------------------------------------------------------
# 3. bench.core.checksums
# ---------------------------------------------------------------------------


def test_checksums_and_determinism(tmp_path: Path):
    f1 = tmp_path / "sub" / "test_R1.fastq.gz"
    f1.parent.mkdir(parents=True)
    with gzip.open(f1, "wb") as h:
        h.write(b"@LH001:1:1:1\nACGT\n+\nIIII\n")

    assert to_posix_rel(f1, tmp_path) == "sub/test_R1.fastq.gz"
    raw_sha = sha256_file(f1)
    content_sha = sha256_gzip_content(f1)
    assert len(raw_sha) == 64
    assert len(content_sha) == 64
    assert raw_sha != content_sha

    entry = SampleEntry(
        sample_id="TX1-0001",
        slot_index=1,
        arm_id="ctrl",
        role="test",
        condition="ctrl",
        generator_condition="ctrl",
        n_fragments=10,
        seed=123,
        replicate_index=1,
        status="generated",
        artifacts=SampleArtifacts(
            r1_path="sub/test_R1.fastq.gz",
            r1_sha256=raw_sha,
            r1_content_sha256=content_sha,
        ),
    )
    manifest = Manifest(
        schema_version="v1",
        benchmark_version="1.0.0",
        run_mode="smoke",
        created_at_utc="2026-12-18T00:00:00Z",
        plan_rng_seed=1,
        id_prefix="TX1",
        generator={},
        arms=[],
        counts={},
        leak_check_summary={},
        samples=[entry],
    )
    ok_res = verify_manifest_checksums(manifest, work_root=tmp_path)
    assert ok_res["ok"] is True
    assert ok_res["matched_digests"] == 2

    # Callback-based determinism check
    def _det_gen(sample: SampleEntry, run_dir: Path, n_frags: int) -> dict[str, Path]:
        out_r1 = run_dir / f"{sample.sample_id}_R1.fastq"
        out_r2 = run_dir / f"{sample.sample_id}_R2.fastq"
        payload = f"@LH001:1:1:{sample.seed}:{n_frags}\nACGT\n+\nIIII\n".encode("ascii")
        out_r1.write_bytes(payload)
        out_r2.write_bytes(payload)
        return {"r1_path": out_r1, "r2_path": out_r2}

    det = verify_sample_determinism(entry, work_dir=tmp_path / "det", generate_fn=_det_gen, n_fragments_override=50)
    assert det["byte_identical"] is True
    assert det["n_fragments"] == 50

    counter = {"n": 0}

    def _nondet_gen(sample: SampleEntry, run_dir: Path, n_frags: int) -> dict[str, Path]:
        counter["n"] += 1
        out_r1 = run_dir / f"{sample.sample_id}_R1.fastq"
        out_r1.write_bytes(f"run_{counter['n']}\n".encode("ascii"))
        return {"r1_path": out_r1}

    nondet = verify_sample_determinism(entry, work_dir=tmp_path / "nondet", generate_fn=_nondet_gen)
    assert nondet["byte_identical"] is False


# ---------------------------------------------------------------------------
# 4. bench.core.stats & bench.core.report
# ---------------------------------------------------------------------------


def test_stats_helpers():
    assert clopper_pearson(0, 0) == (0.0, 1.0)
    lo0, hi0 = clopper_pearson(0, 10)
    assert lo0 == 0.0 and 0.25 < hi0 < 0.35
    lo10, hi10 = clopper_pearson(10, 10)
    assert 0.65 < lo10 < 0.75 and hi10 == 1.0
    with pytest.raises(ValueError):
        clopper_pearson(5, 3)

    assert finite_float("1.5") == 1.5
    assert finite_float(float("nan")) is None
    assert finite_float("bad") is None

    s = summarize_floats([1.0, 2.0, 3.0, None, float("inf")])
    assert s == {"mean": 2.0, "sd": 1.0, "median": 2.0, "min": 1.0, "max": 3.0}
    assert summarize_floats([]) == {"mean": None, "sd": None, "median": None, "min": None, "max": None}

    cm = build_confusion_matrix(
        [{"expected": "null", "called": "null"}, {"expected": "pos", "called": "pos"}],
        conditions=("null", "pos"),
        calls=("null", "pos", "no_call"),
    )
    assert cm["null"]["null"] == 1
    assert cm["pos"]["pos"] == 1
    assert cm["null"]["pos"] == 0

    disp = compute_calibration_dispersion([-1.0, 0.0, 1.0, None])
    assert disp == {"n": 3, "mean": 0.0, "sd": 1.0, "median": 0.0, "min": -1.0, "max": 1.0}


def test_report_helpers(tmp_path: Path):
    assert fmt_pct(0.875, 1) == "87.5%"
    assert fmt_pct(None) == "N/A"
    assert fmt_ci([0.5, 1.0], 1) == "[50.0%, 100.0%]"
    assert fmt_rate_ci(1.0, [0.7, 1.0]) == "100.0% [70.0%, 100.0%]"
    assert fmt_num(3, 0, " bp") == "3 bp"
    assert fmt_mean_sd(1.234, 0.123, 2) == "1.23 ± 0.12"
    assert fmt_range(-1.5, 2.5, 1) == "[-1.5, 2.5]"

    tbl = render_markdown_table(
        ["Arm", "N", "Rate"],
        [["A", 10, "100%"]],
        alignments=["left", "right", "center"],
    )
    assert tbl == [
        "| Arm | N | Rate |",
        "|---|---:|:---:|",
        "| A | 10 | 100% |",
    ]

    banner = render_ruo_banner(
        "My Bench",
        "1.0.0",
        "cfdna.test.v1",
        "smoke",
        "2026-12-18T00:00:00Z",
        "Generated in silico.",
    )
    assert banner[0] == "# My Bench"
    assert "Research Use Only" in banner[4]

    out_md = write_markdown_report("\n".join(banner + tbl), tmp_path / "REPORT.md")
    assert out_md.is_file()
    assert out_md.read_text(encoding="utf-8").endswith("\n")

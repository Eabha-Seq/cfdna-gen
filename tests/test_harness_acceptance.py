"""Acceptance tests for the dev harness, the fast path, and unchanged FASTQ bytes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen.calibrate import dedupe_audit_records, log_calibration_inputs
from cfdna_gen.engine import FastCfDNAEngine
from cfdna_gen.fast_bins import (
    FastPathError,
    WxCounts,
    apply_survival_mask,
    count_truth_starts,
    fit_survival_mask,
    read_wx_npz,
    save_survival_mask,
    write_wx_npz,
    wx_n_bins,
)
from cfdna_gen.genome import PackedGenome
from cfdna_gen.harness import (
    HarnessRefusal,
    build_results_record,
    delete_bams_after_outputs,
    prepare_run,
)
from cfdna_gen.metrics import MetricError, euploid_fpr, t21_sensitivity, wilson_interval
from cfdna_gen.null_fixture import load_null_bands, null_label, select_candidate
from cfdna_gen.pairing import pairing_diagnostic
from cfdna_gen.profile import FragmentomicsProfile
from cfdna_gen.sample_ids import LeakageError, assert_manifest_disjoint
from cfdna_gen.validate_fast_path import ValidationError, compare_panels

# CPU, one worker, latents off, uncompressed. Pinned on this generator
# (updated for M1 read-centric SE + exact true-max and M2 interior indel pos>=7 protecting 7-mer ends).
PINNED_R1_SHA256 = "620872efb471be70fb90582b55422d182db994103d615b476aaffb2288ac20a2"


def _git(repo: Path, args: list[str]) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", *args], cwd=repo, check=True, env=env, capture_output=True, text=True)


def _init_repo(repo: Path, timestamp: str = "2020-01-01T00:00:00+00:00") -> Path:
    repo.mkdir()
    _git(repo, ["init", "-b", "main"])
    prereg = repo / "prereg.json"
    prereg.write_text(json.dumps({"timestamp_utc": timestamp, "note": "toy"}), encoding="utf-8")
    _git(repo, ["add", "prereg.json"])
    _git(repo, ["commit", "-m", "prereg"])
    return prereg


def test_harness_refuses_dirty_future_and_non_ancestor(tmp_path: Path):
    repo = tmp_path / "repo"
    prereg = _init_repo(repo)
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)
    started = prepare_run(repo, prereg, now=now)
    assert started["prereg_sha"]

    dirty = repo / "scratch.txt"
    dirty.write_text("x", encoding="utf-8")
    with pytest.raises(HarnessRefusal, match="not clean"):
        prepare_run(repo, prereg, now=now)
    dirty.unlink()

    future = repo / "future.json"
    future.write_text(
        json.dumps({"timestamp_utc": "2999-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    _git(repo, ["add", "future.json"])
    _git(repo, ["commit", "-m", "future prereg"])
    with pytest.raises(HarnessRefusal, match="not before"):
        prepare_run(repo, future, now=now)

    named = json.loads(prereg.read_text(encoding="utf-8"))
    named["commit"] = "deadbeef" * 5
    prereg.write_text(json.dumps(named), encoding="utf-8")
    _git(repo, ["add", "prereg.json"])
    _git(repo, ["commit", "-m", "point prereg at a missing commit"])
    with pytest.raises(HarnessRefusal, match="not an ancestor"):
        prepare_run(repo, prereg, now=now)


def test_manifest_leakage_uses_woman_key_not_only_path():
    fit = [{"accession": "SRR1", "sample_alias": "alpha", "woman_key": "NIPD-01", "path": "cal/a.bam"}]
    held = [{"accession": "SRR2", "sample_alias": "beta", "woman_key": "NIPD-01", "path": "hold/b.bam"}]
    with pytest.raises(LeakageError, match="woman_key"):
        assert_manifest_disjoint(fit, held)
    held_ok = [{"accession": "SRR2", "sample_alias": "beta", "woman_key": "NIPD-02", "path": "hold/b.bam"}]
    assert_manifest_disjoint(fit, held_ok)
    alias_clash = [{"accession": "SRR9", "sample_alias": "Alpha", "woman_key": "NIPD-09"}]
    with pytest.raises(LeakageError, match="sample_alias"):
        assert_manifest_disjoint(fit, alias_clash)


def test_audit_paths_are_repo_relative_and_run_id_unique(tmp_path: Path):
    inside = tmp_path / "cal.bam"
    inside.write_bytes(b"cal")
    audit = tmp_path / "audit.jsonl"
    log_calibration_inputs(audit, "run-1", [inside], repo_root=tmp_path)
    record = json.loads(audit.read_text(encoding="utf-8"))
    assert record["files"][0]["path"] == "cal.bam"
    assert "abs_path" not in record["files"][0]
    outside = Path("/tmp") / "not-in-repo.bam"
    with pytest.raises(ValueError, match="outside the repo"):
        log_calibration_inputs(audit, "run-2", [outside], repo_root=tmp_path)
    with pytest.raises(ValueError, match="already"):
        log_calibration_inputs(audit, "run-1", [inside], repo_root=tmp_path)

    dup = tmp_path / "dups.jsonl"
    dup.write_text(
        "\n".join(
            [
                json.dumps({"run_id": "a", "n": 1}),
                json.dumps({"run_id": "b", "n": 1}),
                json.dumps({"run_id": "a", "n": 2}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert dedupe_audit_records(dup) == 1
    rows = [json.loads(line) for line in dup.read_text(encoding="utf-8").splitlines()]
    assert [(row["run_id"], row["n"]) for row in rows] == [("a", 2), ("b", 1)]


def test_patient_fpr_toy_and_zero_events():
    calls = {"p1": [0.0, 1.0, 6.0], "p2": [0.2, -0.4], "p3": [5.0, 1.0]}
    report = euploid_fpr(calls, n_boot=200, seed=1)
    patients = report["patients_with_any_false_call"]
    call_rate = report["calls"]
    assert patients["k"] == 2 and patients["n"] == 3
    assert call_rate["k"] == 2 and call_rate["n"] == 7
    assert call_rate["label"] == "non-independent"
    assert call_rate["independent"] is False
    low, high = wilson_interval(0, 4)
    assert low == 0.0
    assert high > 0.0
    zeros = {"a": [0.0, 0.1], "b": [-0.2]}
    zero_report = euploid_fpr(zeros, n_boot=50, seed=2)
    assert zero_report["patients_with_any_false_call"]["k"] == 0
    assert zero_report["calls"]["cluster_bootstrap95"] == (0.0, 0.0)


def test_t21_bands_stay_separate():
    rows = [
        {"ff": 0.02, "z": 4.0},
        {"ff": 0.021, "z": 1.0},
        {"ff": 0.08, "z": 6.0},
        {"ff": 0.05, "z": 2.0},
    ]
    low = t21_sensitivity(rows, "ff_about_2")
    high = t21_sensitivity(rows, "ff_ge_4")
    assert low["n"] == 2 and low["k"] == 1
    assert high["n"] == 2 and high["k"] == 1
    assert low["band"] != high["band"]
    with pytest.raises(MetricError):
        t21_sensitivity(rows, "both")


def test_null_fixture_is_not_a_selector():
    bands = load_null_bands()
    assert bands["qc"] == (0.167, 0.861)
    assert bands["end4"] == (0.097, 0.833)
    assert null_label("qc", 0.5) == "inside_null"
    assert null_label("qc", 0.95) == "outside_null"
    with pytest.raises(RuntimeError, match="not a selection score"):
        select_candidate({"qc": 0.4})


def test_fast_path_npz_and_mask_depth_refusal(tmp_path: Path):
    lengths = {"1": 250, "13": 200, "18": 200, "21": 200}
    assert wx_n_bins(200, 100) == 3
    chroms = ["1", "1", "21", "13", "18"]
    pos0 = [0, 10, 50, 10, 10]
    truth = count_truth_starts(chroms, pos0, lengths, 100)
    aligned = {key: arr.copy() for key, arr in truth.items()}
    aligned["1"] = aligned["1"] * 0.5
    mask = fit_survival_mask(
        truth,
        aligned,
        sample_depth=1000,
        sample_dup_rate=0.01,
        promotion_depth=1000,
        promotion_dup_rate=0.01,
        read_length=50,
        paired=False,
        reference_build="GRCh38",
        source_bam_ids=["CALBAM1"],
    )
    with pytest.raises(FastPathError, match="depth"):
        fit_survival_mask(
            truth,
            aligned,
            sample_depth=1000,
            sample_dup_rate=0.01,
            promotion_depth=5000,
            promotion_dup_rate=0.01,
            read_length=50,
            paired=False,
            reference_build="GRCh38",
            source_bam_ids=["CALBAM1"],
        )
    scaled = apply_survival_mask(
        truth,
        mask,
        depth=1005,
        dup_rate=0.011,
        read_length=50,
        paired=False,
        reference_build="GRCh38",
    )
    assert scaled["1"][0] == pytest.approx(1.0)
    with pytest.raises(FastPathError, match="depth"):
        apply_survival_mask(
            truth,
            mask,
            depth=2000,
            dup_rate=0.01,
            read_length=50,
            paired=False,
            reference_build="GRCh38",
        )
    mask_path = save_survival_mask(mask, tmp_path / "mask.npz", binsize=100)
    assert mask_path.exists()
    payload = WxCounts(binsize=100, sample=scaled, dev_only=True)
    npz_path = tmp_path / "CAL1.npz"
    write_wx_npz(payload, npz_path, purpose="dev")
    with pytest.raises(FastPathError, match="promotion"):
        write_wx_npz(payload, tmp_path / "nope.npz", purpose="promotion")
    loaded = read_wx_npz(npz_path, purpose="dev")
    assert loaded.dev_only is True
    assert loaded.binsize == 100
    assert set(loaded.sample) >= {"1", "13", "18", "21"}
    with pytest.raises(FastPathError, match="promotion"):
        read_wx_npz(npz_path, purpose="promotion")
    with np.load(npz_path, allow_pickle=True) as blob:
        assert "binsize" in blob.files
        assert "sample" in blob.files
        assert "quality" in blob.files
        assert blob["sample"].item()["21"].shape == (3,)


def test_pairing_refuses_non_calibration_ids():
    def _sample(scale: float) -> dict[str, np.ndarray]:
        return {
            "13": np.array([scale, scale], dtype=np.float64),
            "18": np.array([scale, scale * 1.1], dtype=np.float64),
            "21": np.array([scale * 1.2, scale], dtype=np.float64),
        }

    counts = {"C1": _sample(10), "C2": _sample(12), "C3": _sample(9)}
    report = pairing_diagnostic(["C1", "C2", "C3"], counts, ["C1", "C2", "C3"], n_neighbours=1)
    assert report["chr21_ratio_mean_sd"] >= 0.0
    assert "chr21_neighbour_concordance" in report
    with pytest.raises(FastPathError, match="calibration ids only"):
        pairing_diagnostic(["C1", "HELD"], counts, ["C1", "C2", "C3"])


def test_validate_fast_path_reports_agreement_without_tuning(tmp_path: Path):
    sample = {
        "13": np.array([4.0, 4.0, 4.0]),
        "18": np.array([5.0, 5.0, 5.0]),
        "21": np.array([6.0, 6.0, 6.0]),
        "1": np.array([8.0, 8.0, 8.0]),
    }
    fast_dir = tmp_path / "fast"
    aligned_dir = tmp_path / "aligned"
    fast_dir.mkdir()
    aligned_dir.mkdir()
    write_wx_npz(WxCounts(100_000, sample, True), fast_dir / "CAL1.npz", purpose="dev")
    aligned_sample = {key: arr.copy() for key, arr in sample.items()}
    np.savez_compressed(
        aligned_dir / "CAL1.npz",
        binsize=np.int64(100_000),
        sample=_scalar(aligned_sample),
        quality=_scalar({"mapped": 1}),
    )
    manifest = tmp_path / "cal.json"
    manifest.write_text(json.dumps({"calibration_ids": ["CAL1"]}), encoding="utf-8")
    report = compare_panels(fast_dir, aligned_dir, ["CAL1"])
    assert report["agree"] is True
    write_wx_npz(
        WxCounts(100_000, {**sample, "21": np.array([60.0, 60.0, 60.0])}, True),
        fast_dir / "CAL1.npz",
        purpose="dev",
    )
    disagree = compare_panels(fast_dir, aligned_dir, ["CAL1"])
    assert disagree["agree"] is False
    write_wx_npz(WxCounts(100_000, sample, True), fast_dir / "OTHER.npz", purpose="dev")
    with pytest.raises(ValidationError, match="calibration ids"):
        compare_panels(fast_dir, aligned_dir, ["CAL1"])


def _scalar(value: object) -> np.ndarray:
    arr = np.empty((), dtype=object)
    arr[()] = value
    return arr


def test_results_record_and_bam_deletion(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    profile = repo / "profile.bin"
    manifest = repo / "splits.json"
    profile.write_bytes(b"profile")
    manifest.write_bytes(b'{"calibration_ids":["C1"]}')
    record = build_results_record(
        repo=repo,
        profile_path=profile,
        split_manifest_path=manifest,
        prereg_sha="abc",
        command_line=["cfdna-gen", "run"],
        seeds=[1, 2],
    )
    for key in (
        "engine_git_sha",
        "profile_sha256",
        "split_manifest_sha256",
        "prereg_sha",
        "command_line",
        "package_versions",
        "seeds",
    ):
        assert record[key]
    assert record["package_versions"]["cfdna-gen"]
    run = tmp_path / "run"
    run.mkdir()
    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"bam")
    with pytest.raises(HarnessRefusal, match="refusing to delete"):
        delete_bams_after_outputs(run, [bam])
    assert bam.exists()
    for name in ("features.json", "nulls.json", "coverage.npz"):
        (run / name).write_bytes(b"ok")
    removed = delete_bams_after_outputs(run, [bam])
    assert removed and not bam.exists()


def test_generation_bytes_are_pinned(tmp_path: Path):
    digest = _sample_sha256(tmp_path)
    again = _sample_sha256(tmp_path / "second")
    assert digest == again
    assert digest == PINNED_R1_SHA256, (
        f"R1 sha256 {digest} differs from the pin "
        f"(python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__})"
    )


def _sample_sha256(out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=99)
    profile = FragmentomicsProfile.default_biophysical("hiseq_se50")
    engine = FastCfDNAEngine(genome=genome, profile=profile, backend="cpu")
    result = engine.generate_fastq(
        n_fragments=200,
        output_dir=out,
        sample_id="pin",
        seed=123,
        write_truth=True,
        enable_latents=False,
        workers=1,
        compress=False,
    )
    return hashlib.sha256(result.r1_path.read_bytes()).hexdigest()

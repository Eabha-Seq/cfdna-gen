"""Unit, determinism, and label-leak regression tests for NIPT Bench v1."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from bench.nipt_v1 import (
    CFDNA_GEN_PIN_COMMIT,
    CFDNA_GEN_PIN_VERSION,
    GRCH38_PUBLISHED_SHA256,
    PLAN_RNG_SEED,
    PRESET_NAME,
    PROFILE_NAME,
)
from bench.nipt_v1.call_rule import AUTOSOMES, EUPLOID_Z_MAX, autosome_rank_order, decide_call
from bench.nipt_v1.generate import (
    generate_benchmark_dataset,
    verify_manifest_checksums,
    verify_sample_determinism,
)
from bench.nipt_v1.leak_check import (
    check_blinded_directory_no_leaks,
    check_fastq_pair_no_leaks,
    check_header_line,
)
from bench.nipt_v1.plan import build_manifest
from bench.nipt_v1.schema import ArmSpec, CallerPrediction, CallerRunOutput, load_manifest, save_manifest


# ---------------------------------------------------------------------------
# 1. Deterministic Manifest & Plan Matrix
# ---------------------------------------------------------------------------


def test_full_spec_manifest_counts_and_determinism():
    m1 = build_manifest(mode="full_spec", created_at_utc="2026-12-17T00:00:00Z")
    m2 = build_manifest(mode="full_spec", created_at_utc="2026-12-17T00:00:00Z")

    assert m1.to_dict() == m2.to_dict()
    assert m1.plan_rng_seed == PLAN_RNG_SEED
    assert m1.counts["total_samples"] == 100
    assert m1.counts["reference_panel"] == 60
    assert m1.counts["test_total"] == 40
    assert m1.counts["arm_euploid_ref_panel"] == 60
    assert m1.counts["arm_euploid_ctrl"] == 10
    assert m1.counts["arm_T21_ff10"] == 5
    assert m1.counts["arm_T21_ff08"] == 5
    assert m1.counts["arm_T21_ff04"] == 5
    assert m1.counts["arm_T21_ff02"] == 5
    assert m1.counts["arm_T18_ff08"] == 5
    assert m1.counts["arm_T13_ff08"] == 5

    # Unique sample IDs and unique fixed seeds
    ids = [s.sample_id for s in m1.samples]
    seeds = [s.seed for s in m1.samples]
    assert len(set(ids)) == 100
    assert len(set(seeds)) == 100

    # Resume compatibility: core 60 slots preserve exact NB1-0001..NB1-0060 IDs & seeds,
    # and NB1-0061..NB1-0100 are strictly additional euploid_ref_panel replicates 21..60.
    by_id = {s.sample_id: s for s in m1.samples}
    assert by_id["NB1-0001"].arm_id == "euploid_ref_panel"
    assert by_id["NB1-0001"].seed == 1055072053
    assert by_id["NB1-0013"].arm_id == "T21_ff08"
    assert by_id["NB1-0013"].aligns_with_free_t21 is True
    assert by_id["NB1-0013"].seed == 868561071
    for i in range(61, 101):
        ext = by_id[f"NB1-{i:04d}"]
        assert ext.arm_id == "euploid_ref_panel"
        assert ext.role == "reference_panel"
        assert ext.replicate_index == i - 40

    # Exactly one Free-T21 aligned sample at 8% FF, 4M pairs
    free_slots = [s for s in m1.samples if s.aligns_with_free_t21]
    assert len(free_slots) == 1
    assert free_slots[0].condition == "T21"
    assert free_slots[0].fetal_fraction == pytest.approx(0.08)
    assert free_slots[0].n_fragments == 4_000_000

    # Provenance locks
    assert m1.generator["cfdna_gen_version"] == CFDNA_GEN_PIN_VERSION
    assert m1.generator["cfdna_gen_commit"] == CFDNA_GEN_PIN_COMMIT
    assert m1.generator["preset"] == PRESET_NAME
    assert m1.generator["profile_name"] == PROFILE_NAME
    assert m1.generator["read_length"] == 150
    assert m1.generator["paired_end"] is True
    assert m1.generator["enable_latents"] is False
    assert m1.generator["reference_sha256"] == GRCH38_PUBLISHED_SHA256


def test_manifest_roundtrip_json(tmp_path: Path):
    m = build_manifest(mode="smoke", n_fragments=2_000, created_at_utc="2026-12-17T00:00:00Z")
    out = save_manifest(m, tmp_path / "manifest.json")
    loaded = load_manifest(out)
    assert loaded.to_dict() == m.to_dict()


# ---------------------------------------------------------------------------
# 2. Pre-Registered Label-Blind Call Rule
# ---------------------------------------------------------------------------


def _flat_z(val: float = 0.0) -> dict[str, float]:
    return {c: val for c in AUTOSOMES}


def test_call_rule_euploid_below_threshold():
    z = _flat_z(0.1)
    z["21"] = 2.99
    call, top_c, top_z = decide_call(z)
    assert call == "euploid"
    assert top_c == "21"
    assert top_z == pytest.approx(2.99)


@pytest.mark.parametrize(
    ("chrom", "expected"),
    [("21", "T21"), ("18", "T18"), ("13", "T13")],
)
def test_call_rule_trisomy_rank1(chrom: str, expected: str):
    z = _flat_z(0.0)
    z[chrom] = EUPLOID_Z_MAX + 1.5
    call, top_c, top_z = decide_call(z)
    assert call == expected
    assert top_c == chrom
    assert top_z == pytest.approx(4.5)


def test_call_rule_non_target_autosome_is_no_call():
    z = _flat_z(0.0)
    z["7"] = 5.2
    z["21"] = 3.5
    call, top_c, _ = decide_call(z)
    assert call == "no_call"
    assert top_c == "7"


def test_call_rule_tie_breaks_by_lower_chromosome_number():
    z = _flat_z(0.0)
    z["13"] = 4.0
    z["21"] = 4.0
    assert autosome_rank_order(z)[:2] == ["13", "21"]
    call, top_c, _ = decide_call(z)
    assert call == "T13"
    assert top_c == "13"


def test_call_rule_missing_autosome_or_nan_is_no_call():
    z = _flat_z(0.0)
    del z["19"]
    call, _, _ = decide_call(z)
    assert call == "no_call"

    z2 = _flat_z(0.0)
    z2["21"] = float("nan")
    call2, _, _ = decide_call(z2)
    assert call2 == "no_call"


# ---------------------------------------------------------------------------
# 3. Label-Leak Regression Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_header",
    [
        "@LH001:1:1101:000000001 fetal",
        "@chr21_1000_+_fetal",
        "@T21:1:1101:000000001",
        "@spikein_0_21_5000_+_maternal",
        "@LH001:1:1101:000000001 Trisomy21",
        "@NB1_T18_FF08:1:1101:000000001",
    ],
)
def test_leak_check_rejects_bad_headers(bad_header: str):
    assert check_header_line(bad_header), f"Should have rejected {bad_header!r}"


def test_leak_check_accepts_opaque_header():
    assert check_header_line("@LH001:1:1101:000000000") == []
    assert check_header_line("@LH001:1:1101:000000042/1") == []


def test_leak_check_blinded_directory_catches_truth_and_label_names(tmp_path: Path):
    good_dir = tmp_path / "blinded_good" / "NB1-0001"
    good_dir.mkdir(parents=True)
    with gzip.open(good_dir / "NB1-0001_R1.fastq.gz", "wt") as h:
        h.write("@LH001:1:1101:000000000\n" + "A" * 150 + "\n+\n" + "I" * 150 + "\n")
    with gzip.open(good_dir / "NB1-0001_R2.fastq.gz", "wt") as h:
        h.write("@LH001:1:1101:000000000\n" + "T" * 150 + "\n+\n" + "I" * 150 + "\n")

    res_ok = check_blinded_directory_no_leaks(tmp_path / "blinded_good", expected_sample_ids=["NB1-0001"])
    assert res_ok.passed

    pair_ok = check_fastq_pair_no_leaks(
        good_dir / "NB1-0001_R1.fastq.gz",
        good_dir / "NB1-0001_R2.fastq.gz",
        sample_id="NB1-0001",
    )
    assert pair_ok.passed

    # Plant a truth sidecar inside blinded dir -> MUST fail
    (good_dir / "NB1-0001.truth.tsv.gz").write_bytes(b"leak")
    res_bad = check_blinded_directory_no_leaks(tmp_path / "blinded_good", expected_sample_ids=["NB1-0001"])
    assert not res_bad.passed
    assert any("truth" in e.lower() for e in res_bad.errors)


# ---------------------------------------------------------------------------
# 4. End-to-End Deterministic Generation, Checksums & Biological QC
# ---------------------------------------------------------------------------


@pytest.mark.timeout(120)
def test_generate_blinded_deterministic_and_qc(tmp_path: Path):
    mini_arms = [
        ArmSpec("euploid_ref_panel", "Euploid Ref", "euploid", "euploid", None, 0.08, "reference_panel", 1, "ref"),
        ArmSpec("T21_ff10", "T21 10%", "T21", "Trisomy 21", "21", 0.10, "test", 1, "t21"),
    ]
    manifest = build_manifest(
        mode="smoke",
        n_fragments=1_500,
        synthetic_genome=True,
        arms=mini_arms,
        created_at_utc="2026-12-17T00:00:00Z",
    )

    out_dir = tmp_path / "run"
    generated = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        synthetic=True,
        backend="cpu",
        compute_qc=True,
    )

    assert generated.leak_check_summary["all_passed"] is True
    assert generated.leak_check_summary["samples_passed"] == 2
    assert generated.leak_check_summary["blinded_dir_passed"] is True

    # Checksums verify cleanly
    chk = verify_manifest_checksums(generated, work_root=out_dir)
    assert chk["ok"] is True
    assert chk["matched_digests"] >= 8

    # Biological QC sanity: ~166-167 bp maternal peak and fetal shortening > 10 bp
    for s in generated.samples:
        assert s.status == "generated"
        assert s.qc is not None
        assert s.qc["fastq"]["read_lengths_r1"] == [150]
        assert s.qc["fastq"]["read_lengths_r2"] == [150]
        fl = s.qc["truth"]["fragment_length"]
        assert 155 <= fl["maternal"]["mode_peak_bp"] <= 175
        assert fl["fetal_shortening_mean_bp"] is not None
        assert fl["fetal_shortening_mean_bp"] > 10.0

    # Byte-exact determinism check across independent runs
    det = verify_sample_determinism(
        generated.samples[0],
        work_dir=tmp_path / "det",
        synthetic=True,
        backend="cpu",
        n_fragments_override=800,
    )
    assert det["byte_identical"] is True

    # Tampering with a FASTQ file MUST be caught by verify_manifest_checksums
    first_r1 = out_dir / generated.samples[0].artifacts.r1_path
    first_r1.write_bytes(first_r1.read_bytes() + b"x")
    chk_bad = verify_manifest_checksums(generated, work_root=out_dir)
    assert chk_bad["ok"] is False
    assert len(chk_bad["mismatches"]) >= 1


# ---------------------------------------------------------------------------
# 5. Callers (Z-score Baseline Math & WisecondorX Parser / Adapter)
# ---------------------------------------------------------------------------


def test_zscore_baseline_math_detects_t21_t18_t13_and_calls_euploid():
    from bench.nipt_v1.callers.zscore_baseline import compute_zscores_from_bin_counts

    rng = np.random.default_rng(12345)
    n_bins_per_chr = 20

    def _sim_sample(spike_chr: str | None = None, factor: float = 1.0) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for c in AUTOSOMES:
            lam = 5000.0 * (factor if c == spike_chr else 1.0)
            out[c] = rng.poisson(lam, size=n_bins_per_chr).astype(np.float64)
        return out

    panel = {f"REF-{i:02d}": _sim_sample() for i in range(20)}
    tests = {
        "TEST-EUP": _sim_sample(),
        "TEST-T21": _sim_sample("21", 1.05),
        "TEST-T18": _sim_sample("18", 1.04),
        "TEST-T13": _sim_sample("13", 1.04),
    }

    res = compute_zscores_from_bin_counts(panel, tests, gc_correct=False)
    z_map = {row["sample_id"]: row["zscores"] for row in res["results"]}
    assert decide_call(z_map["TEST-EUP"])[0] == "euploid"
    assert decide_call(z_map["TEST-T21"])[0] == "T21"
    assert decide_call(z_map["TEST-T18"])[0] == "T18"
    assert decide_call(z_map["TEST-T13"])[0] == "T13"
    assert z_map["TEST-T21"]["21"] > 5.0
    assert z_map["TEST-T18"]["18"] > 4.0
    assert z_map["TEST-T13"]["13"] > 4.0


def test_zscore_baseline_drops_low_coverage_assembly_gap_bins():
    from bench.nipt_v1.callers.zscore_baseline import compute_zscores_from_bin_counts

    rng = np.random.default_rng(77)

    def _sim_with_gaps(spike_chr: str | None = None, factor: float = 1.0) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for c in AUTOSOMES:
            lam = 500.0 * (factor if c == spike_chr else 1.0)
            active = rng.poisson(lam, size=10).astype(np.float64)
            if c in {"13", "21"}:
                gaps = rng.poisson(1.2, size=50).astype(np.float64)
                out[c] = np.concatenate([gaps, active])
            else:
                out[c] = active
        return out

    panel = {f"REF-{i:02d}": _sim_with_gaps() for i in range(15)}
    tests = {
        "EUP": _sim_with_gaps(),
        "T18": _sim_with_gaps("18", 1.05),
        "T21": _sim_with_gaps("21", 1.05),
    }
    res = compute_zscores_from_bin_counts(panel, tests, gc_correct=False)
    assert res["panel_stats"]["21"]["n_active_bins"] == 10
    assert res["panel_stats"]["13"]["n_active_bins"] == 10
    z_map = {row["sample_id"]: row["zscores"] for row in res["results"]}
    assert decide_call(z_map["EUP"])[0] == "euploid"
    assert decide_call(z_map["T18"])[0] == "T18"
    assert decide_call(z_map["T21"])[0] == "T21"


def test_wisecondorx_parser_and_precomputed_scoring(tmp_path: Path):
    from bench.nipt_v1.callers.wisecondorx_caller import (
        parse_bins_bed_text,
        parse_statistics_text,
        run_wisecondorx_caller,
    )

    stats_lines = ["chr\tcol2\tcol3\tzscore"]
    for c in AUTOSOMES:
        z = 6.25 if c == "21" else 0.15
        stats_lines.append(f"{c}\t0.0\t1.0\t{z:.3f}")
    parsed = parse_statistics_text("\n".join(stats_lines))
    assert parsed["21"] == pytest.approx(6.25)
    assert len(parsed) == 22

    bed_lines = ["chr\tstart\tend\tratio\tcol5\tzscore"]
    for c in AUTOSOMES:
        z = 5.0 if c == "18" else -0.1
        bed_lines.append(f"chr{c}\t0\t100000\t1.0\t0\t{z:.2f}")
    parsed_bed = parse_bins_bed_text("\n".join(bed_lines))
    assert parsed_bed["18"] == pytest.approx(5.0)

    mini_arms = [
        ArmSpec("euploid_ref_panel", "Ref", "euploid", "euploid", None, 0.08, "reference_panel", 1, "ref"),
        ArmSpec("T21_ff10", "T21", "T21", "Trisomy 21", "21", 0.10, "test", 1, "t21"),
    ]
    manifest = build_manifest(mode="smoke", n_fragments=1_000, arms=mini_arms)
    test_sample = next(s for s in manifest.samples if s.role == "test")
    wx_dir = tmp_path / "wx_precomputed"
    wx_dir.mkdir()
    (wx_dir / f"{test_sample.sample_id}_statistics.txt").write_text("\n".join(stats_lines), encoding="utf-8")

    out = run_wisecondorx_caller(
        manifest,
        work_root=tmp_path,
        output_path=tmp_path / "wx_output.json",
        wx_out_dir=wx_dir,
    )
    assert out.status == "completed"
    assert len(out.predictions) == 1
    assert out.predictions[0].sample_id == test_sample.sample_id
    assert out.predictions[0].call == "T21"
    assert out.predictions[0].target_z["chr21"] == pytest.approx(6.25)


# ---------------------------------------------------------------------------
# 6. Evaluation & Report Generation
# ---------------------------------------------------------------------------


def test_evaluate_and_render_report(tmp_path: Path):
    from bench.nipt_v1.evaluate import clopper_pearson, evaluate_benchmark
    from bench.nipt_v1.report import render_markdown_report, write_report

    lo0, hi0 = clopper_pearson(0, 10)
    assert lo0 == 0.0 and 0.25 < hi0 < 0.35
    lo10, hi10 = clopper_pearson(10, 10)
    assert 0.65 < lo10 < 0.75 and hi10 == 1.0

    manifest = build_manifest(mode="smoke", n_fragments=1_000, created_at_utc="2026-12-17T00:00:00Z")
    preds: list[CallerPrediction] = []
    for s in manifest.samples:
        if s.role != "test":
            continue
        z = _flat_z(0.1)
        if s.affected_chromosome is not None and s.fetal_fraction >= 0.04:
            z[s.affected_chromosome] = 6.0
        call, top_c, top_z = decide_call(z)
        preds.append(
            CallerPrediction(
                sample_id=s.sample_id,
                caller="zscore_baseline",
                call=call,
                zscores=z,
                target_z={"chr13": z["13"], "chr18": z["18"], "chr21": z["21"]},
                top_chrom=top_c,
                top_z=top_z,
                input_source="unit_test_fixture",
            )
        )

    caller_out = CallerRunOutput(
        caller="zscore_baseline",
        caller_version="1.0.0",
        call_rule="nipt_bench_v1_z3_rank1",
        input_source="unit_test_fixture",
        reference_panel_ids=[s.sample_id for s in manifest.samples if s.role == "reference_panel"],
        parameters={"bin_size": 100_000},
        generated_at_utc="2026-12-17T00:00:00Z",
        predictions=preds,
    )
    wx_unavail = CallerRunOutput(
        caller="wisecondorx",
        caller_version="v1.2.9",
        status="unavailable",
        call_rule="nipt_bench_v1_z3_rank1",
        input_source="none",
        reference_panel_ids=[],
        parameters={},
        generated_at_utc="2026-12-17T00:00:00Z",
        predictions=[],
        notes=["Missing Linux binaries: bwa, samtools, wisecondorx."],
    )

    results = evaluate_benchmark(manifest, [caller_out, wx_unavail], output_path=tmp_path / "results.json")
    assert (tmp_path / "results.json").is_file()
    zs_metrics = results["callers"]["zscore_baseline"]
    assert zs_metrics["specificity"] == pytest.approx(1.0)
    assert results["callers"]["wisecondorx"]["status"] == "unavailable"

    md = render_markdown_report(manifest, results)
    for heading in (
        "NIPT Bench v1",
        "Methodology",
        "QC",
        "Caller Performance",
        "Reproduction",
        "SHA-256",
        "zscore_baseline",
        "wisecondorx",
    ):
        assert heading in md, f"Missing expected section/token {heading!r} in report"

    report_path = write_report(manifest, results, tmp_path / "NIPT_BENCH_V1.md")
    assert report_path.is_file()
    assert json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["run_mode"] == "smoke"


def test_zscore_baseline_loads_native_wisecondorx_npz_format(tmp_path: Path):
    from bench.nipt_v1.callers.zscore_baseline import _load_wx_npz_bins

    sample_dict = {str(c): np.full(10, c * 5, dtype=np.int32) for c in range(1, 25)}
    native_npz = tmp_path / "native.npz"
    np.savez_compressed(native_npz, binsize=100_000, sample=sample_dict, quality={"mapped": 100})

    loaded = _load_wx_npz_bins(native_npz)
    assert set(loaded.keys()) == set(AUTOSOMES)
    assert loaded["21"].shape == (10,)
    assert float(loaded["21"][0]) == 105.0

    flat_npz = tmp_path / "flat.npz"
    np.savez_compressed(flat_npz, **{str(c): np.full(8, c, dtype=np.int32) for c in range(1, 23)})
    loaded_flat = _load_wx_npz_bins(flat_npz)
    assert set(loaded_flat.keys()) == set(AUTOSOMES)
    assert float(loaded_flat["18"][0]) == 18.0


def test_wisecondorx_native_python_pipeline_end_to_end(tmp_path: Path):
    pytest.importorskip("wisecondorx.newref_control")
    from bench.nipt_v1 import WISECONDORX_YFRAC
    from bench.nipt_v1.callers.wisecondorx_caller import (
        _run_wx_newref_python,
        _run_wx_predict_python,
        parse_wisecondorx_zscores,
        run_wisecondorx_caller,
    )

    rng = np.random.default_rng(42)
    n_bins = 60
    bin_profiles = {str(c): rng.uniform(600.0, 1400.0, size=n_bins) for c in range(1, 24)}

    def _make_sample(t21_boost: float = 1.0, y_frac: float = 0.001) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {}
        for c in range(1, 24):
            lam = bin_profiles[str(c)] * (t21_boost if c == 21 else 1.0)
            d[str(c)] = rng.poisson(lam).astype(np.int32)
        total = sum(int(v.sum()) for v in d.values())
        y_total = max(1, int(total * y_frac))
        d["24"] = rng.multinomial(y_total, np.full(n_bins, 1.0 / n_bins)).astype(np.int32)
        return d

    npz_dir = tmp_path / "callers" / "wisecondorx_work" / "npz"
    npz_dir.mkdir(parents=True)
    arms = [
        ArmSpec("euploid_ref_panel", "Ref", "euploid", "euploid", None, 0.08, "reference_panel", 40, "ref"),
        ArmSpec("euploid_ctrl", "Ctrl", "euploid", "euploid", None, 0.08, "test", 1, "ctrl"),
        ArmSpec("T21_ff10", "T21", "T21", "Trisomy 21", "21", 0.10, "test", 1, "t21"),
    ]
    manifest = build_manifest(mode="smoke", n_fragments=1000, synthetic_genome=False, arms=arms)

    panel_npzs: list[Path] = []
    for idx, s in enumerate(manifest.samples):
        if s.role == "reference_panel":
            yf = 0.0057 + (idx % 3) * 0.0001
            samp = _make_sample(1.0, yf)
        elif s.condition == "T21":
            samp = _make_sample(1.15, 0.0054)
        else:
            samp = _make_sample(1.0, 0.0058)
        p = npz_dir / f"{s.sample_id}.npz"
        np.savez_compressed(p, binsize=100_000, sample=samp, quality={"mapped": 1000})
        if s.role == "reference_panel":
            panel_npzs.append(p)

    ref_npz = tmp_path / "direct_ref.npz"
    _run_wx_newref_python(panel_npzs, ref_npz, binsize=100_000, yfrac=WISECONDORX_YFRAC, cpus=2, nipt=True)
    assert ref_npz.is_file() and ref_npz.stat().st_size > 0
    with np.load(ref_npz, encoding="latin1", allow_pickle=True) as ref_check:
        assert bool(ref_check["is_nipt"]) is True
        assert bool(ref_check["has_female"]) is True

    t21_sample = next(s for s in manifest.samples if s.condition == "T21")
    ctrl_sample = next(s for s in manifest.samples if s.role == "test" and s.condition == "euploid")
    _run_wx_predict_python(npz_dir / f"{t21_sample.sample_id}.npz", ref_npz, tmp_path / "direct_t21", zscore=3.0)
    z_t21 = parse_wisecondorx_zscores(tmp_path / "direct_t21")
    assert len(z_t21) >= 22
    assert z_t21["21"] > 3.0

    out = run_wisecondorx_caller(manifest, work_root=tmp_path, threads=4, align_workers=2, resume=True)
    assert out.status == "completed"
    assert out.input_source == "bwa_mem_stream_wisecondorx_v129"
    assert out.parameters.get("wx_ref_is_nipt") is True
    assert out.parameters.get("wx_ref_n_samples") == 40
    preds = {p.sample_id: p for p in out.predictions}
    assert preds[t21_sample.sample_id].call == "T21"
    assert preds[ctrl_sample.sample_id].call == "euploid"
    assert manifest.samples[0].artifacts.wx_npz_sha256 is not None

    out2 = run_wisecondorx_caller(manifest, work_root=tmp_path, threads=4, align_workers=2, resume=True)
    assert out2.status == "completed"
    assert [p.call for p in out2.predictions] == [p.call for p in out.predictions]

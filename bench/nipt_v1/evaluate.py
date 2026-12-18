"""Evaluation aggregator, Clopper-Pearson CIs, and QC summary for NIPT Bench v1."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bench.core.stats import (
    build_confusion_matrix,
    clopper_pearson,
    compute_calibration_dispersion,
    finite_float,
    summarize_floats,
)
from bench.nipt_v1 import (
    BENCH_VERSION,
    RESULTS_SCHEMA_VERSION,
    WISECONDORX_GIT_COMMIT,
    WISECONDORX_GIT_TAG,
)
from bench.nipt_v1.call_rule import (
    CALL_RULE_ID,
    CALLS,
    EUPLOID_Z_MAX,
    autosome_rank_order,
    normalize_autosome_z,
)
from bench.nipt_v1.schema import (
    CallerPrediction,
    CallerRunOutput,
    Manifest,
    SampleEntry,
    canonical_json_dumps,
)

CONDITIONS = ("euploid", "T21", "T18", "T13")


def _extract_chr_z(
    pred: CallerPrediction | None,
    norm_z: Mapping[str, float],
    chrom: str,
) -> float | None:
    key = chrom.removeprefix("chr")
    if key in norm_z:
        return norm_z[key]
    if pred is None:
        return None
    for candidate in (f"chr{key}", key):
        val = finite_float(pred.target_z.get(candidate))
        if val is not None:
            return val
    return None


def _score_group(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    n_samples = len(rows)
    n_correct = sum(1 for r in rows if r["correct"])
    n_no_call = sum(1 for r in rows if r["called"] == "no_call")
    n_wrong_call = sum(1 for r in rows if (not r["correct"]) and r["called"] != "no_call")
    called_counts = {c: sum(1 for r in rows if r["called"] == c) for c in CALLS}
    rate = (n_correct / n_samples) if n_samples > 0 else None
    rate_ci95 = list(clopper_pearson(n_correct, n_samples)) if n_samples > 0 else None
    z_stats = summarize_floats([r["target_chr_z"] for r in rows])
    return {
        "n_samples": n_samples,
        "n_correct": n_correct,
        "n_no_call": n_no_call,
        "n_wrong_call": n_wrong_call,
        "called_counts": called_counts,
        "detection_rate": rate,
        "detection_rate_ci95": rate_ci95,
        "target_z_mean": z_stats["mean"],
        "target_z_sd": z_stats["sd"],
        "target_z_median": z_stats["median"],
        "target_z_min": z_stats["min"],
        "target_z_max": z_stats["max"],
    }


def evaluate_caller(manifest: Manifest, caller_output: CallerRunOutput) -> dict[str, Any]:
    """Score one caller strictly on ``role == 'test'`` samples against ground truth."""
    base: dict[str, Any] = {
        "caller": caller_output.caller,
        "caller_version": caller_output.caller_version,
        "status": caller_output.status,
        "call_rule": caller_output.call_rule,
        "input_source": caller_output.input_source,
        "reference_panel_ids": list(caller_output.reference_panel_ids),
        "parameters": dict(caller_output.parameters),
        "generated_at_utc": caller_output.generated_at_utc,
        "notes": list(caller_output.notes),
    }

    if caller_output.status != "completed":
        return {
            **base,
            "n_test_total": 0,
            "n_euploid_total": 0,
            "n_aneuploid_total": 0,
            "n_no_call": 0,
            "n_false_trisomy_euploid": 0,
            "n_wrong_trisomy_total": 0,
            "specificity": None,
            "specificity_ci95": None,
            "target_specificity": None,
            "target_specificity_ci95": None,
            "overall_sensitivity": None,
            "overall_sensitivity_ci95": None,
            "overall_accuracy": None,
            "overall_accuracy_ci95": None,
            "euploid_calibration": {},
            "confusion_matrix": {},
            "by_arm": [],
            "by_condition": {},
            "samples": [],
        }

    test_samples = [s for s in manifest.samples if s.role == "test"]
    pred_by_id: dict[str, CallerPrediction] = {
        p.sample_id: p for p in caller_output.predictions
    }

    sample_rows: list[dict[str, Any]] = []
    for sample in test_samples:
        pred = pred_by_id.get(sample.sample_id)
        called = pred.call if (pred is not None and pred.call in CALLS) else "no_call"
        norm_z = normalize_autosome_z(pred.zscores) if pred is not None else {}

        chr21_z = _extract_chr_z(pred, norm_z, "21")
        chr18_z = _extract_chr_z(pred, norm_z, "18")
        chr13_z = _extract_chr_z(pred, norm_z, "13")

        top_chrom: str | None = None
        top_z: float | None = None
        if pred is not None and pred.top_chrom is not None:
            cand_chrom = str(pred.top_chrom).strip()
            if cand_chrom.lower().startswith("chr"):
                cand_chrom = cand_chrom[3:]
            top_chrom = cand_chrom or None
            top_z = finite_float(pred.top_z)
        if top_chrom is None and norm_z:
            ranked = autosome_rank_order(norm_z)
            if ranked:
                top_chrom = ranked[0]
                top_z = norm_z[top_chrom]

        if sample.condition == "euploid":
            target_chr_z = max(norm_z.values()) if norm_z else top_z
        elif sample.affected_chromosome is not None:
            target_chr_z = _extract_chr_z(pred, norm_z, sample.affected_chromosome)
        else:
            target_chr_z = None

        correct = bool(called == sample.condition)
        sample_rows.append(
            {
                "sample_id": sample.sample_id,
                "arm_id": sample.arm_id,
                "expected": sample.condition,
                "called": called,
                "correct": correct,
                "fetal_fraction": sample.fetal_fraction,
                "target_chr_z": target_chr_z,
                "chr21_z": chr21_z,
                "chr18_z": chr18_z,
                "chr13_z": chr13_z,
                "top_chrom": top_chrom,
                "top_z": top_z,
                "aligns_with_free_t21": sample.aligns_with_free_t21,
            }
        )

    n_test_total = len(sample_rows)
    euploid_rows = [r for r in sample_rows if r["expected"] == "euploid"]
    aneuploid_rows = [r for r in sample_rows if r["expected"] in ("T21", "T18", "T13")]
    n_euploid_total = len(euploid_rows)
    n_aneuploid_total = len(aneuploid_rows)
    n_no_call = sum(1 for r in sample_rows if r["called"] == "no_call")

    n_euploid_correct = sum(1 for r in euploid_rows if r["correct"])
    n_aneuploid_correct = sum(1 for r in aneuploid_rows if r["correct"])
    n_correct_total = sum(1 for r in sample_rows if r["correct"])

    # Clinical target-chromosome (chr13/18/21) specificity and reference-panel calibration
    n_false_trisomy_euploid = sum(
        1 for r in euploid_rows if r["called"] in ("T21", "T18", "T13")
    )
    n_wrong_trisomy_total = sum(
        1
        for r in sample_rows
        if r["called"] in ("T21", "T18", "T13") and r["called"] != r["expected"]
    )
    n_target_lt_3 = 0
    pan_autosomal_eup_z: list[float] = []
    for r in euploid_rows:
        tvals = [r["chr13_z"], r["chr18_z"], r["chr21_z"]]
        if all(v is not None and v < EUPLOID_Z_MAX for v in tvals):
            n_target_lt_3 += 1
        pred = pred_by_id.get(r["sample_id"])
        if pred is not None:
            nz = normalize_autosome_z(pred.zscores)
            pan_autosomal_eup_z.extend(nz.values())

    target_specificity = (
        (n_target_lt_3 / n_euploid_total) if n_euploid_total > 0 else None
    )
    target_specificity_ci95 = (
        list(clopper_pearson(n_target_lt_3, n_euploid_total))
        if n_euploid_total > 0
        else None
    )
    pan_z_stats = compute_calibration_dispersion(pan_autosomal_eup_z)
    euploid_calibration: dict[str, Any] = {
        "n_euploid_ctrl": n_euploid_total,
        "n_target_lt_3": n_target_lt_3,
        "n_euploid_no_call": sum(1 for r in euploid_rows if r["called"] == "no_call"),
        "n_false_trisomy_euploid": n_false_trisomy_euploid,
        "pan_autosomal_z_mean": pan_z_stats["mean"],
        "pan_autosomal_z_sd": pan_z_stats["sd"],
        "pan_autosomal_z_min": pan_z_stats["min"],
        "pan_autosomal_z_max": pan_z_stats["max"],
        "target_chroms": {
            "chr21": summarize_floats([r["chr21_z"] for r in euploid_rows]),
            "chr18": summarize_floats([r["chr18_z"] for r in euploid_rows]),
            "chr13": summarize_floats([r["chr13_z"] for r in euploid_rows]),
        },
    }

    specificity = (n_euploid_correct / n_euploid_total) if n_euploid_total > 0 else None
    specificity_ci95 = (
        list(clopper_pearson(n_euploid_correct, n_euploid_total))
        if n_euploid_total > 0
        else None
    )

    overall_sensitivity = (
        (n_aneuploid_correct / n_aneuploid_total) if n_aneuploid_total > 0 else None
    )
    overall_sensitivity_ci95 = (
        list(clopper_pearson(n_aneuploid_correct, n_aneuploid_total))
        if n_aneuploid_total > 0
        else None
    )

    overall_accuracy = (n_correct_total / n_test_total) if n_test_total > 0 else None
    overall_accuracy_ci95 = (
        list(clopper_pearson(n_correct_total, n_test_total)) if n_test_total > 0 else None
    )

    confusion_matrix = build_confusion_matrix(sample_rows, CONDITIONS, CALLS)

    by_arm: list[dict[str, Any]] = []
    for arm in manifest.arms:
        if arm.role != "test":
            continue
        arm_rows = [r for r in sample_rows if r["arm_id"] == arm.arm_id]
        stats = _score_group(arm_rows)
        by_arm.append(
            {
                "arm_id": arm.arm_id,
                "label": arm.label,
                "condition": arm.condition,
                "affected_chromosome": arm.affected_chromosome,
                "fetal_fraction": arm.fetal_fraction,
                **stats,
            }
        )

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in ("T21", "T18", "T13", "euploid"):
        cond_rows = [r for r in sample_rows if r["expected"] == cond]
        stats = _score_group(cond_rows)
        by_condition[cond] = {
            "condition": cond,
            "metric_name": "specificity" if cond == "euploid" else "sensitivity",
            **stats,
        }

    return {
        **base,
        "n_test_total": n_test_total,
        "n_euploid_total": n_euploid_total,
        "n_aneuploid_total": n_aneuploid_total,
        "n_no_call": n_no_call,
        "n_false_trisomy_euploid": n_false_trisomy_euploid,
        "n_wrong_trisomy_total": n_wrong_trisomy_total,
        "specificity": specificity,
        "specificity_ci95": specificity_ci95,
        "target_specificity": target_specificity,
        "target_specificity_ci95": target_specificity_ci95,
        "overall_sensitivity": overall_sensitivity,
        "overall_sensitivity_ci95": overall_sensitivity_ci95,
        "overall_accuracy": overall_accuracy,
        "overall_accuracy_ci95": overall_accuracy_ci95,
        "euploid_calibration": euploid_calibration,
        "confusion_matrix": confusion_matrix,
        "by_arm": by_arm,
        "by_condition": by_condition,
        "samples": sample_rows,
    }


def _aggregate_fragment_lengths(truth_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata: dict[str, Any] = {}
    for stratum in ("overall", "maternal", "fetal"):
        rows = [
            t.get("fragment_length", {}).get(stratum)
            for t in truth_dicts
            if isinstance(t.get("fragment_length"), Mapping)
            and isinstance(t.get("fragment_length", {}).get(stratum), Mapping)
        ]
        means = [finite_float(r.get("mean")) for r in rows]
        medians = [finite_float(r.get("median")) for r in rows]
        modes = [finite_float(r.get("mode_peak_bp")) for r in rows]
        p10s = [finite_float(r.get("p10")) for r in rows]
        p90s = [finite_float(r.get("p90")) for r in rows]
        lt150 = [finite_float(r.get("frac_lt_150bp")) for r in rows]

        mean_s = summarize_floats(means)
        med_s = summarize_floats(medians)
        mode_s = summarize_floats(modes)
        p10_s = summarize_floats(p10s)
        p90_s = summarize_floats(p90s)
        lt150_s = summarize_floats(lt150)

        strata[stratum] = {
            "n_samples": len(rows),
            "mean_bp": mean_s["mean"],
            "sd_of_sample_means_bp": mean_s["sd"],
            "median_bp": med_s["median"],
            "mode_peak_bp_median": mode_s["median"],
            "mode_peak_bp_mean": mode_s["mean"],
            "mode_peak_bp_min": mode_s["min"],
            "mode_peak_bp_max": mode_s["max"],
            "p10_bp": p10_s["mean"],
            "p90_bp": p90_s["mean"],
            "frac_lt_150bp": lt150_s["mean"],
        }

    short_means = [
        finite_float(t.get("fragment_length", {}).get("fetal_shortening_mean_bp"))
        for t in truth_dicts
        if isinstance(t.get("fragment_length"), Mapping)
    ]
    short_modes = [
        finite_float(t.get("fragment_length", {}).get("fetal_shortening_mode_bp"))
        for t in truth_dicts
        if isinstance(t.get("fragment_length"), Mapping)
    ]
    short_mean_summary = summarize_floats(short_means)
    short_mode_summary = summarize_floats(short_modes)

    mat_peak = strata["maternal"]["mode_peak_bp_median"]
    maternal_peak_ok = (
        bool(160.0 <= mat_peak <= 172.0) if mat_peak is not None else None
    )
    short_delta = short_mean_summary["mean"]
    fetal_shorter_ok = bool(short_delta > 0.0) if short_delta is not None else None

    return {
        **strata,
        "fetal_shortening_mean_bp": short_mean_summary["mean"],
        "fetal_shortening_mean_sd_bp": short_mean_summary["sd"],
        "fetal_shortening_mode_bp_median": short_mode_summary["median"],
        "maternal_peak_in_expected_range": maternal_peak_ok,
        "fetal_shorter_than_maternal": fetal_shorter_ok,
    }


def _aggregate_dosage_ratios(
    manifest: Manifest,
    samples_with_truth: Sequence[tuple[SampleEntry, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    ref_euploid = [
        t["autosome_fractions"]
        for s, t in samples_with_truth
        if s.condition == "euploid"
        and s.role == "reference_panel"
        and isinstance(t.get("autosome_fractions"), Mapping)
    ]
    if not ref_euploid:
        ref_euploid = [
            t["autosome_fractions"]
            for s, t in samples_with_truth
            if s.condition == "euploid" and isinstance(t.get("autosome_fractions"), Mapping)
        ]

    baseline_frac: dict[str, float] = {}
    for chrom in ("21", "18", "13"):
        vals = [
            finite_float(f.get(chrom))
            for f in ref_euploid
            if finite_float(f.get(chrom)) is not None
        ]
        vals_f = [v for v in vals if v is not None and v > 0.0]
        if vals_f:
            baseline_frac[chrom] = float(np.mean(vals_f))

    by_sample_id = {s.sample_id: t for s, t in samples_with_truth}
    rows: list[dict[str, Any]] = []
    for arm in manifest.arms:
        arm_samples = [s for s in manifest.samples if s.arm_id == arm.arm_id]
        ratios: dict[str, list[float | None]] = {"21": [], "18": [], "13": []}
        for s in arm_samples:
            t = by_sample_id.get(s.sample_id)
            if not t or not isinstance(t.get("autosome_fractions"), Mapping):
                continue
            fracs = t["autosome_fractions"]
            for chrom in ("21", "18", "13"):
                base = baseline_frac.get(chrom)
                obs = finite_float(fracs.get(chrom))
                if base and base > 0 and obs is not None:
                    ratios[chrom].append(obs / base)

        r21 = summarize_floats(ratios["21"])
        r18 = summarize_floats(ratios["18"])
        r13 = summarize_floats(ratios["13"])
        expected_ratio = (
            round(1.0 + 0.5 * arm.fetal_fraction, 6)
            if arm.affected_chromosome is not None
            else 1.0
        )
        aff = arm.affected_chromosome.removeprefix("chr") if arm.affected_chromosome else None
        target_summary = (
            {"21": r21, "18": r18, "13": r13}.get(aff)
            if aff in ("21", "18", "13")
            else None
        )
        target_mean = target_summary["mean"] if target_summary else None
        target_sd = target_summary["sd"] if target_summary else None
        target_err = (
            round(target_mean - expected_ratio, 6)
            if target_mean is not None
            else None
        )
        rows.append(
            {
                "arm_id": arm.arm_id,
                "label": arm.label,
                "condition": arm.condition,
                "role": arm.role,
                "affected_chromosome": arm.affected_chromosome,
                "fetal_fraction": arm.fetal_fraction,
                "n_samples_with_qc": max(len(ratios["21"]), len(ratios["18"]), len(ratios["13"])),
                "expected_target_dosage_ratio": expected_ratio,
                "target_ratio_mean": target_mean,
                "target_ratio_sd": target_sd,
                "target_ratio_error": target_err,
                "chr21_ratio_mean": r21["mean"],
                "chr21_ratio_sd": r21["sd"],
                "chr18_ratio_mean": r18["mean"],
                "chr18_ratio_sd": r18["sd"],
                "chr13_ratio_mean": r13["mean"],
                "chr13_ratio_sd": r13["sd"],
            }
        )
    return rows


def aggregate_qc(manifest: Manifest) -> dict[str, Any]:
    """Aggregate per-sample empirical FASTQ and truth-sidecar QC metrics."""
    qc_samples = [
        (s, s.qc) for s in manifest.samples if isinstance(s.qc, Mapping) and s.qc
    ]
    fastq_dicts = [
        qc["fastq"] for _, qc in qc_samples if isinstance(qc.get("fastq"), Mapping)
    ]
    samples_with_truth = [
        (s, qc["truth"])
        for s, qc in qc_samples
        if isinstance(qc.get("truth"), Mapping) and qc["truth"].get("available")
    ]
    truth_dicts = [t for _, t in samples_with_truth]

    fragment_length = _aggregate_fragment_lengths(truth_dicts)

    ff_errors: list[float | None] = []
    for s, t in samples_with_truth:
        realised = finite_float(t.get("realised_fetal_fraction"))
        if realised is not None:
            ff_errors.append(abs(realised - s.fetal_fraction))
    ff_err_summary = summarize_floats(ff_errors)

    gc_means = summarize_floats([finite_float(f.get("mean_gc")) for f in fastq_dicts])
    gc_buckets: dict[str, dict[str, list[float | None]]] = {}
    gc_bucket_order: list[str] = []
    for t in truth_dicts:
        for row in t.get("gc_bias_profile") or []:
            if not isinstance(row, Mapping):
                continue
            rng_label = str(row.get("gc_range", ""))
            if not rng_label:
                continue
            if rng_label not in gc_buckets:
                gc_bucket_order.append(rng_label)
                gc_buckets[rng_label] = {"n_bins": [], "mean_gc": [], "rel_cov": []}
            gc_buckets[rng_label]["n_bins"].append(finite_float(row.get("n_bins")))
            gc_buckets[rng_label]["mean_gc"].append(finite_float(row.get("mean_gc")))
            gc_buckets[rng_label]["rel_cov"].append(
                finite_float(row.get("mean_relative_coverage"))
            )

    binned_gc_coverage: list[dict[str, Any]] = []
    for rng_label in gc_bucket_order:
        bucket = gc_buckets[rng_label]
        nb = summarize_floats(bucket["n_bins"])
        mgc = summarize_floats(bucket["mean_gc"])
        rcov = summarize_floats(bucket["rel_cov"])
        binned_gc_coverage.append(
            {
                "gc_range": rng_label,
                "n_samples": sum(1 for x in bucket["rel_cov"] if x is not None),
                "mean_n_bins": nb["mean"],
                "mean_gc": mgc["mean"],
                "mean_relative_coverage": rcov["mean"],
                "sd_relative_coverage": rcov["sd"],
            }
        )

    cov_dicts = [
        t.get("coverage_uniformity")
        for t in truth_dicts
        if isinstance(t.get("coverage_uniformity"), Mapping)
    ]
    bin_sizes = {
        int(c["bin_size_bp"]) for c in cov_dicts if c.get("bin_size_bp") is not None
    }
    active_bins_s = summarize_floats(
        [finite_float(c.get("n_active_autosomal_bins")) for c in cov_dicts]
    )
    reads_per_bin_s = summarize_floats(
        [finite_float(c.get("mean_reads_per_bin")) for c in cov_dicts]
    )
    cv_s = summarize_floats([finite_float(c.get("cv")) for c in cov_dicts])
    iqr_s = summarize_floats([finite_float(c.get("iqr_over_median")) for c in cov_dicts])

    expected_rl = int(manifest.generator.get("read_length", 150))
    expected_frags = manifest.generator.get("fragments_per_sample")
    rl_r1: set[int] = set()
    rl_r2: set[int] = set()
    for f in fastq_dicts:
        for val in f.get("read_lengths_r1") or []:
            rl_r1.add(int(val))
        for val in f.get("read_lengths_r2") or []:
            rl_r2.add(int(val))
    q_r1 = summarize_floats([finite_float(f.get("mean_q_r1")) for f in fastq_dicts])
    q_r2 = summarize_floats([finite_float(f.get("mean_q_r2")) for f in fastq_dicts])
    frag_counts = [
        int(t["n_fragments"]) for t in truth_dicts if t.get("n_fragments") is not None
    ]
    read_length_match = (
        bool(rl_r1 == {expected_rl} and (not rl_r2 or rl_r2 == {expected_rl}))
        if fastq_dicts
        else None
    )
    frag_count_match = (
        bool(
            expected_frags is not None
            and frag_counts
            and all(cnt == int(expected_frags) for cnt in frag_counts)
        )
        if frag_counts
        else None
    )

    leak_meta = manifest.leak_check_summary or {}
    checked_fallback = sum(1 for s in manifest.samples if s.leak_check_passed is not None)
    passed_fallback = sum(1 for s in manifest.samples if s.leak_check_passed is True)
    samples_checked = int(leak_meta.get("samples_checked", checked_fallback))
    samples_passed = int(leak_meta.get("samples_passed", passed_fallback))

    return {
        "n_samples_total": len(manifest.samples),
        "n_samples_generated": sum(1 for s in manifest.samples if s.status == "generated"),
        "n_samples_with_qc": len(qc_samples),
        "n_samples_with_truth_qc": len(samples_with_truth),
        "fragment_length": fragment_length,
        "realised_ff_abs_error_mean": ff_err_summary["mean"],
        "realised_ff_abs_error_max": ff_err_summary["max"],
        "gc_profile": {
            "mean_read_gc": gc_means["mean"],
            "sd_read_gc": gc_means["sd"],
            "min_read_gc": gc_means["min"],
            "max_read_gc": gc_means["max"],
            "binned_gc_coverage": binned_gc_coverage,
        },
        "coverage_uniformity": {
            "bin_size_bp": sorted(bin_sizes)[0] if len(bin_sizes) == 1 else sorted(bin_sizes),
            "mean_active_autosomal_bins": active_bins_s["mean"],
            "mean_reads_per_bin": reads_per_bin_s["mean"],
            "mean_cv": cv_s["mean"],
            "sd_cv": cv_s["sd"],
            "min_cv": cv_s["min"],
            "max_cv": cv_s["max"],
            "mean_iqr_over_median": iqr_s["mean"],
            "sd_iqr_over_median": iqr_s["sd"],
        },
        "dosage_ratios_by_arm": _aggregate_dosage_ratios(manifest, samples_with_truth),
        "fastq_technical": {
            "expected_read_length": expected_rl,
            "observed_read_lengths_r1": sorted(rl_r1),
            "observed_read_lengths_r2": sorted(rl_r2),
            "read_length_all_match": read_length_match,
            "mean_q_r1": q_r1["mean"],
            "min_q_r1": q_r1["min"],
            "max_q_r1": q_r1["max"],
            "mean_q_r2": q_r2["mean"],
            "min_q_r2": q_r2["min"],
            "max_q_r2": q_r2["max"],
            "expected_n_fragments": expected_frags,
            "n_fragments_min": min(frag_counts) if frag_counts else None,
            "n_fragments_max": max(frag_counts) if frag_counts else None,
            "fragment_count_all_match": frag_count_match,
        },
        "leak_verification": {
            "samples_total": len(manifest.samples),
            "samples_checked": samples_checked,
            "samples_passed": samples_passed,
            "blinded_dir_passed": leak_meta.get("blinded_dir_passed"),
            "all_passed": bool(leak_meta.get("all_passed", False)),
        },
    }


def evaluate_benchmark(
    manifest: Manifest,
    caller_outputs: Sequence[CallerRunOutput],
    *,
    output_path: str | Path | None = None,
    qc_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete NIPT Bench v1 ``results.json`` payload."""
    evaluated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    qc = qc_summary if qc_summary is not None else aggregate_qc(manifest)
    callers: dict[str, Any] = {}
    for out in caller_outputs:
        callers[out.caller] = evaluate_caller(manifest, out)

    payload: dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "benchmark_version": manifest.benchmark_version or BENCH_VERSION,
        "run_mode": manifest.run_mode,
        "evaluated_at_utc": evaluated_at,
        "provenance": {
            "manifest_schema_version": manifest.schema_version,
            "manifest_created_at_utc": manifest.created_at_utc,
            "plan_rng_seed": manifest.plan_rng_seed,
            "id_prefix": manifest.id_prefix,
            "generator": dict(manifest.generator),
            "call_rule_id": CALL_RULE_ID,
            "euploid_z_max": EUPLOID_Z_MAX,
            "wisecondorx_tag": WISECONDORX_GIT_TAG,
            "wisecondorx_commit": WISECONDORX_GIT_COMMIT,
        },
        "manifest_summary": {
            "counts": dict(manifest.counts),
            "arms": [arm.to_dict() for arm in manifest.arms],
            "notes": list(manifest.notes),
        },
        "leak_check_summary": dict(manifest.leak_check_summary),
        "qc_summary": qc,
        "callers": callers,
    }

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(canonical_json_dumps(payload), encoding="utf-8")

    return payload


__all__ = [
    "CONDITIONS",
    "aggregate_qc",
    "clopper_pearson",
    "evaluate_benchmark",
    "evaluate_caller",
]

"""Evaluation aggregator, regression metrics, LoD sensitivity/specificity, IBD bias, and QC for Transplant Bench v1."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bench.core.plan import Manifest, SampleEntry, canonical_json_dumps
from bench.core.stats import clopper_pearson, finite_float, summarize_floats
from bench.transplant_v1 import (
    BENCH_VERSION,
    RESULTS_SCHEMA_VERSION,
    THRESHOLD_BORDERLINE,
    THRESHOLD_LOD_LRT,
    THRESHOLD_REJECTION,
)
from bench.transplant_v1.schema import TransplantCallerPrediction, TransplantCallerRunOutput


def _regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, R^2, and mean bias for empirical vs. theoretical dd-cfDNA."""
    if not y_true or len(y_true) != len(y_pred):
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "bias": None}
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else None
    return {
        "n": int(yt.size),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6) if r2 is not None and math.isfinite(r2) else None,
        "bias": round(bias, 6),
    }


def _threshold_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    call_key: str,
) -> dict[str, Any]:
    """Compute sensitivity, specificity, and negative-control specificity at ``threshold``."""
    pos_rows = [r for r in rows if r["expected_dd_cfdna"] >= threshold - 1e-9]
    neg_rows = [r for r in rows if r["expected_dd_cfdna"] < threshold - 1e-9]
    ctrl_rows = [r for r in rows if r["expected_dd_cfdna"] <= 1e-9]

    tp = sum(1 for r in pos_rows if r[call_key] == "positive")
    tn = sum(1 for r in neg_rows if r[call_key] == "negative")
    tn_ctrl = sum(1 for r in ctrl_rows if r[call_key] == "negative")
    fp = sum(1 for r in neg_rows if r[call_key] == "positive")
    fn = sum(1 for r in pos_rows if r[call_key] != "positive")

    sens = (tp / len(pos_rows)) if pos_rows else None
    spec = (tn / len(neg_rows)) if neg_rows else None
    ctrl_spec = (tn_ctrl / len(ctrl_rows)) if ctrl_rows else None

    return {
        "threshold": float(threshold),
        "n_positive": len(pos_rows),
        "n_negative": len(neg_rows),
        "n_negative_control": len(ctrl_rows),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": round(sens, 4) if sens is not None else None,
        "sensitivity_ci95": list(clopper_pearson(tp, len(pos_rows))) if pos_rows else None,
        "specificity": round(spec, 4) if spec is not None else None,
        "specificity_ci95": list(clopper_pearson(tn, len(neg_rows))) if neg_rows else None,
        "negative_control_specificity": round(ctrl_spec, 4) if ctrl_spec is not None else None,
        "negative_control_specificity_ci95": (
            list(clopper_pearson(tn_ctrl, len(ctrl_rows))) if ctrl_rows else None
        ),
    }


def evaluate_caller(
    manifest: Manifest,
    caller_output: TransplantCallerRunOutput,
) -> dict[str, Any]:
    """Score one label-blind dd-cfDNA caller against manifest ground truth."""
    base: dict[str, Any] = {
        "caller": caller_output.caller,
        "caller_version": caller_output.caller_version,
        "status": caller_output.status,
        "input_source": caller_output.input_source,
        "parameters": dict(caller_output.parameters),
        "generated_at_utc": caller_output.generated_at_utc,
        "notes": list(caller_output.notes),
    }
    if caller_output.status != "completed":
        return {
            **base,
            "n_samples_evaluated": 0,
            "regression_unrelated": _regression_metrics([], []),
            "regression_all": _regression_metrics([], []),
            "threshold_050": {},
            "threshold_100": {},
            "lod_015_lrt": {},
            "ibd_relatedness_bias": {},
            "by_arm": [],
            "samples": [],
        }

    pred_by_id: dict[str, TransplantCallerPrediction] = {
        p.sample_id: p for p in caller_output.predictions
    }

    sample_rows: list[dict[str, Any]] = []
    for s in manifest.samples:
        pred = pred_by_id.get(s.sample_id)
        expected_dd = float(s.metadata.get("dd_cfdna_fraction", s.fraction))
        relatedness = str(s.metadata.get("relatedness", "unrelated"))
        organ = str(s.metadata.get("organ") or s.target or "kidney")
        realized_dd = None
        if isinstance(s.qc, Mapping) and isinstance(s.qc.get("truth"), Mapping):
            realized_dd = finite_float(s.qc["truth"].get("realized_dd_cfdna_fraction"))

        est_dd = float(pred.estimated_dd_cfdna) if pred is not None else float("nan")
        lrt = finite_float(pred.lrt_statistic) if pred is not None else None
        call_050 = pred.call_050 if pred is not None else "no_call"
        call_100 = pred.call_100 if pred is not None else "no_call"
        call_lod_lrt = (
            "positive"
            if (lrt is not None and lrt >= THRESHOLD_LOD_LRT)
            else ("negative" if pred is not None else "no_call")
        )

        sample_rows.append(
            {
                "sample_id": s.sample_id,
                "arm_id": s.arm_id,
                "organ": organ,
                "relatedness": relatedness,
                "expected_dd_cfdna": expected_dd,
                "realized_dd_cfdna": realized_dd,
                "estimated_dd_cfdna": est_dd if math.isfinite(est_dd) else None,
                "error_dd_cfdna": (
                    round(est_dd - expected_dd, 6) if math.isfinite(est_dd) else None
                ),
                "se_dd_cfdna": pred.se_dd_cfdna if pred is not None else None,
                "ci95_low": pred.ci95_low if pred is not None else None,
                "ci95_high": pred.ci95_high if pred is not None else None,
                "estimated_error_rate": pred.estimated_error_rate if pred is not None else None,
                "lrt_statistic": lrt,
                "call_050": call_050,
                "call_100": call_100,
                "call_lod_lrt": call_lod_lrt,
                "n_loci_used": pred.n_loci_used if pred is not None else 0,
                "n_hom_loci": pred.n_hom_loci if pred is not None else 0,
                "mean_site_depth": pred.mean_site_depth if pred is not None else 0.0,
            }
        )

    valid_rows = [r for r in sample_rows if r["estimated_dd_cfdna"] is not None]
    unrel_rows = [r for r in valid_rows if r["relatedness"] == "unrelated"]
    ibd_rows = [r for r in valid_rows if r["arm_id"] == "related_ibd_100"]
    unrel_100_rows = [r for r in valid_rows if r["arm_id"] == "rejection_100"]

    reg_unrelated = _regression_metrics(
        [float(r["expected_dd_cfdna"]) for r in unrel_rows],
        [float(r["estimated_dd_cfdna"]) for r in unrel_rows],
    )
    reg_all = _regression_metrics(
        [float(r["expected_dd_cfdna"]) for r in valid_rows],
        [float(r["estimated_dd_cfdna"]) for r in valid_rows],
    )

    # Threshold performance on primary unrelated cohort
    thr_050 = _threshold_metrics(unrel_rows, threshold=THRESHOLD_BORDERLINE, call_key="call_050")
    thr_100 = _threshold_metrics(unrel_rows, threshold=THRESHOLD_REJECTION, call_key="call_100")

    # Ultra-low LoD detection (0.15% vs 0.00% via profile LRT)
    sub_015 = [r for r in unrel_rows if r["arm_id"] == "subclinical_015"]
    ctrl_000 = [r for r in unrel_rows if r["arm_id"] == "healthy_000"]
    tp_015 = sum(1 for r in sub_015 if r["call_lod_lrt"] == "positive")
    tn_000 = sum(1 for r in ctrl_000 if r["call_lod_lrt"] == "negative")
    lod_015 = {
        "lrt_threshold": THRESHOLD_LOD_LRT,
        "n_subclinical_015": len(sub_015),
        "n_detected_015": tp_015,
        "sensitivity_015": round(tp_015 / len(sub_015), 4) if sub_015 else None,
        "sensitivity_015_ci95": list(clopper_pearson(tp_015, len(sub_015))) if sub_015 else None,
        "n_healthy_000": len(ctrl_000),
        "n_negative_000": tn_000,
        "specificity_000": round(tn_000 / len(ctrl_000), 4) if ctrl_000 else None,
        "specificity_000_ci95": list(clopper_pearson(tn_000, len(ctrl_000))) if ctrl_000 else None,
    }

    # IBD-relatedness bias analysis (related_ibd_100 vs rejection_100)
    ibd_est_s = summarize_floats([r["estimated_dd_cfdna"] for r in ibd_rows])
    u100_est_s = summarize_floats([r["estimated_dd_cfdna"] for r in unrel_100_rows])
    ibd_true = float(ibd_rows[0]["expected_dd_cfdna"]) if ibd_rows else 0.01
    ibd_mean = ibd_est_s["mean"]
    u100_mean = u100_est_s["mean"]
    ibd_abs_bias = round(ibd_mean - ibd_true, 6) if ibd_mean is not None else None
    ibd_rel_bias = (
        round((ibd_mean - ibd_true) / ibd_true, 4)
        if (ibd_mean is not None and ibd_true > 0.0)
        else None
    )
    ibd_ratio = (
        round(ibd_mean / u100_mean, 4)
        if (ibd_mean is not None and u100_mean is not None and u100_mean > 1e-9)
        else None
    )
    ibd_bias_block: dict[str, Any] = {
        "n_related_ibd": len(ibd_rows),
        "n_unrelated_100": len(unrel_100_rows),
        "true_dd_cfdna": ibd_true,
        "related_ibd_mean_est": ibd_mean,
        "related_ibd_sd_est": ibd_est_s["sd"],
        "unrelated_100_mean_est": u100_mean,
        "unrelated_100_sd_est": u100_est_s["sd"],
        "ibd_absolute_bias": ibd_abs_bias,
        "ibd_relative_bias": ibd_rel_bias,
        "ibd_to_unrelated_ratio": ibd_ratio,
        "ibd_sensitivity_100": (
            round(sum(1 for r in ibd_rows if r["call_100"] == "positive") / len(ibd_rows), 4)
            if ibd_rows
            else None
        ),
        "ibd_sensitivity_050": (
            round(sum(1 for r in ibd_rows if r["call_050"] == "positive") / len(ibd_rows), 4)
            if ibd_rows
            else None
        ),
    }

    by_arm: list[dict[str, Any]] = []
    for arm in manifest.arms:
        a_rows = [r for r in valid_rows if r["arm_id"] == arm.arm_id]
        est_s = summarize_floats([r["estimated_dd_cfdna"] for r in a_rows])
        real_s = summarize_floats([r["realized_dd_cfdna"] for r in a_rows])
        lrt_s = summarize_floats([r["lrt_statistic"] for r in a_rows])
        depth_s = summarize_floats([r["mean_site_depth"] for r in a_rows])
        reg_a = _regression_metrics(
            [float(r["expected_dd_cfdna"]) for r in a_rows],
            [float(r["estimated_dd_cfdna"]) for r in a_rows],
        )
        n_a = len(a_rows)
        pos_050 = sum(1 for r in a_rows if r["call_050"] == "positive")
        pos_100 = sum(1 for r in a_rows if r["call_100"] == "positive")
        pos_lod = sum(1 for r in a_rows if r["call_lod_lrt"] == "positive")
        by_arm.append(
            {
                "arm_id": arm.arm_id,
                "label": arm.label,
                "relatedness": str(arm.metadata.get("relatedness", "unrelated")),
                "expected_dd_cfdna": float(arm.fraction),
                "n_samples": n_a,
                "realized_dd_cfdna_mean": real_s["mean"],
                "estimated_dd_cfdna_mean": est_s["mean"],
                "estimated_dd_cfdna_sd": est_s["sd"],
                "estimated_dd_cfdna_min": est_s["min"],
                "estimated_dd_cfdna_max": est_s["max"],
                "mae": reg_a["mae"],
                "rmse": reg_a["rmse"],
                "bias": reg_a["bias"],
                "lrt_mean": lrt_s["mean"],
                "mean_site_depth": depth_s["mean"],
                "pos_050_count": pos_050,
                "pos_050_rate": round(pos_050 / n_a, 4) if n_a else None,
                "pos_100_count": pos_100,
                "pos_100_rate": round(pos_100 / n_a, 4) if n_a else None,
                "pos_lod_lrt_count": pos_lod,
                "pos_lod_lrt_rate": round(pos_lod / n_a, 4) if n_a else None,
            }
        )

    return {
        **base,
        "n_samples_evaluated": len(valid_rows),
        "regression_unrelated": reg_unrelated,
        "regression_all": reg_all,
        "threshold_050": thr_050,
        "threshold_100": thr_100,
        "lod_015_lrt": lod_015,
        "ibd_relatedness_bias": ibd_bias_block,
        "by_arm": by_arm,
        "samples": sample_rows,
    }


def _aggregate_fragment_lengths(truth_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata: dict[str, Any] = {}
    for stratum in ("overall", "recipient", "donor"):
        rows = [
            t.get("fragment_length", {}).get(stratum)
            for t in truth_dicts
            if isinstance(t.get("fragment_length"), Mapping)
            and isinstance(t.get("fragment_length", {}).get(stratum), Mapping)
            and int(t.get("fragment_length", {}).get(stratum, {}).get("n", 0)) > 0
        ]
        mean_s = summarize_floats([finite_float(r.get("mean")) for r in rows])
        med_s = summarize_floats([finite_float(r.get("median")) for r in rows])
        mode_s = summarize_floats([finite_float(r.get("mode_peak_bp")) for r in rows])
        p10_s = summarize_floats([finite_float(r.get("p10")) for r in rows])
        p90_s = summarize_floats([finite_float(r.get("p90")) for r in rows])
        lt150_s = summarize_floats([finite_float(r.get("frac_lt_150bp")) for r in rows])
        strata[stratum] = {
            "n_samples": len(rows),
            "mean_bp": mean_s["mean"],
            "sd_of_sample_means_bp": mean_s["sd"],
            "median_bp": med_s["median"],
            "mode_peak_bp_median": mode_s["median"],
            "mode_peak_bp_mean": mode_s["mean"],
            "p10_bp": p10_s["mean"],
            "p90_bp": p90_s["mean"],
            "frac_lt_150bp": lt150_s["mean"],
        }

    short_means = [
        finite_float(t.get("fragment_length", {}).get("donor_shortening_mean_bp"))
        for t in truth_dicts
        if isinstance(t.get("fragment_length"), Mapping)
    ]
    short_modes = [
        finite_float(t.get("fragment_length", {}).get("donor_shortening_mode_bp"))
        for t in truth_dicts
        if isinstance(t.get("fragment_length"), Mapping)
    ]
    short_mean_s = summarize_floats(short_means)
    short_mode_s = summarize_floats(short_modes)

    rec_peak = strata["recipient"]["mode_peak_bp_median"]
    rec_peak_ok = bool(160.0 <= rec_peak <= 173.0) if rec_peak is not None else None
    short_delta = short_mean_s["mean"]
    donor_shorter_ok = bool(short_delta > 0.0) if short_delta is not None else None

    return {
        **strata,
        "donor_shortening_mean_bp": short_mean_s["mean"],
        "donor_shortening_mean_sd_bp": short_mean_s["sd"],
        "donor_shortening_mode_bp_median": short_mode_s["median"],
        "recipient_peak_in_expected_range": rec_peak_ok,
        "donor_shorter_than_recipient": donor_shorter_ok,
    }


def aggregate_qc(manifest: Manifest) -> dict[str, Any]:
    """Aggregate empirical FASTQ, fragmentomics, capture, IBD, and leak-audit QC across samples."""
    qc_samples: list[tuple[SampleEntry, Mapping[str, Any]]] = [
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

    dd_errors: list[float | None] = []
    for s, t in samples_with_truth:
        realized = finite_float(t.get("realized_dd_cfdna_fraction"))
        target = float(s.metadata.get("dd_cfdna_fraction", s.fraction))
        if realized is not None:
            dd_errors.append(abs(realized - target))
    dd_err_s = summarize_floats(dd_errors)

    cap_dicts = [
        t.get("capture")
        for t in truth_dicts
        if isinstance(t.get("capture"), Mapping) and t.get("capture")
    ]
    on_target_s = summarize_floats([finite_float(c.get("on_target_rate")) for c in cap_dicts])
    snp_cov_s = summarize_floats([finite_float(c.get("snp_covering_rate")) for c in cap_dicts])
    depth_mean_s = summarize_floats([finite_float(c.get("mean_target_depth")) for c in cap_dicts])
    depth_med_s = summarize_floats([finite_float(c.get("median_target_depth")) for c in cap_dicts])
    depth_cv_s = summarize_floats([finite_float(c.get("cv_target_depth")) for c in cap_dicts])
    fold80_s = summarize_floats([finite_float(c.get("fold80_base_penalty")) for c in cap_dicts])

    # Empirical IBD summary across full_sibling arm samples
    ibd_genos = [
        qc["genotype_summary"]
        for s, qc in qc_samples
        if str(s.metadata.get("relatedness", "unrelated")) == "full_sibling"
        and isinstance(qc.get("genotype_summary"), Mapping)
    ]
    ibd_qc = {
        "n_full_sibling_samples": len(ibd_genos),
        "ibd0_mean": summarize_floats([finite_float(g.get("ibd0_fraction")) for g in ibd_genos])["mean"],
        "ibd1_mean": summarize_floats([finite_float(g.get("ibd1_fraction")) for g in ibd_genos])["mean"],
        "ibd2_mean": summarize_floats([finite_float(g.get("ibd2_fraction")) for g in ibd_genos])["mean"],
    }

    expected_rl = int(manifest.generator.get("read_length", 150))
    expected_frags = manifest.generator.get("fragments_per_sample")
    rl_r1: set[int] = set()
    rl_r2: set[int] = set()
    for f in fastq_dicts:
        for v in f.get("read_lengths_r1") or []:
            rl_r1.add(int(v))
        for v in f.get("read_lengths_r2") or []:
            rl_r2.add(int(v))
    gc_s = summarize_floats([finite_float(f.get("mean_gc")) for f in fastq_dicts])
    q1_s = summarize_floats([finite_float(f.get("mean_q_r1")) for f in fastq_dicts])
    q2_s = summarize_floats([finite_float(f.get("mean_q_r2")) for f in fastq_dicts])
    frag_counts = [
        int(t["n_fragments"]) for t in truth_dicts if t.get("n_fragments") is not None
    ]

    leak_meta = manifest.leak_check_summary or {}
    checked_fb = sum(1 for s in manifest.samples if s.leak_check_passed is not None)
    passed_fb = sum(1 for s in manifest.samples if s.leak_check_passed is True)

    return {
        "n_samples_total": len(manifest.samples),
        "n_samples_generated": sum(1 for s in manifest.samples if s.status == "generated"),
        "n_samples_with_qc": len(qc_samples),
        "n_samples_with_truth_qc": len(samples_with_truth),
        "fragment_length": fragment_length,
        "realized_dd_abs_error_mean": dd_err_s["mean"],
        "realized_dd_abs_error_max": dd_err_s["max"],
        "targeted_capture": {
            "n_samples": len(cap_dicts),
            "on_target_rate_mean": on_target_s["mean"],
            "on_target_rate_sd": on_target_s["sd"],
            "on_target_rate_min": on_target_s["min"],
            "on_target_rate_max": on_target_s["max"],
            "snp_covering_rate_mean": snp_cov_s["mean"],
            "mean_target_depth_mean": depth_mean_s["mean"],
            "median_target_depth_mean": depth_med_s["mean"],
            "cv_target_depth_mean": depth_cv_s["mean"],
            "fold80_base_penalty_mean": fold80_s["mean"],
        },
        "ibd_genotype_qc": ibd_qc,
        "fastq_technical": {
            "expected_read_length": expected_rl,
            "observed_read_lengths_r1": sorted(rl_r1),
            "observed_read_lengths_r2": sorted(rl_r2),
            "read_length_all_match": (
                bool(rl_r1 == {expected_rl} and (not rl_r2 or rl_r2 == {expected_rl}))
                if fastq_dicts
                else None
            ),
            "mean_gc": gc_s["mean"],
            "mean_q_r1": q1_s["mean"],
            "mean_q_r2": q2_s["mean"],
            "expected_n_fragments": expected_frags,
            "fragment_count_all_match": (
                bool(
                    expected_frags is not None
                    and frag_counts
                    and all(c == int(expected_frags) for c in frag_counts)
                )
                if frag_counts
                else None
            ),
        },
        "leak_verification": {
            "samples_total": len(manifest.samples),
            "samples_checked": int(leak_meta.get("samples_checked", checked_fb)),
            "samples_passed": int(leak_meta.get("samples_passed", passed_fb)),
            "blinded_dir_passed": leak_meta.get("blinded_dir_passed"),
            "all_passed": bool(leak_meta.get("all_passed", False)),
        },
    }


def evaluate_benchmark(
    manifest: Manifest,
    caller_outputs: Sequence[TransplantCallerRunOutput],
    *,
    output_path: str | Path | None = None,
    qc_summary: dict[str, Any] | None = None,
    checksum_verification: Mapping[str, Any] | None = None,
    determinism_check: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete Transplant Bench v1 ``results.json`` payload."""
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
    if checksum_verification is not None:
        payload["checksum_verification"] = dict(checksum_verification)
    if determinism_check is not None:
        payload["determinism_check"] = dict(determinism_check)

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(canonical_json_dumps(payload), encoding="utf-8")

    return payload


__all__ = [
    "aggregate_qc",
    "evaluate_benchmark",
    "evaluate_caller",
]

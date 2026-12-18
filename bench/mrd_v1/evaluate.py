"""Evaluation aggregator, Clopper-Pearson CIs, and biophysical QC summary for MRD Bench v1.

Reuses ``bench.core.stats`` directly (zero duplicated statistical code).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.core.plan import Manifest, canonical_json_dumps
from bench.core.stats import (
    build_confusion_matrix,
    clopper_pearson,
    summarize_floats,
)
from bench.mrd_v1 import BENCH_VERSION, RESULTS_SCHEMA_VERSION
from bench.mrd_v1.schema import MRDCallerPrediction, MRDCallerRunOutput, VariantCall
from cfdna_gen.domains.oncology.profiles import CONTRIB_CHIP, CONTRIB_NORMAL, CONTRIB_TUMOR

MRD_CALLS = ("MRD_NEGATIVE", "MRD_POSITIVE", "NO_CALL")
MRD_CONDITIONS = ("MRD_NEGATIVE", "MRD_POSITIVE")


def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return round(num / den, 2)


def _aggregate_background_error(preds: Sequence[MRDCallerPrediction]) -> dict[str, Any]:
    raw_mm = sum(p.background_error.raw_mismatches for p in preds)
    raw_b = sum(p.background_error.raw_bases for p in preds)
    sscs_mm = sum(p.background_error.sscs_mismatches for p in preds)
    sscs_b = sum(p.background_error.sscs_bases for p in preds)
    dcs_mm = sum(p.background_error.dcs_mismatches for p in preds)
    dcs_b = sum(p.background_error.dcs_bases for p in preds)

    s_ox_mm = sum(p.background_error.sscs_oxog_mismatches for p in preds)
    s_ox_b = sum(p.background_error.sscs_oxog_bases for p in preds)
    d_ox_mm = sum(p.background_error.dcs_oxog_mismatches for p in preds)
    d_ox_b = sum(p.background_error.dcs_oxog_bases for p in preds)

    s_de_mm = sum(p.background_error.sscs_deam_end_mismatches for p in preds)
    s_de_b = sum(p.background_error.sscs_deam_end_bases for p in preds)
    s_di_mm = sum(p.background_error.sscs_deam_interior_mismatches for p in preds)
    s_di_b = sum(p.background_error.sscs_deam_interior_bases for p in preds)
    d_de_mm = sum(p.background_error.dcs_deam_end_mismatches for p in preds)
    d_de_b = sum(p.background_error.dcs_deam_end_bases for p in preds)

    raw_rate = (raw_mm / float(raw_b)) if raw_b > 0 else 0.0
    sscs_rate = (sscs_mm / float(sscs_b)) if sscs_b > 0 else 0.0
    dcs_rate = (dcs_mm / float(dcs_b)) if dcs_b > 0 else 0.0

    s_ox_rate = (s_ox_mm / float(s_ox_b)) if s_ox_b > 0 else 0.0
    d_ox_rate = (d_ox_mm / float(d_ox_b)) if d_ox_b > 0 else 0.0
    s_de_rate = (s_de_mm / float(s_de_b)) if s_de_b > 0 else 0.0
    s_di_rate = (s_di_mm / float(s_di_b)) if s_di_b > 0 else 0.0
    d_de_rate = (d_de_mm / float(d_de_b)) if d_de_b > 0 else 0.0

    return {
        "raw_mismatches": raw_mm,
        "raw_bases": raw_b,
        "raw_error_rate": raw_rate,
        "sscs_mismatches": sscs_mm,
        "sscs_bases": sscs_b,
        "sscs_error_rate": sscs_rate,
        "dcs_mismatches": dcs_mm,
        "dcs_bases": dcs_b,
        "dcs_error_rate": dcs_rate,
        "raw_to_dcs_suppression_x": _safe_ratio(raw_rate, dcs_rate),
        "sscs_to_dcs_suppression_x": _safe_ratio(sscs_rate, dcs_rate),
        "sscs_oxog_rate": s_ox_rate,
        "dcs_oxog_rate": d_ox_rate,
        "sscs_deam_end_rate": s_de_rate,
        "sscs_deam_interior_rate": s_di_rate,
        "sscs_deam_end_enrichment_x": _safe_ratio(s_de_rate, s_di_rate),
        "dcs_deam_end_rate": d_de_rate,
    }


def evaluate_caller(manifest: Manifest, caller_output: MRDCallerRunOutput) -> dict[str, Any]:
    """Evaluate one strictly label-blind MRD caller against manifest truth."""
    base: dict[str, Any] = {
        "caller": caller_output.caller,
        "caller_version": caller_output.caller_version,
        "status": caller_output.status,
        "call_rule": caller_output.call_rule,
        "input_source": caller_output.input_source,
        "parameters": dict(caller_output.parameters),
        "generated_at_utc": caller_output.generated_at_utc,
        "notes": list(caller_output.notes),
    }
    if caller_output.status != "completed":
        return {
            **base,
            "n_samples": 0,
            "sample_level": {},
            "variant_level": {},
            "chip_confounder_metrics": {},
            "background_error": {},
            "caller_fragment_length_separation": {},
            "confusion_matrix": {},
            "by_arm": [],
            "samples": [],
        }

    pred_by_id: dict[str, MRDCallerPrediction] = {p.sample_id: p for p in caller_output.predictions}
    sample_rows: list[dict[str, Any]] = []

    # Collect blinded caller alt vs ref fragment lengths for somatic vs CHIP variants
    caller_som_alt_lens: list[float] = []
    caller_som_ref_lens: list[float] = []
    caller_chip_alt_lens: list[float] = []
    caller_chip_ref_lens: list[float] = []

    for entry in manifest.samples:
        pred = pred_by_id.get(entry.sample_id)
        called = pred.mrd_call if (pred is not None and pred.mrd_call in MRD_CALLS) else "NO_CALL"
        expected = str(entry.condition)
        correct = called == expected

        qc = entry.qc or {}
        truth_som_list = list(qc.get("somatic_variants") or [])
        truth_chip_list = list(qc.get("chip_variants") or [])
        truth_som_ids = {str(v["variant_id"]) for v in truth_som_list}
        truth_som_present_ids = {
            str(v["variant_id"]) for v in truth_som_list if int(v.get("n_mutated", 0)) > 0
        }
        truth_chip_present_ids = {
            str(v["variant_id"]) for v in truth_chip_list if int(v.get("n_mutated", 0)) > 0
        }

        call_by_vid: dict[str, VariantCall] = (
            {vc.variant_id: vc for vc in pred.variant_calls} if pred is not None else {}
        )

        # Variant-level somatic sensitivity & false positives
        n_som_target = len(truth_som_ids)
        n_som_present = len(truth_som_present_ids)
        n_som_tp_all = sum(
            1 for vid in truth_som_ids if (vid in call_by_vid and call_by_vid[vid].called_somatic)
        )
        n_som_tp_present = sum(
            1
            for vid in truth_som_present_ids
            if (vid in call_by_vid and call_by_vid[vid].called_somatic)
        )
        n_non_truth_fp = sum(
            1
            for vc in (pred.variant_calls if pred is not None else [])
            if vc.called_somatic and vc.variant_id not in truth_som_ids
        )

        # CHIP confounder evaluation
        n_chip_present = len(truth_chip_present_ids)
        n_chip_fp = sum(
            1
            for vid in truth_chip_present_ids
            if (vid in call_by_vid and call_by_vid[vid].called_somatic)
        )
        n_chip_gene_rej = sum(
            1
            for vid in truth_chip_present_ids
            if (vid in call_by_vid and call_by_vid[vid].filter_status == "CHIP_GENE_FILTERED")
        )
        n_chip_len_rej = sum(
            1
            for vid in truth_chip_present_ids
            if (vid in call_by_vid and call_by_vid[vid].filter_status == "CHIP_LENGTH_FILTERED")
        )

        # Fragment-length tracking from blinded caller predictions
        for vid in truth_som_present_ids:
            vc = call_by_vid.get(vid)
            if vc is not None and vc.dcs_alt_count > 0:
                if vc.alt_mean_frag_len is not None:
                    caller_som_alt_lens.append(vc.alt_mean_frag_len)
                if vc.ref_mean_frag_len is not None:
                    caller_som_ref_lens.append(vc.ref_mean_frag_len)
        for vid in truth_chip_present_ids:
            vc = call_by_vid.get(vid)
            if vc is not None and vc.dcs_alt_count > 0:
                if vc.alt_mean_frag_len is not None:
                    caller_chip_alt_lens.append(vc.alt_mean_frag_len)
                if vc.ref_mean_frag_len is not None:
                    caller_chip_ref_lens.append(vc.ref_mean_frag_len)

        sample_rows.append(
            {
                "sample_id": entry.sample_id,
                "arm_id": entry.arm_id,
                "expected": expected,
                "called": called,
                "correct": correct,
                "tumor_vaf": float((entry.metadata or {}).get("tumor_vaf", entry.fraction)),
                "has_chip": bool((entry.metadata or {}).get("has_chip", False)),
                "n_somatic_calls": pred.n_somatic_calls if pred else 0,
                "n_chip_filtered": pred.n_chip_filtered if pred else 0,
                "n_som_target": n_som_target,
                "n_som_present": n_som_present,
                "n_som_tp_all": n_som_tp_all,
                "n_som_tp_present": n_som_tp_present,
                "n_non_truth_fp": n_non_truth_fp,
                "n_chip_present": n_chip_present,
                "n_chip_fp": n_chip_fp,
                "n_chip_gene_rejected": n_chip_gene_rej,
                "n_chip_length_rejected": n_chip_len_rej,
                "max_somatic_vaf": pred.max_somatic_vaf if pred else 0.0,
                "duplex_recovery_rate": pred.duplex_recovery_rate if pred else 0.0,
                "dcs_error_rate": pred.background_error.dcs_error_rate if pred else 0.0,
            }
        )

    # Sample-level metrics
    neg_rows = [r for r in sample_rows if r["expected"] == "MRD_NEGATIVE"]
    pos_rows = [r for r in sample_rows if r["expected"] == "MRD_POSITIVE"]
    neg_clean_rows = [r for r in sample_rows if r["arm_id"] == "neg_clean"]
    neg_chip_rows = [r for r in sample_rows if r["arm_id"] == "neg_chip_confounder"]

    n_neg = len(neg_rows)
    n_neg_ok = sum(1 for r in neg_rows if r["correct"])
    n_pos = len(pos_rows)
    n_pos_ok = sum(1 for r in pos_rows if r["correct"])
    n_clean = len(neg_clean_rows)
    n_clean_ok = sum(1 for r in neg_clean_rows if r["correct"])
    n_chip_samp = len(neg_chip_rows)
    n_chip_samp_fp = sum(1 for r in neg_chip_rows if r["called"] == "MRD_POSITIVE")

    # Variant-level totals across positive arms
    tot_var_target = sum(r["n_som_target"] for r in pos_rows)
    tot_var_present = sum(r["n_som_present"] for r in pos_rows)
    tot_var_tp_all = sum(r["n_som_tp_all"] for r in pos_rows)
    tot_var_tp_present = sum(r["n_som_tp_present"] for r in pos_rows)

    # CHIP variant-level totals on neg_chip_confounder
    tot_chip_var = sum(r["n_chip_present"] for r in neg_chip_rows)
    tot_chip_var_fp = sum(r["n_chip_fp"] for r in neg_chip_rows)
    tot_chip_gene_rej = sum(r["n_chip_gene_rejected"] for r in neg_chip_rows)
    tot_chip_len_rej = sum(r["n_chip_length_rejected"] for r in neg_chip_rows)

    # Per-arm breakdown
    by_arm: list[dict[str, Any]] = []
    for arm in manifest.arms:
        arows = [r for r in sample_rows if r["arm_id"] == arm.arm_id]
        apreds = [pred_by_id[r["sample_id"]] for r in arows if r["sample_id"] in pred_by_id]
        n_s = len(arows)
        n_s_ok = sum(1 for r in arows if r["correct"])
        n_s_pos_call = sum(1 for r in arows if r["called"] == "MRD_POSITIVE")
        v_tgt = sum(r["n_som_target"] for r in arows)
        v_pres = sum(r["n_som_present"] for r in arows)
        v_tp = sum(r["n_som_tp_all"] for r in arows)
        v_tp_pres = sum(r["n_som_tp_present"] for r in arows)
        v_fp = sum(r["n_non_truth_fp"] for r in arows)
        c_pres = sum(r["n_chip_present"] for r in arows)
        c_fp = sum(r["n_chip_fp"] for r in arows)
        arm_bg = _aggregate_background_error(apreds)

        by_arm.append(
            {
                "arm_id": arm.arm_id,
                "label": arm.label,
                "expected": arm.condition,
                "tumor_vaf": float((arm.metadata or {}).get("tumor_vaf", arm.fraction)),
                "has_chip": bool((arm.metadata or {}).get("has_chip", False)),
                "n_samples": n_s,
                "n_correct": n_s_ok,
                "n_called_positive": n_s_pos_call,
                "sample_rate": (n_s_ok / n_s) if n_s > 0 else None,
                "sample_rate_ci95": list(clopper_pearson(n_s_ok, n_s)) if n_s > 0 else None,
                "variant_target_total": v_tgt,
                "variant_present_total": v_pres,
                "variant_tp_total": v_tp,
                "variant_sensitivity_all": (v_tp / v_tgt) if v_tgt > 0 else None,
                "variant_sensitivity_all_ci95": list(clopper_pearson(v_tp, v_tgt)) if v_tgt > 0 else None,
                "variant_sensitivity_present": (v_tp_pres / v_pres) if v_pres > 0 else None,
                "variant_sensitivity_present_ci95": list(clopper_pearson(v_tp_pres, v_pres)) if v_pres > 0 else None,
                "variant_false_positives": v_fp,
                "chip_variants_present": c_pres,
                "chip_variant_false_positives": c_fp,
                "chip_variant_fp_rate": (c_fp / c_pres) if c_pres > 0 else None,
                "background_error": arm_bg,
            }
        )

    bg_all = _aggregate_background_error(caller_output.predictions)
    bg_clean = _aggregate_background_error(
        [pred_by_id[r["sample_id"]] for r in neg_clean_rows if r["sample_id"] in pred_by_id]
    )

    som_alt_sum = summarize_floats(caller_som_alt_lens)
    som_ref_sum = summarize_floats(caller_som_ref_lens)
    chip_alt_sum = summarize_floats(caller_chip_alt_lens)
    chip_ref_sum = summarize_floats(caller_chip_ref_lens)

    return {
        **base,
        "n_samples": len(sample_rows),
        "sample_level": {
            "overall_specificity": (n_neg_ok / n_neg) if n_neg > 0 else None,
            "overall_specificity_ci95": list(clopper_pearson(n_neg_ok, n_neg)) if n_neg > 0 else None,
            "neg_clean_specificity": (n_clean_ok / n_clean) if n_clean > 0 else None,
            "neg_clean_specificity_ci95": list(clopper_pearson(n_clean_ok, n_clean)) if n_clean > 0 else None,
            "overall_sensitivity": (n_pos_ok / n_pos) if n_pos > 0 else None,
            "overall_sensitivity_ci95": list(clopper_pearson(n_pos_ok, n_pos)) if n_pos > 0 else None,
            "n_neg_total": n_neg,
            "n_neg_correct": n_neg_ok,
            "n_pos_total": n_pos,
            "n_pos_correct": n_pos_ok,
        },
        "variant_level": {
            "total_target_variants": tot_var_target,
            "total_present_variants": tot_var_present,
            "total_tp_all": tot_var_tp_all,
            "total_tp_present": tot_var_tp_present,
            "sensitivity_all": (tot_var_tp_all / tot_var_target) if tot_var_target > 0 else None,
            "sensitivity_all_ci95": list(clopper_pearson(tot_var_tp_all, tot_var_target)) if tot_var_target > 0 else None,
            "sensitivity_present": (tot_var_tp_present / tot_var_present) if tot_var_present > 0 else None,
            "sensitivity_present_ci95": list(clopper_pearson(tot_var_tp_present, tot_var_present)) if tot_var_present > 0 else None,
        },
        "chip_confounder_metrics": {
            "n_chip_samples": n_chip_samp,
            "sample_false_positives": n_chip_samp_fp,
            "sample_fp_rate": (n_chip_samp_fp / n_chip_samp) if n_chip_samp > 0 else None,
            "sample_fp_rate_ci95": list(clopper_pearson(n_chip_samp_fp, n_chip_samp)) if n_chip_samp > 0 else None,
            "n_chip_variants_present": tot_chip_var,
            "variant_false_positives": tot_chip_var_fp,
            "variant_fp_rate": (tot_chip_var_fp / tot_chip_var) if tot_chip_var > 0 else None,
            "variant_fp_rate_ci95": list(clopper_pearson(tot_chip_var_fp, tot_chip_var)) if tot_chip_var > 0 else None,
            "rejected_by_chip_gene_filter": tot_chip_gene_rej,
            "rejected_by_chip_length_filter": tot_chip_len_rej,
        },
        "background_error": {
            "all_samples": bg_all,
            "neg_clean_only": bg_clean,
        },
        "caller_fragment_length_separation": {
            "somatic_alt_mean_bp": som_alt_sum["mean"],
            "somatic_ref_mean_bp": som_ref_sum["mean"],
            "somatic_shortening_bp": (
                round(som_ref_sum["mean"] - som_alt_sum["mean"], 2)
                if (som_ref_sum["mean"] is not None and som_alt_sum["mean"] is not None)
                else None
            ),
            "chip_alt_mean_bp": chip_alt_sum["mean"],
            "chip_ref_mean_bp": chip_ref_sum["mean"],
            "chip_shortening_bp": (
                round(chip_ref_sum["mean"] - chip_alt_sum["mean"], 2)
                if (chip_ref_sum["mean"] is not None and chip_alt_sum["mean"] is not None)
                else None
            ),
        },
        "confusion_matrix": build_confusion_matrix(
            sample_rows,
            conditions=MRD_CONDITIONS,
            calls=MRD_CALLS,
        ),
        "by_arm": by_arm,
        "samples": sample_rows,
    }


def summarize_dataset_qc(manifest: Manifest) -> dict[str, Any]:
    """Summarize biophysical truth QC across all generated samples (lengths, UMI, damage)."""
    norm_means: list[float | None] = []
    tum_means: list[float | None] = []
    chip_means: list[float | None] = []
    norm_lt150: list[float | None] = []
    tum_lt150: list[float | None] = []
    chip_lt150: list[float | None] = []
    duplex_rates: list[float | None] = []
    mean_fams: list[float | None] = []
    deam_enrich: list[float | None] = []

    for s in manifest.samples:
        qc = s.qc or {}
        contribs = qc.get("contributors") or {}
        cn = contribs.get(CONTRIB_NORMAL) or {}
        ct = contribs.get(CONTRIB_TUMOR) or {}
        cc = contribs.get(CONTRIB_CHIP) or {}
        if cn.get("n", 0) > 0:
            norm_means.append(cn.get("mean"))
            norm_lt150.append(cn.get("frac_lt_150bp"))
        if ct.get("n", 0) > 0:
            tum_means.append(ct.get("mean"))
            tum_lt150.append(ct.get("frac_lt_150bp"))
        if cc.get("n", 0) > 0:
            chip_means.append(cc.get("mean"))
            chip_lt150.append(cc.get("frac_lt_150bp"))
        umi = qc.get("duplex_umi_stats") or {}
        if umi:
            duplex_rates.append(umi.get("duplex_recovery_rate"))
            mean_fams.append(umi.get("mean_family_size"))
        dmg = qc.get("damage_stats") or {}
        if dmg:
            deam_enrich.append(dmg.get("deam_end_enrichment"))

    n_sum = summarize_floats(norm_means)
    t_sum = summarize_floats(tum_means)
    c_sum = summarize_floats(chip_means)

    return {
        "n_samples": len(manifest.samples),
        "fragment_length_separation": {
            "normal_hematopoietic_mean_bp": n_sum,
            "tumor_ctdna_mean_bp": t_sum,
            "chip_hematopoietic_mean_bp": c_sum,
            "normal_frac_lt_150bp": summarize_floats(norm_lt150),
            "tumor_frac_lt_150bp": summarize_floats(tum_lt150),
            "chip_frac_lt_150bp": summarize_floats(chip_lt150),
            "tumor_vs_normal_shortening_bp": (
                round(n_sum["mean"] - t_sum["mean"], 2)
                if (n_sum["mean"] is not None and t_sum["mean"] is not None)
                else None
            ),
            "chip_vs_normal_delta_bp": (
                round(c_sum["mean"] - n_sum["mean"], 2)
                if (c_sum["mean"] is not None and n_sum["mean"] is not None)
                else None
            ),
            "tumor_vs_chip_shortening_bp": (
                round(c_sum["mean"] - t_sum["mean"], 2)
                if (c_sum["mean"] is not None and t_sum["mean"] is not None)
                else None
            ),
        },
        "duplex_umi": {
            "duplex_recovery_rate": summarize_floats(duplex_rates),
            "mean_family_size": summarize_floats(mean_fams),
        },
        "pre_pcr_damage": {
            "deam_end_enrichment": summarize_floats(deam_enrich),
        },
    }


def evaluate_benchmark(
    manifest: Manifest,
    caller_outputs: Sequence[MRDCallerRunOutput],
    *,
    checksum_verification: Mapping[str, Any] | None = None,
    determinism_check: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Produce complete machine-readable ``results.json`` for MRD Bench v1."""
    results: dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "benchmark_version": manifest.benchmark_version or BENCH_VERSION,
        "run_mode": manifest.run_mode,
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_rng_seed": manifest.plan_rng_seed,
        "counts": dict(manifest.counts),
        "leak_check_summary": dict(manifest.leak_check_summary),
        "checksum_verification": dict(checksum_verification) if checksum_verification else None,
        "determinism_check": dict(determinism_check) if determinism_check else None,
        "dataset_qc": summarize_dataset_qc(manifest),
        "callers": {co.caller: evaluate_caller(manifest, co) for co in caller_outputs},
    }
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(canonical_json_dumps(results), encoding="utf-8")
    return results


__all__ = [
    "MRD_CALLS",
    "MRD_CONDITIONS",
    "evaluate_caller",
    "summarize_dataset_qc",
    "evaluate_benchmark",
]

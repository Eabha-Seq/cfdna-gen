"""Publication-ready Markdown technical report builder for Transplant Bench v1.

Reuses :mod:`bench.core.report` formatting and rendering helpers directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from bench.core.plan import Manifest
from bench.core.report import (
    fmt_mean_sd,
    fmt_num,
    fmt_pct,
    fmt_rate_ci,
    render_markdown_table,
    render_ruo_banner,
    write_markdown_report,
)
from bench.transplant_v1 import (
    BENCH_VERSION,
    PLAN_RNG_SEED,
    THRESHOLD_BORDERLINE,
    THRESHOLD_REJECTION,
)


def _fmt_dd_pct(val: float | None, decimals: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.{decimals}f}%"


def _render_status_banner(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    run_mode = str(results.get("run_mode") or manifest.run_mode)
    bench_ver = str(results.get("benchmark_version") or manifest.benchmark_version or BENCH_VERSION)
    schema_ver = str(results.get("schema_version") or manifest.schema_version)
    eval_ts = str(results.get("evaluated_at_utc") or manifest.created_at_utc)

    lines = render_ruo_banner(
        "Transplant Bench v1 — Deterministic Synthetic dd-cfDNA Benchmark",
        bench_ver,
        schema_ver,
        run_mode,
        eval_ts,
        (
            "All samples in Transplant Bench v1 are synthetically generated in silico using "
            "`cfdna-gen` (`FastCfDNAEngine`) across a curated 1,000-SNP autosomal panel. "
            "This benchmark evaluates donor-free dd-cfDNA estimators and is NOT a clinical "
            "diagnostic study or a substitute for clinical validation."
        ),
    )
    if run_mode != "full":
        lines.extend(
            [
                (
                    f"> **NOTE — `{run_mode}` Verification Run:** "
                    "Metrics below are from a reduced-depth smoke run on cfdna-gen's synthetic "
                    "genome for fast local verification. Run `--mode full` on GRCh38 at ~800x "
                    "targeted on-target depth for full clinical-depth benchmark figures."
                ),
                "",
            ]
        )
    return lines


def _render_executive_summary(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    counts = manifest.counts or {}
    total_n = counts.get("total_samples", len(manifest.samples))
    unrel_n = counts.get("unrelated_total", 0)
    ibd_n = counts.get("related_ibd_total", 0)

    leak = results.get("leak_check_summary") or manifest.leak_check_summary or {}
    leak_str = (
        f"PASS ({leak.get('samples_passed', 0)}/{leak.get('samples_checked', 0)} passed; "
        f"blinded directory clean: `{leak.get('blinded_dir_passed')}`)"
        if leak.get("all_passed") is True
        else f"FAILED / INCOMPLETE ({leak})"
    )

    chk = results.get("checksum_verification") or {}
    if chk:
        chk_str = (
            f"{'PASS' if chk.get('ok') else 'FAIL'} "
            f"({chk.get('matched_digests', 0)}/{chk.get('checked_digests', 0)} SHA-256 digests matched)"
        )
    else:
        chk_str = "Not run"

    det = results.get("determinism_check") or {}
    det_str = (
        f"`byte_identical={det.get('byte_identical')}` "
        f"(sample `{det.get('sample_id')}`, seed `{det.get('seed')}`)"
        if det
        else "Not run"
    )

    lines: list[str] = [
        "## 1. Executive Summary",
        "",
        (
            f"- **Cohort:** **{total_n} samples** across 6 clinical dd-cfDNA arms "
            f"(**{unrel_n}** unrelated-donor sweep `0.00%–3.00%` + **{ibd_n}** `full_sibling` IBD stress-test at `1.00%`)."
        ),
        f"- **Zero Label-Leakage Audit:** {leak_str}.",
        f"- **Dual SHA-256 Verification:** {chk_str}.",
        f"- **Byte-Exact Determinism:** {det_str}.",
        "",
    ]

    callers: Mapping[str, Any] = results.get("callers") or {}
    if callers:
        rows: list[list[Any]] = []
        for name, cd in callers.items():
            reg = cd.get("regression_unrelated") or {}
            t05 = cd.get("threshold_050") or {}
            t10 = cd.get("threshold_100") or {}
            ibd = cd.get("ibd_relatedness_bias") or {}
            rows.append(
                [
                    f"`{name}`",
                    _fmt_dd_pct(reg.get("mae"), 3),
                    _fmt_dd_pct(reg.get("rmse"), 3),
                    fmt_num(reg.get("r2"), 4),
                    _fmt_dd_pct(reg.get("bias"), 3),
                    fmt_pct(t05.get("sensitivity"), 1),
                    fmt_pct(t05.get("specificity"), 1),
                    fmt_pct(t10.get("sensitivity"), 1),
                    fmt_pct(t10.get("specificity"), 1),
                    fmt_pct(ibd.get("ibd_relative_bias"), 1),
                ]
            )
        lines.extend(
            render_markdown_table(
                [
                    "Caller",
                    "MAE (Unrel)",
                    "RMSE (Unrel)",
                    "R² (Unrel)",
                    "Bias (Unrel)",
                    "Sens @0.5%",
                    "Spec @0.5%",
                    "Sens @1.0%",
                    "Spec @1.0%",
                    "IBD Rel Bias",
                ],
                rows,
                alignments=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"],
            )
        )
        lines.append("")
    return lines


def _render_qc_section(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    qc = results.get("qc_summary") or {}
    lines: list[str] = ["## 2. Biological & Capture QC", ""]
    if not qc or qc.get("n_samples_with_qc", 0) == 0:
        lines.extend(["_No QC data recorded._", ""])
        return lines

    fl = qc.get("fragment_length") or {}
    fl_rows: list[list[Any]] = []
    for label, key in (("Overall", "overall"), ("Recipient", "recipient"), ("Donor (dd-cfDNA)", "donor")):
        row = fl.get(key) or {}
        fl_rows.append(
            [
                label,
                row.get("n_samples", 0),
                fmt_num(row.get("mean_bp"), 2),
                fmt_num(row.get("median_bp"), 1),
                fmt_num(row.get("mode_peak_bp_median"), 1),
                fmt_pct(row.get("frac_lt_150bp"), 1),
            ]
        )
    lines.extend(["### 2.1 Recipient vs. Donor Fragmentomics", ""])
    lines.extend(
        render_markdown_table(
            ["Stratum", "Samples", "Mean (bp)", "Median (bp)", "Mode Peak (bp)", "<150 bp Fraction"],
            fl_rows,
            alignments=["l", "r", "r", "r", "r", "r"],
        )
    )
    lines.extend(
        [
            "",
            (
                f"- **Donor Fragment Shortening (Recipient − Donor):** "
                f"mean = `{fmt_num(fl.get('donor_shortening_mean_bp'), 2, ' bp')}`, "
                f"median mode shift = `{fmt_num(fl.get('donor_shortening_mode_bp_median'), 1, ' bp')}` "
                f"(`recipient_peak_in_expected_range={fl.get('recipient_peak_in_expected_range')}`, "
                f"`donor_shorter_than_recipient={fl.get('donor_shorter_than_recipient')}`)."
            ),
            (
                f"- **Realized vs. Target dd-cfDNA Error:** "
                f"mean |Δdd| = `{_fmt_dd_pct(qc.get('realized_dd_abs_error_mean'), 4)}`, "
                f"max |Δdd| = `{_fmt_dd_pct(qc.get('realized_dd_abs_error_max'), 4)}`."
            ),
            "",
        ]
    )

    cap = qc.get("targeted_capture") or {}
    ibd_qc = qc.get("ibd_genotype_qc") or {}
    fq_tech = qc.get("fastq_technical") or {}
    lines.extend(
        [
            "### 2.2 Targeted Bait Capture, IBD Genotypes & Technical FASTQ Checks",
            "",
            (
                f"- **On-Target Capture Rate:** "
                f"{fmt_pct(cap.get('on_target_rate_mean'), 2)} "
                f"(SD {fmt_pct(cap.get('on_target_rate_sd'), 2)}, "
                f"range {fmt_pct(cap.get('on_target_rate_min'), 2)}–{fmt_pct(cap.get('on_target_rate_max'), 2)}); "
                f"SNP-covering rate = {fmt_pct(cap.get('snp_covering_rate_mean'), 2)}."
            ),
            (
                f"- **Per-Target Depth Uniformity (1,000 SNPs):** "
                f"mean = `{fmt_num(cap.get('mean_target_depth_mean'), 1)}x`, "
                f"median = `{fmt_num(cap.get('median_target_depth_mean'), 1)}x`, "
                f"CV = `{fmt_num(cap.get('cv_target_depth_mean'), 3)}`, "
                f"Fold-80 base penalty = `{fmt_num(cap.get('fold80_base_penalty_mean'), 3)}`."
            ),
            (
                f"- **Full-Sibling Mendelian IBD Check (`n={ibd_qc.get('n_full_sibling_samples', 0)}`):** "
                f"IBD=0 `{fmt_pct(ibd_qc.get('ibd0_mean'), 1)}` (theory 25.0%), "
                f"IBD=1 `{fmt_pct(ibd_qc.get('ibd1_mean'), 1)}` (theory 50.0%), "
                f"IBD=2 `{fmt_pct(ibd_qc.get('ibd2_mean'), 1)}` (theory 25.0%)."
            ),
            (
                f"- **FASTQ Technical Integrity:** read lengths R1 `{fq_tech.get('observed_read_lengths_r1')}` / "
                f"R2 `{fq_tech.get('observed_read_lengths_r2')}` (`all_match={fq_tech.get('read_length_all_match')}`), "
                f"mean GC = `{fmt_pct(fq_tech.get('mean_gc'), 2)}`, "
                f"mean Phred Q (R1/R2) = `{fmt_num(fq_tech.get('mean_q_r1'), 2)}` / `{fmt_num(fq_tech.get('mean_q_r2'), 2)}`."
            ),
            "",
        ]
    )
    return lines


def _render_callers_section(results: Mapping[str, Any]) -> list[str]:
    callers: Mapping[str, Any] = results.get("callers") or {}
    lines: list[str] = ["## 3. Caller Performance", ""]
    if not callers:
        lines.extend(["_No caller outputs supplied._", ""])
        return lines

    for idx, (name, cd) in enumerate(callers.items(), start=1):
        lines.append(f"### 3.{idx} `{name}` (`v{cd.get('caller_version', 'unknown')}`)")
        lines.append("")
        lines.append(
            f"- **Input Source:** `{cd.get('input_source')}` | **Donor-Free:** `True` | "
            f"**Evaluated Samples:** `{cd.get('n_samples_evaluated', 0)}`"
        )
        reg_u = cd.get("regression_unrelated") or {}
        reg_a = cd.get("regression_all") or {}
        lines.append(
            f"- **Unrelated Calibration (`n={reg_u.get('n', 0)}`):** "
            f"MAE = `{_fmt_dd_pct(reg_u.get('mae'), 3)}`, RMSE = `{_fmt_dd_pct(reg_u.get('rmse'), 3)}`, "
            f"R² = `{fmt_num(reg_u.get('r2'), 4)}`, Bias = `{_fmt_dd_pct(reg_u.get('bias'), 3)}`."
        )
        lines.append(
            f"- **All-Arm Calibration (`n={reg_a.get('n', 0)}`, incl. IBD):** "
            f"MAE = `{_fmt_dd_pct(reg_a.get('mae'), 3)}`, RMSE = `{_fmt_dd_pct(reg_a.get('rmse'), 3)}`, "
            f"R² = `{fmt_num(reg_a.get('r2'), 4)}`, Bias = `{_fmt_dd_pct(reg_a.get('bias'), 3)}`."
        )

        t05 = cd.get("threshold_050") or {}
        t10 = cd.get("threshold_100") or {}
        lod = cd.get("lod_015_lrt") or {}
        lines.append(
            f"- **0.50% Clinical Boundary (`>= {THRESHOLD_BORDERLINE * 100:.2f}%`):** "
            f"Sensitivity = {fmt_rate_ci(t05.get('sensitivity'), t05.get('sensitivity_ci95'))}, "
            f"Specificity = {fmt_rate_ci(t05.get('specificity'), t05.get('specificity_ci95'))}, "
            f"0.0% Ctrl Specificity = {fmt_rate_ci(t05.get('negative_control_specificity'), t05.get('negative_control_specificity_ci95'))}."
        )
        lines.append(
            f"- **1.00% Rejection Threshold (`>= {THRESHOLD_REJECTION * 100:.2f}%`):** "
            f"Sensitivity = {fmt_rate_ci(t10.get('sensitivity'), t10.get('sensitivity_ci95'))}, "
            f"Specificity = {fmt_rate_ci(t10.get('specificity'), t10.get('specificity_ci95'))}, "
            f"0.0% Ctrl Specificity = {fmt_rate_ci(t10.get('negative_control_specificity'), t10.get('negative_control_specificity_ci95'))}."
        )
        lines.append(
            f"- **Ultra-Low 0.15% LoD (Profile LRT >= {fmt_num(lod.get('lrt_threshold'), 2)}):** "
            f"0.15% Detection = {fmt_rate_ci(lod.get('sensitivity_015'), lod.get('sensitivity_015_ci95'))}, "
            f"0.00% Control Specificity = {fmt_rate_ci(lod.get('specificity_000'), lod.get('specificity_000_ci95'))}."
        )

        ibd = cd.get("ibd_relatedness_bias") or {}
        lines.append(
            f"- **IBD-Relatedness Bias (`related_ibd_100` full-sibling vs. `rejection_100` unrelated at 1.00%):** "
            f"Full-Sibling Est = `{_fmt_dd_pct(ibd.get('related_ibd_mean_est'), 3)}` vs. "
            f"Unrelated Est = `{_fmt_dd_pct(ibd.get('unrelated_100_mean_est'), 3)}` "
            f"(ratio = `{fmt_num(ibd.get('ibd_to_unrelated_ratio'), 3)}`, "
            f"abs bias = `{_fmt_dd_pct(ibd.get('ibd_absolute_bias'), 3)}`, "
            f"rel bias = `{fmt_pct(ibd.get('ibd_relative_bias'), 1)}`, "
            f"@1.0% sens = `{fmt_pct(ibd.get('ibd_sensitivity_100'), 1)}`)."
        )
        lines.append("")

        arm_rows: list[list[Any]] = []
        for arm in cd.get("by_arm") or []:
            arm_rows.append(
                [
                    f"`{arm.get('arm_id')}`",
                    f"`{arm.get('relatedness')}`",
                    _fmt_dd_pct(arm.get("expected_dd_cfdna"), 2),
                    arm.get("n_samples", 0),
                    _fmt_dd_pct(arm.get("realized_dd_cfdna_mean"), 3),
                    fmt_mean_sd(
                        (arm["estimated_dd_cfdna_mean"] * 100.0) if arm.get("estimated_dd_cfdna_mean") is not None else None,
                        (arm["estimated_dd_cfdna_sd"] * 100.0) if arm.get("estimated_dd_cfdna_sd") is not None else None,
                        3,
                    )
                    + "%",
                    _fmt_dd_pct(arm.get("bias"), 3),
                    fmt_num(arm.get("lrt_mean"), 1),
                    f"{arm.get('pos_050_count', 0)}/{arm.get('n_samples', 0)}",
                    f"{arm.get('pos_100_count', 0)}/{arm.get('n_samples', 0)}",
                ]
            )
        lines.extend(
            render_markdown_table(
                [
                    "Arm ID",
                    "Relatedness",
                    "Target dd-cfDNA",
                    "N",
                    "Realized",
                    "Estimated (Mean ± SD)",
                    "Bias",
                    "Mean LRT",
                    "Pos @0.5%",
                    "Pos @1.0%",
                ],
                arm_rows,
                alignments=["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"],
            )
        )
        lines.append("")
    return lines


def _render_checksum_section(manifest: Manifest) -> list[str]:
    if manifest.run_mode == "full":
        repro_cmd = (
            "python -m bench.transplant_v1.run_bench all --mode full "
            "--out-dir bench/transplant_v1/full_run --publish-dir bench/transplant_v1 "
            "--backend cuda --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa "
            "--check-determinism"
        )
    else:
        repro_cmd = (
            "python -m bench.transplant_v1.run_bench all --mode smoke "
            "--out-dir bench/transplant_v1/smoke_out --check-determinism"
        )
    lines: list[str] = [
        "## 4. Reproducibility & Dual SHA-256 Manifest",
        "",
        "```bash",
        repro_cmd,
        "```",
        "",
        "<details>",
        f"<summary>All {len(manifest.samples)} deterministic sample slots (PLAN_RNG_SEED={PLAN_RNG_SEED})</summary>",
        "",
    ]
    rows: list[list[Any]] = []
    for s in manifest.samples:
        r1_sha = f"`{s.artifacts.r1_sha256[:12]}...`" if s.artifacts.r1_sha256 else "`planned`"
        r2_sha = f"`{s.artifacts.r2_sha256[:12]}...`" if s.artifacts.r2_sha256 else "`planned`"
        r1_csha = f"`{s.artifacts.r1_content_sha256[:12]}...`" if s.artifacts.r1_content_sha256 else "`planned`"
        r2_csha = f"`{s.artifacts.r2_content_sha256[:12]}...`" if s.artifacts.r2_content_sha256 else "`planned`"
        rows.append(
            [
                f"`{s.sample_id}`",
                f"`{s.arm_id}`",
                f"`{s.metadata.get('relatedness', 'unrelated')}`",
                _fmt_dd_pct(s.fraction, 2),
                f"`{s.seed}`",
                r1_sha,
                r2_sha,
                r1_csha,
                r2_csha,
            ]
        )
    lines.extend(
        render_markdown_table(
            [
                "Sample ID",
                "Arm ID",
                "Relatedness",
                "dd-cfDNA",
                "Seed",
                "R1 File SHA-256",
                "R2 File SHA-256",
                "R1 Content SHA-256",
                "R2 Content SHA-256",
            ],
            rows,
            alignments=["l", "l", "l", "r", "r", "l", "l", "l", "l"],
        )
    )
    lines.extend(["", "</details>", ""])
    return lines


def render_markdown_report(manifest: Manifest, results: Mapping[str, Any]) -> str:
    """Render the complete Transplant Bench v1 Markdown report."""
    sections: list[str] = []
    sections.extend(_render_status_banner(manifest, results))
    sections.extend(_render_executive_summary(manifest, results))
    sections.extend(_render_qc_section(manifest, results))
    sections.extend(_render_callers_section(results))
    sections.extend(_render_checksum_section(manifest))
    return "\n".join(sections).rstrip() + "\n"


def write_report(
    manifest: Manifest,
    results: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Render and write ``TRANSPLANT_BENCH_V1.md`` to ``output_path``."""
    return write_markdown_report(render_markdown_report(manifest, results), output_path)


__all__ = [
    "render_markdown_report",
    "write_report",
]

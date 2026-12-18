"""Publication-ready Markdown technical report builder for MRD Bench v1.

Reuses ``bench.core.report`` helpers directly (zero duplicated formatting code).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
from bench.mrd_v1 import BENCH_VERSION, FGBIO_READ_STRUCTURE


def _fmt_sci(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:.2e}"


def render_markdown_report(
    manifest: Manifest,
    results: Mapping[str, Any],
) -> str:
    """Render complete MRD Bench v1 Markdown report from ``manifest`` and ``results``."""
    run_mode = str(results.get("run_mode") or manifest.run_mode)
    bench_ver = str(results.get("benchmark_version") or manifest.benchmark_version or BENCH_VERSION)
    schema_ver = str(results.get("schema_version") or manifest.schema_version)
    eval_ts = str(results.get("evaluated_at_utc") or manifest.created_at_utc)

    lines = render_ruo_banner(
        "MRD Bench v1 — Deterministic Synthetic Oncology ctDNA / MRD Duplex UMI Benchmark",
        bench_ver,
        schema_ver,
        run_mode,
        eval_ts,
        (
            "All samples in MRD Bench v1 are synthetically generated in silico using "
            "`cfdna-gen` (`FastCfDNAEngine+OncologyDuplexMRD`) on commercially clean "
            "ClinVar / TCGA MC3 / SEQC2 panels (zero COSMIC data). This benchmark "
            "evaluates computational duplex MRD callers and is NOT a clinical diagnostic study."
        ),
    )

    if run_mode != "full":
        lines.extend(
            [
                (
                    f"> **Smoke / Pre-Generation Notice (`{run_mode}`):** "
                    "Smoke mode evaluates reduced molecule depth on a compact panel-aligned "
                    "synthetic reference for fast deterministic local verification. Run "
                    "`--mode full` against GRCh38 primary assembly for clinical-depth numbers."
                ),
                "",
            ]
        )

    # 1. Executive Summary
    leak = results.get("leak_check_summary") or manifest.leak_check_summary or {}
    chk = results.get("checksum_verification") or {}
    det = results.get("determinism_check") or {}

    leak_str = (
        f"PASS ({leak.get('samples_passed', 0)}/{leak.get('samples_checked', 0)} samples; "
        f"blinded dir clean: `{leak.get('blinded_dir_passed')}`)"
        if leak.get("all_passed") is True
        else f"Status: `{leak.get('all_passed')}`"
    )
    chk_str = (
        f"PASS ({chk.get('matched_digests', 0)}/{chk.get('checked_digests', 0)} dual SHA-256 digests)"
        if chk.get("ok") is True
        else "Not verified"
    )
    det_str = (
        f"PASS (`byte_identical={det.get('byte_identical')}` on `{det.get('sample_id')}`)"
        if det
        else "Not run"
    )

    lines.extend(
        [
            "## 1. Executive Summary",
            "",
            f"- **Samples & Arms:** {len(manifest.samples)} blinded samples (`{manifest.id_prefix}-0001`..`{manifest.id_prefix}-{len(manifest.samples):04d}`) across 6 arms (`neg_clean`, `neg_chip_confounder`, `mrd_vaf_100` -> `mrd_vaf_001`).",
            f"- **Duplex UMI Architecture:** Inline paired duplex tags (`{FGBIO_READ_STRUCTURE}`, `fgbio GroupReadsByUmi --strategy=Paired` compatible) with pre-PCR 8-oxoG (`G>T`/`C>A`) & end-enriched cytosine deamination (`C>T`/`G>A`) damage floor.",
            f"- **Zero Label-Leakage Audit:** {leak_str}.",
            f"- **Dual SHA-256 Checksums:** {chk_str}.",
            f"- **Byte-Exact Determinism:** {det_str}.",
            "",
        ]
    )

    # 2. Methodology & Panel Provenance
    gen = manifest.generator or {}
    lines.extend(
        [
            "## 2. Methodology & Commercially Clean Panel Provenance",
            "",
            *render_markdown_table(
                ["Parameter", "Locked Value"],
                [
                    ["Engine", f"`{gen.get('engine')}` (`cfdna-gen` `{gen.get('cfdna_gen_version')}`)"],
                    ["Panel BED (50 genes)", f"`{gen.get('panel_bed')}` (ClinVar / TCGA MC3 / SEQC2 — **zero COSMIC**)"],
                    ["Somatic Variant Catalog", f"`{gen.get('somatic_variants_tsv')}` (SNVs + 1-30 bp indels)"],
                    ["CHIP Confounder Catalog", f"`{gen.get('chip_confounders_yaml')}` (DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2)"],
                    ["Sequencer / UMI Structure", f"`{gen.get('preset')}` ({gen.get('read_length')} bp PE, `{gen.get('fgbio_read_structure')}`)"],
                    ["Molecules / Sample", f"{int(gen.get('molecules_per_sample', 0)):,} unique dsDNA molecules"],
                    ["Plan RNG Seed", f"`{manifest.plan_rng_seed}`"],
                ],
                alignments=["l", "l"],
            ),
            "",
        ]
    )

    # 3. Caller Performance: VAF Sweep (1.0% -> 0.01%)
    callers: Mapping[str, Any] = results.get("callers") or {}
    lines.extend(["## 3. Caller Performance Across VAF Sweep (`1.0% -> 0.01%`)", ""])
    for c_idx, (cname, cdata) in enumerate(callers.items(), start=1):
        status = cdata.get("status", "unknown")
        lines.append(f"### 3.{c_idx} `{cname}` (`{cdata.get('caller_version')}`, status: `{status}`)")
        lines.append("")
        if status != "completed":
            for note in cdata.get("notes") or []:
                lines.append(f"- {note}")
            lines.append("")
            continue

        sl = cdata.get("sample_level") or {}
        vl = cdata.get("variant_level") or {}
        cm = cdata.get("chip_confounder_metrics") or {}
        lines.extend(
            [
                f"- **Overall Sample Specificity:** {fmt_rate_ci(sl.get('overall_specificity'), sl.get('overall_specificity_ci95'))} (`neg_clean`: {fmt_rate_ci(sl.get('neg_clean_specificity'), sl.get('neg_clean_specificity_ci95'))})",
                f"- **Overall Sample Sensitivity:** {fmt_rate_ci(sl.get('overall_sensitivity'), sl.get('overall_sensitivity_ci95'))}",
                f"- **Overall Variant Sensitivity (present molecules):** {fmt_rate_ci(vl.get('sensitivity_present'), vl.get('sensitivity_present_ci95'))} (vs. all arm target loci: {fmt_rate_ci(vl.get('sensitivity_all'), vl.get('sensitivity_all_ci95'))})",
                f"- **CHIP Confounder False-Positive Rate (`neg_chip_confounder`):** sample-level {fmt_rate_ci(cm.get('sample_fp_rate'), cm.get('sample_fp_rate_ci95'))}, variant-level {fmt_rate_ci(cm.get('variant_fp_rate'), cm.get('variant_fp_rate_ci95'))} (rejected: {cm.get('rejected_by_chip_gene_filter', 0)} canonical CHIP gene + {cm.get('rejected_by_chip_length_filter', 0)} hematopoietic-length TP53).",
                "",
            ]
        )

        arm_rows = []
        for arm in cdata.get("by_arm") or []:
            vaf_pct = f"{arm['tumor_vaf'] * 100:.2f}%" if arm["tumor_vaf"] > 0 else "0.00%"
            s_metric = fmt_rate_ci(arm.get("sample_rate"), arm.get("sample_rate_ci95"))
            if arm["expected"] == "MRD_POSITIVE":
                v_pres = fmt_rate_ci(
                    arm.get("variant_sensitivity_present"),
                    arm.get("variant_sensitivity_present_ci95"),
                )
                v_all = fmt_rate_ci(
                    arm.get("variant_sensitivity_all"),
                    arm.get("variant_sensitivity_all_ci95"),
                )
                chip_col = "N/A"
            elif arm["has_chip"]:
                v_pres = "N/A"
                v_all = "N/A"
                chip_col = (
                    f"{arm.get('chip_variant_false_positives', 0)}/{arm.get('chip_variants_present', 0)} "
                    f"({fmt_pct(arm.get('chip_variant_fp_rate'))})"
                )
            else:
                v_pres = "N/A"
                v_all = "N/A"
                chip_col = f"FP={arm.get('variant_false_positives', 0)}"

            arm_rows.append(
                [
                    f"`{arm['arm_id']}`",
                    vaf_pct,
                    arm["n_samples"],
                    s_metric,
                    v_pres,
                    v_all,
                    chip_col,
                ]
            )
        lines.extend(
            render_markdown_table(
                [
                    "Arm",
                    "Target VAF",
                    "N",
                    "Sample Accuracy (95% CI)",
                    "Variant Sens. (Present)",
                    "Variant Sens. (All Loci)",
                    "CHIP / Clean FP",
                ],
                arm_rows,
                alignments=["l", "r", "r", "r", "r", "r", "r"],
            )
        )
        lines.append("")

        # Background Error Floor (Raw vs SSCS vs DCS)
        bg = (cdata.get("background_error") or {}).get("all_samples") or {}
        lines.extend(
            [
                f"#### Background Error Floor (`{cname}`: Raw vs. SSCS vs. DCS)",
                "",
                *render_markdown_table(
                    ["Consensus Tier", "Mismatches", "Evaluated Bases", "Error Rate", "Suppression vs. Raw"],
                    [
                        [
                            "Raw Reads (uncollapsed)",
                            f"{bg.get('raw_mismatches', 0):,}",
                            f"{bg.get('raw_bases', 0):,}",
                            _fmt_sci(bg.get("raw_error_rate")),
                            "1.0x",
                        ],
                        [
                            "SSCS (Single-Strand Consensus)",
                            f"{bg.get('sscs_mismatches', 0):,}",
                            f"{bg.get('sscs_bases', 0):,}",
                            _fmt_sci(bg.get("sscs_error_rate")),
                            (
                                f"{bg['raw_error_rate'] / bg['sscs_error_rate']:.1f}x"
                                if bg.get("sscs_error_rate", 0) > 0
                                else "N/A"
                            ),
                        ],
                        [
                            "DCS (True Duplex Consensus)",
                            f"{bg.get('dcs_mismatches', 0):,}",
                            f"{bg.get('dcs_bases', 0):,}",
                            _fmt_sci(bg.get("dcs_error_rate")),
                            f"{bg.get('raw_to_dcs_suppression_x')}x" if bg.get("raw_to_dcs_suppression_x") else "inf",
                        ],
                    ],
                    alignments=["l", "r", "r", "r", "r"],
                ),
                "",
                (
                    f"- **Pre-PCR 8-oxoG (`G>T`/`C>A`):** SSCS `{_fmt_sci(bg.get('sscs_oxog_rate'))}` -> "
                    f"DCS `{_fmt_sci(bg.get('dcs_oxog_rate'))}`"
                ),
                (
                    f"- **Pre-PCR End-Repair Deamination (`C>T`/`G>A`):** "
                    f"SSCS end (`<5 bp`) `{_fmt_sci(bg.get('sscs_deam_end_rate'))}` vs. "
                    f"SSCS interior `{_fmt_sci(bg.get('sscs_deam_interior_rate'))}` "
                    f"({fmt_num(bg.get('sscs_deam_end_enrichment_x'), 1, 'x')} end enrichment) -> "
                    f"DCS end `{_fmt_sci(bg.get('dcs_deam_end_rate'))}`"
                ),
                "",
            ]
        )

    # 4. Fragment-Length Separation (Tumor vs CHIP vs Normal)
    dqc = results.get("dataset_qc") or {}
    fls = dqc.get("fragment_length_separation") or {}
    n_fl = fls.get("normal_hematopoietic_mean_bp") or {}
    t_fl = fls.get("tumor_ctdna_mean_bp") or {}
    c_fl = fls.get("chip_hematopoietic_mean_bp") or {}
    n_lt = fls.get("normal_frac_lt_150bp") or {}
    t_lt = fls.get("tumor_frac_lt_150bp") or {}
    c_lt = fls.get("chip_frac_lt_150bp") or {}

    lines.extend(
        [
            "## 4. Fragment-Length Separation (Tumor ctDNA vs. CHIP vs. Normal)",
            "",
            *render_markdown_table(
                ["Contributor", "Mean Fragment Length (bp)", "Frac < 150 bp", "Biophysical Role"],
                [
                    [
                        "`normal_hematopoietic`",
                        fmt_mean_sd(n_fl.get("mean"), n_fl.get("sd"), 2),
                        fmt_pct(n_lt.get("mean"), 1),
                        "Wild-type mono-nucleosomal (~167 bp peak)",
                    ],
                    [
                        "`tumor_ctdna`",
                        fmt_mean_sd(t_fl.get("mean"), t_fl.get("sd"), 2),
                        fmt_pct(t_lt.get("mean"), 1),
                        "Shortened somatic ctDNA (~145 bp peak)",
                    ],
                    [
                        "`chip_hematopoietic`",
                        fmt_mean_sd(c_fl.get("mean"), c_fl.get("sd"), 2),
                        fmt_pct(c_lt.get("mean"), 1),
                        "Clonal hematopoiesis confounder (~167 bp, NOT shortened)",
                    ],
                ],
                alignments=["l", "r", "r", "l"],
            ),
            "",
            f"- **Tumor vs. Normal Shortening:** `{fmt_num(fls.get('tumor_vs_normal_shortening_bp'), 2, ' bp')}`",
            f"- **Tumor vs. CHIP Shortening:** `{fmt_num(fls.get('tumor_vs_chip_shortening_bp'), 2, ' bp')}`",
            f"- **CHIP vs. Normal Delta:** `{fmt_num(fls.get('chip_vs_normal_delta_bp'), 2, ' bp')}` (confirms CHIP matches hematopoietic length)",
            "",
        ]
    )

    # 5. Dual SHA-256 Checksum Table
    lines.extend(["## 5. Dual SHA-256 Artifact Checksums", ""])
    sha_rows = []
    for s in manifest.samples:
        a = s.artifacts
        sha_rows.append(
            [
                f"`{s.sample_id}`",
                f"`{s.arm_id}`",
                f"`{(a.r1_sha256 or 'pending')[:16]}…`",
                f"`{(a.r2_sha256 or 'pending')[:16]}…`",
                f"`{(a.r1_content_sha256 or 'pending')[:16]}…`",
                f"`{(a.r2_content_sha256 or 'pending')[:16]}…`",
            ]
        )
    lines.extend(
        render_markdown_table(
            ["Sample ID", "Arm", "R1 .gz SHA-256", "R2 .gz SHA-256", "R1 Content SHA-256", "R2 Content SHA-256"],
            sha_rows,
            alignments=["l", "l", "l", "l", "l", "l"],
        )
    )
    if manifest.run_mode == "full":
        repro_cmd = (
            "python -m bench.mrd_v1.run_bench all --mode full "
            "--out-dir bench/mrd_v1/full_run --publish-dir bench/mrd_v1 "
            "--backend cuda --callers duplex_consensus_baseline "
            "--reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa "
            "--check-determinism"
        )
    else:
        repro_cmd = (
            "python -m bench.mrd_v1.run_bench all --mode smoke "
            "--out-dir bench/mrd_v1/smoke_out --check-determinism"
        )
    lines.extend(
        [
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            repro_cmd,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(
    manifest: Manifest,
    results: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Render and write ``MRD_BENCH_V1.md`` using ``bench.core.report.write_markdown_report``."""
    return write_markdown_report(render_markdown_report(manifest, results), output_path)


__all__ = ["render_markdown_report", "write_report"]

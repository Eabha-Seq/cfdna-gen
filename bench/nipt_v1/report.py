"""Publication-ready Markdown technical report builder for NIPT Bench v1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from bench.core.report import (
    fmt_mean_sd,
    fmt_num,
    fmt_pct,
    fmt_range,
    fmt_rate_ci,
    render_markdown_table,
    render_ruo_banner,
    write_markdown_report,
)
from bench.nipt_v1 import (
    BENCH_VERSION,
    CFDNA_GEN_PIN_COMMIT,
    CFDNA_GEN_PIN_VERSION,
    DEFAULT_BIN_SIZE,
    ENABLE_LATENTS,
    ENGINE_NAME,
    FACTORY_NAME,
    FULL_DEPTH,
    GRCH38_FILENAME,
    GRCH38_PUBLISHED_SHA256,
    PAIRED_END,
    PLAN_RNG_SEED,
    PRESET_NAME,
    PROFILE_NAME,
    READ_LENGTH,
    WISECONDORX_GIT_COMMIT,
    WISECONDORX_GIT_TAG,
    WISECONDORX_YFRAC,
    WISECONDORX_ZSCORE,
    WX_BINSIZE,
)
from bench.nipt_v1.call_rule import CALL_RULE_ID, EUPLOID_Z_MAX, PLAIN_WORDS
from bench.nipt_v1.schema import Manifest


def _render_status_banner(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    run_mode = str(results.get("run_mode") or manifest.run_mode)
    bench_ver = str(results.get("benchmark_version") or manifest.benchmark_version or BENCH_VERSION)
    schema_ver = str(results.get("schema_version") or manifest.schema_version)
    eval_ts = str(results.get("evaluated_at_utc") or manifest.created_at_utc)

    lines = render_ruo_banner(
        "NIPT Bench v1 — Deterministic Synthetic cfDNA Aneuploidy Benchmark",
        bench_ver,
        schema_ver,
        run_mode,
        eval_ts,
        (
            "All samples in NIPT Bench v1 are synthetically generated in silico using "
            "`cfdna-gen` (`FastCfDNAEngine`). This benchmark evaluates computational "
            "aneuploidy callers on deterministic synthetic cfDNA mixtures and is NOT a "
            "clinical diagnostic study or a substitute for clinical validation."
        ),
    )

    if run_mode != "full":
        mode_label = (
            "Pre-Generation Specification (`full_spec`)"
            if run_mode == "full_spec"
            else f"Smoke Verification Run (`{run_mode}`)"
        )
        lines.extend(
            [
                (
                    f"> **IMPORTANT — {mode_label}:** "
                    "The metrics reported in this document are from a **Smoke Verification Run** "
                    "(or pre-generation plan) using a reduced-depth synthetic genome rather than "
                    "the full 4,000,000 read-pair GRCh38 + WisecondorX v1.2.9 benchmark. "
                    "**Do not interpret smoke metrics as full GRCh38 clinical-depth performance.** "
                    "To generate the full 100-sample x 4M-pair GRCh38 + WisecondorX v1.2.9 results, run:"
                ),
                ">",
                "> ```bash",
                "> bash bench/nipt_v1/docker/run_full_runpod.sh",
                "> ```",
                "",
            ]
        )

    return lines


def _render_executive_summary(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    counts = manifest.counts or {}
    total_n = counts.get("total_samples", len(manifest.samples))
    ref_n = counts.get("reference_panel", sum(1 for s in manifest.samples if s.role == "reference_panel"))
    test_n = counts.get("test_total", sum(1 for s in manifest.samples if s.role == "test"))

    leak = results.get("leak_check_summary") or manifest.leak_check_summary or {}
    checked = leak.get("samples_checked", 0)
    passed = leak.get("samples_passed", 0)
    dir_passed = leak.get("blinded_dir_passed")
    all_passed = leak.get("all_passed")

    if all_passed is True:
        leak_str = f"PASS ({passed}/{checked} samples passed; blinded directory clean: `{dir_passed}`)"
    elif checked:
        leak_str = f"INCOMPLETE / FAILED ({passed}/{checked} passed; blinded_dir_passed=`{dir_passed}`)"
    else:
        leak_str = "Not yet executed (planned manifest)"

    lines: list[str] = [
        "## 1. Executive Summary",
        "",
        (
            f"- **Canonical Design & Current Cohort:** Canonical NIPT Bench v1 specifies **100 samples** "
            f"(60 euploid reference panel + 40 blinded test samples at 4M PE150 pairs on GRCh38). "
            f"This run evaluates **{total_n} samples** (**{ref_n}** euploid reference panel + "
            f"**{test_n}** blinded test samples)."
        ),
        (
            "- **Conditions & Fetal-Fraction Sweep:** Euploid negative controls (8% FF), "
            "Trisomy 21 across **10%, 8% (Free-T21 aligned), 4%, and 2% FF**, "
            "Trisomy 18 at **8% FF**, and Trisomy 13 at **8% FF**."
        ),
        f"- **Zero Label-Leakage Audit:** {leak_str}.",
        "",
    ]

    callers: Mapping[str, Any] = results.get("callers") or {}
    if callers:
        table_rows: list[list[Any]] = []
        for name, cdata in callers.items():
            ver = cdata.get("caller_version", "unknown")
            status = cdata.get("status", "unknown")
            if status != "completed":
                table_rows.append(
                    [f"`{name}`", f"`{ver}`", f"`{status}`", "Unavailable", "Unavailable", "Unavailable", "N/A", "N/A"]
                )
            else:
                tspec = fmt_rate_ci(cdata.get("target_specificity"), cdata.get("target_specificity_ci95"))
                spec = fmt_rate_ci(cdata.get("specificity"), cdata.get("specificity_ci95"))
                sens = fmt_rate_ci(cdata.get("overall_sensitivity"), cdata.get("overall_sensitivity_ci95"))
                fp_tri = cdata.get("n_wrong_trisomy_total", 0)
                nc = cdata.get("n_no_call", 0)
                table_rows.append(
                    [f"`{name}`", f"`{ver}`", f"`{status}`", tspec, spec, sens, fp_tri, nc]
                )
        lines.extend(
            render_markdown_table(
                [
                    "Caller",
                    "Version",
                    "Status",
                    "Target Spec chr13/18/21 (95% CI)",
                    "Pan-22 Strict Spec (95% CI)",
                    "Overall Sensitivity (95% CI)",
                    "False Trisomy",
                    "No-Call",
                ],
                table_rows,
                alignments=["l", "l", "l", "r", "r", "r", "r", "r"],
            )
        )
        lines.append("")

    return lines


def _render_methodology(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    gen = manifest.generator or {}
    cf_ver = gen.get("cfdna_gen_version", CFDNA_GEN_PIN_VERSION)
    cf_commit = gen.get("cfdna_gen_commit", CFDNA_GEN_PIN_COMMIT)
    repo_commit = gen.get("eabhaseq_commit", "unrecorded")
    factory = gen.get("factory", FACTORY_NAME)
    engine = gen.get("engine", ENGINE_NAME)
    preset = gen.get("preset", PRESET_NAME)
    profile = gen.get("profile_name", PROFILE_NAME)
    read_len = gen.get("read_length", READ_LENGTH)
    paired = gen.get("paired_end", PAIRED_END)
    latents = gen.get("enable_latents", ENABLE_LATENTS)
    bin_size = gen.get("bin_size", DEFAULT_BIN_SIZE)
    frag_depth = gen.get("fragments_per_sample", FULL_DEPTH)
    backend = gen.get("backend", "cpu")
    ref_genome = gen.get("reference_genome", GRCH38_FILENAME)
    is_synth = bool(gen.get("synthetic_genome", False))
    ref_sha_raw = gen.get("reference_sha256")
    ref_sha_label = (
        "N/A (synthetic smoke genome)"
        if is_synth
        else f"`{ref_sha_raw or GRCH38_PUBLISHED_SHA256}`"
    )

    lines: list[str] = [
        "## 2. Methodology",
        "",
        "### 2.1 Engine & Generator Provenance",
        "",
        "| Parameter | Locked Value |",
        "|---|---|",
        f"| Generator Factory | `{factory}` |",
        f"| Core Engine | `{engine}` (`cfdna-gen` `{cf_ver}`, commit `{cf_commit}`) |",
        f"| Repository Commit | `{repo_commit}` |",
        f"| Published GRCh38 Reference | `{GRCH38_FILENAME}` (SHA-256 `{GRCH38_PUBLISHED_SHA256}`) |",
        f"| Active Reference in This Run | `{ref_genome}` (`synthetic_genome={is_synth}`, SHA-256 {ref_sha_label}) |",
        (
            f"| Sequencer Preset / Profile | `{preset}` / `{profile}` "
            f"({read_len} bp {'Paired-End' if paired else 'Single-End'}, opaque headers `@LH001:1:1101:...`) |"
        ),
        (
            f"| Coverage Model | `enable_latents={latents}` (coverage PCA off); "
            f"{int(bin_size):,} bp catalogue dosage modifiers (`mixed_coverage = (1 - FF) * 1.0 + FF * modifier`) |"
        ),
        f"| Fragments per Sample (This Run) | {int(frag_depth):,} read pairs |",
        f"| Execution Backend | `{backend}` |",
        "",
        "### 2.2 Benchmark Dataset Matrix",
        "",
        (
            "Replicate 1 of `T21_ff08` (8% FF, 4M PE150 pairs on GRCh38) aligns directly with the "
            "EabhaSeq Free T21 sample specification. Both Trisomy 18 (`trisomy_18.yaml`) and "
            "Trisomy 13 (`trisomy_13.yaml`) are fully supported in the condition catalogue alongside "
            "Trisomy 21 and euploid controls."
        ),
        "",
        "| Arm ID | Condition | Role | Fetal Fraction | Depth (Read Pairs) | Replicates | Notes |",
        "|---|---|---|---:|---:|---:|---|",
    ]

    for arm in manifest.arms:
        free_note = " **[Free T21 4M GRCh38 aligned: rep 1]**" if arm.aligns_with_free_t21 else ""
        lines.append(
            f"| `{arm.arm_id}` | `{arm.condition}` | `{arm.role}` | "
            f"{arm.fetal_fraction * 100:.0f}% | {int(frag_depth):,} | {arm.n_replicates} | "
            f"{arm.description}{free_note} |"
        )
    lines.append("")

    lines.extend(
        [
            "### 2.3 Blinding, Determinism & Label-Leak Prevention",
            "",
            (
                f"- **Deterministic Plan & Seeds:** Every arm slot is expanded, shuffled with "
                f"`random.Random({manifest.plan_rng_seed})`, and assigned a unique 31-bit RNG seed "
                f"and opaque sample ID (`{manifest.id_prefix}-0001`..`{manifest.id_prefix}-{len(manifest.samples):04d}`) "
                "so sample IDs carry zero correlation with condition, role, or fetal fraction."
            ),
            (
                "- **Strict Directory Isolation:** Generated artifacts are split into "
                "`blinded/<sample_id>/` (containing ONLY `{sample_id}_R1.fastq.gz` and `{sample_id}_R2.fastq.gz`) "
                "and `truth/<sample_id>/` (isolated truth TSVs and engine metadata). Callers only read `blinded/`."
            ),
            (
                "- **Opaque Header & Directory Audit:** Every FASTQ header is checked against the strict "
                "Illumina-like grammar `^@(?P<instrument>[A-Za-z]{1,4}[0-9]{1,6})(?P<fields>(?::[0-9]+)+)(?P<mate>/[12])?$` "
                "and scanned against forbidden condition/origin tokens (`fetal`, `maternal`, `trisomy`, `t21`, `chr`, etc.). "
                "Both compressed byte SHA-256 and uncompressed FASTQ content SHA-256 are recorded."
            ),
            "",
            "### 2.4 Pre-Registered Label-Blind Call Rule",
            "",
            f"- **Call Rule ID:** `{CALL_RULE_ID}` (`EUPLOID_Z_MAX = {EUPLOID_Z_MAX:.1f}`)",
            f"- **Specification:** {PLAIN_WORDS}",
            "",
        ]
    )

    return lines


def _render_qc_section(manifest: Manifest, results: Mapping[str, Any]) -> list[str]:
    qc = results.get("qc_summary") or {}
    lines: list[str] = [
        "## 3. QC & Biological Realism Sanity Checks",
        "",
    ]

    if not qc or qc.get("n_samples_with_qc", 0) == 0:
        lines.extend(
            [
                "_No empirical QC metrics recorded in this manifest (pre-generation plan or `compute_qc=False`)._",
                "",
            ]
        )
        return lines

    frag = qc.get("fragment_length") or {}
    lines.extend(
        [
            "### 3.1 Fragment Length Distribution & Fetal Shortening",
            "",
            "| Stratum | Samples | Mean (bp) | Median (bp) | Mode / Peak (bp) | P10–P90 (bp) | <150 bp Fraction |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in (("Overall", "overall"), ("Maternal", "maternal"), ("Fetal", "fetal")):
        row = frag.get(key) or {}
        p10_90 = (
            f"{fmt_num(row.get('p10_bp'), 1)}–{fmt_num(row.get('p90_bp'), 1)}"
            if row.get("p10_bp") is not None and row.get("p90_bp") is not None
            else "N/A"
        )
        lines.append(
            f"| {label} | {row.get('n_samples', 0)} | "
            f"{fmt_num(row.get('mean_bp'), 2)} | {fmt_num(row.get('median_bp'), 1)} | "
            f"{fmt_num(row.get('mode_peak_bp_median'), 1)} | {p10_90} | "
            f"{fmt_pct(row.get('frac_lt_150bp'), 1)} |"
        )

    lines.extend(
        [
            "",
            (
                f"- **Fetal Shortening Delta (Maternal − Fetal):** "
                f"mean = `{fmt_num(frag.get('fetal_shortening_mean_bp'), 2, ' bp')}`, "
                f"median mode shift = `{fmt_num(frag.get('fetal_shortening_mode_bp_median'), 1, ' bp')}` "
                f"(target ~18–22 bp shortening; maternal mono-nucleosomal peak target ~166–167 bp: "
                f"`maternal_peak_in_expected_range={frag.get('maternal_peak_in_expected_range')}`, "
                f"`fetal_shorter_than_maternal={frag.get('fetal_shorter_than_maternal')}`)."
            ),
            (
                f"- **Realised vs Target Fetal Fraction Error:** "
                f"mean |ΔFF| = `{fmt_pct(qc.get('realised_ff_abs_error_mean'), 3)}`, "
                f"max |ΔFF| = `{fmt_pct(qc.get('realised_ff_abs_error_max'), 3)}`."
            ),
            "",
        ]
    )

    gc_prof = qc.get("gc_profile") or {}
    cov_u = qc.get("coverage_uniformity") or {}
    fq_tech = qc.get("fastq_technical") or {}

    lines.extend(
        [
            "### 3.2 GC Bias Profile, Coverage Uniformity & Technical FASTQ Checks",
            "",
            (
                f"- **Read-Level GC%:** mean = `{fmt_pct(gc_prof.get('mean_read_gc'), 2)}` "
                f"(SD = `{fmt_pct(gc_prof.get('sd_read_gc'), 2)}`, "
                f"range `{fmt_pct(gc_prof.get('min_read_gc'), 2)}`–`{fmt_pct(gc_prof.get('max_read_gc'), 2)}`)."
            ),
            (
                f"- **Autosomal Bin Coverage Uniformity ({cov_u.get('bin_size_bp', DEFAULT_BIN_SIZE):,} bp bins):** "
                f"mean active bins = `{fmt_num(cov_u.get('mean_active_autosomal_bins'), 1)}`, "
                f"mean reads/bin = `{fmt_num(cov_u.get('mean_reads_per_bin'), 1)}`, "
                f"mean CV = `{fmt_num(cov_u.get('mean_cv'), 4)}` (SD `{fmt_num(cov_u.get('sd_cv'), 4)}`), "
                f"mean IQR/median = `{fmt_num(cov_u.get('mean_iqr_over_median'), 4)}`."
            ),
            (
                f"- **FASTQ Technical Integrity:** expected read length = `{fq_tech.get('expected_read_length')}` bp "
                f"(observed R1 `{fq_tech.get('observed_read_lengths_r1')}`, R2 `{fq_tech.get('observed_read_lengths_r2')}`, "
                f"`all_match={fq_tech.get('read_length_all_match')}`), "
                f"mean Phred Q (R1/R2) = `{fmt_num(fq_tech.get('mean_q_r1'), 2)}` / `{fmt_num(fq_tech.get('mean_q_r2'), 2)}`, "
                f"fragment counts match manifest = `{fq_tech.get('fragment_count_all_match')}`."
            ),
            "",
        ]
    )

    binned_gc = gc_prof.get("binned_gc_coverage") or []
    if binned_gc:
        lines.extend(
            [
                "| GC% Bin | Samples | Mean Active Bins | Mean GC% | Relative Coverage (Mean ± SD) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in binned_gc:
            lines.append(
                f"| `{row.get('gc_range')}` | {row.get('n_samples', 0)} | "
                f"{fmt_num(row.get('mean_n_bins'), 1)} | "
                f"{fmt_pct(row.get('mean_gc'), 2)} | "
                f"{fmt_mean_sd(row.get('mean_relative_coverage'), row.get('sd_relative_coverage'), 4)} |"
            )
        lines.append("")

    dosage_rows = qc.get("dosage_ratios_by_arm") or []
    if dosage_rows:
        lines.extend(
            [
                "### 3.3 Empirical vs Theoretical Target Dosage Ratio (`1 + 0.5 × FF`)",
                "",
                "| Arm ID | Condition | FF | Expected Target Ratio | Empirical Target Ratio (Mean ± SD) | Chr21 Ratio | Chr18 Ratio | Chr13 Ratio |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in dosage_rows:
            lines.append(
                f"| `{row.get('arm_id')}` | `{row.get('condition')}` | "
                f"{row.get('fetal_fraction', 0.0) * 100:.0f}% | "
                f"{fmt_num(row.get('expected_target_dosage_ratio'), 4)} | "
                f"{fmt_mean_sd(row.get('target_ratio_mean'), row.get('target_ratio_sd'), 4)} | "
                f"{fmt_mean_sd(row.get('chr21_ratio_mean'), row.get('chr21_ratio_sd'), 4)} | "
                f"{fmt_mean_sd(row.get('chr18_ratio_mean'), row.get('chr18_ratio_sd'), 4)} | "
                f"{fmt_mean_sd(row.get('chr13_ratio_mean'), row.get('chr13_ratio_sd'), 4)} |"
            )
        lines.append("")

    leak_v = qc.get("leak_verification") or {}
    lines.extend(
        [
            "### 3.4 Label-Leak Regression Audit",
            "",
            "| Check | Outcome |",
            "|---|---|",
            f"| Samples Checked / Passed | {leak_v.get('samples_passed', 0)} / {leak_v.get('samples_checked', 0)} (of {leak_v.get('samples_total', len(manifest.samples))} total) |",
            f"| Blinded Directory Hygiene | `{leak_v.get('blinded_dir_passed')}` |",
            f"| Overall Audit Status | `{'PASS' if leak_v.get('all_passed') else 'FAIL / INCOMPLETE'}` |",
            "",
        ]
    )

    return lines


def _caller_description(name: str, cdata: Mapping[str, Any]) -> list[str]:
    lower = name.lower()
    params = cdata.get("parameters") or {}
    lines: list[str] = [
        f"- **Version:** `{cdata.get('caller_version', 'unknown')}` | "
        f"**Input Source:** `{cdata.get('input_source', 'unknown')}` | "
        f"**Reference Panel Size:** {len(cdata.get('reference_panel_ids') or [])} euploid samples | "
        f"**Call Rule:** `{cdata.get('call_rule', CALL_RULE_ID)}`",
    ]
    if "zscore" in lower:
        lines.append(
            "- **Method Formula:** Within-sample autosomal read fraction "
            "$f_{i,c} = N_{i,c} / \\sum_{k=1}^{22} N_{i,k}$ across chromosomes $1..22$, "
            "standardized against the blinded euploid reference panel mean $\\mu_{\\text{ref},c}$ "
            "and sample standard deviation $\\sigma_{\\text{ref},c}$ as "
            "$Z_{i,c} = (f_{i,c} - \\mu_{\\text{ref},c}) / \\sigma_{\\text{ref},c}$."
        )
    elif "wisecondorx" in lower:
        binsize = params.get("binsize", WX_BINSIZE)
        yfrac = params.get("yfrac", WISECONDORX_YFRAC)
        zscore = params.get("zscore", WISECONDORX_ZSCORE)
        input_src = str(cdata.get("input_source", ""))
        cbs_mode = params.get("cbs_mode")
        is_nipt = params.get("wx_ref_is_nipt")
        nipt_note = ""
        if is_nipt is not None:
            nipt_note = f" Reference archive verified `is_nipt={is_nipt}`."
        if input_src == "bwa_mem_stream_wisecondorx_v129":
            align_desc = (
                "paired-end FASTQs aligned to GRCh38 with `bwa mem -M` streamed directly "
                "into WisecondorX 100 kb `.npz` bin counts (matching WisecondorX `convert` "
                "deduplication and MAPQ >= 1 filtering)"
            )
        else:
            align_desc = "GRCh38-aligned BAMs"
        cbs_note = ""
        if cbs_mode == "skipped_no_rscript":
            cbs_note = (
                " Chromosome-level Z-scores (`_statistics.txt`) and bin scores (`_bins.bed`) "
                "are computed directly by WisecondorX v1.2.9 Python normalization; sub-chromosomal "
                "CBS segmentation (`Rscript`) was omitted because it is unused by chromosome Z-score calling."
            )
        lines.append(
            f"- **Pinned Tool & Parameters:** `WisecondorX {WISECONDORX_GIT_TAG}` "
            f"(commit `{WISECONDORX_GIT_COMMIT}`) executed with "
            f"`--binsize {binsize} --nipt --yfrac {yfrac} --zscore {zscore}` on {align_desc}.{nipt_note}{cbs_note}"
        )
    return lines


def _render_callers_section(results: Mapping[str, Any]) -> list[str]:
    callers: Mapping[str, Any] = results.get("callers") or {}
    lines: list[str] = [
        "## 4. Caller Performance",
        "",
    ]

    if not callers:
        lines.extend(["_No caller outputs were supplied for evaluation._", ""])
        return lines

    for idx, (name, cdata) in enumerate(callers.items(), start=1):
        ver = cdata.get("caller_version", "unknown")
        status = cdata.get("status", "unknown")
        lines.append(f"### 4.{idx} Caller: `{name}` (`{ver}`)")
        lines.append("")
        lines.extend(_caller_description(name, cdata))

        notes = cdata.get("notes") or []
        for note in notes:
            lines.append(f"- **Note:** {note}")
        lines.append("")

        if status != "completed":
            lines.extend(
                [
                    (
                        f"> **Caller Unavailable (`status={status}`):** `{name}` did not run in this environment. "
                        "To execute the full GRCh38 + WisecondorX v1.2.9 benchmark inside the pinned container:"
                    ),
                    ">",
                    "> ```bash",
                    "> docker build -f bench/nipt_v1/docker/Dockerfile -t nipt-bench:v1 .",
                    "> bash bench/nipt_v1/docker/run_full_runpod.sh",
                    "> ```",
                    "",
                ]
            )
            continue

        lines.extend(
            [
                (
                    f"- **Target-Chromosome Specificity (`chr13/18/21` all Z < 3.0, n={cdata.get('n_euploid_total', 0)}):** "
                    f"{fmt_rate_ci(cdata.get('target_specificity'), cdata.get('target_specificity_ci95'))} "
                    f"(False Trisomy Calls: {cdata.get('n_wrong_trisomy_total', 0)}/{cdata.get('n_test_total', 0)})"
                ),
                (
                    f"- **Strict Pan-Autosomal Specificity (`nipt_bench_v1_z3_rank1`, all 22 autosomes Z < 3.0, n={cdata.get('n_euploid_total', 0)}):** "
                    f"{fmt_rate_ci(cdata.get('specificity'), cdata.get('specificity_ci95'))}"
                ),
                (
                    f"- **Overall Sensitivity (Aneuploid, n={cdata.get('n_aneuploid_total', 0)}):** "
                    f"{fmt_rate_ci(cdata.get('overall_sensitivity'), cdata.get('overall_sensitivity_ci95'))}"
                ),
                (
                    f"- **Overall Accuracy (All Test Samples, n={cdata.get('n_test_total', 0)}):** "
                    f"{fmt_rate_ci(cdata.get('overall_accuracy'), cdata.get('overall_accuracy_ci95'))} "
                    f"(No-Call: {cdata.get('n_no_call', 0)})"
                ),
                "",
                "#### Performance by Arm & Fetal Fraction",
                "",
                "| Arm | Expected | FF | N | Called (T21/T18/T13/Eup/NC) | Target Z (Mean ± SD) | Z Range | Sensitivity / Specificity (95% CI) |",
                "|---|---|---:|---:|:---:|---:|---:|---:|",
            ]
        )

        for arm in cdata.get("by_arm") or []:
            cc = arm.get("called_counts") or {}
            called_compact = (
                f"{cc.get('T21', 0)}/{cc.get('T18', 0)}/{cc.get('T13', 0)}/"
                f"{cc.get('euploid', 0)}/{cc.get('no_call', 0)}"
            )
            lines.append(
                f"| `{arm.get('arm_id')}` | `{arm.get('condition')}` | "
                f"{arm.get('fetal_fraction', 0.0) * 100:.0f}% | "
                f"{arm.get('n_samples', 0)} | {called_compact} | "
                f"{fmt_mean_sd(arm.get('target_z_mean'), arm.get('target_z_sd'), 2)} | "
                f"{fmt_range(arm.get('target_z_min'), arm.get('target_z_max'), 2)} | "
                f"{fmt_rate_ci(arm.get('detection_rate'), arm.get('detection_rate_ci95'))} |"
            )

        lines.extend(
            [
                "",
                "#### Confusion Matrix",
                "",
                "| Expected \\ Called | `euploid` | `T21` | `T18` | `T13` | `no_call` |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        cm = cdata.get("confusion_matrix") or {}
        for exp in ("euploid", "T21", "T18", "T13"):
            row = cm.get(exp) or {}
            lines.append(
                f"| `{exp}` | {row.get('euploid', 0)} | {row.get('T21', 0)} | "
                f"{row.get('T18', 0)} | {row.get('T13', 0)} | {row.get('no_call', 0)} |"
            )
        lines.append("")

    completed_with_cal = [
        (name, cdata)
        for name, cdata in callers.items()
        if cdata.get("status") == "completed"
        and (cdata.get("euploid_calibration") or {}).get("n_euploid_ctrl", 0) > 0
    ]
    if completed_with_cal:
        fp_parts = [
            f"`{name}`: {cdata.get('n_false_trisomy_euploid', 0)}/{cdata.get('n_euploid_total', 0)}"
            for name, cdata in completed_with_cal
        ]
        total_fp_eup = sum(int(cdata.get("n_false_trisomy_euploid", 0)) for _, cdata in completed_with_cal)
        if total_fp_eup == 0:
            fp_lead = "Across all completed callers, **zero euploid controls were falsely called as T21, T18, or T13**."
        else:
            fp_lead = (
                "Euploid false-trisomy calls across completed callers: "
                + ", ".join(fp_parts)
                + "."
            )
        lines.extend(
            [
                "### 4.3 Reference-Panel Calibration & Specificity Analysis (`euploid_ctrl`)",
                "",
                (
                    f"{fp_lead} "
                    "The table below contrasts **target-chromosome specificity** (standard clinical NIPT check that "
                    "`chr13`, `chr18`, and `chr21` all remain `< 3.0`) against **pan-autosomal Z-score dispersion** "
                    "across all 22 autosomes (`22 x n_euploid_ctrl` Z-scores; ideal calibration: mean `0.00`, SD `~1.00`):"
                ),
                "",
                "| Caller | Panel N | Euploid Pan-22 Z (Mean ± SD) | Chr21 Z (Mean ± SD, Range) | Chr18 Z (Mean ± SD, Range) | Chr13 Z (Mean ± SD, Range) | Target Spec (`chr13/18/21 < 3`) | Strict Pan-22 `no_call` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, cdata in completed_with_cal:
            cal = cdata.get("euploid_calibration") or {}
            tc = cal.get("target_chroms") or {}
            c21 = tc.get("chr21") or {}
            c18 = tc.get("chr18") or {}
            c13 = tc.get("chr13") or {}
            panel_n = len(cdata.get("reference_panel_ids") or [])
            lines.append(
                f"| `{name}` | {panel_n} | "
                f"{fmt_mean_sd(cal.get('pan_autosomal_z_mean'), cal.get('pan_autosomal_z_sd'), 2)} | "
                f"{fmt_mean_sd(c21.get('mean'), c21.get('sd'), 2)} {fmt_range(c21.get('min'), c21.get('max'), 2)} | "
                f"{fmt_mean_sd(c18.get('mean'), c18.get('sd'), 2)} {fmt_range(c18.get('min'), c18.get('max'), 2)} | "
                f"{fmt_mean_sd(c13.get('mean'), c13.get('sd'), 2)} {fmt_range(c13.get('min'), c13.get('max'), 2)} | "
                f"{cal.get('n_target_lt_3', 0)}/{cal.get('n_euploid_ctrl', 0)} ({fmt_pct(cdata.get('target_specificity'), 1)}) | "
                f"{cal.get('n_euploid_no_call', 0)}/{cal.get('n_euploid_ctrl', 0)} |"
            )

        panel_sizes = sorted({len(cd.get("reference_panel_ids") or []) for _, cd in completed_with_cal})
        panel_n_label = f"N={panel_sizes[0]}" if len(panel_sizes) == 1 else f"N={'/'.join(str(x) for x in panel_sizes)}"
        wx_entry = callers.get("wisecondorx") or {}
        wx_params = wx_entry.get("parameters") or {}
        wx_yfrac = wx_params.get("yfrac", WISECONDORX_YFRAC)
        wx_is_nipt = wx_params.get("wx_ref_is_nipt")

        lines.extend(
            [
                "",
                f"**Reference-Panel Calibration Notes ({panel_n_label}):**",
                "",
                (
                    f"1. **Multiplicity Under Pan-22 Calling (`zscore_baseline`):** "
                    f"The pre-registered call rule (`nipt_bench_v1_z3_rank1`) checks all 22 autosomes at an "
                    f"unadjusted threshold (`Z >= 3.0`), emitting `no_call` whenever any non-target autosome "
                    f"crosses 3.0. Reporting both **Target Specificity (`chr13/18/21 < 3.0`)** and **Pan-22 "
                    f"Strict Specificity** separates clinical trisomy false positives from pan-autosomal multiplicity."
                ),
                (
                    f"2. **PCA Reference Calibration on Zero-Latent Synthetic Panels (`wisecondorx` v1.2.9):** "
                    f"`WisecondorX newref` fits a 5-component PCA (`pcacomp=5`) and selects 300 minimum-distance "
                    f"within-sample reference bins across the `{panel_n_label}` training panel. Because "
                    f"`enable_latents=False` yields pure paired-end Poisson counting noise without inter-sample "
                    f"coverage batch waves, expanding the reference panel to `N=60` tightens both PCA and "
                    f"within-sample bin-matching variance estimates compared to smaller `N=20` panels, while "
                    f"retaining transparent auditability of any residual overdispersion."
                ),
                (
                    f"3. **NIPT Gonosome Threshold (`--yfrac {wx_yfrac}`):** "
                    f"`cfdna-gen` euploid samples carry a `chrY` read fraction of ~0.57–0.59%. Setting "
                    f"`--yfrac {wx_yfrac}` sits cleanly above that baseline so `WisecondorX newref --nipt` "
                    f"retains female-plasma NIPT mode across the entire euploid reference panel"
                    + (f" (verified `is_nipt={wx_is_nipt}`)." if wx_is_nipt is not None else ".")
                ),
                "",
            ]
        )

    return lines


def _render_reproduction_section(manifest: Manifest) -> list[str]:
    lines: list[str] = [
        "## 5. Reproduction & SHA-256 Verification Instructions",
        "",
        "### 5.1 Local Smoke Verification (Synthetic 96 Mb Genome)",
        "",
        "```bash",
        "python -m bench.nipt_v1.run_bench all --mode smoke --out-dir bench/nipt_v1/smoke_out --publish-dir bench/nipt_v1 --check-determinism",
        "```",
        "",
        "### 5.2 Full 4M-Pair GRCh38 + WisecondorX v1.2.9 Run",
        "",
        "#### Local Workstation (GRCh38 + `bwa` + WisecondorX v1.2.9)",
        "",
        "```bash",
        "python -m bench.nipt_v1.run_bench generate --mode full \\",
        "  --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \\",
        "  --out-dir bench/nipt_v1/full_run --backend cuda --gen-workers 6 --verify-reference-sha256 --resume",
        "",
        "python -m bench.nipt_v1.run_bench call \\",
        "  --manifest bench/nipt_v1/full_run/manifest.json --work-root bench/nipt_v1/full_run \\",
        "  --callers wisecondorx,zscore_baseline \\",
        "  --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \\",
        "  --bwa-bin data/tools/bwa.exe \\",
        "  --bwa-index data/tools/bwa_index/GCA_000001405.15_GRCh38_no_alt_analysis_set.fna \\",
        "  --threads 64 --align-workers 4 --resume",
        "",
        "python -m bench.nipt_v1.run_bench evaluate --manifest bench/nipt_v1/full_run/manifest.json \\",
        "  --caller-outputs bench/nipt_v1/full_run/callers/zscore_baseline_output.json bench/nipt_v1/full_run/callers/wisecondorx_output.json \\",
        "  --out bench/nipt_v1/results.json",
        "python -m bench.nipt_v1.run_bench report --manifest bench/nipt_v1/manifest.json --results bench/nipt_v1/results.json --out bench/nipt_v1/NIPT_BENCH_V1.md",
        "```",
        "",
        "#### Containerized Linux / RunPod",
        "",
        "```bash",
        "docker build -f bench/nipt_v1/docker/Dockerfile -t nipt-bench:v1 .",
        "bash bench/nipt_v1/docker/run_full_runpod.sh",
        "```",
        "",
        "### 5.3 SHA-256 Integrity Verification",
        "",
        "```bash",
        "python -m bench.nipt_v1.run_bench verify-checksums --manifest bench/nipt_v1/manifest.json --work-root bench/nipt_v1/full_run",
        "# or for a local smoke run:",
        "python -m bench.nipt_v1.run_bench verify-checksums --manifest bench/nipt_v1/smoke_out/manifest.json --work-root bench/nipt_v1/smoke_out",
        "```",
        "",
        "### 5.4 Deterministic Seed & Checksum Table",
        "",
        "<details>",
        f"<summary>All {len(manifest.samples)} deterministic sample slots (derived from PLAN_RNG_SEED={PLAN_RNG_SEED})</summary>",
        "",
        "| Sample ID | Arm ID | Role | Condition | FF | Seed | Status | R1 SHA-256 (prefix) | R2 SHA-256 (prefix) |",
        "|---|---|---|---|---:|---:|---|---|---|",
    ]

    for s in manifest.samples:
        r1_sha = f"`{s.artifacts.r1_sha256[:12]}...`" if s.artifacts.r1_sha256 else "`planned`"
        r2_sha = f"`{s.artifacts.r2_sha256[:12]}...`" if s.artifacts.r2_sha256 else "`planned`"
        lines.append(
            f"| `{s.sample_id}` | `{s.arm_id}` | `{s.role}` | `{s.condition}` | "
            f"{s.fetal_fraction * 100:.0f}% | `{s.seed}` | `{s.status}` | {r1_sha} | {r2_sha} |"
        )

    lines.extend(["", "</details>", ""])
    return lines


def render_markdown_report(manifest: Manifest, results: Mapping[str, Any]) -> str:
    """Render a publication-ready Markdown benchmark report from manifest & results."""
    sections: list[str] = []
    sections.extend(_render_status_banner(manifest, results))
    sections.extend(_render_executive_summary(manifest, results))
    sections.extend(_render_methodology(manifest, results))
    sections.extend(_render_qc_section(manifest, results))
    sections.extend(_render_callers_section(results))
    sections.extend(_render_reproduction_section(manifest))
    return "\n".join(sections).rstrip() + "\n"


def write_report(
    manifest: Manifest,
    results: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Render and write the NIPT Bench v1 Markdown report to ``output_path``."""
    return write_markdown_report(render_markdown_report(manifest, results), output_path)

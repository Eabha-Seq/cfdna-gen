"""Reusable, vertical-agnostic benchmark core for cfdna-gen."""

from __future__ import annotations

from bench.core.audit import (
    FORBIDDEN_BLINDED_SUFFIXES,
    GENERIC_LABEL_TOKENS,
    HEADER_RE,
    LeakCheckResult,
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

__all__ = [
    "ArmSpec",
    "FORBIDDEN_BLINDED_SUFFIXES",
    "GENERIC_LABEL_TOKENS",
    "HEADER_RE",
    "LeakCheckResult",
    "Manifest",
    "SampleArtifacts",
    "SampleEntry",
    "build_confusion_matrix",
    "canonical_json_dumps",
    "check_blinded_directory_no_leaks",
    "check_fastq_pair_no_leaks",
    "check_header_line",
    "clopper_pearson",
    "compute_calibration_dispersion",
    "draw_unique_seeds",
    "expand_and_shuffle_arms",
    "finite_float",
    "fmt_ci",
    "fmt_mean_sd",
    "fmt_num",
    "fmt_pct",
    "fmt_range",
    "fmt_rate_ci",
    "load_manifest",
    "render_markdown_table",
    "render_ruo_banner",
    "save_manifest",
    "sha256_file",
    "sha256_gzip_content",
    "summarize_floats",
    "to_posix_rel",
    "verify_manifest_checksums",
    "verify_sample_determinism",
    "write_markdown_report",
]

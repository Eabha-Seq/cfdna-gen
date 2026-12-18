"""Label-leak regression checks for NIPT Bench v1 (delegating to ``bench.core.audit``)."""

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

__all__ = [
    "FORBIDDEN_BLINDED_SUFFIXES",
    "GENERIC_LABEL_TOKENS",
    "HEADER_RE",
    "LeakCheckResult",
    "check_blinded_directory_no_leaks",
    "check_fastq_pair_no_leaks",
    "check_header_line",
]

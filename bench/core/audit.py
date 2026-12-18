"""Vertical-agnostic label-leak regression checks for FASTQ files and blinded directories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gzip
from pathlib import Path
import re
from typing import Iterable, Iterator, Sequence

# Exact Illumina-like opaque read-ID grammar.
HEADER_RE = re.compile(
    r"^@(?P<instrument>[A-Za-z]{1,4}[0-9]{1,6})(?P<fields>(?::[0-9]+)+)(?P<mate>/[12])?$"
)

GENERIC_LABEL_TOKENS: tuple[str, ...] = (
    "fetal",
    "maternal",
    "euploid",
    "normal",
    "control",
    "trisomy",
    "monosomy",
    "triploid",
    "aneuploid",
    "monogenic",
    "syndrome",
    "condition",
    "variant",
    "mutant",
    "carrier",
    "spikein",
    "spike_in",
    "truth",
    "var",
    "ref",
    "alt",
    "chr",
    "t21",
    "t18",
    "t13",
    "down",
    "edwards",
    "patau",
    "ff02",
    "ff04",
    "ff08",
    "ff10",
    "reference_panel",
    "metadata",
)

FORBIDDEN_BLINDED_SUFFIXES: tuple[str, ...] = (
    ".truth.tsv",
    ".truth.tsv.gz",
    ".metadata.json",
    "metadata.json",
    "manifest.json",
)


@dataclass
class LeakCheckResult:
    """Outcome of label-leak verification for one sample or directory."""

    sample_id: str
    passed: bool
    n_records_checked: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _iter_fastq_records(path: Path) -> Iterator[tuple[str, str, str, str]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="ascii", errors="replace") as handle:
        while True:
            hdr = handle.readline()
            if not hdr:
                break
            seq = handle.readline()
            plus = handle.readline()
            qual = handle.readline()
            if not (seq and plus and qual):
                raise ValueError(f"Truncated FASTQ record in {path}")
            yield hdr.rstrip("\r\n"), seq.rstrip("\r\n"), plus.rstrip("\r\n"), qual.rstrip("\r\n")


def check_header_line(
    header: str,
    *,
    forbidden_tokens: Sequence[str] = GENERIC_LABEL_TOKENS,
) -> list[str]:
    """Validate a single FASTQ header line against strict opaque grammar & token list."""
    errors: list[str] = []
    match = HEADER_RE.match(header)
    if match is None:
        errors.append(f"header violates opaque grammar: {header!r}")
        return errors

    lower_hdr = header.lower()
    for token in forbidden_tokens:
        tok = token.strip().lower()
        if not tok or tok.isdigit():
            continue
        if tok in lower_hdr:
            errors.append(f"forbidden token {tok!r} found in header {header!r}")
            break
    return errors


def check_fastq_pair_no_leaks(
    r1_path: str | Path,
    r2_path: str | Path | None,
    *,
    sample_id: str,
    expected_read_length: int | None = 150,
    extra_forbidden_tokens: Iterable[str] = (),
    max_records: int | None = None,
    max_errors: int = 20,
) -> LeakCheckResult:
    """Audit R1/R2 FASTQ files for read-header grammar, pairing, and zero label leakage."""
    r1 = Path(r1_path)
    r2 = Path(r2_path) if r2_path is not None else None
    errors: list[str] = []

    if not r1.is_file():
        return LeakCheckResult(
            sample_id=sample_id,
            passed=False,
            n_records_checked=0,
            errors=[f"missing R1: {r1}"],
        )
    if r2 is not None and not r2.is_file():
        return LeakCheckResult(
            sample_id=sample_id,
            passed=False,
            n_records_checked=0,
            errors=[f"missing R2: {r2}"],
        )

    forbidden = tuple(
        dict.fromkeys([*GENERIC_LABEL_TOKENS, *(t.lower() for t in extra_forbidden_tokens if t)])
    )

    # Check filenames themselves do not leak labels.
    for p in (r1, r2):
        if p is None:
            continue
        low_name = p.name.lower()
        for tok in forbidden:
            if not tok or tok.isdigit():
                continue
            if tok in low_name and tok not in {"r1", "r2"}:
                parts = [seg for seg in re.split(r"[^a-z0-9]+", low_name) if seg]
                if tok in parts or (len(tok) >= 4 and tok in low_name):
                    errors.append(f"forbidden label token {tok!r} in FASTQ filename {p.name!r}")
                    break

    # Track strict monotonicity of numeric read indices in O(1) memory; only
    # keep a full ID set when scanning bounded prefixes.
    seen_ids: set[str] | None = (
        set() if (max_records is not None and max_records <= 250_000) else None
    )
    prev_index: int | None = None
    checked = 0

    try:
        r1_iter = _iter_fastq_records(r1)
        r2_iter = _iter_fastq_records(r2) if r2 is not None else None

        for rec_idx, (h1, s1, p1, q1) in enumerate(r1_iter):
            if max_records is not None and checked >= max_records:
                break
            checked += 1

            hdr_errs = check_header_line(h1, forbidden_tokens=forbidden)
            if hdr_errs:
                errors.extend(f"R1 record {rec_idx}: {e}" for e in hdr_errs)

            if p1 != "+":
                errors.append(f"R1 record {rec_idx}: '+' line is not bare ({p1!r})")
            if len(s1) != len(q1):
                errors.append(f"R1 record {rec_idx}: seq/qual length mismatch ({len(s1)} != {len(q1)})")
            if expected_read_length is not None and len(s1) != expected_read_length:
                errors.append(
                    f"R1 record {rec_idx}: read length {len(s1)} != {expected_read_length}"
                )

            base_id_1 = h1[:-2] if h1.endswith(("/1", "/2")) else h1
            if seen_ids is not None:
                if base_id_1 in seen_ids:
                    errors.append(f"R1 record {rec_idx}: duplicate read id {base_id_1!r}")
                else:
                    seen_ids.add(base_id_1)

            last_field = base_id_1.rsplit(":", 1)[-1]
            if last_field.isdigit():
                idx_val = int(last_field)
                if prev_index is not None and idx_val <= prev_index:
                    errors.append(
                        f"R1 record {rec_idx}: non-increasing read index ({idx_val} after {prev_index})"
                    )
                prev_index = idx_val

            if r2_iter is not None:
                try:
                    h2, s2, p2, q2 = next(r2_iter)
                except StopIteration:
                    errors.append(f"R2 ended early at record {rec_idx}")
                    break

                hdr2_errs = check_header_line(h2, forbidden_tokens=forbidden)
                if hdr2_errs:
                    errors.extend(f"R2 record {rec_idx}: {e}" for e in hdr2_errs)
                if p2 != "+":
                    errors.append(f"R2 record {rec_idx}: '+' line is not bare ({p2!r})")
                if len(s2) != len(q2):
                    errors.append(
                        f"R2 record {rec_idx}: seq/qual length mismatch ({len(s2)} != {len(q2)})"
                    )
                if expected_read_length is not None and len(s2) != expected_read_length:
                    errors.append(
                        f"R2 record {rec_idx}: read length {len(s2)} != {expected_read_length}"
                    )

                base_id_2 = h2[:-2] if h2.endswith(("/1", "/2")) else h2
                if base_id_1 != base_id_2:
                    errors.append(
                        f"record {rec_idx}: R1/R2 header mismatch ({h1!r} vs {h2!r})"
                    )

            if len(errors) >= max_errors:
                break

        if r2_iter is not None and max_records is None and len(errors) < max_errors:
            try:
                next(r2_iter)
                errors.append("R2 has extra records beyond R1")
            except StopIteration:
                pass
    except Exception as exc:
        errors.append(f"FASTQ parse error: {exc}")

    if checked == 0:
        errors.append("FASTQ contains 0 records")

    return LeakCheckResult(
        sample_id=sample_id,
        passed=len(errors) == 0,
        n_records_checked=checked,
        errors=errors[:max_errors],
    )


def check_blinded_directory_no_leaks(
    blinded_dir: str | Path,
    *,
    expected_sample_ids: Sequence[str] | None = None,
    extra_forbidden_tokens: Iterable[str] = (),
) -> LeakCheckResult:
    """Verify a blinded caller directory contains ONLY opaque FASTQ pairs and zero truth/metadata files."""
    root = Path(blinded_dir)
    errors: list[str] = []
    if not root.is_dir():
        return LeakCheckResult(
            sample_id="__blinded_dir__",
            passed=False,
            n_records_checked=0,
            errors=[f"blinded directory does not exist: {root}"],
        )

    forbidden = tuple(
        dict.fromkeys([*GENERIC_LABEL_TOKENS, *(t.lower() for t in extra_forbidden_tokens if t)])
    )

    files = sorted(p for p in root.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(root).as_posix()
        low = rel.lower()
        for bad_suffix in FORBIDDEN_BLINDED_SUFFIXES:
            if low.endswith(bad_suffix):
                errors.append(f"forbidden ground-truth/metadata file in blinded dir: {rel}")
                break
        if not (
            low.endswith(".fastq.gz")
            or low.endswith(".fastq")
            or low.endswith(".fq.gz")
            or low.endswith(".fq")
        ):
            errors.append(f"unexpected non-FASTQ file in blinded dir: {rel}")
        segments = [seg for seg in re.split(r"[^a-z0-9]+", low) if seg]
        for tok in forbidden:
            if tok in segments:
                errors.append(f"forbidden label token {tok!r} in blinded path {rel!r}")
                break

    if expected_sample_ids is not None:
        present_dirs = {p.name for p in root.iterdir() if p.is_dir()}
        missing = sorted(set(expected_sample_ids) - present_dirs)
        if missing:
            errors.append(f"missing expected sample directories in blinded dir: {missing[:5]}")

    return LeakCheckResult(
        sample_id="__blinded_dir__",
        passed=len(errors) == 0,
        n_records_checked=len(files),
        errors=errors,
    )

"""Vertical-agnostic Markdown formatting and report-writing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def fmt_pct(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def fmt_ci(ci: Sequence[float] | None, decimals: int = 1) -> str:
    if not ci or len(ci) != 2:
        return "N/A"
    return f"[{ci[0] * 100:.{decimals}f}%, {ci[1] * 100:.{decimals}f}%]"


def fmt_rate_ci(
    rate: float | None,
    ci: Sequence[float] | None,
    decimals: int = 1,
) -> str:
    if rate is None:
        return "N/A"
    if ci and len(ci) == 2:
        return f"{fmt_pct(rate, decimals)} {fmt_ci(ci, decimals)}"
    return fmt_pct(rate, decimals)


def fmt_num(value: float | int | None, decimals: int = 2, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int) and decimals == 0:
        return f"{value}{suffix}"
    return f"{float(value):.{decimals}f}{suffix}"


def fmt_mean_sd(mean: float | None, sd: float | None, decimals: int = 2) -> str:
    if mean is None:
        return "N/A"
    if sd is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def fmt_range(vmin: float | None, vmax: float | None, decimals: int = 2) -> str:
    if vmin is None or vmax is None:
        return "N/A"
    return f"[{vmin:.{decimals}f}, {vmax:.{decimals}f}]"


def _normalize_alignment(align: str) -> str:
    a = str(align).strip().lower()
    if a in {"r", "right", "---:"}:
        return "---:"
    if a in {"c", "center", ":---:"}:
        return ":---:"
    return "---"


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    alignments: Sequence[str] | None = None,
) -> list[str]:
    """Render a GFM Markdown table from headers, rows, and optional column alignments."""
    if not headers:
        raise ValueError("headers cannot be empty")
    n_cols = len(headers)
    if alignments is None:
        sep_cells = ["---"] * n_cols
    else:
        if len(alignments) != n_cols:
            raise ValueError(
                f"alignments length ({len(alignments)}) must match headers ({n_cols})"
            )
        sep_cells = [_normalize_alignment(a) for a in alignments]

    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join(sep_cells) + "|",
    ]
    for row in rows:
        if len(row) != n_cols:
            raise ValueError(f"row length ({len(row)}) must match headers ({n_cols})")
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def render_ruo_banner(
    title: str,
    benchmark_version: str,
    schema_version: str,
    run_mode: str,
    evaluated_at_utc: str,
    engine_desc: str,
) -> list[str]:
    """Render the standard Research-Use-Only synthetic benchmark title and banner."""
    return [
        f"# {title}",
        "",
        (
            f"**Benchmark Version:** `{benchmark_version}` | "
            f"**Schema:** `{schema_version}` | "
            f"**Run Mode:** `{run_mode}` | "
            f"**Evaluated (UTC):** `{evaluated_at_utc}`"
        ),
        "",
        (
            "> **Research Use Only — In-Silico Synthetic Benchmark:** "
            f"{engine_desc}"
        ),
        "",
    ]


def write_markdown_report(content: str, output_path: str | Path) -> Path:
    """Write a rendered Markdown report string to ``output_path`` with UTF-8 encoding."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = content if content.endswith("\n") else (content + "\n")
    dest.write_text(text, encoding="utf-8")
    return dest

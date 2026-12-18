"""Vertical-agnostic statistical helpers for benchmark evaluation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval.

    Handles edge cases cleanly: ``successes == 0`` returns lower bound ``0.0``,
    ``successes == trials`` returns upper bound ``1.0``, and ``trials == 0``
    returns ``(0.0, 1.0)``.
    """
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(
            f"Invalid binomial counts: successes={successes}, trials={trials}"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    if trials == 0:
        return (0.0, 1.0)

    lower = (
        0.0
        if successes == 0
        else float(beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    )
    upper = (
        1.0
        if successes == trials
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    )
    return (lower, upper)


def finite_float(value: Any) -> float | None:
    """Coerce ``value`` to a finite Python float, or return ``None``."""
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def summarize_floats(values: Sequence[float | None]) -> dict[str, float | None]:
    """Compute mean, sample SD (ddof=1), median, min, and max over finite values."""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {
            "mean": None,
            "sd": None,
            "median": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else 0.0,
        "median": round(float(np.median(arr)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def build_confusion_matrix(
    rows: Sequence[Mapping[str, Any]],
    conditions: Sequence[str],
    calls: Sequence[str],
    *,
    expected_key: str = "expected",
    called_key: str = "called",
) -> dict[str, dict[str, int]]:
    """Aggregate an ``expected -> called`` count matrix over evaluated sample rows."""
    matrix: dict[str, dict[str, int]] = {
        str(cond): {str(call): 0 for call in calls} for cond in conditions
    }
    for row in rows:
        exp = str(row[expected_key])
        called = str(row[called_key])
        if exp not in matrix:
            matrix[exp] = {str(call): 0 for call in calls}
        matrix[exp][called] = matrix[exp].get(called, 0) + 1
    return matrix


def compute_calibration_dispersion(
    z_values: Sequence[float | None],
) -> dict[str, float | int | None]:
    """Compute calibration dispersion (mean, sd, min, max) across euploid/null Z-scores."""
    vals = [float(v) for v in z_values if v is not None and math.isfinite(float(v))]
    summary = summarize_floats(vals)
    return {
        "n": len(vals),
        "mean": summary["mean"],
        "sd": summary["sd"],
        "median": summary["median"],
        "min": summary["min"],
        "max": summary["max"],
    }

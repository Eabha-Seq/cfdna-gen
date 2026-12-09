"""Patient-level caller metrics.

Call-level rates are labelled non-independent: chromosomes from one pregnancy
share a patient. T21 sensitivity at FF >= 4% and at FF about 2% are separate
bars and cannot be pooled.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

# Two-sided 95% normal quantile.
WILSON_Z = 1.959963984540054

# FF about 2% is a closed window that does not include 4%.
FF_ABOUT_2 = (0.015, 0.025)
FF_AT_LEAST_4 = 0.04


class MetricError(ValueError):
    """A caller metric was asked to mix bars or to divide by zero."""


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval for ``k`` events in ``n`` trials.

    ``n`` is the number of patients or the number of calls, whichever the
    caller passes. The interval is not a clinical claim by itself.
    """
    if n <= 0:
        raise MetricError(f"Wilson interval needs n > 0, got {n}")
    if k < 0 or k > n:
        raise MetricError(f"k must lie in 0..n, got k={k} n={n}")
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return low, high


def _false_calls(z_values: Sequence[float], threshold: float) -> list[bool]:
    return [abs(float(z)) >= threshold for z in z_values]


def cluster_bootstrap_fpr(
    calls_by_patient: Mapping[str, Sequence[float]],
    *,
    threshold: float = 5.0,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[float, float]:
    """Patient-cluster bootstrap of the call-level false positive rate.

    Patients are resampled with replacement. Their calls stay together.
    When every call is a true negative the interval is (0, 0).
    """
    if n_boot < 1:
        raise MetricError("n_boot must be >= 1")
    patients = list(calls_by_patient)
    if not patients:
        raise MetricError("cluster bootstrap needs at least one patient")
    flags = {pid: _false_calls(calls_by_patient[pid], threshold) for pid in patients}
    if any(len(flags[pid]) == 0 for pid in patients):
        raise MetricError("every patient needs at least one call")
    rng = np.random.default_rng(seed)
    rates = np.empty(n_boot, dtype=np.float64)
    index = np.arange(len(patients))
    for b in range(n_boot):
        draw = rng.choice(index, size=len(patients), replace=True)
        hits = 0
        total = 0
        for i in draw:
            row = flags[patients[int(i)]]
            hits += sum(row)
            total += len(row)
        rates[b] = hits / total
    low, high = np.quantile(rates, [0.025, 0.975])
    return float(low), float(high)


def euploid_fpr(
    calls_by_patient: Mapping[str, Sequence[float]],
    *,
    threshold: float = 5.0,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, object]:
    """Whole-genome euploid false positive rate at ``|Z| >= threshold``.

    Returns a patient rate (any false call) and a call rate. The call rate is
    labelled non-independent. Both carry a Wilson interval. The call rate also
    carries a patient-cluster bootstrap.
    """
    if not calls_by_patient:
        raise MetricError("euploid FPR needs at least one patient")
    patient_hit: list[bool] = []
    call_hit: list[bool] = []
    for pid in calls_by_patient:
        flags = _false_calls(calls_by_patient[pid], threshold)
        if not flags:
            raise MetricError(f"patient {pid} has no calls")
        patient_hit.append(any(flags))
        call_hit.extend(flags)
    k_pat = int(sum(patient_hit))
    n_pat = len(patient_hit)
    k_call = int(sum(call_hit))
    n_call = len(call_hit)
    return {
        "threshold_abs_z": threshold,
        "patients_with_any_false_call": {
            "k": k_pat,
            "n": n_pat,
            "rate": k_pat / n_pat,
            "wilson95": wilson_interval(k_pat, n_pat),
        },
        "calls": {
            "k": k_call,
            "n": n_call,
            "rate": k_call / n_call,
            "wilson95": wilson_interval(k_call, n_call),
            "independent": False,
            "label": "non-independent",
            "cluster_bootstrap95": cluster_bootstrap_fpr(
                calls_by_patient, threshold=threshold, n_boot=n_boot, seed=seed
            ),
        },
    }


def _in_band(ff: float, band: str) -> bool:
    if band == "ff_ge_4":
        return ff >= FF_AT_LEAST_4
    if band == "ff_about_2":
        low, high = FF_ABOUT_2
        return low <= ff <= high
    raise MetricError("band must be 'ff_ge_4' or 'ff_about_2'")


def t21_sensitivity(
    rows: Sequence[Mapping[str, float]],
    band: str,
    *,
    threshold: float = 3.0,
) -> dict[str, object]:
    """Sensitivity inside one fetal-fraction band.

    ``band`` is ``ff_ge_4`` or ``ff_about_2``. Rows outside the band are ignored.
    There is no combined bar.
    """
    chosen = [row for row in rows if _in_band(float(row["ff"]), band)]
    if not chosen:
        raise MetricError(f"no T21 rows in band {band}")
    detected = [float(row["z"]) >= threshold for row in chosen]
    k = int(sum(detected))
    n = len(detected)
    return {
        "band": band,
        "k": k,
        "n": n,
        "rate": k / n,
        "wilson95": wilson_interval(k, n),
        "threshold_z": threshold,
    }

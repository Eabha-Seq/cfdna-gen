"""Frozen 500-split real-versus-real null.

The bands are copied from the committed v2.4 report. They are not recomputed
for a candidate, and they are not a selection score.
"""

from __future__ import annotations

import json
from pathlib import Path

_FIXTURE = Path(__file__).resolve().parent / "data" / "real_vs_real_null_v24.json"


class NullFixtureError(RuntimeError):
    """The null fixture was asked to choose a winner."""


def load_null_bands() -> dict[str, tuple[float, float]]:
    """Return the frozen 95% bands keyed by feature block."""
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    if payload.get("selection_score") is not False:
        raise NullFixtureError("fixture must declare selection_score false")
    bands = {}
    for name, pair in payload["bands"].items():
        low, high = float(pair[0]), float(pair[1])
        if not low <= high:
            raise NullFixtureError(f"band {name} is not ordered")
        bands[name] = (low, high)
    return bands


def null_label(block: str, auc: float) -> str:
    """Diagnostic label only. Do not sort candidates by this label."""
    bands = load_null_bands()
    if block not in bands:
        raise KeyError(f"no frozen null for block {block!r}")
    low, high = bands[block]
    if low <= float(auc) <= high:
        return "inside_null"
    return "outside_null"


def select_candidate(*_args: object, **_kwargs: object) -> None:
    """The null is not a selection score. This always refuses."""
    raise NullFixtureError(
        "the 500-split null is a frozen diagnostic fixture and is not a selection score"
    )

"""Pre-registered, label-blind autosomal aneuploidy call rule for NIPT Bench v1.

Matches the fixed thresholds and rank ordering in
``cfdna_gen.domains.nipt.wisecondorx``, applied blindly without reading sample
labels:

1. Require all 22 autosomal Z-scores (chromosomes 1..22); if any autosome is
   missing or NaN, emit ``no_call``.
2. Rank autosomes 1..22 by descending Z-score, breaking exact ties in favor of
   the lower chromosome number.
3. ``EUPLOID_Z_MAX = 3.0``. If every autosome has ``Z < 3.0``, emit ``euploid``.
4. If any autosome has ``Z >= 3.0`` and the rank-1 autosome is 13, 18, or 21,
   emit ``T13``, ``T18``, or ``T21`` respectively.
5. Otherwise (a non-target autosome is rank 1 with ``Z >= 3.0``), emit ``no_call``.
"""

from __future__ import annotations

import math
from typing import Mapping

EUPLOID_Z_MAX = 3.0
AUTOSOMES = tuple(str(index) for index in range(1, 23))
TRISOMY_CALL = {"13": "T13", "18": "T18", "21": "T21"}
CALLS = ("euploid", "T21", "T18", "T13", "no_call")

CALL_RULE_ID = "nipt_bench_v1_z3_rank1"
PLAIN_WORDS = (
    "Require finite Z-scores for all 22 autosomes (1..22); otherwise emit no_call. "
    "Rank autosomes 1..22 by descending Z-score with ties broken by lower chromosome "
    "number. Using EUPLOID_Z_MAX = 3.0: if every autosome Z < 3.0, call euploid; "
    "if any autosome Z >= 3.0 and rank-1 is chr13, chr18, or chr21, call T13, T18, "
    "or T21 respectively; otherwise call no_call. The caller never inspects labels."
)


def normalize_autosome_z(zscores: Mapping[str, float]) -> dict[str, float]:
    """Normalize chromosome keys to '1'..'22' and drop non-finite values."""
    found: dict[str, float] = {}
    for raw_key, raw_value in zscores.items():
        key = str(raw_key).strip()
        if key.lower().startswith("chr"):
            key = key[3:]
        if key not in AUTOSOMES:
            continue
        value = float(raw_value)
        if not math.isfinite(value):
            continue
        found[key] = value
    return found


def autosome_rank_order(zscores: Mapping[str, float]) -> list[str]:
    """Return autosomes sorted by highest Z first; ties keep the lower chrom number."""
    norm = normalize_autosome_z(zscores)
    return sorted(norm, key=lambda chrom: (-norm[chrom], int(chrom)))


def decide_call(
    zscores: Mapping[str, float],
    *,
    euploid_z_max: float = EUPLOID_Z_MAX,
) -> tuple[str, str | None, float | None]:
    """Apply the pre-registered call rule.

    Returns:
        ``(call, top_chrom, top_z)`` where ``call`` is in ``CALLS``.
    """
    norm = normalize_autosome_z(zscores)
    if any(chrom not in norm for chrom in AUTOSOMES):
        ranked = autosome_rank_order(norm)
        top = ranked[0] if ranked else None
        return "no_call", top, (norm[top] if top is not None else None)
    ranked = autosome_rank_order(norm)
    top = ranked[0]
    top_z = norm[top]
    if any(norm[chrom] >= euploid_z_max for chrom in AUTOSOMES):
        return TRISOMY_CALL.get(top, "no_call"), top, top_z
    return "euploid", top, top_z


def reported_target_z(zscores: Mapping[str, float]) -> dict[str, float | None]:
    """Return target trisomy chromosome Z-scores (chr13, chr18, chr21)."""
    norm = normalize_autosome_z(zscores)
    return {
        "chr13": norm.get("13"),
        "chr18": norm.get("18"),
        "chr21": norm.get("21"),
    }

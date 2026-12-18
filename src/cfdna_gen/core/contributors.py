"""
Contributor specification helpers, validation, and NIPT factory for cfdna-gen v2.7.0+.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .hooks import (
    ContributorSpec,
    EpigeneticShift,
    InversionSpec,
    PointMutation,
    RegionalDosage,
    RepeatExpansionSpec,
    UPDInterval,
)


@runtime_checkable
class ContributorOverlayHook(Protocol):
    """Protocol for optional per-contributor fragment sequence overlay hooks."""

    def __call__(self, codes: np.ndarray, context: Dict[str, Any]) -> np.ndarray:
        """Transform or overlay 2D uint8 base codes `(N, read_length)` using `context`."""
        ...


def validate_contributors(contributors: Sequence[ContributorSpec]) -> None:
    """Validate non-empty contributors with unique names and non-negative fractions summing to 1.0."""
    if not contributors:
        raise ValueError("contributors must be non-empty")
    seen_names: set[str] = set()
    total_fraction = 0.0
    for c in contributors:
        if c.name in seen_names:
            raise ValueError(f"Duplicate contributor name: {c.name!r}")
        seen_names.add(c.name)
        frac = float(c.fraction)
        if not math.isfinite(frac) or frac < 0.0:
            raise ValueError(f"Contributor {c.name!r} has invalid negative/non-finite fraction: {c.fraction}")
        total_fraction += frac
    if abs(total_fraction - 1.0) > 1e-4:
        raise ValueError(f"Contributor fractions must sum to 1.0 within 1e-4 (got {total_fraction:.6f})")


def make_nipt_contributors(
    fetal_fraction: float,
    *,
    fetal_sex: str = "female",
    maternal_chrom_factors: Optional[Dict[str, float]] = None,
    fetal_chrom_factors: Optional[Dict[str, float]] = None,
    fetal_regional_dosage: Optional[Sequence[RegionalDosage]] = None,
    fetal_mutations: Optional[Sequence[PointMutation]] = None,
    fetal_repeats: Optional[Sequence[RepeatExpansionSpec]] = None,
    fetal_inversions: Optional[Sequence[InversionSpec]] = None,
    fetal_upd_intervals: Optional[Sequence[UPDInterval]] = None,
    fetal_epigenetic_shifts: Optional[Sequence[EpigeneticShift]] = None,
    fetal_ploidy: int = 2,
) -> List[ContributorSpec]:
    """Construct a standard 2-contributor (maternal + fetal) NIPT plasma mixture."""
    ff = float(fetal_fraction)
    if not math.isfinite(ff) or ff < 0.0 or ff > 1.0:
        raise ValueError(f"fetal_fraction must be in [0.0, 1.0], got {fetal_fraction!r}")
    if fetal_chrom_factors is None:
        if fetal_sex == "female":
            fet_cf: Dict[str, float] = {"X": 1.0, "Y": 0.0}
        elif fetal_sex == "male":
            fet_cf = {"X": 0.5, "Y": 0.5}
        else:
            raise ValueError(f"fetal_sex must be 'female' or 'male', got {fetal_sex!r}")
    else:
        fet_cf = dict(fetal_chrom_factors)
    mat_cf = dict(maternal_chrom_factors) if maternal_chrom_factors is not None else {"X": 1.0, "Y": 0.0}
    ploidy = int(fetal_ploidy)
    hap_slot = 2 if ploidy >= 3 else 1

    contribs = [
        ContributorSpec(
            name="maternal",
            fraction=1.0 - ff,
            role="maternal",
            length_profile="maternal",
            ploidy=2,
            chrom_factors=mat_cf,
            haplotype_slot=0,
        ),
        ContributorSpec(
            name="fetal",
            fraction=ff,
            role="fetal",
            length_profile="fetal",
            ploidy=ploidy,
            chrom_factors=fet_cf,
            regional_dosage=list(fetal_regional_dosage) if fetal_regional_dosage is not None else [],
            mutations=list(fetal_mutations) if fetal_mutations is not None else [],
            repeats=list(fetal_repeats) if fetal_repeats is not None else [],
            inversions=list(fetal_inversions) if fetal_inversions is not None else [],
            upd_intervals=list(fetal_upd_intervals) if fetal_upd_intervals is not None else [],
            epigenetic_shifts=list(fetal_epigenetic_shifts) if fetal_epigenetic_shifts is not None else [],
            haplotype_slot=hap_slot,
        ),
    ]
    validate_contributors(contribs)
    return contribs


__all__ = [
    "ContributorSpec",
    "ContributorOverlayHook",
    "validate_contributors",
    "make_nipt_contributors",
]

"""
Coverage modifier generation for clinical cfDNA samples.

Fetal and maternal modifiers come from ``cfdna_gen.domains.nipt.conditions.karyotype``.
A modifier of 1.0 is diploid per-base depth (two copies). One copy is 0.5.
The mother is 46,XX. See ``docs/fetal-signal-baseline.md``.

Name-based special cases (XXY = 1.25, XXYY by substring) are not used.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from cfdna_gen.domains.nipt.conditions.karyotype import (
    FEMALE,
    copy_factor,
    fetal_copy_numbers,
    maternal_copies,
    region_overlays,
    require_fetal_sex,
    resolve_fetal_sex,
)
from cfdna_gen.domains.nipt.position_sampler import PositionSampler, apply_region_copy_factor


def _modifier_from_copies(sampler: PositionSampler, copies: dict[str, int]) -> np.ndarray:
    modifier = np.ones(sampler.n_bins, dtype=np.float64)
    for chrom, n_copies in copies.items():
        start, end = sampler.get_chromosome_bins(chrom)
        modifier[start:end] = copy_factor(int(n_copies))
    return modifier


def euploid_coverage_modifier(
    sampler: PositionSampler, fetal_sex: str = FEMALE
) -> np.ndarray:
    """Euploid fetal modifier for ``female`` (46,XX) or ``male`` (46,XY)."""
    sex = require_fetal_sex(fetal_sex)
    from cfdna_gen.domains.nipt.conditions.karyotype import baseline_copies

    return _modifier_from_copies(sampler, baseline_copies(sex, 2))


def maternal_coverage_modifier(sampler: PositionSampler) -> np.ndarray:
    """Maternal modifier. The mother is 46,XX, so chromosome Y is 0."""
    return _modifier_from_copies(sampler, maternal_copies())


def create_condition_modifier(
    sampler: PositionSampler,
    condition: Any,
    fetal_sex: Optional[str] = None,
) -> np.ndarray:
    """Per-bin fetal coverage multiplier for one catalogue condition.

    Whole-chromosome factors come from the karyotype (or from chromosome
    copy alterations plus the sex baseline). Deletions and duplications
    then replace the factor inside their interval, including a partial-bin
    scale. Imprinting without a copy-number change, point variants, and
    repeat expansions leave depth at the sex baseline. Methylation is not
    applied.
    """
    sex = resolve_fetal_sex(condition, fetal_sex)
    modifier = _modifier_from_copies(sampler, fetal_copy_numbers(condition, sex))
    for chrom, start, end, factor in region_overlays(condition, sex):
        apply_region_copy_factor(sampler, chrom, start, end, factor, modifier)
    return modifier


def fetal_and_maternal_modifiers(
    sampler: PositionSampler,
    condition: Any,
    fetal_sex: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetal modifier and the 46,XX maternal modifier."""
    return (
        create_condition_modifier(sampler, condition, fetal_sex),
        maternal_coverage_modifier(sampler),
    )

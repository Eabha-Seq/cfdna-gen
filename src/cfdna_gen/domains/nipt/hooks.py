"""Map the condition catalogue onto cfdna-gen ``ConditionHooks``.

Sampling weights stay on the 1 Mb bins used by ``PositionSampler``.

Un-normalised per-bin multiplier, fetal modifier only:

    mixed_coverage = (1 - FF) * 1.0 + FF * modifier

Each contributor is then normalised on its own, after assembly-gap bins are
dropped. Aneuploidy and CNV change only the fetal modifier. Monogenic point
variants are fetal-only, heterozygous by default, so VAF = FF * 0.5.
Signals are in which fragments are sampled, not in a rewritten reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from cfdna_gen.core.hooks import (
    ConditionHooks,
    ContributorSpec,
    EpigeneticShift,
    PointMutation,
    RegionalDosage,
    RepeatExpansionSpec,
)
from cfdna_gen.domains.nipt.conditions.coords import catalog_pos0
from cfdna_gen.domains.nipt.conditions.models import (
    ConditionCategory,
    GeneticCondition,
    ImprintingCondition,
    MonogenicCondition,
    RepeatExpansionCondition,
)
from cfdna_gen.domains.nipt.conditions.registry import (
    ConditionRegistry,
    load_condition_registry,
)
from cfdna_gen.domains.nipt.conditions.resolve import EUPLOID_ALIASES
from cfdna_gen.domains.nipt.coverage_modifiers import create_condition_modifier
from cfdna_gen.domains.nipt.position_sampler import (
    CHROM_ORDER,
    CHROM_SIZES,
    PositionSampler,
)
from cfdna_gen.domains.nipt.variant_injector import (
    MonogenicVariantInjector,
    VariantDefinition,
    get_gene_region,
)

BIN_SIZE_DEFAULT = 1_000_000

# Paired-end engine keeps a 550 bp margin at the contig end. See FastCfDNAEngine.
_PAIRED_END_MARGIN = 550


def _has_structural_cnv(condition: GeneticCondition) -> bool:
    """True when a catalogue condition carries a deletion/duplication interval."""
    if not hasattr(condition, "alterations"):
        return False
    return any(
        alt.region and alt.type.value in ("deletion", "duplication")
        for alt in condition.alterations
    )


def unsupported_imprinting_message(condition_name: str) -> str:
    """Dashboard-safe copy: this printer cannot emit methylation or UPD."""
    return (
        f"{condition_name} is methylation/UPD imprinting. "
        "This printer cannot emit methylation or uniparental disomy, "
        "so the sample was not generated."
    )


def mixed_coverage(fetal_fraction: float, modifier: np.ndarray) -> np.ndarray:
    """Un-normalised mixture ``(1-FF)*1 + FF*modifier`` on a modifier array."""
    ff = float(fetal_fraction)
    mod = np.asarray(modifier, dtype=np.float64)
    return (1.0 - ff) * np.ones_like(mod) + ff * mod


def engine_bin_count(chrom_length: int, bin_size: int = BIN_SIZE_DEFAULT) -> int:
    """Bin count ``_ExactDosageSampler`` uses for a paired-end contig."""
    if chrom_length < 600:
        return 0
    max_pos = int(chrom_length) - _PAIRED_END_MARGIN
    if max_pos <= 0:
        return 0
    return (max_pos + bin_size - 1) // bin_size


@dataclass
class CataloguePlan:
    """Fetal-only hooks plus the 1 Mb weights those hooks are built from."""

    condition_name: str
    fetal_fraction: float
    hooks: ConditionHooks
    modifier: np.ndarray
    maternal_unnormalized: np.ndarray
    fetal_unnormalized: np.ndarray
    bin_densities: dict[str, np.ndarray]
    expected_vaf: Optional[float] = None
    notes: list[str] = field(default_factory=list)


def _gap_zero(sampler: PositionSampler, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64).copy()
    w[sampler._bin_is_gap] = 0.0
    return w


def _densities_for_sampler(
    sampler: PositionSampler, baseline: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-contig per-bp densities. Engine weight is ``length * density * factor``."""
    out: dict[str, np.ndarray] = {}
    for chrom in CHROM_ORDER:
        start, end = sampler.get_chromosome_bins(chrom)
        sizes = sampler._bin_sizes[start:end].astype(np.float64)
        dens = np.zeros(end - start, dtype=np.float64)
        ok = sizes > 0
        dens[ok] = baseline[start:end][ok] / sizes[ok]
        n_engine = engine_bin_count(CHROM_SIZES[chrom], sampler.bin_size)
        if dens.size < n_engine:
            padded = np.zeros(n_engine, dtype=np.float64)
            padded[: dens.size] = dens
            dens = padded
        elif dens.size > n_engine:
            dens = dens[:n_engine].copy()
        out[chrom] = dens
    return out


def _regions_for_factor(
    sampler: PositionSampler,
    factors: np.ndarray,
) -> list[RegionalDosage]:
    regions: list[RegionalDosage] = []
    for chrom in CHROM_ORDER:
        start, end = sampler.get_chromosome_bins(chrom)
        for bin_info, factor in zip(sampler.bins[start:end], factors[start:end]):
            regions.append(
                RegionalDosage(
                    chrom=chrom,
                    start=int(bin_info.start),
                    end=int(bin_info.end),
                    copy_factor=float(factor),
                )
            )
    return regions


def _resolve_point_variant(
    condition: MonogenicCondition,
    injector: MonogenicVariantInjector,
) -> Optional[VariantDefinition]:
    """First catalog SNV or indel. Same order as ``ClinicalSampleGenerator``."""
    for alt in condition.alterations:
        variant = alt.variant
        if variant is None or not (variant.ref or variant.alt):
            continue
        chrom = alt.chromosome.replace("chr", "") if alt.chromosome else None
        if chrom is None:
            try:
                chrom, _, _ = get_gene_region(variant.gene)
            except ValueError:
                chrom = None
        if chrom is None:
            continue
        name = variant.hgvs_p or variant.hgvs_c or variant.gene
        return VariantDefinition(
            gene=variant.gene,
            chromosome=chrom,
            position=int(variant.position),
            ref=variant.ref or "",
            alt=variant.alt or "",
            name=name,
            consequence=variant.consequence or "",
        )
    for variant in condition.common_variants:
        if not (variant.ref or variant.alt):
            continue
        try:
            chrom, _, _ = get_gene_region(variant.gene)
        except ValueError:
            continue
        name = variant.hgvs_p or variant.hgvs_c or variant.gene
        return VariantDefinition(
            gene=variant.gene,
            chromosome=chrom,
            position=int(variant.position),
            ref=variant.ref or "",
            alt=variant.alt or "",
            name=name,
            consequence=variant.consequence or "",
        )
    variants = injector.get_variants_for_condition(condition.name)
    return variants[0] if variants else None


def _fetal_mutations(
    condition: GeneticCondition,
    injector: MonogenicVariantInjector,
    notes: list[str],
) -> tuple[list[PointMutation], Optional[float]]:
    if not isinstance(condition, MonogenicCondition):
        return [], None
    if _has_structural_cnv(condition):
        notes.append(
            "Structural monogenic CNV uses the fetal coverage modifier only. "
            "No extra targeted fragments are appended."
        )
        return [], None
    variant = _resolve_point_variant(condition, injector)
    if variant is None or not variant.ref or not variant.alt:
        return [], None
    mutation = PointMutation(
        chrom=variant.chromosome.replace("chr", ""),
        pos0=catalog_pos0(variant.position),
        ref=variant.ref,
        alt=variant.alt,
        alt_fraction=0.5,
        maternal_carrier=False,
        gene=variant.gene or "",
    )
    notes.append(
        "Point variant is fetal-only and heterozygous (alt_fraction 0.5). "
        "VAF among fragments that cover the site is FF * 0.5."
    )
    return [mutation], 0.5


def _fetal_repeats(condition: GeneticCondition) -> list[RepeatExpansionSpec]:
    if not isinstance(condition, RepeatExpansionCondition):
        return []
    spec = condition.repeat_specification
    chrom = None
    for alt in condition.alterations:
        if alt.chromosome:
            chrom = alt.chromosome.replace("chr", "")
            break
        if alt.region is not None and alt.region.chromosome:
            chrom = alt.region.chromosome.replace("chr", "")
            break
    if chrom is None:
        try:
            chrom, _, _ = get_gene_region(spec.gene)
        except ValueError:
            return []
    normal_hi = int(spec.normal_range[1]) if spec.normal_range else 20
    return [
        RepeatExpansionSpec(
            chrom=chrom,
            pos0=catalog_pos0(int(spec.position)),
            repeat_unit=spec.repeat_unit,
            normal_copies=normal_hi,
            pathogenic_copies=int(spec.pathogenic_threshold),
            alt_fraction=0.5,
            gene=spec.gene,
        )
    ]


def _imprinting_shifts(condition: GeneticCondition, notes: list[str]) -> list[EpigeneticShift]:
    if not isinstance(condition, ImprintingCondition):
        return []
    if not _has_structural_cnv(condition):
        raise ValueError(unsupported_imprinting_message(condition.name))
    region = condition.imprinted_region
    notes.append(
        "Imprinting CNV keeps the fetal coverage modifier and a -10 bp fetal "
        "length shift in the imprinted interval. Methylation is not modelled."
    )
    return [
        EpigeneticShift(
            chrom=region.chromosome.replace("chr", ""),
            start=int(region.start),
            end=int(region.end),
            methylation_delta=0.0,
            length_shift_bp=-10.0,
        )
    ]


def build_catalogue_plan(
    condition_name: str,
    fetal_fraction: float,
    registry: Optional[ConditionRegistry] = None,
    sampler: Optional[PositionSampler] = None,
    *,
    fetal_sex: str = "unspecified",
) -> CataloguePlan:
    """Build hooks whose fetal copy factors are the catalogue 1 Mb modifier.

    ``fetal_sex`` is recorded only. Sex-chromosome dosage comes from the
    modifier, the same way ``PositionSampler`` treats X and Y. There is no
    extra maternal chrY floor and no implicit 46,XY fetal model.
    """
    ff = float(fetal_fraction)
    if not 0.0 < ff < 1.0:
        raise ValueError(f"fetal_fraction must be between 0 and 1 (got {ff})")

    registry = registry or load_condition_registry()
    sampler = sampler or PositionSampler(seed=0)
    notes: list[str] = []

    if condition_name in EUPLOID_ALIASES or condition_name in {
        "Normal",
        "Euploid",
        "euploid",
        "Euploid control",
    }:
        name = "euploid"
        condition: Optional[GeneticCondition] = None
        modifier = np.ones(sampler.n_bins, dtype=np.float64)
    else:
        condition = registry.get(condition_name)
        if condition is None:
            raise ValueError(f"Unknown condition: {condition_name}")
        name = condition.name
        if condition.category == ConditionCategory.IMPRINTING and not _has_structural_cnv(condition):
            raise ValueError(unsupported_imprinting_message(condition.name))
        modifier = np.asarray(create_condition_modifier(sampler, condition), dtype=np.float64)

    baseline = _gap_zero(sampler, sampler.get_baseline_weights())
    maternal_w = baseline
    fetal_w = baseline * modifier
    densities = _densities_for_sampler(sampler, baseline)

    injector = MonogenicVariantInjector(seed=0)
    mutations: list[PointMutation] = []
    expected_vaf: Optional[float] = None
    repeats: list[RepeatExpansionSpec] = []
    shifts: list[EpigeneticShift] = []
    if condition is not None:
        mutations, carrier = _fetal_mutations(condition, injector, notes)
        if carrier is not None:
            expected_vaf = carrier * ff
        repeats = _fetal_repeats(condition)
        if repeats:
            notes.append(
                "Repeat expansion is fetal-only (alt_fraction 0.5). "
                "No extra targeted fragments are appended."
            )
        shifts = _imprinting_shifts(condition, notes)
        if condition.category == ConditionCategory.ANEUPLOIDY and "triploid" in condition.name.lower():
            notes.append(
                "Triploidy is a 1.5x fetal autosome coverage modifier. "
                "Ploidy stays 2 so the signal is sampling weight, not a third haplotype."
            )

    maternal = ContributorSpec(
        name="maternal",
        fraction=1.0 - ff,
        role="maternal",
        length_profile="maternal",
        ploidy=2,
        regional_dosage=_regions_for_factor(sampler, np.ones(sampler.n_bins, dtype=np.float64)),
        haplotype_slot=0,
    )
    fetal = ContributorSpec(
        name="fetal",
        fraction=ff,
        role="fetal",
        length_profile="fetal",
        ploidy=2,
        regional_dosage=_regions_for_factor(sampler, modifier),
        mutations=mutations,
        repeats=repeats,
        epigenetic_shifts=shifts,
        haplotype_slot=1,
    )
    hooks = ConditionHooks(
        condition_name=name,
        fetal_sex=fetal_sex,
        fetal_fraction=ff,
        contributors=[maternal, fetal],
        metadata={
            "pipeline": "v26",
            "bin_size": int(sampler.bin_size),
            "mixed_coverage": "(1-FF)*1.0 + FF*modifier",
            "expected_vaf": expected_vaf,
            "notes": list(notes),
            "fetal_only_dosage": True,
        },
    )
    hooks.validate()
    return CataloguePlan(
        condition_name=name,
        fetal_fraction=ff,
        hooks=hooks,
        modifier=modifier,
        maternal_unnormalized=maternal_w,
        fetal_unnormalized=fetal_w,
        bin_densities=densities,
        expected_vaf=expected_vaf,
        notes=notes,
    )

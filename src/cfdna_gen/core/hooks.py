"""
Composable Condition Injection Protocol (`ConditionHooks`) for cfdna-gen v2.

Designed so downstream clinical condition engines (such as `eabhaseq-synthetic`'s
107+ condition catalogue) plug directly into `FastCfDNAEngine` with zero duplication:
  - Exact base-pair piecewise dosage (autosomes, sex chromosomes, PAR1/PAR2, sub-Mb CNVs)
  - N-contributor plasma mixing (Mother, Fetus, Mosaic subclone, Oncology ctDNA, Vanished Twin)
  - Point variants (SNVs & indels with exact zygosity & maternal-carrier Mendelian modes)
  - Structural inversions (Hemophilia A intron-22 discordant/split read pairs)
  - Repeat expansions (full pathogenic repeat arrays with flanking genomic haplotype)
  - Uniparental disomy (UPD) & epigenetic methylation cleavage/size shifts (BWS, RSS, PWS/AS)
  - Triploidy 3-haplotype Mendelian transmission (detectable via genome-wide BAF shifts!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RegionalDosage:
    """Exact base-pair half-open interval `[start, end)` copy-number factor override."""

    chrom: str
    start: int
    end: int
    copy_factor: float  # 1.0 = diploid (2 copies), 0.5 = het del (1 copy), 1.5 = het dup (3 copies), 0.0 = hom del


@dataclass(frozen=True)
class PointMutation:
    """Exact 0-based genomic SNV or small indel on a contributor."""

    chrom: str
    pos0: int  # 0-based start coordinate on chrom
    ref: str
    alt: str
    alt_fraction: float = 0.5  # 0.5 = heterozygous, 1.0 = homozygous/hemizygous
    maternal_carrier: bool = False  # if True, mother also carries het ALT (0.5) on H_m1!
    gene: str = ""


@dataclass(frozen=True)
class RepeatExpansionSpec:
    """Pathogenic tandem repeat expansion spliced seamlessly with flanking DNA."""

    chrom: str
    pos0: int
    repeat_unit: str
    normal_copies: int = 20
    pathogenic_copies: int = 200
    alt_fraction: float = 0.5
    gene: str = ""


@dataclass(frozen=True)
class InversionSpec:
    """Balanced structural inversion (e.g., F8 intron 22 inversion in Hemophilia A)."""

    chrom: str
    start: int
    end: int
    alt_fraction: float = 1.0  # 1.0 hemizygous male X, 0.5 het female
    gene: str = ""


@dataclass(frozen=True)
class UPDInterval:
    """
    Uniparental disomy (UPD) interval on a contributor.
    - origin='paternal': both copies inherit paternal haplotype H_p (loss of maternal alleles -> BAF/ROH!)
    - origin='maternal_iso': both copies inherit H_m1 (isodisomy -> ROH + maternal allele enrichment!)
    - origin='maternal_hetero': inherits (H_m1, H_m2) (heterodisomy -> zero paternal alleles!)
    """

    chrom: str
    start: int
    end: int
    origin: str = "paternal"  # 'paternal' | 'maternal_iso' | 'maternal_hetero'


@dataclass(frozen=True)
class EpigeneticShift:
    """
    Epigenetic / methylation-driven cfDNA fragmentomic signature (e.g., BWS/RSS/PWS/AS/FMR1):
    DNASE1L3 preferentially cleaves methylated CpG regions; hypomethylation alters fragment size
    and local nucleosome/end-motif protection.
    """

    chrom: str
    start: int
    end: int
    methylation_delta: float = 0.0  # +0.5 hypermethylated, -0.5 hypomethylated
    length_shift_bp: float = 0.0    # e.g., -8 bp in hypomethylated / open imprinted chromatin


@dataclass(frozen=True)
class FocusRegion:
    """Optional targeted-capture enrichment region (for targeted panels, never unrequested WGS spikes)."""

    chrom: str
    start: int
    end: int
    fraction: float = 0.02  # fraction of total library drawn from this focus window


@dataclass
class ContributorSpec:
    """
    One DNA contributor in the plasma mixture (Mother, Fetus, Mosaic, ctDNA, Vanished Twin).
    Fractions across contributors in `ConditionHooks` must sum to 1.0.
    """

    name: str
    fraction: float
    role: str = "maternal"  # 'maternal' | 'fetal' | 'ctdna' | 'mosaic' | 'vanished_twin'
    length_profile: str = "maternal"  # 'maternal' | 'fetal' | 'ctdna'
    ploidy: int = 2  # 2 = diploid, 3 = triploid (3 haplotypes -> BAF shift!)
    # Whole-chromosome copy-number factors (1.0 = diploid 2 copies, 0.5 = 1 copy, 1.5 = 3 copies, 0.0 = absent)
    chrom_factors: Dict[str, float] = field(default_factory=dict)
    regional_dosage: List[RegionalDosage] = field(default_factory=list)
    mutations: List[PointMutation] = field(default_factory=list)
    repeats: List[RepeatExpansionSpec] = field(default_factory=list)
    inversions: List[InversionSpec] = field(default_factory=list)
    upd_intervals: List[UPDInterval] = field(default_factory=list)
    epigenetic_shifts: List[EpigeneticShift] = field(default_factory=list)
    haplotype_slot: int = 0  # 0=mother(H1,H2), 1=fetus(H1,H3), 2=triploid(H1,H3,H4), 3=twin(H2,H4), 4=tumor(H1,H2)
    length_weights: Optional[Tuple[float, ...]] = None
    length_shift_bp: float = 0.0
    haplotype_overlay: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConditionHooks:
    """Complete plasma-mixture + condition injection specification passed into FastCfDNAEngine."""

    condition_name: str = "euploid"
    fetal_sex: str = "female"
    fetal_fraction: float = 0.10
    contributors: List[ContributorSpec] = field(default_factory=list)
    focus_regions: List[FocusRegion] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def euploid(cls, fetal_fraction: float = 0.10, fetal_sex: str = "female") -> "ConditionHooks":
        """Standard euploid pregnancy: 46,XX mother (1-FF) + 46,XX or 46,XY fetus (FF)."""
        mat_cf = {"X": 1.0, "Y": 0.0}
        fet_cf = {"X": 1.0, "Y": 0.0} if fetal_sex == "female" else {"X": 0.5, "Y": 0.5}
        ff = float(min(max(fetal_fraction, 0.0), 1.0))
        return cls(
            condition_name="euploid",
            fetal_sex=fetal_sex,
            fetal_fraction=ff,
            contributors=[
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
                    ploidy=2,
                    chrom_factors=fet_cf,
                    haplotype_slot=1,
                ),
            ],
        )

    def validate(self) -> None:
        if not self.contributors:
            raise ValueError("ConditionHooks requires at least one ContributorSpec")
        tot = sum(c.fraction for c in self.contributors)
        if abs(tot - 1.0) > 1e-4:
            raise ValueError(f"Contributor fractions must sum to 1.0 (got {tot:.6f})")
        for c in self.contributors:
            if c.fraction < 0.0:
                raise ValueError(f"Negative contributor fraction on {c.name}: {c.fraction}")

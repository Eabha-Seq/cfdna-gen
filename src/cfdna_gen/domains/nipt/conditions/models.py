"""Pydantic models for genetic conditions with strict validation."""

from enum import Enum
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.types import confloat, conint


class ConditionCategory(str, Enum):
    """Categories of genetic conditions."""

    ANEUPLOIDY = "aneuploidy"
    MICRODELETION = "microdeletion"
    MICRODUPLICATION = "microduplication"
    MONOGENIC = "monogenic"
    IMPRINTING = "imprinting"
    REPEAT_EXPANSION = "repeat_expansion"


class AlterationType(str, Enum):
    """Types of genomic alterations."""

    CHROMOSOME_COPY = "chromosome_copy"
    DELETION = "deletion"
    DUPLICATION = "duplication"
    SNV = "snv"
    INDEL = "indel"
    REPEAT = "repeat"
    INVERSION = "inversion"
    METHYLATION = "methylation"
    UPD = "upd"  # Uniparental disomy


class InheritancePattern(str, Enum):
    """Inheritance patterns for monogenic disorders."""

    AUTOSOMAL_DOMINANT = "autosomal_dominant"
    AUTOSOMAL_RECESSIVE = "autosomal_recessive"
    X_LINKED_DOMINANT = "x_linked_dominant"
    X_LINKED_RECESSIVE = "x_linked_recessive"
    DE_NOVO = "de_novo"
    MITOCHONDRIAL = "mitochondrial"


class GenomicRegion(BaseModel):
    """Genomic region specification."""

    model_config = ConfigDict(frozen=True)

    chromosome: str = Field(..., pattern=r"^(chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M)$")
    start: conint(ge=0) = Field(..., description="0-based start position")
    end: conint(ge=1) = Field(..., description="End position (exclusive)")
    genes: Optional[list[str]] = Field(default=None, description="Affected genes")

    @field_validator("end")
    @classmethod
    def validate_region(cls, v: int, info) -> int:
        if "start" in info.data and v <= info.data["start"]:
            raise ValueError(f"End position {v} must be greater than start {info.data['start']}")
        return v

    @property
    def length(self) -> int:
        return self.end - self.start


class Variant(BaseModel):
    """Genetic variant specification."""

    model_config = ConfigDict(frozen=True)

    gene: str = Field(..., description="Gene symbol")
    transcript: Optional[str] = Field(default=None, description="Transcript ID")
    position: conint(ge=0) = Field(
        ...,
        description="1-based genomic position (ClinVar / VCF / YAML catalog)",
    )
    ref: str = Field(..., pattern=r"^[ATGCN]*$", description="Reference allele")
    alt: str = Field(..., pattern=r"^[ATGCN]*$", description="Alternative allele")
    hgvs_c: Optional[str] = Field(default=None, description="HGVS coding notation")
    hgvs_p: Optional[str] = Field(default=None, description="HGVS protein notation")
    consequence: Optional[str] = Field(default=None, description="Variant consequence")
    pathogenicity: Optional[str] = Field(default=None, description="Clinical significance")


class RepeatExpansion(BaseModel):
    """Repeat expansion specification."""

    model_config = ConfigDict(frozen=True)

    gene: str = Field(..., description="Gene with repeat")
    repeat_unit: str = Field(..., pattern=r"^[ATGC]+$", description="Repeat motif")
    normal_range: tuple[conint(ge=0), conint(ge=0)] = Field(
        ..., description="Normal repeat count range"
    )
    pathogenic_threshold: conint(ge=1) = Field(..., description="Pathogenic repeat count")
    position: conint(ge=0) = Field(..., description="Genomic position of repeat")


class GenomicAlteration(BaseModel):
    """Specification of a genomic alteration."""

    model_config = ConfigDict(frozen=True)

    type: AlterationType
    chromosome: Optional[str] = Field(default=None, pattern=r"^(chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M)$")
    region: Optional[GenomicRegion] = None
    variant: Optional[Variant] = None
    repeat: Optional[RepeatExpansion] = None
    copy_number: Optional[conint(ge=0, le=10)] = Field(default=None, description="Copy number")
    methylation_level: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Methylation fraction"
    )

    @model_validator(mode="after")
    def validate_alteration_specifics(self) -> "GenomicAlteration":
        if self.type == AlterationType.CHROMOSOME_COPY:
            if not self.chromosome or self.copy_number is None:
                raise ValueError("Chromosome copy alterations require chromosome and copy_number")

        elif self.type in [AlterationType.DELETION, AlterationType.DUPLICATION]:
            if not self.region:
                raise ValueError(f"{self.type.value} requires region specification")

        elif self.type in [AlterationType.SNV, AlterationType.INDEL]:
            if not self.variant:
                raise ValueError(f"{self.type.value} requires variant specification")

        elif self.type == AlterationType.REPEAT:
            if not self.repeat:
                raise ValueError("Repeat expansion requires repeat specification")

        elif self.type == AlterationType.METHYLATION:
            if not self.region or self.methylation_level is None:
                raise ValueError("Methylation alterations require region and methylation_level")

        return self


class ConditionManifestations(BaseModel):
    """Observable manifestations in cfDNA."""

    model_config = ConfigDict(frozen=True)

    coverage_change: Optional[confloat(ge=-1.0, le=2.0)] = Field(
        default=None,
        description=(
            "Fetal copy factor minus 1 on the diploid scale (1.0 = two copies), "
            "when that single number is the whole signal"
        ),
    )
    min_detectable_ff: confloat(ge=0.0, le=0.5) = Field(
        default=0.04, description="Minimum detectable fetal fraction"
    )
    z_score_threshold: confloat(ge=0.0) = Field(
        default=3.0, description="Z-score threshold for detection"
    )
    fragment_size_shift: Optional[confloat(ge=-50.0, le=50.0)] = Field(
        default=None, description="Fragment size distribution shift in bp"
    )
    methylation_change: Optional[confloat(ge=-1.0, le=1.0)] = Field(
        default=None, description="Methylation level change"
    )
    variant_allele_frequency: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Expected VAF in fetal fragments"
    )

    # Extended cfDNA parameters from clinical validation studies
    fragment_size_mean: Optional[confloat(ge=50.0, le=300.0)] = Field(
        default=None, description="Mean fragment size in bp"
    )
    fragment_size_std: Optional[confloat(ge=1.0, le=50.0)] = Field(
        default=None, description="Fragment size standard deviation in bp"
    )
    gc_content_mean: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Mean GC content fraction"
    )
    gc_content_std: Optional[confloat(ge=0.0, le=0.2)] = Field(
        default=None, description="GC content standard deviation"
    )
    fetal_fraction_mean: Optional[confloat(ge=0.0, le=0.5)] = Field(
        default=None, description="Mean fetal fraction"
    )
    fetal_fraction_std: Optional[confloat(ge=0.0, le=0.2)] = Field(
        default=None, description="Fetal fraction standard deviation"
    )


class PopulationPrevalence(BaseModel):
    """Population-specific prevalence data."""

    model_config = ConfigDict(frozen=True)

    EUR: Optional[confloat(ge=0.0, le=1.0)] = Field(default=None, description="European prevalence")
    AFR: Optional[confloat(ge=0.0, le=1.0)] = Field(default=None, description="African prevalence")
    EAS: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="East Asian prevalence"
    )
    SAS: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="South Asian prevalence"
    )
    AMR: Optional[confloat(ge=0.0, le=1.0)] = Field(default=None, description="American prevalence")
    
    def get_prevalence(self, population: str) -> float:
        """Get prevalence for specific population."""
        return getattr(self, population, 0.001)  # Default to 1 in 1000 if not specified


class GeneticConditionBase(BaseModel):
    """Base class for genetic conditions."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., description="Condition name")
    category: ConditionCategory
    alterations: list[GenomicAlteration] = Field(..., min_length=1)
    manifestations: ConditionManifestations
    prevalence: Optional[PopulationPrevalence] = None
    omim_id: Optional[str] = Field(default=None, pattern=r"^\d{6}$")
    description: Optional[str] = None
    clinical_features: Optional[list[str]] = None
    detection_rate: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Clinical detection rate"
    )
    mosaicism_frequency: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Frequency of mosaicism"
    )
    validation_study: Optional[str] = Field(
        default=None, description="Reference to validation study"
    )
    # Whole-chromosome copy numbers. Examples: 47,XXY, 45,X, 69,XXX, 47,XX,+21.
    karyotype: Optional[str] = None
    default_fetal_sex: Optional[str] = Field(default=None, pattern=r"^(female|male)$")
    zygosity: Optional[str] = Field(
        default=None,
        pattern=r"^(heterozygous|homozygous|hemizygous|compound_heterozygous)$",
    )
    depth_detectable: Optional[bool] = None
    generatable: Optional[bool] = None
    signal_note: Optional[str] = None

    def is_detectable_at_ff(self, fetal_fraction: float) -> bool:
        """Check if condition is detectable at given fetal fraction."""
        return fetal_fraction >= self.manifestations.min_detectable_ff

    def calculate_expected_z_score(self, fetal_fraction: float, num_reads: int = 1000000) -> float:
        """Calculate expected z-score for detection."""
        if not self.manifestations.coverage_change:
            return 0.0

        expected_change = self.manifestations.coverage_change * fetal_fraction
        variance = 1 / num_reads  # Simplified variance model
        return expected_change / (variance**0.5)


class AneuploidyCondition(GeneticConditionBase):
    """Aneuploidy-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.ANEUPLOIDY, frozen=True)
    affected_chromosome: Optional[str] = Field(
        default=None, pattern=r"^(chr)?([1-9]|1[0-9]|2[0-2]|X|Y)$"
    )
    copy_number: Optional[int] = Field(default=None, ge=0, le=4, description="Chromosome copy number")
    sex_specific: bool = Field(default=False, description="Sex chromosome aneuploidy")

    @model_validator(mode="after")
    def validate_aneuploidy(self) -> "AneuploidyCondition":
        chr_alterations = [
            a for a in self.alterations if a.type == AlterationType.CHROMOSOME_COPY
        ]
        if self.karyotype:
            from cfdna_gen.domains.nipt.conditions.karyotype import parse_karyotype

            copies = parse_karyotype(self.karyotype)
            for alt in chr_alterations:
                if not alt.chromosome or alt.copy_number is None:
                    continue
                chrom = alt.chromosome.replace("chr", "")
                if int(alt.copy_number) != int(copies[chrom]):
                    raise ValueError(
                        f"{self.name}: {chrom} copy {alt.copy_number} does not match "
                        f"karyotype {self.karyotype} ({copies[chrom]})"
                    )
            return self
        if not chr_alterations:
            raise ValueError("Aneuploidy condition must have chromosome copy alteration")
        if not self.affected_chromosome or self.copy_number is None:
            raise ValueError(
                "affected_chromosome and copy_number are required unless karyotype is set"
            )
        clean_chr = self.affected_chromosome.replace("chr", "")
        for alt in chr_alterations:
            if alt.chromosome and alt.chromosome.replace("chr", "") != clean_chr:
                raise ValueError("Affected chromosome must match alteration chromosome")
            if alt.copy_number is not None and alt.copy_number != self.copy_number:
                raise ValueError(
                    f"Alteration copy number {alt.copy_number} doesn't match "
                    f"condition copy number {self.copy_number}"
                )
        return self


class MicrodeletionCondition(GeneticConditionBase):
    """Microdeletion/duplication-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.MICRODELETION, frozen=True)
    deletion_region: GenomicRegion = Field(..., description="Deleted genomic region")
    critical_region: Optional[GenomicRegion] = Field(
        default=None, description="Minimum critical region"
    )
    size_range: tuple[conint(ge=1000), conint(ge=1)] = Field(
        ..., description="Typical deletion size range in bp"
    )
    parent_of_origin: Optional[str] = Field(
        default=None, pattern=r"^(maternal|paternal|either)$", description="Parent of origin effect"
    )

    @model_validator(mode="after")
    def validate_deletion(self) -> "MicrodeletionCondition":
        # Ensure size range is valid
        if self.size_range[1] <= self.size_range[0]:
            raise ValueError("Maximum size must be greater than minimum size")

        # Check that deletion region is within size range
        region_size = self.deletion_region.length
        if not (self.size_range[0] <= region_size <= self.size_range[1]):
            raise ValueError(f"Deletion region size {region_size} outside specified range")

        return self


class MicroduplicationCondition(GeneticConditionBase):
    """Microduplication-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.MICRODUPLICATION, frozen=True)
    duplication_region: GenomicRegion = Field(..., description="Duplicated genomic region")
    size_range: tuple[conint(ge=1000), conint(ge=1)] = Field(
        ..., description="Typical duplication size range in bp"
    )

    @model_validator(mode="after")
    def validate_duplication(self) -> "MicroduplicationCondition":
        if self.size_range[1] <= self.size_range[0]:
            raise ValueError("Maximum size must be greater than minimum size")

        region_size = self.duplication_region.length
        if not (self.size_range[0] <= region_size <= self.size_range[1]):
            raise ValueError(f"Duplication region size {region_size} outside specified range")

        return self


class MonogenicCondition(GeneticConditionBase):
    """Monogenic disorder-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.MONOGENIC, frozen=True)
    gene: str = Field(..., description="Primary affected gene")
    inheritance: InheritancePattern
    common_variants: list[Variant] = Field(default_factory=list, description="Common pathogenic variants")
    carrier_frequency: Optional[dict[str, float]] = Field(
        default=None, description="Population-specific carrier frequencies"
    )
    compound_heterozygote_frequency: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Frequency of compound heterozygotes"
    )
    penetrance: confloat(ge=0.0, le=1.0) = Field(default=1.0, description="Disease penetrance")

    @model_validator(mode="after")
    def validate_monogenic(self) -> "MonogenicCondition":
        # Validate inheritance pattern requirements
        if self.inheritance in [
            InheritancePattern.AUTOSOMAL_RECESSIVE,
            InheritancePattern.X_LINKED_RECESSIVE,
        ]:
            if not self.carrier_frequency and not self.common_variants:
                raise ValueError(
                    "Recessive conditions require carrier frequency or common variants"
                )

        # Check variant specifications
        for variant in self.common_variants:
            if variant.gene != self.gene:
                raise ValueError(f"Variant gene {variant.gene} doesn't match condition gene {self.gene}")

        return self


class ImprintingCondition(GeneticConditionBase):
    """Imprinting disorder-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.IMPRINTING, frozen=True)
    imprinted_region: GenomicRegion = Field(..., description="Imprinted genomic region")
    parent_of_origin: str = Field(..., pattern=r"^(maternal|paternal)$")
    methylation_pattern: dict[str, confloat(ge=0.0, le=1.0)] = Field(
        ..., description="Expected methylation patterns"
    )
    upd_frequency: Optional[confloat(ge=0.0, le=1.0)] = Field(
        default=None, description="Frequency of uniparental disomy"
    )


class RepeatExpansionCondition(GeneticConditionBase):
    """Repeat expansion disorder-specific condition."""

    category: ConditionCategory = Field(default=ConditionCategory.REPEAT_EXPANSION, frozen=True)
    repeat_specification: RepeatExpansion
    anticipation: bool = Field(default=False, description="Shows genetic anticipation")
    maternal_expansion_bias: Optional[confloat(ge=0.0, le=10.0)] = Field(
        default=None, description="Maternal transmission expansion factor"
    )
    paternal_expansion_bias: Optional[confloat(ge=0.0, le=10.0)] = Field(
        default=None, description="Paternal transmission expansion factor"
    )
    
    @model_validator(mode="after")
    def validate_repeat(self) -> "RepeatExpansionCondition":
        # Ensure repeat alteration exists
        repeat_alts = [a for a in self.alterations if a.type == AlterationType.REPEAT]
        if not repeat_alts:
            raise ValueError("Repeat expansion condition must have repeat alteration")
        
        return self


# Type alias for any condition type
GeneticCondition = Union[
    AneuploidyCondition,
    MicrodeletionCondition,
    MicroduplicationCondition,
    MonogenicCondition,
    ImprintingCondition,
    RepeatExpansionCondition,
]
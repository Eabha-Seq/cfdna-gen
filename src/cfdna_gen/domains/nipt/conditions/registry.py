"""Registry system for loading and managing genetic conditions."""

import json
from pathlib import Path
from typing import Any, Optional

import yaml
from loguru import logger
from pydantic import ValidationError

from cfdna_gen.domains.nipt.conditions.models import (
    AlterationType,
    AneuploidyCondition,
    ConditionCategory,
    ConditionManifestations,
    GeneticCondition,
    GeneticConditionBase,
    GenomicAlteration,
    GenomicRegion,
    ImprintingCondition,
    MicrodeletionCondition,
    MicroduplicationCondition,
    MonogenicCondition,
    PopulationPrevalence,
    RepeatExpansion,
    RepeatExpansionCondition,
    Variant,
)


class ConditionRegistry:
    """Central registry for genetic conditions."""

    def __init__(self):
        self._conditions: dict[str, GeneticCondition] = {}
        self._aliases: dict[str, str] = {}
        self._stems: dict[str, str] = {}
        self._by_category: dict[ConditionCategory, list[str]] = {}
        self._by_chromosome: dict[str, list[str]] = {}
        
        logger.info("Initialized condition registry")

    def add_alias(self, alias: str, display_name: str) -> None:
        """Map a YAML stem / slug onto a registered display name."""
        token = (alias or "").strip()
        if not token or not display_name:
            return
        self._aliases[token] = display_name
        self._aliases[token.lower()] = display_name

    def set_stem(self, display_name: str, stem: str) -> None:
        """Record the YAML file stem (canonical id) for a display name."""
        if display_name and stem:
            self._stems[display_name] = stem

    def stem_for(self, display_name: str) -> Optional[str]:
        """Canonical id for a registered display name.

        YAML-loaded conditions return their file stem. Built-in conditions
        (no YAML) return the snake_case slug of the display name, which is
        already registered as an alias by :meth:`register`.
        """
        if display_name not in self._conditions:
            return None
        stem = self._stems.get(display_name)
        if stem:
            return stem
        from cfdna_gen.domains.nipt.conditions.resolve import condition_slug

        return condition_slug(display_name)

    def resolve_alias(self, query: str) -> Optional[str]:
        """Return the display name for a registered alias, or ``None``."""
        if not query:
            return None
        token = str(query).strip()
        return self._aliases.get(token) or self._aliases.get(token.lower())

    def register(self, condition: GeneticCondition) -> None:
        """Register a genetic condition."""
        if condition.name in self._conditions:
            logger.warning(f"Overwriting existing condition: {condition.name}")

        self._conditions[condition.name] = condition
        from cfdna_gen.domains.nipt.conditions.resolve import condition_slug

        self.add_alias(condition_slug(condition.name), condition.name)

        # Index by category
        if condition.category not in self._by_category:
            self._by_category[condition.category] = []
        self._by_category[condition.category].append(condition.name)

        # Index by affected chromosomes
        for alteration in condition.alterations:
            if alteration.chromosome:
                chr_key = alteration.chromosome.replace("chr", "")
                if chr_key not in self._by_chromosome:
                    self._by_chromosome[chr_key] = []
                if condition.name not in self._by_chromosome[chr_key]:
                    self._by_chromosome[chr_key].append(condition.name)
            elif alteration.region:
                chr_key = alteration.region.chromosome.replace("chr", "")
                if chr_key not in self._by_chromosome:
                    self._by_chromosome[chr_key] = []
                if condition.name not in self._by_chromosome[chr_key]:
                    self._by_chromosome[chr_key].append(condition.name)

        logger.debug(f"Registered condition: {condition.name} ({condition.category.value})")

    def get(self, name: str) -> Optional[GeneticCondition]:
        """Get condition by display name or registered alias (YAML stem / slug)."""
        if not name:
            return None
        hit = self._conditions.get(name)
        if hit is not None:
            return hit
        aliased = self.resolve_alias(name)
        if aliased is not None:
            return self._conditions.get(aliased)
        return None

    def get_by_category(self, category: ConditionCategory) -> list[GeneticCondition]:
        """Get all conditions in a category."""
        names = self._by_category.get(category, [])
        return [self._conditions[name] for name in names]

    def get_by_chromosome(self, chromosome: str) -> list[GeneticCondition]:
        """Get all conditions affecting a chromosome."""
        chr_key = chromosome.replace("chr", "")
        names = self._by_chromosome.get(chr_key, [])
        return [self._conditions[name] for name in names]

    def get_all(self) -> list[GeneticCondition]:
        """Get all registered conditions."""
        return list(self._conditions.values())

    def get_weighted_for_population(
        self, population: str, num_samples: int
    ) -> dict[str, int]:
        """Get condition sample counts weighted by population prevalence."""
        weighted_counts = {}
        
        for condition in self._conditions.values():
            if condition.prevalence:
                prevalence = condition.prevalence.get_prevalence(population)
                count = int(num_samples * prevalence)
                if count > 0:
                    weighted_counts[condition.name] = count

        # Ensure we don't exceed total samples
        total = sum(weighted_counts.values())
        if total > num_samples:
            scale = num_samples / total
            weighted_counts = {
                name: max(1, int(count * scale))
                for name, count in weighted_counts.items()
            }

        return weighted_counts

    def __len__(self) -> int:
        return len(self._conditions)

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None


def _create_condition_from_dict(data: dict[str, Any]) -> GeneticCondition:
    """Create appropriate condition type from dictionary."""
    category = ConditionCategory(data.get("category"))
    
    # Convert alterations
    alterations = []
    for alt_data in data.get("alterations", []):
        alteration = _create_alteration_from_dict(alt_data)
        alterations.append(alteration)
    
    # Convert manifestations
    manifestations = ConditionManifestations(**data.get("manifestations", {}))
    
    # Convert prevalence if present
    prevalence = None
    if "prevalence" in data:
        prevalence = PopulationPrevalence(**data["prevalence"])
    
    # Base fields
    base_fields = {
        "name": data["name"],
        "alterations": alterations,
        "manifestations": manifestations,
        "prevalence": prevalence,
        "omim_id": data.get("omim_id"),
        "description": data.get("description"),
        "clinical_features": data.get("clinical_features"),
        "detection_rate": data.get("detection_rate"),
        "mosaicism_frequency": data.get("mosaicism_frequency"),
        "validation_study": data.get("validation_study"),
        "karyotype": data.get("karyotype"),
        "default_fetal_sex": data.get("default_fetal_sex"),
        "zygosity": data.get("zygosity"),
        "depth_detectable": data.get("depth_detectable"),
        "generatable": data.get("generatable"),
        "signal_note": data.get("signal_note"),
    }
    
    # Create specific condition type
    if category == ConditionCategory.ANEUPLOIDY:
        aneuploidy_fields = {
            "sex_specific": data.get("sex_specific", False),
        }
        if data.get("affected_chromosome"):
            aneuploidy_fields["affected_chromosome"] = data["affected_chromosome"]
        if data.get("copy_number") is not None:
            aneuploidy_fields["copy_number"] = data["copy_number"]
        return AneuploidyCondition(**base_fields, **aneuploidy_fields)
    
    elif category == ConditionCategory.MICRODELETION:
        deletion_region = GenomicRegion(**data["deletion_region"])
        critical_region = None
        if "critical_region" in data:
            critical_region = GenomicRegion(**data["critical_region"])
        
        return MicrodeletionCondition(
            **base_fields,
            deletion_region=deletion_region,
            critical_region=critical_region,
            size_range=tuple(data["size_range"]),
            parent_of_origin=data.get("parent_of_origin"),
        )
    
    elif category == ConditionCategory.MICRODUPLICATION:
        duplication_region = GenomicRegion(**data["duplication_region"])

        return MicroduplicationCondition(
            **base_fields,
            duplication_region=duplication_region,
            size_range=tuple(data["size_range"]),
        )

    elif category == ConditionCategory.MONOGENIC:
        common_variants = []
        for var_data in data.get("common_variants", []):
            common_variants.append(Variant(**var_data))
        
        return MonogenicCondition(
            **base_fields,
            gene=data["gene"],
            inheritance=data["inheritance"],
            common_variants=common_variants,
            carrier_frequency=data.get("carrier_frequency"),
            compound_heterozygote_frequency=data.get("compound_heterozygote_frequency"),
            penetrance=data.get("penetrance", 1.0),
        )
    
    elif category == ConditionCategory.IMPRINTING:
        imprinted_region = GenomicRegion(**data["imprinted_region"])
        
        return ImprintingCondition(
            **base_fields,
            imprinted_region=imprinted_region,
            parent_of_origin=data["parent_of_origin"],
            methylation_pattern=data["methylation_pattern"],
            upd_frequency=data.get("upd_frequency"),
        )
    
    elif category == ConditionCategory.REPEAT_EXPANSION:
        repeat_spec = RepeatExpansion(**data["repeat_specification"])
        
        return RepeatExpansionCondition(
            **base_fields,
            repeat_specification=repeat_spec,
            anticipation=data.get("anticipation", False),
            maternal_expansion_bias=data.get("maternal_expansion_bias"),
            paternal_expansion_bias=data.get("paternal_expansion_bias"),
        )
    
    else:
        # Fallback to base class
        return GeneticConditionBase(**base_fields, category=category)


def _create_alteration_from_dict(data: dict[str, Any]) -> GenomicAlteration:
    """Create genomic alteration from dictionary."""
    alt_type = AlterationType(data["type"])
    
    # Build alteration fields
    alt_fields = {
        "type": alt_type,
        "chromosome": data.get("chromosome"),
        "copy_number": data.get("copy_number"),
        "methylation_level": data.get("methylation_level"),
    }
    
    # Add region if present
    if "region" in data:
        alt_fields["region"] = GenomicRegion(**data["region"])
    
    # Add variant if present
    if "variant" in data:
        alt_fields["variant"] = Variant(**data["variant"])
    
    # Add repeat if present
    if "repeat" in data:
        alt_fields["repeat"] = RepeatExpansion(**data["repeat"])
    
    return GenomicAlteration(**alt_fields)


def load_condition_from_file(file_path: Path) -> GeneticCondition:
    """Load a single condition from YAML or JSON file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Condition file not found: {file_path}")
    
    with open(file_path) as f:
        if file_path.suffix in [".yaml", ".yml"]:
            data = yaml.safe_load(f)
        elif file_path.suffix == ".json":
            data = json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    try:
        condition = _create_condition_from_dict(data)
        logger.info(f"Loaded condition from {file_path}: {condition.name}")
        return condition
    except (ValidationError, KeyError) as e:
        logger.error(f"Failed to load condition from {file_path}: {e}")
        raise


def load_condition_registry(config_dir: Optional[Path] = None) -> ConditionRegistry:
    """Load all conditions from configuration directory."""
    if config_dir is None:
        config_dir = Path(__file__).parent / "config"
    
    registry = ConditionRegistry()
    
    if not config_dir.exists():
        logger.warning(f"Condition config directory not found: {config_dir}")
        # Load built-in conditions
        _load_builtin_conditions(registry)
        return registry
    
    # Load all YAML/JSON files
    loaded_count = 0
    for file_path in config_dir.iterdir():
        if file_path.suffix in [".yaml", ".yml", ".json"]:
            try:
                condition = load_condition_from_file(file_path)
                registry.register(condition)
                from cfdna_gen.domains.nipt.conditions.resolve import register_yaml_stem_alias

                register_yaml_stem_alias(registry, file_path.stem, condition.name)
                loaded_count += 1
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
    
    logger.info(f"Loaded {loaded_count} conditions from {config_dir}")
    
    # Add built-in conditions if registry is empty
    if len(registry) == 0:
        logger.info("Loading built-in conditions")
        _load_builtin_conditions(registry)
    
    return registry


def _load_builtin_conditions(registry: ConditionRegistry) -> None:
    """Load built-in conditions (trisomies for now)."""
    # Trisomy 21 (Down syndrome)
    trisomy_21 = AneuploidyCondition(
        name="Trisomy 21",
        affected_chromosome="chr21",
        copy_number=3,
        alterations=[
            GenomicAlteration(
                type=AlterationType.CHROMOSOME_COPY,
                chromosome="chr21",
                copy_number=3,
            )
        ],
        manifestations=ConditionManifestations(
            coverage_change=0.5,  # 50% increase * FF
            min_detectable_ff=0.04,
            z_score_threshold=3.0,
        ),
        prevalence=PopulationPrevalence(
            EUR=0.0013,
            AFR=0.0011,
            EAS=0.0012,
            SAS=0.0010,
            AMR=0.0014,
        ),
        omim_id="190685",
        description="Down syndrome - most common chromosomal aneuploidy",
        clinical_features=["Intellectual disability", "Characteristic facial features", "Congenital heart defects"],
        detection_rate=0.99,
    )
    registry.register(trisomy_21)
    
    # Trisomy 18 (Edwards syndrome)
    trisomy_18 = AneuploidyCondition(
        name="Trisomy 18",
        affected_chromosome="chr18",
        copy_number=3,
        alterations=[
            GenomicAlteration(
                type=AlterationType.CHROMOSOME_COPY,
                chromosome="chr18",
                copy_number=3,
            )
        ],
        manifestations=ConditionManifestations(
            coverage_change=0.5,
            min_detectable_ff=0.04,
            z_score_threshold=3.0,
        ),
        prevalence=PopulationPrevalence(
            EUR=0.0002,
            AFR=0.0002,
            EAS=0.0001,
            SAS=0.0002,
            AMR=0.0002,
        ),
        omim_id="601161",
        description="Edwards syndrome - severe developmental abnormalities",
        clinical_features=["Growth deficiency", "Multiple organ defects", "Intellectual disability"],
        detection_rate=0.97,
    )
    registry.register(trisomy_18)
    
    # Trisomy 13 (Patau syndrome)
    trisomy_13 = AneuploidyCondition(
        name="Trisomy 13",
        affected_chromosome="chr13",
        copy_number=3,
        alterations=[
            GenomicAlteration(
                type=AlterationType.CHROMOSOME_COPY,
                chromosome="chr13",
                copy_number=3,
            )
        ],
        manifestations=ConditionManifestations(
            coverage_change=0.5,
            min_detectable_ff=0.04,
            z_score_threshold=3.0,
        ),
        prevalence=PopulationPrevalence(
            EUR=0.0001,
            AFR=0.0001,
            EAS=0.0001,
            SAS=0.0001,
            AMR=0.0001,
        ),
        omim_id="601162",
        description="Patau syndrome - severe congenital abnormalities",
        clinical_features=["Holoprosencephaly", "Polydactyly", "Cleft lip/palate"],
        detection_rate=0.96,
    )
    registry.register(trisomy_13)
    
    # Monosomy X (Turner syndrome)
    monosomy_x = AneuploidyCondition(
        name="Monosomy X",
        affected_chromosome="chrX",
        copy_number=1,
        sex_specific=True,
        alterations=[
            GenomicAlteration(
                type=AlterationType.CHROMOSOME_COPY,
                chromosome="chrX",
                copy_number=1,
            )
        ],
        manifestations=ConditionManifestations(
            coverage_change=-0.5,  # 50% decrease * FF
            min_detectable_ff=0.04,
            z_score_threshold=3.0,
        ),
        prevalence=PopulationPrevalence(
            EUR=0.0003,
            AFR=0.0003,
            EAS=0.0002,
            SAS=0.0003,
            AMR=0.0003,
        ),
        omim_id="470000",
        description="Turner syndrome - affects females",
        clinical_features=["Short stature", "Webbed neck", "Infertility"],
        detection_rate=0.95,
        mosaicism_frequency=0.15,
    )
    registry.register(monosomy_x)
    
    logger.info(f"Loaded {len(registry)} built-in conditions")
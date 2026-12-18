"""NIPT cfDNA domain package (107-condition catalogue + FastCfDNAEngine injection).

``generator`` and ``hooks`` are loaded lazily via ``__getattr__`` so importing
``conditions`` or ``sample_rng`` never pulls in ``torch``.
"""

from __future__ import annotations

import importlib
from typing import Any

from cfdna_gen.domains.nipt.conditions.karyotype import (
    assert_generatable,
    condition_capabilities,
    normalize_fetal_sex,
    resolve_fetal_sex,
)
from cfdna_gen.domains.nipt.conditions.registry import (
    ConditionRegistry,
    load_condition_registry,
)
from cfdna_gen.domains.nipt.conditions.resolve import (
    EUPLOID_ALIASES,
    AmbiguousConditionError,
    canonical_condition_slug,
    require_canonical_condition_slug,
    require_condition_name,
    resolve_condition_name,
)
from cfdna_gen.domains.nipt.position_sampler import PositionSampler
from cfdna_gen.domains.nipt.sample_rng import (
    DEFAULT_BASE_SEED,
    derive_cli_generate_seed,
    derive_sample_seed,
    derive_sample_seed_for_spec,
    fresh_entropy,
)
from cfdna_gen.domains.nipt.wisecondorx import (
    parse_bins_bed_text,
    parse_statistics_text,
    parse_wisecondorx_zscores,
)

_LAZY_SUBMODULES: dict[str, tuple[str, str]] = {
    "make_v26_generator": ("cfdna_gen.domains.nipt.generator", "make_v26_generator"),
    "make_nipt_generator": ("cfdna_gen.domains.nipt.generator", "make_nipt_generator"),
    "V26SampleGenerator": ("cfdna_gen.domains.nipt.generator", "V26SampleGenerator"),
    "ENGINE_NAME": ("cfdna_gen.domains.nipt.generator", "ENGINE_NAME"),
    "ENGINE_VERSION": ("cfdna_gen.domains.nipt.generator", "ENGINE_VERSION"),
    "WORKER_REFERENCE": ("cfdna_gen.domains.nipt.generator", "WORKER_REFERENCE"),
    "resolve_grch38": ("cfdna_gen.domains.nipt.generator", "resolve_grch38"),
    "apply_catalogue_bins": ("cfdna_gen.domains.nipt.generator", "apply_catalogue_bins"),
    "build_catalogue_plan": ("cfdna_gen.domains.nipt.hooks", "build_catalogue_plan"),
    "mixed_coverage": ("cfdna_gen.domains.nipt.hooks", "mixed_coverage"),
    "CataloguePlan": ("cfdna_gen.domains.nipt.hooks", "CataloguePlan"),
}

__all__ = [
    "make_v26_generator",
    "make_nipt_generator",
    "V26SampleGenerator",
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "WORKER_REFERENCE",
    "resolve_grch38",
    "apply_catalogue_bins",
    "build_catalogue_plan",
    "mixed_coverage",
    "CataloguePlan",
    "PositionSampler",
    "load_condition_registry",
    "ConditionRegistry",
    "resolve_condition_name",
    "require_condition_name",
    "canonical_condition_slug",
    "require_canonical_condition_slug",
    "EUPLOID_ALIASES",
    "AmbiguousConditionError",
    "derive_sample_seed",
    "derive_sample_seed_for_spec",
    "derive_cli_generate_seed",
    "DEFAULT_BASE_SEED",
    "fresh_entropy",
    "normalize_fetal_sex",
    "resolve_fetal_sex",
    "assert_generatable",
    "condition_capabilities",
    "parse_wisecondorx_zscores",
    "parse_statistics_text",
    "parse_bins_bed_text",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_SUBMODULES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""Resolve catalog condition names from display names, slugs, and YAML stems.

Workers and order create used to match only registry display names
(exact / case-insensitive / substring). YAML snake_case stems such as
``pfeiffer_syndrome`` do not substring-match ``Pfeiffer syndrome``, so
the cloud worker raised ``No matching condition found``.

Slugification matches the CLI helper: strip non-alphanumeric for a
normalized key, and also accept the YAML file stem registered as an alias.
"""

from __future__ import annotations

import re
from typing import Optional

from cfdna_gen.domains.nipt.conditions.registry import ConditionRegistry, load_condition_registry

EUPLOID_ALIASES = frozenset(
    {"euploid", "normal", "Normal", "Euploid", "Euploid control"}
)

# Common names and shorthand for conditions that have a YAML config in
# ``cfdna_gen/domains/nipt/conditions/config``. This is the only alias table for condition
# resolution: order create/update and the worker both go through it.
# Keys are matched after :func:`normalize_condition_key`, so ``T21``,
# ``t21``, ``trisomy21``, ``trisomy_21`` and ``Trisomy-21`` are one key.
# Values are YAML file stems. Never point an alias at a condition that has
# no config, and never add a catch-all: an unknown name must fail.
CONDITION_ALIASES: dict[str, str] = {
    # Common autosomal trisomies
    "T21": "trisomy_21",
    "Trisomy21": "trisomy_21",
    "Down syndrome": "trisomy_21",
    "Down's syndrome": "trisomy_21",
    "T18": "trisomy_18",
    "Trisomy18": "trisomy_18",
    "Edwards syndrome": "trisomy_18",
    "T13": "trisomy_13",
    "Trisomy13": "trisomy_13",
    "Patau syndrome": "trisomy_13",
    # Rare autosomal trisomies
    "T8": "trisomy_8",
    "T9": "trisomy_9",
    "T10": "trisomy_10",
    "T16": "trisomy_16",
    "T22": "trisomy_22",
    # Sex chromosome aneuploidies
    "Monosomy X": "monosomy_x",
    "45,X": "monosomy_x",
    "45,XO": "monosomy_x",
    "Turner syndrome": "monosomy_x",
    "47,XXY": "klinefelter_syndrome",
    "XXY": "klinefelter_syndrome",
    "Klinefelter syndrome": "klinefelter_syndrome",
    "47,XXX": "triple_x_syndrome",
    "XXX": "triple_x_syndrome",
    "Triple X syndrome": "triple_x_syndrome",
    "Trisomy X": "triple_x_syndrome",
    "XYY": "xyy_syndrome",
    "XYY syndrome": "xyy_syndrome",
    "48,XXYY": "xxyy_syndrome",
    "XXYY": "xxyy_syndrome",
    "XXYY syndrome": "xxyy_syndrome",
    # Named microdeletions offered in the commerce packs
    # The generic config. The 1.5Mb and 2.0Mb variants are reachable only by
    # their stem or display name.
    "DiGeorge": "digeorge_syndrome",
    "DiGeorge syndrome": "digeorge_syndrome",
    "22q11 deletion": "digeorge_syndrome",
    "22q11.2 deletion": "digeorge_syndrome",
    "22q11.2 deletion syndrome": "digeorge_syndrome",
    "Cri du chat": "cri_du_chat",
    "Cri du chat syndrome": "cri_du_chat",
    "5p deletion": "cri_du_chat",
    "Williams syndrome": "williams_syndrome",
    "7q11.23 deletion": "williams_syndrome",
}


# Partial (substring) matching needs at least this many alphanumeric
# characters, so ``X`` or ``21`` never pick a condition by accident.
MIN_PARTIAL_MATCH_LENGTH = 4


class AmbiguousConditionError(ValueError):
    """A partial name matched more than one condition."""

    def __init__(self, query: str, candidates: list[str]):
        self.query = query
        self.candidates = list(candidates)
        super().__init__(
            f"Condition '{query}' is ambiguous; it matches {len(self.candidates)} "
            f"conditions: {', '.join(self.candidates)}. Use the full name."
        )


def condition_slug(name: str) -> str:
    """Snake_case stem for a display name (``Pfeiffer syndrome`` → ``pfeiffer_syndrome``)."""
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower())
    return slug.strip("_")


def normalize_condition_key(name: str) -> str:
    """Alphanumeric-only key so ``pfeiffer_syndrome`` matches ``Pfeiffer syndrome``."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _normalized_aliases() -> dict[str, str]:
    return {normalize_condition_key(alias): stem for alias, stem in CONDITION_ALIASES.items()}


def _alias_display_name(token: str, registry: ConditionRegistry) -> Optional[str]:
    """Display name for a :data:`CONDITION_ALIASES` hit, or ``None``."""
    stem = _normalized_aliases().get(normalize_condition_key(token))
    if stem is None:
        return None
    condition = registry.get(stem)
    return condition.name if condition is not None else None


def resolve_condition_name(
    query: str,
    registry: Optional[ConditionRegistry] = None,
    *,
    allow_partial: bool = True,
) -> Optional[str]:
    """Map a user/API condition token to the registry display name.

    Order:
    1. Exact display name
    2. Case-insensitive display name
    3. :data:`CONDITION_ALIASES` (``T21``, ``45,X``, ...)
    4. Registered alias (YAML file stem, extra slugs)
    5. Snake_case stem of a display name
    6. Normalized alphanumeric equality
    7. Substring / normalized-substring, only when exactly one condition
       matches and the query has at least ``MIN_PARTIAL_MATCH_LENGTH``
       alphanumeric characters. More than one match raises
       :class:`AmbiguousConditionError` listing the candidates.

    ``allow_partial=False`` stops after step 6. Order create/update uses
    that, so anything accepted there resolves to the same condition here in
    the worker (steps 1 to 6 are shared and run first).

    Returns ``None`` when nothing matches. Callers that must fail should raise.
    """
    if query is None:
        return None
    token = str(query).strip()
    if not token:
        return None

    registry = registry or load_condition_registry()
    names = [c.name for c in registry.get_all()]

    if token in names:
        return token

    token_lower = token.lower()
    for name in names:
        if name.lower() == token_lower:
            return name

    aliased_display = _alias_display_name(token, registry)
    if aliased_display is not None:
        return aliased_display

    resolve_alias = getattr(registry, "resolve_alias", None)
    if callable(resolve_alias):
        try:
            aliased = resolve_alias(token)
        except Exception:
            aliased = None
        if isinstance(aliased, str) and aliased:
            return aliased

    token_slug = condition_slug(token)
    slug_hits = [name for name in names if condition_slug(name) == token_slug]
    if len(slug_hits) == 1:
        return slug_hits[0]
    if slug_hits:
        return min(slug_hits, key=len)

    token_norm = normalize_condition_key(token)
    if token_norm:
        exact_norm = [name for name in names if normalize_condition_key(name) == token_norm]
        if len(exact_norm) == 1:
            return exact_norm[0]
        if exact_norm:
            return min(exact_norm, key=len)

    if not allow_partial:
        return None

    if len(token_norm) < MIN_PARTIAL_MATCH_LENGTH:
        return None

    candidates = sorted(
        {name for name in names if token_lower in name.lower()}
        | {name for name in names if token_norm in normalize_condition_key(name)}
    )
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise AmbiguousConditionError(token, candidates)
    return None


def require_condition_name(
    query: str,
    registry: Optional[ConditionRegistry] = None,
) -> str:
    """Like :func:`resolve_condition_name` but raise if unmatched."""
    matched = resolve_condition_name(query, registry=registry)
    if matched is None:
        raise ValueError(f"No matching condition found for '{query}'")
    return matched


def is_euploid_name(query: str) -> bool:
    token = str(query or "").strip().lower()
    return bool(token) and token in {alias.lower() for alias in EUPLOID_ALIASES}


def canonical_condition_slug(
    query: str,
    registry: Optional[ConditionRegistry] = None,
) -> Optional[str]:
    """Strictly resolve a condition to its canonical id (the YAML file stem).

    Euploid controls return ``"euploid"``. Substring guesses are not used, and
    there is no default: an unknown name returns ``None``.
    """
    if is_euploid_name(query):
        return "euploid"
    registry = registry or load_condition_registry()
    display = resolve_condition_name(query, registry=registry, allow_partial=False)
    if display is None:
        return None
    return registry.stem_for(display)


def require_canonical_condition_slug(
    query: str,
    registry: Optional[ConditionRegistry] = None,
) -> str:
    """Like :func:`canonical_condition_slug` but raise ``ValueError`` if unmatched."""
    slug = canonical_condition_slug(query, registry=registry)
    if slug is None:
        raise ValueError(
            f"Unknown condition '{query}'. Use a catalogue name from /api/conditions."
        )
    return slug


def register_yaml_stem_alias(registry: ConditionRegistry, stem: str, display_name: str) -> None:
    """Record a YAML filename stem as an alias for ``display_name``."""
    if not stem or not display_name:
        return
    registry.add_alias(stem, display_name)
    registry.add_alias(stem.lower(), display_name)
    registry.set_stem(display_name, stem)
    slug = condition_slug(stem)
    if slug:
        registry.add_alias(slug, display_name)

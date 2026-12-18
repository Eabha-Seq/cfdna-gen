"""Sample identity keys for leakage checks.

A path regex is not enough. Two files leak when they share an accession, a
sample alias, or a woman key. Woman keys use the NIPD- prefix.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

ACCESSION_RE = re.compile(r"(?:[SED]RR|EGAR|EGAN|EGAS)\d+", re.IGNORECASE)
WOMAN_KEY_RE = re.compile(r"NIPD-\d+", re.IGNORECASE)


class LeakageError(AssertionError):
    """Calibration and held-out identities overlap."""


def parse_identifiers(text: str) -> dict[str, set[str]]:
    """Pull accessions and woman keys out of a free-text string."""
    return {
        "accession": {m.group(0).upper() for m in ACCESSION_RE.finditer(text)},
        "woman_key": {m.group(0).upper() for m in WOMAN_KEY_RE.finditer(text)},
    }


def identity_keys(row: Mapping[str, str]) -> dict[str, set[str]]:
    """Keys for one manifest row: accession, sample_alias, woman_key."""
    keys = {
        "accession": set(),
        "sample_alias": set(),
        "woman_key": set(),
    }
    alias = str(row.get("sample_alias") or "").strip()
    if alias:
        keys["sample_alias"].add(alias.casefold())
    blob = " ".join(str(row.get(field) or "") for field in ("accession", "sample_alias", "woman_key", "path"))
    found = parse_identifiers(blob)
    keys["accession"] |= found["accession"]
    keys["woman_key"] |= found["woman_key"]
    explicit_woman = str(row.get("woman_key") or "").strip()
    if explicit_woman:
        keys["woman_key"].add(explicit_woman.upper())
    explicit_acc = str(row.get("accession") or "").strip()
    if explicit_acc:
        keys["accession"].add(explicit_acc.upper())
    return keys


def assert_manifest_disjoint(
    fit_rows: Iterable[Mapping[str, str]],
    held_out_rows: Iterable[Mapping[str, str]],
) -> None:
    """Raise if any identity key is in both the fit set and the held-out set."""
    fit_keys = {"accession": set(), "sample_alias": set(), "woman_key": set()}
    held_keys = {"accession": set(), "sample_alias": set(), "woman_key": set()}
    for row in fit_rows:
        parsed = identity_keys(row)
        for name in fit_keys:
            fit_keys[name] |= parsed[name]
    for row in held_out_rows:
        parsed = identity_keys(row)
        for name in held_keys:
            held_keys[name] |= parsed[name]
    overlaps = []
    for name in fit_keys:
        hit = sorted(fit_keys[name] & held_keys[name])
        if hit:
            overlaps.append(f"{name}: {hit}")
    if overlaps:
        raise LeakageError("sample-id leakage: " + "; ".join(overlaps))

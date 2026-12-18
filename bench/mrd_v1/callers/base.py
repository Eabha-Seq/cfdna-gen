"""Strictly label-blind caller input contract for MRD Bench v1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bench.core.plan import Manifest


@dataclass(frozen=True)
class MRDCallerInput:
    """Strictly label-blind sample input passed to MRD benchmark callers.

    Exposes ONLY opaque ``sample_id`` and paths to blinded paired-end FASTQ
    files. All ground-truth fields (arm ID, tumor VAF, CHIP status, truth TSV,
    engine metadata) are intentionally excluded by construction.
    """

    sample_id: str
    r1_path: Path
    r2_path: Path


def _resolve_path(raw: str | None, work_root: Path) -> Path:
    if not raw:
        raise ValueError("Missing required blinded FASTQ artifact path")
    p = Path(raw)
    return p if p.is_absolute() else (work_root / p)


def build_blinded_inputs(
    manifest: Manifest,
    work_root: str | Path,
) -> list[MRDCallerInput]:
    """Project an MRD Bench v1 ``Manifest`` into strictly label-blind ``MRDCallerInput`` items."""
    root = Path(work_root)
    blinded: list[MRDCallerInput] = []
    for entry in manifest.samples:
        blinded.append(
            MRDCallerInput(
                sample_id=str(entry.sample_id),
                r1_path=_resolve_path(entry.artifacts.r1_path, root),
                r2_path=_resolve_path(entry.artifacts.r2_path, root),
            )
        )
    return blinded


__all__ = ["MRDCallerInput", "build_blinded_inputs"]

"""Label-blind caller input contract for Transplant Bench v1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bench.core.plan import Manifest


@dataclass(frozen=True)
class CallerInput:
    """Strictly label-blind sample input passed to transplant dd-cfDNA callers.

    Exposes ONLY opaque ``sample_id`` and blinded sequencing artifact paths
    (``r1_path``, ``r2_path``, ``bam_path``). Ground-truth dd-cfDNA fraction,
    arm ID, donor relatedness, organ, and truth/metadata paths are excluded by
    construction.
    """

    sample_id: str
    r1_path: Path | None = None
    r2_path: Path | None = None
    bam_path: Path | None = None


def _resolve_artifact_path(raw: str | None, work_root: Path) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    return work_root / path


def build_blinded_inputs(
    manifest: Manifest,
    work_root: str | Path,
) -> list[CallerInput]:
    """Project a benchmark ``Manifest`` into strictly label-blind ``CallerInput`` items."""
    root = Path(work_root)
    blinded: list[CallerInput] = []
    for entry in manifest.samples:
        artifacts = entry.artifacts
        blinded.append(
            CallerInput(
                sample_id=str(entry.sample_id),
                r1_path=_resolve_artifact_path(artifacts.r1_path, root),
                r2_path=_resolve_artifact_path(artifacts.r2_path, root),
                bam_path=_resolve_artifact_path(artifacts.bam_path, root),
            )
        )
    return blinded


__all__ = [
    "CallerInput",
    "build_blinded_inputs",
]

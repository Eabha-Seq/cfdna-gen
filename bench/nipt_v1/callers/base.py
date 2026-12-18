"""Label-blind caller input contract for NIPT Bench v1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bench.nipt_v1.schema import Manifest

VALID_ROLES = frozenset({"reference_panel", "test"})


@dataclass(frozen=True)
class CallerInput:
    """Strictly label-blind sample input passed to benchmark callers.

    Contains ONLY opaque ``sample_id``, ``role`` (``"reference_panel"`` or
    ``"test"``), and paths to blinded sequencing or bin-count artifacts.
    Ground-truth fields (condition, fetal fraction, truth/metadata paths) are
    intentionally excluded by construction.
    """

    sample_id: str
    role: str
    r1_path: Path | None = None
    r2_path: Path | None = None
    bam_path: Path | None = None
    wx_npz_path: Path | None = None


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
    """Project a benchmark ``Manifest`` into strictly label-blind ``CallerInput`` items.

    Resolves relative artifact paths against ``work_root`` and exposes ONLY
    ``sample_id``, ``role``, and blinded FASTQ/BAM/NPZ paths.
    """
    root = Path(work_root)
    blinded: list[CallerInput] = []
    for entry in manifest.samples:
        role = str(entry.role)
        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid sample role {role!r} for {entry.sample_id}; expected one of {sorted(VALID_ROLES)}"
            )
        artifacts = entry.artifacts
        blinded.append(
            CallerInput(
                sample_id=str(entry.sample_id),
                role=role,
                r1_path=_resolve_artifact_path(artifacts.r1_path, root),
                r2_path=_resolve_artifact_path(artifacts.r2_path, root),
                bam_path=_resolve_artifact_path(artifacts.bam_path, root),
                wx_npz_path=_resolve_artifact_path(artifacts.wx_npz_path, root),
            )
        )
    return blinded

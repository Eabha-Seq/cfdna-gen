"""Vertical-agnostic SHA-256 hashing, manifest verification, and determinism checks."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

from bench.core.plan import Manifest, load_manifest


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute lowercase hex SHA-256 of raw file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_gzip_content(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 of decompressed bytes (or raw bytes if uncompressed)."""
    p = Path(path)
    digest = hashlib.sha256()
    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def to_posix_rel(path: Path | str | None, root: Path | None = None) -> str | None:
    """Convert path to a deterministic POSIX string (relative to root when possible)."""
    if path is None:
        return None
    p = Path(path)
    if root is not None:
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def verify_manifest_checksums(
    manifest: Manifest | str | Path,
    *,
    work_root: str | Path,
    check_content_sha256: bool = True,
) -> dict[str, Any]:
    """Re-hash every generated artifact listed in ``manifest`` and verify SHA-256 integrity."""
    resolved_manifest = (
        manifest
        if hasattr(manifest, "samples")
        else load_manifest(manifest)
    )
    root = Path(work_root)
    checked = 0
    matched = 0
    mismatches: list[dict[str, Any]] = []
    skipped_planned = 0

    for entry in resolved_manifest.samples:
        if entry.status != "generated":
            skipped_planned += 1
            continue
        art = entry.artifacts
        pairs: list[tuple[str, str | None, str | None, bool]] = [
            ("r1_sha256", art.r1_path, art.r1_sha256, False),
            ("r2_sha256", art.r2_path, art.r2_sha256, False),
        ]
        if check_content_sha256:
            pairs.extend(
                [
                    ("r1_content_sha256", art.r1_path, art.r1_content_sha256, True),
                    ("r2_content_sha256", art.r2_path, art.r2_content_sha256, True),
                ]
            )
        if art.truth_path and art.truth_sha256:
            pairs.append(("truth_sha256", art.truth_path, art.truth_sha256, False))

        for field_name, rel_path, expected, decompress in pairs:
            if not rel_path or not expected:
                continue
            full_path = Path(rel_path) if Path(rel_path).is_absolute() else (root / rel_path)
            checked += 1
            if not full_path.is_file():
                mismatches.append(
                    {
                        "sample_id": entry.sample_id,
                        "field": field_name,
                        "path": str(full_path),
                        "error": "missing_file",
                    }
                )
                continue
            try:
                actual = sha256_gzip_content(full_path) if decompress else sha256_file(full_path)
            except Exception as exc:
                mismatches.append(
                    {
                        "sample_id": entry.sample_id,
                        "field": field_name,
                        "path": str(full_path),
                        "expected": expected,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if actual == expected:
                matched += 1
            else:
                mismatches.append(
                    {
                        "sample_id": entry.sample_id,
                        "field": field_name,
                        "path": str(full_path),
                        "expected": expected,
                        "actual": actual,
                    }
                )

    return {
        "ok": len(mismatches) == 0 and checked > 0,
        "checked_digests": checked,
        "matched_digests": matched,
        "skipped_planned_samples": skipped_planned,
        "mismatches": mismatches,
    }


def verify_sample_determinism(
    sample: Any,
    *,
    work_dir: str | Path,
    generate_fn: Callable[[Any, Path, int], Mapping[str, Any]],
    n_fragments_override: int | None = None,
) -> dict[str, Any]:
    """Generate one sample twice independently via ``generate_fn`` and verify SHA-256 identity.

    ``generate_fn(sample, run_dir, n_fragments)`` must return a mapping containing
    at least ``"r1_path"`` (and optionally ``"r2_path"``).
    """
    root = Path(work_dir)
    n_frags = int(n_fragments_override) if n_fragments_override is not None else int(sample.n_fragments)
    digests: list[dict[str, str | None]] = []

    for run_idx in (1, 2):
        run_dir = root / f"det_run_{run_idx}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        stats = generate_fn(sample, run_dir, n_frags)
        r1 = Path(stats["r1_path"])
        r2_raw = stats.get("r2_path")
        r2 = Path(r2_raw) if r2_raw else None
        digests.append(
            {
                "r1_sha256": sha256_file(r1),
                "r2_sha256": sha256_file(r2) if r2 is not None else None,
                "r1_content_sha256": sha256_gzip_content(r1),
                "r2_content_sha256": sha256_gzip_content(r2) if r2 is not None else None,
            }
        )

    return {
        "sample_id": sample.sample_id,
        "seed": sample.seed,
        "n_fragments": n_frags,
        "byte_identical": digests[0] == digests[1],
        "run1": digests[0],
        "run2": digests[1],
    }

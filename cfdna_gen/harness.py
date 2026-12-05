"""Pre-run guards, provenance, and the explicit BAM deletion step.

A run refuses to start unless the worktree is clean, the preregistration
commit is an ancestor of HEAD, and the preregistration timestamp is earlier
than the run. Paths recorded from here on are relative to the repository.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from ._version import __version__

RUN_OUTPUTS = ("features.json", "nulls.json", "coverage.npz")


class HarnessRefusal(RuntimeError):
    """The harness refused to start or to delete files."""


def _git(repo: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )


def assert_worktree_clean(repo: Path) -> None:
    """Refuse when ``git status --porcelain`` is not empty."""
    proc = _git(repo, ["status", "--porcelain"])
    if proc.returncode != 0:
        raise HarnessRefusal(f"git status failed: {proc.stderr.strip()}")
    if proc.stdout.strip():
        raise HarnessRefusal("worktree is not clean:\n" + proc.stdout)


def prereg_commit(repo: Path, prereg_path: Path) -> str:
    """Git sha of the commit that last changed the preregistration file."""
    rel = prereg_path.resolve().relative_to(Path(repo).resolve()).as_posix()
    proc = _git(repo, ["log", "-1", "--format=%H", "--", rel])
    if proc.returncode != 0:
        raise HarnessRefusal(f"git log failed for {rel}: {proc.stderr.strip()}")
    sha = proc.stdout.strip()
    if not sha:
        raise HarnessRefusal(f"preregistration file has no commit: {rel}")
    return sha


def assert_prereg_ancestor(repo: Path, prereg_path: Path, payload: Mapping[str, object]) -> str:
    """Return the preregistration sha when that commit is an ancestor of HEAD.

    A ``commit`` field in the preregistration is checked as written. Without
    that field, the commit is the last one on this branch that changed the file.
    """
    named = payload.get("commit")
    if isinstance(named, str) and named.strip():
        sha = named.strip()
    else:
        sha = prereg_commit(repo, prereg_path)
    proc = _git(repo, ["merge-base", "--is-ancestor", sha, "HEAD"])
    if proc.returncode != 0:
        raise HarnessRefusal(f"preregistration commit {sha} is not an ancestor of HEAD")
    return sha


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp. A timezone is required."""
    text = value.strip().replace("Z", "+00:00")
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError as exc:
        raise HarnessRefusal(f"preregistration timestamp is not ISO-8601: {value}") from exc
    if stamp.tzinfo is None:
        raise HarnessRefusal("preregistration timestamp must include a timezone")
    return stamp


def assert_prereg_before_run(payload: Mapping[str, object], now: datetime) -> None:
    """Refuse when the preregistration timestamp is not strictly before ``now``."""
    raw = payload.get("timestamp_utc")
    if not isinstance(raw, str) or not raw:
        raise HarnessRefusal("preregistration is missing timestamp_utc")
    if now.tzinfo is None:
        raise HarnessRefusal("run start must include a timezone")
    stamp = parse_timestamp(raw)
    if stamp >= now:
        raise HarnessRefusal(
            f"preregistration timestamp {stamp.isoformat()} is not before the run start {now.isoformat()}"
        )


def prepare_run(repo: Path, prereg_path: Path, now: datetime | None = None) -> dict[str, object]:
    """Run the three start-up guards. Raise :class:`HarnessRefusal` on failure."""
    assert_worktree_clean(repo)
    payload = json.loads(Path(prereg_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise HarnessRefusal("preregistration JSON must be an object")
    sha = assert_prereg_ancestor(repo, prereg_path, payload)
    moment = now if now is not None else datetime.now(timezone.utc)
    assert_prereg_before_run(payload, moment)
    return {"prereg_sha": sha, "prereg": payload, "started_at": moment.isoformat()}


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_relative(path: Path, repo: Path) -> str:
    """Return a posix path relative to ``repo``, or refuse."""
    try:
        return Path(path).resolve().relative_to(Path(repo).resolve()).as_posix()
    except ValueError as exc:
        raise HarnessRefusal(f"refusing to record a path outside the repo: {path}") from exc


def package_versions() -> dict[str, str | None]:
    """Versions recorded on every results file."""
    versions: dict[str, str | None] = {"cfdna-gen": __version__}
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except ImportError:
        versions["numpy"] = None
    try:
        import torch

        versions["torch"] = torch.__version__
    except ImportError:
        versions["torch"] = None
    return versions


def engine_git_sha(repo: Path) -> str:
    """``git rev-parse HEAD`` for the engine repository."""
    proc = _git(repo, ["rev-parse", "HEAD"])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise HarnessRefusal(f"git rev-parse failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def build_results_record(
    *,
    repo: Path,
    profile_path: Path,
    split_manifest_path: Path,
    prereg_sha: str,
    command_line: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, object]:
    """Assemble the provenance block required on every results JSON."""
    record: dict[str, object] = {
        "engine_git_sha": engine_git_sha(repo),
        "profile_sha256": sha256_file(profile_path),
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "prereg_sha": str(prereg_sha),
        "command_line": [str(part) for part in command_line],
        "package_versions": package_versions(),
        "seeds": [int(seed) for seed in seeds],
    }
    required = (
        "engine_git_sha",
        "profile_sha256",
        "split_manifest_sha256",
        "prereg_sha",
        "command_line",
        "package_versions",
        "seeds",
    )
    missing = [key for key in required if record.get(key) in (None, "", [])]
    if missing:
        raise HarnessRefusal("results record is missing: " + ", ".join(missing))
    return record


def delete_bams_after_outputs(run_dir: Path, bams: Sequence[Path]) -> list[str]:
    """Delete BAMs only after features, nulls, and coverage npz exist.

    This is the only deletion step. Nothing else removes those files.
    """
    run_dir = Path(run_dir)
    missing = [name for name in RUN_OUTPUTS if not (run_dir / name).is_file()]
    if missing:
        raise HarnessRefusal(
            "refusing to delete BAMs before the run outputs exist: " + ", ".join(missing)
        )
    removed: list[str] = []
    for bam in bams:
        path = Path(bam)
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed

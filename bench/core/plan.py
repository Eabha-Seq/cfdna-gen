"""Vertical-agnostic deterministic benchmark planning, dataclasses, and JSON I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence, TypeVar


def canonical_json_dumps(payload: Any) -> str:
    """Deterministic pretty JSON serialization with trailing newline."""
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


@dataclass
class ArmSpec:
    """Vertical-agnostic definition of one benchmark condition / mixture arm."""

    arm_id: str
    label: str
    condition: str
    generator_condition: str
    role: str
    n_replicates: int
    description: str = ""
    fraction: float = 0.0
    target: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArmSpec":
        target = data.get("target")
        if target is None and data.get("affected_chromosome") is not None:
            target = str(data["affected_chromosome"])
        fraction = data.get("fraction")
        if fraction is None:
            fraction = data.get("fetal_fraction", 0.0)
        return cls(
            arm_id=str(data["arm_id"]),
            label=str(data["label"]),
            condition=str(data["condition"]),
            generator_condition=str(data["generator_condition"]),
            role=str(data["role"]),
            n_replicates=int(data["n_replicates"]),
            description=str(data.get("description", "")),
            fraction=float(fraction),
            target=None if target is None else str(target),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class SampleArtifacts:
    """Paths and SHA-256 checksums for one generated sample."""

    r1_path: str | None = None
    r2_path: str | None = None
    r1_sha256: str | None = None
    r2_sha256: str | None = None
    r1_content_sha256: str | None = None
    r2_content_sha256: str | None = None
    r1_bytes: int | None = None
    r2_bytes: int | None = None
    truth_path: str | None = None
    truth_sha256: str | None = None
    engine_metadata_path: str | None = None
    bam_path: str | None = None
    bam_sha256: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SampleArtifacts":
        if not data:
            return cls()
        return cls(
            r1_path=data.get("r1_path"),
            r2_path=data.get("r2_path"),
            r1_sha256=data.get("r1_sha256"),
            r2_sha256=data.get("r2_sha256"),
            r1_content_sha256=data.get("r1_content_sha256"),
            r2_content_sha256=data.get("r2_content_sha256"),
            r1_bytes=data.get("r1_bytes"),
            r2_bytes=data.get("r2_bytes"),
            truth_path=data.get("truth_path"),
            truth_sha256=data.get("truth_sha256"),
            engine_metadata_path=data.get("engine_metadata_path"),
            bam_path=data.get("bam_path"),
            bam_sha256=data.get("bam_sha256"),
            extras=dict(data.get("extras") or {}),
        )


@dataclass
class SampleEntry:
    """One deterministic sample slot in a benchmark manifest."""

    sample_id: str
    slot_index: int
    arm_id: str
    role: str
    condition: str
    generator_condition: str
    n_fragments: int
    seed: int
    replicate_index: int
    fraction: float = 0.0
    target: str | None = None
    status: str = "planned"
    leak_check_passed: bool | None = None
    artifacts: SampleArtifacts = field(default_factory=SampleArtifacts)
    qc: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["artifacts"] = self.artifacts.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SampleEntry":
        target = data.get("target")
        if target is None and data.get("affected_chromosome") is not None:
            target = str(data["affected_chromosome"])
        fraction = data.get("fraction")
        if fraction is None:
            fraction = data.get("fetal_fraction", 0.0)
        return cls(
            sample_id=str(data["sample_id"]),
            slot_index=int(data["slot_index"]),
            arm_id=str(data["arm_id"]),
            role=str(data["role"]),
            condition=str(data["condition"]),
            generator_condition=str(data["generator_condition"]),
            n_fragments=int(data["n_fragments"]),
            seed=int(data["seed"]),
            replicate_index=int(data["replicate_index"]),
            fraction=float(fraction),
            target=None if target is None else str(target),
            status=str(data.get("status", "planned")),
            leak_check_passed=data.get("leak_check_passed"),
            artifacts=SampleArtifacts.from_dict(data.get("artifacts")),
            qc=data.get("qc"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Manifest:
    """Top-level vertical-agnostic benchmark manifest."""

    schema_version: str
    benchmark_version: str
    run_mode: str
    created_at_utc: str
    plan_rng_seed: int
    id_prefix: str
    generator: dict[str, Any]
    arms: list[Any]
    counts: dict[str, int]
    leak_check_summary: dict[str, Any]
    samples: list[Any]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "benchmark_version": self.benchmark_version,
            "run_mode": self.run_mode,
            "created_at_utc": self.created_at_utc,
            "plan_rng_seed": self.plan_rng_seed,
            "id_prefix": self.id_prefix,
            "generator": dict(self.generator),
            "arms": [a.to_dict() for a in self.arms],
            "counts": dict(self.counts),
            "leak_check_summary": dict(self.leak_check_summary),
            "notes": list(self.notes),
            "samples": [s.to_dict() for s in self.samples],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Manifest":
        return cls(
            schema_version=str(data["schema_version"]),
            benchmark_version=str(data["benchmark_version"]),
            run_mode=str(data["run_mode"]),
            created_at_utc=str(data["created_at_utc"]),
            plan_rng_seed=int(data["plan_rng_seed"]),
            id_prefix=str(data["id_prefix"]),
            generator=dict(data["generator"]),
            arms=[ArmSpec.from_dict(a) for a in data["arms"]],
            counts={str(k): int(v) for k, v in data["counts"].items()},
            leak_check_summary=dict(data.get("leak_check_summary") or {}),
            samples=[SampleEntry.from_dict(s) for s in data["samples"]],
            notes=[str(x) for x in data.get("notes", [])],
        )


_ManifestT = TypeVar("_ManifestT", bound=Manifest)


def save_manifest(manifest: Any, path: str | Path) -> Path:
    """Serialize a benchmark manifest to canonical JSON on disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(canonical_json_dumps(manifest.to_dict()), encoding="utf-8")
    return dest


def load_manifest(
    path: str | Path,
    manifest_cls: type[_ManifestT] = Manifest,  # type: ignore[assignment]
) -> _ManifestT:
    """Load a benchmark manifest JSON file into ``manifest_cls``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return manifest_cls.from_dict(data)


def draw_unique_seeds(
    rng: random.Random,
    count: int,
    *,
    seen: set[int] | None = None,
) -> list[int]:
    """Draw ``count`` unique 31-bit positive integer seeds from ``rng``."""
    seeds: list[int] = []
    used: set[int] = set(seen) if seen is not None else set()
    while len(seeds) < count:
        candidate = rng.randint(1, (1 << 31) - 1)
        if candidate not in used:
            used.add(candidate)
            seeds.append(candidate)
    return seeds


def expand_and_shuffle_arms(
    arms: Sequence[ArmSpec],
    *,
    plan_rng_seed: int,
    id_prefix: str,
    n_fragments: int,
    base_cap_by_arm: Mapping[str, int] | None = None,
) -> list[SampleEntry]:
    """Expand arms into shuffled blinded slots with optional resume-compatible appending.

    Any replicates of an arm exceeding ``base_cap_by_arm[arm.arm_id]`` are appended
    in order after the shuffled base core and assigned seeds from the continuation of
    the same RNG stream, preserving exact IDs and seeds of the base core for
    ``--resume`` compatibility.
    """
    caps = dict(base_cap_by_arm or {})
    base_slots: list[dict[str, Any]] = []
    extra_slots: list[dict[str, Any]] = []

    for arm in arms:
        cap = caps.get(arm.arm_id)
        for rep_idx in range(1, arm.n_replicates + 1):
            slot = {
                "arm_id": arm.arm_id,
                "role": arm.role,
                "condition": arm.condition,
                "generator_condition": arm.generator_condition,
                "target": arm.target,
                "fraction": float(arm.fraction),
                "replicate_index": rep_idx,
                "metadata": dict(arm.metadata),
            }
            if cap is not None and rep_idx > int(cap):
                extra_slots.append(slot)
            else:
                base_slots.append(slot)

    rng = random.Random(int(plan_rng_seed))
    rng.shuffle(base_slots)
    base_seeds = draw_unique_seeds(rng, len(base_slots))
    extra_seeds = draw_unique_seeds(rng, len(extra_slots), seen=set(base_seeds))

    raw_slots = base_slots + extra_slots
    seeds = base_seeds + extra_seeds

    samples: list[SampleEntry] = []
    for slot_index, (raw, seed) in enumerate(zip(raw_slots, seeds), start=1):
        sample_id = f"{id_prefix}-{slot_index:04d}"
        samples.append(
            SampleEntry(
                sample_id=sample_id,
                slot_index=slot_index,
                arm_id=raw["arm_id"],
                role=raw["role"],
                condition=raw["condition"],
                generator_condition=raw["generator_condition"],
                n_fragments=int(n_fragments),
                seed=int(seed),
                replicate_index=int(raw["replicate_index"]),
                fraction=float(raw["fraction"]),
                target=raw["target"],
                status="planned",
                leak_check_passed=None,
                artifacts=SampleArtifacts(),
                qc=None,
                metadata=raw["metadata"],
            )
        )
    return samples

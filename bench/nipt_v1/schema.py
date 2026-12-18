"""Typed schemas, hashing, and deterministic JSON I/O for NIPT Bench v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

from bench.core.checksums import sha256_file, sha256_gzip_content, to_posix_rel
from bench.core.plan import (
    canonical_json_dumps,
    load_manifest as _core_load_manifest,
    save_manifest,
)
from bench.nipt_v1 import (
    BENCH_VERSION,
    CALLER_OUTPUT_SCHEMA_VERSION,
    SCHEMA_VERSION,
)


@dataclass
class ArmSpec:
    """Definition of one NIPT benchmark condition / fetal-fraction arm."""

    arm_id: str
    label: str
    condition: str  # "euploid", "T21", "T18", "T13"
    generator_condition: str  # "euploid", "Trisomy 21", "Trisomy 18", "Trisomy 13"
    affected_chromosome: str | None  # None, "21", "18", "13"
    fetal_fraction: float
    role: str  # "reference_panel" or "test"
    n_replicates: int
    description: str
    aligns_with_free_t21: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArmSpec":
        return cls(
            arm_id=str(data["arm_id"]),
            label=str(data["label"]),
            condition=str(data["condition"]),
            generator_condition=str(data["generator_condition"]),
            affected_chromosome=(
                None if data.get("affected_chromosome") is None else str(data["affected_chromosome"])
            ),
            fetal_fraction=float(data["fetal_fraction"]),
            role=str(data["role"]),
            n_replicates=int(data["n_replicates"]),
            description=str(data["description"]),
            aligns_with_free_t21=bool(data.get("aligns_with_free_t21", False)),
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
    wx_npz_path: str | None = None
    wx_npz_sha256: str | None = None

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
            wx_npz_path=data.get("wx_npz_path"),
            wx_npz_sha256=data.get("wx_npz_sha256"),
        )


@dataclass
class SampleEntry:
    """One deterministic sample slot in bench/nipt_v1/manifest.json."""

    sample_id: str
    slot_index: int
    arm_id: str
    role: str  # "reference_panel" or "test"
    condition: str  # "euploid", "T21", "T18", "T13"
    generator_condition: str
    affected_chromosome: str | None
    fetal_fraction: float
    n_fragments: int
    seed: int
    replicate_index: int
    aligns_with_free_t21: bool = False
    status: str = "planned"  # "planned" or "generated"
    leak_check_passed: bool | None = None
    artifacts: SampleArtifacts = field(default_factory=SampleArtifacts)
    qc: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["artifacts"] = self.artifacts.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SampleEntry":
        return cls(
            sample_id=str(data["sample_id"]),
            slot_index=int(data["slot_index"]),
            arm_id=str(data["arm_id"]),
            role=str(data["role"]),
            condition=str(data["condition"]),
            generator_condition=str(data["generator_condition"]),
            affected_chromosome=(
                None if data.get("affected_chromosome") is None else str(data["affected_chromosome"])
            ),
            fetal_fraction=float(data["fetal_fraction"]),
            n_fragments=int(data["n_fragments"]),
            seed=int(data["seed"]),
            replicate_index=int(data["replicate_index"]),
            aligns_with_free_t21=bool(data.get("aligns_with_free_t21", False)),
            status=str(data.get("status", "planned")),
            leak_check_passed=data.get("leak_check_passed"),
            artifacts=SampleArtifacts.from_dict(data.get("artifacts")),
            qc=data.get("qc"),
        )


@dataclass
class Manifest:
    """Top-level NIPT Bench v1 manifest."""

    schema_version: str
    benchmark_version: str
    run_mode: str  # "full_spec", "full", or "smoke"
    created_at_utc: str
    plan_rng_seed: int
    id_prefix: str
    generator: dict[str, Any]
    arms: list[ArmSpec]
    counts: dict[str, int]
    leak_check_summary: dict[str, Any]
    samples: list[SampleEntry]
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
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            benchmark_version=str(data.get("benchmark_version", BENCH_VERSION)),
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


def load_manifest(path: str | Path) -> Manifest:
    return _core_load_manifest(path, manifest_cls=Manifest)


@dataclass
class CallerPrediction:
    """Single sample prediction produced by a strictly label-blind caller."""

    sample_id: str
    caller: str
    call: str  # "euploid", "T21", "T18", "T13", "no_call"
    zscores: dict[str, float]
    target_z: dict[str, float | None]
    top_chrom: str | None
    top_z: float | None
    input_source: str
    runtime_seconds: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CallerPrediction":
        return cls(
            sample_id=str(data["sample_id"]),
            caller=str(data["caller"]),
            call=str(data["call"]),
            zscores={str(k): float(v) for k, v in (data.get("zscores") or {}).items()},
            target_z={
                str(k): (None if v is None else float(v))
                for k, v in (data.get("target_z") or {}).items()
            },
            top_chrom=None if data.get("top_chrom") is None else str(data["top_chrom"]),
            top_z=None if data.get("top_z") is None else float(data["top_z"]),
            input_source=str(data.get("input_source", "unknown")),
            runtime_seconds=(
                None if data.get("runtime_seconds") is None else float(data["runtime_seconds"])
            ),
            details=dict(data.get("details") or {}),
        )


@dataclass
class CallerRunOutput:
    """Machine-readable output of one caller evaluated across a benchmark run."""

    caller: str
    caller_version: str
    call_rule: str
    input_source: str
    reference_panel_ids: list[str]
    parameters: dict[str, Any]
    generated_at_utc: str
    predictions: list[CallerPrediction]
    schema_version: str = CALLER_OUTPUT_SCHEMA_VERSION
    status: str = "completed"  # "completed" or "unavailable"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "caller": self.caller,
            "caller_version": self.caller_version,
            "status": self.status,
            "call_rule": self.call_rule,
            "input_source": self.input_source,
            "reference_panel_ids": list(self.reference_panel_ids),
            "parameters": dict(self.parameters),
            "generated_at_utc": self.generated_at_utc,
            "notes": list(self.notes),
            "predictions": [p.to_dict() for p in self.predictions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CallerRunOutput":
        return cls(
            schema_version=str(data.get("schema_version", CALLER_OUTPUT_SCHEMA_VERSION)),
            caller=str(data["caller"]),
            caller_version=str(data.get("caller_version", "unknown")),
            status=str(data.get("status", "completed")),
            call_rule=str(data.get("call_rule", "")),
            input_source=str(data.get("input_source", "unknown")),
            reference_panel_ids=[str(x) for x in data.get("reference_panel_ids", [])],
            parameters=dict(data.get("parameters") or {}),
            generated_at_utc=str(data.get("generated_at_utc", "")),
            notes=[str(x) for x in data.get("notes", [])],
            predictions=[CallerPrediction.from_dict(p) for p in data.get("predictions", [])],
        )


def save_caller_output(output: CallerRunOutput, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(canonical_json_dumps(output.to_dict()), encoding="utf-8")
    return dest


def load_caller_output(path: str | Path) -> CallerRunOutput:
    return CallerRunOutput.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "ArmSpec",
    "CallerPrediction",
    "CallerRunOutput",
    "Manifest",
    "SampleArtifacts",
    "SampleEntry",
    "canonical_json_dumps",
    "load_caller_output",
    "load_manifest",
    "save_caller_output",
    "save_manifest",
    "sha256_file",
    "sha256_gzip_content",
    "to_posix_rel",
]

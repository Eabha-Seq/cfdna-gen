"""Typed schemas and JSON I/O for Transplant Bench v1 (reusing ``bench.core``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

from bench.core.checksums import sha256_file, sha256_gzip_content, to_posix_rel
from bench.core.plan import (
    ArmSpec,
    Manifest,
    SampleArtifacts,
    SampleEntry,
    canonical_json_dumps,
    load_manifest,
    save_manifest,
)
from bench.transplant_v1 import CALLER_OUTPUT_SCHEMA_VERSION


@dataclass
class TransplantCallerPrediction:
    """Single sample prediction produced by a strictly label-blind dd-cfDNA caller."""

    sample_id: str
    caller: str
    estimated_dd_cfdna: float
    se_dd_cfdna: float | None
    ci95_low: float | None
    ci95_high: float | None
    estimated_error_rate: float | None
    lrt_statistic: float | None
    call_050: str  # "positive" | "negative" | "no_call"
    call_100: str  # "positive" | "negative" | "no_call"
    n_loci_used: int
    n_hom_loci: int
    mean_site_depth: float
    input_source: str
    runtime_seconds: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransplantCallerPrediction":
        def _opt_float(key: str) -> float | None:
            v = data.get(key)
            return None if v is None else float(v)

        return cls(
            sample_id=str(data["sample_id"]),
            caller=str(data["caller"]),
            estimated_dd_cfdna=float(data["estimated_dd_cfdna"]),
            se_dd_cfdna=_opt_float("se_dd_cfdna"),
            ci95_low=_opt_float("ci95_low"),
            ci95_high=_opt_float("ci95_high"),
            estimated_error_rate=_opt_float("estimated_error_rate"),
            lrt_statistic=_opt_float("lrt_statistic"),
            call_050=str(data["call_050"]),
            call_100=str(data["call_100"]),
            n_loci_used=int(data.get("n_loci_used", 0)),
            n_hom_loci=int(data.get("n_hom_loci", 0)),
            mean_site_depth=float(data.get("mean_site_depth", 0.0)),
            input_source=str(data.get("input_source", "unknown")),
            runtime_seconds=_opt_float("runtime_seconds"),
            details=dict(data.get("details") or {}),
        )


@dataclass
class TransplantCallerRunOutput:
    """Machine-readable output of one dd-cfDNA caller across a benchmark run."""

    caller: str
    caller_version: str
    input_source: str
    parameters: dict[str, Any]
    generated_at_utc: str
    predictions: list[TransplantCallerPrediction]
    schema_version: str = CALLER_OUTPUT_SCHEMA_VERSION
    status: str = "completed"  # "completed" | "unavailable"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "caller": self.caller,
            "caller_version": self.caller_version,
            "status": self.status,
            "input_source": self.input_source,
            "parameters": dict(self.parameters),
            "generated_at_utc": self.generated_at_utc,
            "notes": list(self.notes),
            "predictions": [p.to_dict() for p in self.predictions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransplantCallerRunOutput":
        return cls(
            schema_version=str(data.get("schema_version", CALLER_OUTPUT_SCHEMA_VERSION)),
            caller=str(data["caller"]),
            caller_version=str(data.get("caller_version", "unknown")),
            status=str(data.get("status", "completed")),
            input_source=str(data.get("input_source", "unknown")),
            parameters=dict(data.get("parameters") or {}),
            generated_at_utc=str(data.get("generated_at_utc", "")),
            notes=[str(x) for x in data.get("notes", [])],
            predictions=[
                TransplantCallerPrediction.from_dict(p) for p in data.get("predictions", [])
            ],
        )


def save_caller_output(output: TransplantCallerRunOutput, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(canonical_json_dumps(output.to_dict()), encoding="utf-8")
    return dest


def load_caller_output(path: str | Path) -> TransplantCallerRunOutput:
    return TransplantCallerRunOutput.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "ArmSpec",
    "Manifest",
    "SampleArtifacts",
    "SampleEntry",
    "TransplantCallerPrediction",
    "TransplantCallerRunOutput",
    "canonical_json_dumps",
    "load_caller_output",
    "load_manifest",
    "save_caller_output",
    "save_manifest",
    "sha256_file",
    "sha256_gzip_content",
    "to_posix_rel",
]

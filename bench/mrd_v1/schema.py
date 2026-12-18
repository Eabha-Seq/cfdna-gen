"""Typed schemas for MRD Bench v1 built directly on ``bench.core``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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
from bench.mrd_v1 import CALLER_OUTPUT_SCHEMA_VERSION


@dataclass
class BackgroundErrorMetrics:
    """Empirical background error rates across raw reads, SSCS, and DCS."""

    raw_mismatches: int = 0
    raw_bases: int = 0
    raw_error_rate: float = 0.0
    sscs_mismatches: int = 0
    sscs_bases: int = 0
    sscs_error_rate: float = 0.0
    dcs_mismatches: int = 0
    dcs_bases: int = 0
    dcs_error_rate: float = 0.0
    sscs_oxog_mismatches: int = 0
    sscs_oxog_bases: int = 0
    sscs_oxog_rate: float = 0.0
    dcs_oxog_mismatches: int = 0
    dcs_oxog_bases: int = 0
    dcs_oxog_rate: float = 0.0
    sscs_deam_end_mismatches: int = 0
    sscs_deam_end_bases: int = 0
    sscs_deam_end_rate: float = 0.0
    sscs_deam_interior_mismatches: int = 0
    sscs_deam_interior_bases: int = 0
    sscs_deam_interior_rate: float = 0.0
    dcs_deam_end_mismatches: int = 0
    dcs_deam_end_bases: int = 0
    dcs_deam_end_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> BackgroundErrorMetrics:
        if not data:
            return cls()
        return cls(
            raw_mismatches=int(data.get("raw_mismatches", 0)),
            raw_bases=int(data.get("raw_bases", 0)),
            raw_error_rate=float(data.get("raw_error_rate", 0.0)),
            sscs_mismatches=int(data.get("sscs_mismatches", 0)),
            sscs_bases=int(data.get("sscs_bases", 0)),
            sscs_error_rate=float(data.get("sscs_error_rate", 0.0)),
            dcs_mismatches=int(data.get("dcs_mismatches", 0)),
            dcs_bases=int(data.get("dcs_bases", 0)),
            dcs_error_rate=float(data.get("dcs_error_rate", 0.0)),
            sscs_oxog_mismatches=int(data.get("sscs_oxog_mismatches", 0)),
            sscs_oxog_bases=int(data.get("sscs_oxog_bases", 0)),
            sscs_oxog_rate=float(data.get("sscs_oxog_rate", 0.0)),
            dcs_oxog_mismatches=int(data.get("dcs_oxog_mismatches", 0)),
            dcs_oxog_bases=int(data.get("dcs_oxog_bases", 0)),
            dcs_oxog_rate=float(data.get("dcs_oxog_rate", 0.0)),
            sscs_deam_end_mismatches=int(data.get("sscs_deam_end_mismatches", 0)),
            sscs_deam_end_bases=int(data.get("sscs_deam_end_bases", 0)),
            sscs_deam_end_rate=float(data.get("sscs_deam_end_rate", 0.0)),
            sscs_deam_interior_mismatches=int(data.get("sscs_deam_interior_mismatches", 0)),
            sscs_deam_interior_bases=int(data.get("sscs_deam_interior_bases", 0)),
            sscs_deam_interior_rate=float(data.get("sscs_deam_interior_rate", 0.0)),
            dcs_deam_end_mismatches=int(data.get("dcs_deam_end_mismatches", 0)),
            dcs_deam_end_bases=int(data.get("dcs_deam_end_bases", 0)),
            dcs_deam_end_rate=float(data.get("dcs_deam_end_rate", 0.0)),
        )


@dataclass
class VariantCall:
    """Label-blind variant support & filter call at one panel locus."""

    variant_id: str
    chrom: str
    pos0: int
    ref: str
    alt: str
    gene: str
    variant_type: str
    called_somatic: bool
    filter_status: str  # PASS | CHIP_GENE_FILTERED | CHIP_LENGTH_FILTERED | LOW_DCS_SUPPORT | LOW_DEPTH
    raw_alt_count: int = 0
    raw_depth: int = 0
    sscs_alt_count: int = 0
    sscs_depth: int = 0
    dcs_alt_count: int = 0
    dcs_depth: int = 0
    dcs_vaf: float = 0.0
    alt_mean_frag_len: float | None = None
    ref_mean_frag_len: float | None = None
    frag_len_delta_bp: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VariantCall:
        return cls(
            variant_id=str(data["variant_id"]),
            chrom=str(data["chrom"]),
            pos0=int(data["pos0"]),
            ref=str(data["ref"]),
            alt=str(data["alt"]),
            gene=str(data.get("gene", "")),
            variant_type=str(data.get("variant_type", "SNV")),
            called_somatic=bool(data.get("called_somatic", False)),
            filter_status=str(data.get("filter_status", "LOW_DCS_SUPPORT")),
            raw_alt_count=int(data.get("raw_alt_count", 0)),
            raw_depth=int(data.get("raw_depth", 0)),
            sscs_alt_count=int(data.get("sscs_alt_count", 0)),
            sscs_depth=int(data.get("sscs_depth", 0)),
            dcs_alt_count=int(data.get("dcs_alt_count", 0)),
            dcs_depth=int(data.get("dcs_depth", 0)),
            dcs_vaf=float(data.get("dcs_vaf", 0.0)),
            alt_mean_frag_len=(
                None if data.get("alt_mean_frag_len") is None else float(data["alt_mean_frag_len"])
            ),
            ref_mean_frag_len=(
                None if data.get("ref_mean_frag_len") is None else float(data["ref_mean_frag_len"])
            ),
            frag_len_delta_bp=(
                None if data.get("frag_len_delta_bp") is None else float(data["frag_len_delta_bp"])
            ),
        )


@dataclass
class MRDCallerPrediction:
    """Single sample prediction produced by a strictly label-blind MRD caller."""

    sample_id: str
    caller: str
    mrd_call: str  # "MRD_POSITIVE" | "MRD_NEGATIVE" | "NO_CALL"
    n_somatic_calls: int
    n_chip_filtered: int
    max_somatic_vaf: float
    mean_somatic_vaf: float
    n_raw_read_pairs: int
    n_mapped_pairs: int
    n_sscs_families: int
    n_dcs_families: int
    duplex_recovery_rate: float
    background_error: BackgroundErrorMetrics = field(default_factory=BackgroundErrorMetrics)
    variant_calls: list[VariantCall] = field(default_factory=list)
    input_source: str = "blinded_fastq_duplex"
    runtime_seconds: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["background_error"] = self.background_error.to_dict()
        d["variant_calls"] = [v.to_dict() for v in self.variant_calls]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MRDCallerPrediction:
        return cls(
            sample_id=str(data["sample_id"]),
            caller=str(data["caller"]),
            mrd_call=str(data["mrd_call"]),
            n_somatic_calls=int(data.get("n_somatic_calls", 0)),
            n_chip_filtered=int(data.get("n_chip_filtered", 0)),
            max_somatic_vaf=float(data.get("max_somatic_vaf", 0.0)),
            mean_somatic_vaf=float(data.get("mean_somatic_vaf", 0.0)),
            n_raw_read_pairs=int(data.get("n_raw_read_pairs", 0)),
            n_mapped_pairs=int(data.get("n_mapped_pairs", 0)),
            n_sscs_families=int(data.get("n_sscs_families", 0)),
            n_dcs_families=int(data.get("n_dcs_families", 0)),
            duplex_recovery_rate=float(data.get("duplex_recovery_rate", 0.0)),
            background_error=BackgroundErrorMetrics.from_dict(data.get("background_error")),
            variant_calls=[VariantCall.from_dict(v) for v in data.get("variant_calls", [])],
            input_source=str(data.get("input_source", "blinded_fastq_duplex")),
            runtime_seconds=(
                None if data.get("runtime_seconds") is None else float(data["runtime_seconds"])
            ),
            details=dict(data.get("details") or {}),
        )


@dataclass
class MRDCallerRunOutput:
    """Machine-readable output of one MRD caller across a benchmark run."""

    caller: str
    caller_version: str
    call_rule: str
    input_source: str
    parameters: dict[str, Any]
    generated_at_utc: str
    predictions: list[MRDCallerPrediction]
    schema_version: str = CALLER_OUTPUT_SCHEMA_VERSION
    status: str = "completed"  # "completed" | "unavailable"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "caller": self.caller,
            "caller_version": self.caller_version,
            "status": self.status,
            "call_rule": self.call_rule,
            "input_source": self.input_source,
            "parameters": dict(self.parameters),
            "generated_at_utc": self.generated_at_utc,
            "notes": list(self.notes),
            "predictions": [p.to_dict() for p in self.predictions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MRDCallerRunOutput:
        return cls(
            schema_version=str(data.get("schema_version", CALLER_OUTPUT_SCHEMA_VERSION)),
            caller=str(data["caller"]),
            caller_version=str(data.get("caller_version", "unknown")),
            status=str(data.get("status", "completed")),
            call_rule=str(data.get("call_rule", "")),
            input_source=str(data.get("input_source", "unknown")),
            parameters=dict(data.get("parameters") or {}),
            generated_at_utc=str(data.get("generated_at_utc", "")),
            notes=[str(x) for x in data.get("notes", [])],
            predictions=[MRDCallerPrediction.from_dict(p) for p in data.get("predictions", [])],
        )


def save_caller_output(output: MRDCallerRunOutput, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(canonical_json_dumps(output.to_dict()), encoding="utf-8")
    return dest


def load_caller_output(path: str | Path) -> MRDCallerRunOutput:
    return MRDCallerRunOutput.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "ArmSpec",
    "BackgroundErrorMetrics",
    "Manifest",
    "MRDCallerPrediction",
    "MRDCallerRunOutput",
    "SampleArtifacts",
    "SampleEntry",
    "VariantCall",
    "canonical_json_dumps",
    "load_caller_output",
    "load_manifest",
    "save_caller_output",
    "save_manifest",
    "sha256_file",
    "sha256_gzip_content",
    "to_posix_rel",
]

"""Deterministic 100-sample dataset matrix & manifest builder for NIPT Bench v1.

Locks every arm, sample ID, role, condition, fetal fraction, and unique RNG seed
from ``PLAN_RNG_SEED = 20261217`` so external bioinformaticians reproduce the
exact truth-set layout byte for byte.

Preserves exact slot IDs and RNG seeds for the original 60-sample core
(``NB1-0001``..``NB1-0060``, including all 40 shuffled blinded test samples)
and deterministically appends the expanded euploid reference panel replicates
21..60 as ``NB1-0061``..``NB1-0100`` from the same RNG stream for ``--resume``
compatibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
from typing import Any

from bench.core.plan import ArmSpec as CoreArmSpec, expand_and_shuffle_arms
from bench.nipt_v1 import (
    BENCH_VERSION,
    CFDNA_GEN_PIN_COMMIT,
    CFDNA_GEN_PIN_VERSION,
    DEFAULT_BIN_SIZE,
    ENABLE_LATENTS,
    ENGINE_NAME,
    FACTORY_NAME,
    FULL_DEPTH,
    GRCH38_FILENAME,
    GRCH38_PUBLISHED_SHA256,
    GRCH38_PUBLISHED_URL,
    GRCH38_RELATIVE_PATH,
    ID_PREFIX,
    PAIRED_END,
    PLAN_RNG_SEED,
    PRESET_NAME,
    PROFILE_NAME,
    READ_LENGTH,
    SCHEMA_VERSION,
    SMOKE_DEPTH,
)
from bench.nipt_v1.schema import ArmSpec, Manifest, SampleArtifacts, SampleEntry


BASE_REF_PANEL_REPLICATES = 20
FULL_REF_PANEL_REPLICATES = 60


def full_clinical_arms() -> list[ArmSpec]:
    """Canonical 100-sample NIPT Bench v1 clinical validation matrix.

    - 60 euploid reference panel (8% FF)
    - 10 euploid negative controls (8% FF)
    - 5 T21 standard (10% FF)
    - 5 T21 Free-T21-aligned (8% FF; replicate 1 matches Free T21 spec)
    - 5 T21 low fetal fraction (4% FF)
    - 5 T21 sensitivity floor (2% FF)
    - 5 T18 standard (8% FF; trisomy_18.yaml)
    - 5 T13 standard (8% FF; trisomy_13.yaml)
    """
    return [
        ArmSpec(
            arm_id="euploid_ref_panel",
            label="Euploid Reference Panel (8% FF)",
            condition="euploid",
            generator_condition="euploid",
            affected_chromosome=None,
            fetal_fraction=0.08,
            role="reference_panel",
            n_replicates=FULL_REF_PANEL_REPLICATES,
            description="Euploid reference panel used to build baseline & WisecondorX normal references.",
        ),
        ArmSpec(
            arm_id="euploid_ctrl",
            label="Euploid Negative Control (8% FF)",
            condition="euploid",
            generator_condition="euploid",
            affected_chromosome=None,
            fetal_fraction=0.08,
            role="test",
            n_replicates=10,
            description="Blinded negative controls for specificity and false-positive rate evaluation.",
        ),
        ArmSpec(
            arm_id="T21_ff10",
            label="Trisomy 21 Standard (10% FF)",
            condition="T21",
            generator_condition="Trisomy 21",
            affected_chromosome="21",
            fetal_fraction=0.10,
            role="test",
            n_replicates=5,
            description="Standard-FF Trisomy 21 arm matching scripts/smoke_v26_grch38.py default FF.",
        ),
        ArmSpec(
            arm_id="T21_ff08",
            label="Trisomy 21 Free-Sample Match (8% FF)",
            condition="T21",
            generator_condition="Trisomy 21",
            affected_chromosome="21",
            fetal_fraction=0.08,
            role="test",
            n_replicates=5,
            description=(
                "Trisomy 21 at 8% FF, 4M PE150 pairs - replicate 1 aligns with the "
                "EabhaSeq 4M-pair GRCh38 Free T21 sample specification."
            ),
            aligns_with_free_t21=True,
        ),
        ArmSpec(
            arm_id="T21_ff04",
            label="Trisomy 21 Low FF (4% FF)",
            condition="T21",
            generator_condition="Trisomy 21",
            affected_chromosome="21",
            fetal_fraction=0.04,
            role="test",
            n_replicates=5,
            description="Low fetal-fraction clinical boundary (4% FF) sensitivity test.",
        ),
        ArmSpec(
            arm_id="T21_ff02",
            label="Trisomy 21 Sensitivity Floor (2% FF)",
            condition="T21",
            generator_condition="Trisomy 21",
            affected_chromosome="21",
            fetal_fraction=0.02,
            role="test",
            n_replicates=5,
            description="Ultra-low fetal-fraction limit-of-detection sweep (2% FF).",
        ),
        ArmSpec(
            arm_id="T18_ff08",
            label="Trisomy 18 Standard (8% FF)",
            condition="T18",
            generator_condition="Trisomy 18",
            affected_chromosome="18",
            fetal_fraction=0.08,
            role="test",
            n_replicates=5,
            description="Trisomy 18 (Edwards syndrome) at 8% FF.",
        ),
        ArmSpec(
            arm_id="T13_ff08",
            label="Trisomy 13 Standard (8% FF)",
            condition="T13",
            generator_condition="Trisomy 13",
            affected_chromosome="13",
            fetal_fraction=0.08,
            role="test",
            n_replicates=5,
            description="Trisomy 13 (Patau syndrome) at 8% FF.",
        ),
    ]


def smoke_arms() -> list[ArmSpec]:
    """Compact deterministic arm matrix covering every condition & FF tier for fast smoke tests.

    - 10 euploid reference panel (8% FF)
    - 3 euploid negative controls (8% FF)
    - 2 T21 @ 10%, 2 T21 @ 8% (Free-T21 aligned), 2 T21 @ 4%, 2 T21 @ 2%
    - 2 T18 @ 8%, 2 T13 @ 8%
    Total = 25 samples.
    """
    rep_map = {
        "euploid_ref_panel": 10,
        "euploid_ctrl": 3,
        "T21_ff10": 2,
        "T21_ff08": 2,
        "T21_ff04": 2,
        "T21_ff02": 2,
        "T18_ff08": 2,
        "T13_ff08": 2,
    }
    out: list[ArmSpec] = []
    for arm in full_clinical_arms():
        out.append(
            ArmSpec(
                arm_id=arm.arm_id,
                label=arm.label,
                condition=arm.condition,
                generator_condition=arm.generator_condition,
                affected_chromosome=arm.affected_chromosome,
                fetal_fraction=arm.fetal_fraction,
                role=arm.role,
                n_replicates=rep_map[arm.arm_id],
                description=arm.description,
                aligns_with_free_t21=arm.aligns_with_free_t21,
            )
        )
    return out


def _git_head(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unrecorded"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_manifest(
    *,
    mode: str = "full_spec",
    n_fragments: int | None = None,
    plan_rng_seed: int = PLAN_RNG_SEED,
    id_prefix: str = ID_PREFIX,
    backend: str = "cpu",
    workers: int = 1,
    chunk_size: int = 100_000,
    reference_path: str | None = None,
    reference_sha256: str | None = None,
    synthetic_genome: bool | None = None,
    created_at_utc: str | None = None,
    arms: list[ArmSpec] | None = None,
) -> Manifest:
    """Build a deterministic, seed-locked NIPT Bench v1 manifest.

    Args:
        mode: ``"full_spec"`` (canonical 100x4M GRCh38 plan prior to artifact generation),
            ``"full"`` (100x4M GRCh38 run), or ``"smoke"`` (25-sample reduced-depth smoke run).
    """
    if mode not in {"full_spec", "full", "smoke"}:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'full_spec', 'full', or 'smoke')")

    use_arms = arms if arms is not None else (smoke_arms() if mode == "smoke" else full_clinical_arms())
    depth = int(n_fragments) if n_fragments is not None else (SMOKE_DEPTH if mode == "smoke" else FULL_DEPTH)
    is_synthetic = (mode == "smoke") if synthetic_genome is None else bool(synthetic_genome)

    core_arms = [
        CoreArmSpec(
            arm_id=arm.arm_id,
            label=arm.label,
            condition=arm.condition,
            generator_condition=arm.generator_condition,
            role=arm.role,
            n_replicates=arm.n_replicates,
            description=arm.description,
            fraction=arm.fetal_fraction,
            target=arm.affected_chromosome,
            metadata={"aligns_with_free_t21": bool(arm.aligns_with_free_t21)},
        )
        for arm in use_arms
    ]

    core_samples = expand_and_shuffle_arms(
        core_arms,
        plan_rng_seed=plan_rng_seed,
        id_prefix=id_prefix,
        n_fragments=depth,
        base_cap_by_arm={"euploid_ref_panel": BASE_REF_PANEL_REPLICATES},
    )

    samples = [
        SampleEntry(
            sample_id=cs.sample_id,
            slot_index=cs.slot_index,
            arm_id=cs.arm_id,
            role=cs.role,
            condition=cs.condition,
            generator_condition=cs.generator_condition,
            affected_chromosome=cs.target,
            fetal_fraction=float(cs.fraction),
            n_fragments=cs.n_fragments,
            seed=cs.seed,
            replicate_index=cs.replicate_index,
            aligns_with_free_t21=bool(
                cs.metadata.get("aligns_with_free_t21", False) and cs.replicate_index == 1
            ),
            status="planned",
            leak_check_passed=None,
            artifacts=SampleArtifacts(),
            qc=None,
        )
        for cs in core_samples
    ]

    counts: dict[str, int] = {
        "total_samples": len(samples),
        "reference_panel": sum(1 for s in samples if s.role == "reference_panel"),
        "test_total": sum(1 for s in samples if s.role == "test"),
    }
    for arm in use_arms:
        counts[f"arm_{arm.arm_id}"] = sum(1 for s in samples if s.arm_id == arm.arm_id)

    ref_genome_label = "synthetic_human_96mb" if is_synthetic else (reference_path or GRCH38_RELATIVE_PATH)
    ref_sha = None if is_synthetic else (reference_sha256 or GRCH38_PUBLISHED_SHA256)

    generator_meta: dict[str, Any] = {
        "factory": FACTORY_NAME,
        "engine": ENGINE_NAME,
        "cfdna_gen_version": CFDNA_GEN_PIN_VERSION,
        "cfdna_gen_commit": CFDNA_GEN_PIN_COMMIT,
        "eabhaseq_commit": _git_head(_repo_root()),
        "preset": PRESET_NAME,
        "profile_name": PROFILE_NAME,
        "read_length": READ_LENGTH,
        "paired_end": PAIRED_END,
        "enable_latents": ENABLE_LATENTS,
        "coverage_pca": False,
        "bin_size": DEFAULT_BIN_SIZE,
        "backend": backend,
        "workers": int(workers),
        "chunk_size": int(chunk_size),
        "fragments_per_sample": depth,
        "reference_genome": ref_genome_label,
        "reference_filename": None if is_synthetic else GRCH38_FILENAME,
        "reference_sha256": ref_sha,
        "reference_url": None if is_synthetic else GRCH38_PUBLISHED_URL,
        "synthetic_genome": is_synthetic,
    }

    notes = [
        f"In silico synthetic benchmark generated with cfdna-gen v{CFDNA_GEN_PIN_VERSION} FastCfDNAEngine on the locked novaseq_pe150 preset.",
        "T18 (Trisomy 18) and T13 (Trisomy 13) are fully supported and included alongside euploid controls and the T21 fetal-fraction sweep (10%, 8%, 4%, 2%).",
        "Sample IDs (NB1-0001..NB1-NNNN) are seed-shuffled so filenames and read headers leak zero condition, role, or fetal-fraction metadata.",
    ]
    if is_synthetic:
        notes.append(
            "SMOKE MODE: generated on cfdna-gen's explicit 96 Mb synthetic genome at reduced depth for fast local verification; "
            "run bench/nipt_v1/docker/run_full_runpod.sh on GRCh38 for publication numbers."
        )

    timestamp = created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return Manifest(
        schema_version=SCHEMA_VERSION,
        benchmark_version=BENCH_VERSION,
        run_mode=mode,
        created_at_utc=timestamp,
        plan_rng_seed=int(plan_rng_seed),
        id_prefix=id_prefix,
        generator=generator_meta,
        arms=use_arms,
        counts=counts,
        leak_check_summary={
            "samples_checked": 0,
            "samples_passed": 0,
            "blinded_dir_passed": None,
            "all_passed": False,
        },
        samples=samples,
        notes=notes,
    )

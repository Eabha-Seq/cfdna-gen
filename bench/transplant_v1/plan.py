"""Deterministic dataset matrix & manifest builder for Transplant Bench v1.

Built directly on :mod:`bench.core.plan` with zero duplicated harness code.
Locks all 6 clinical arms, opaque sample IDs (``TB1-0001..TB1-NNNN``), and
unique 31-bit RNG seeds from ``PLAN_RNG_SEED = 20261218``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
from typing import Any, Sequence

from bench.core.plan import ArmSpec, Manifest, expand_and_shuffle_arms
from bench.transplant_v1 import (
    BENCH_VERSION,
    CFDNA_GEN_PIN_VERSION,
    DEFAULT_CAPTURE_DISPERSION_CV,
    DEFAULT_ON_TARGET_RATE,
    DEFAULT_ORGAN,
    ENABLE_LATENTS,
    ENGINE_NAME,
    FACTORY_NAME,
    FULL_DEPTH,
    ID_PREFIX,
    PAIRED_END,
    PANEL_N_SNPS,
    PLAN_RNG_SEED,
    PRESET_NAME,
    PROFILE_NAME,
    READ_LENGTH,
    SCHEMA_VERSION,
    SMOKE_DEPTH,
    THRESHOLD_BORDERLINE,
    THRESHOLD_REJECTION,
)
from cfdna_gen.domains.transplant.profiles import get_organ_preset

FULL_REPLICATES_PER_ARM = 10
SMOKE_REPLICATES_PER_ARM = 2


def full_clinical_arms(
    *,
    organ: str = DEFAULT_ORGAN,
    replicates_per_arm: int = FULL_REPLICATES_PER_ARM,
) -> list[ArmSpec]:
    """Canonical 6-arm Transplant Bench v1 clinical validation matrix."""
    preset = get_organ_preset(organ)
    n_rep = int(replicates_per_arm)
    return [
        ArmSpec(
            arm_id="healthy_000",
            label="Healthy Negative Control (0.00% dd-cfDNA)",
            condition="healthy",
            generator_condition=f"transplant_{preset.organ}_unrelated",
            role="test",
            n_replicates=n_rep,
            description="Zero-donor negative controls (0.00% dd-cfDNA) for specificity and error-floor calibration.",
            fraction=0.0000,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "unrelated",
                "dd_cfdna_fraction": 0.0000,
                "expected_positive_050": False,
                "expected_positive_100": False,
            },
        ),
        ArmSpec(
            arm_id="subclinical_015",
            label="Subclinical Ultra-Low LoD (0.15% dd-cfDNA)",
            condition="subclinical",
            generator_condition=f"transplant_{preset.organ}_unrelated",
            role="test",
            n_replicates=n_rep,
            description="Ultra-low limit-of-detection arm (0.15% dd-cfDNA, unrelated donor).",
            fraction=0.0015,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "unrelated",
                "dd_cfdna_fraction": 0.0015,
                "expected_positive_050": False,
                "expected_positive_100": False,
            },
        ),
        ArmSpec(
            arm_id="borderline_050",
            label="Clinical Boundary (0.50% dd-cfDNA)",
            condition="borderline",
            generator_condition=f"transplant_{preset.organ}_unrelated",
            role="test",
            n_replicates=n_rep,
            description="Clinical borderline threshold arm (0.50% dd-cfDNA, unrelated donor).",
            fraction=0.0050,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "unrelated",
                "dd_cfdna_fraction": 0.0050,
                "expected_positive_050": True,
                "expected_positive_100": False,
            },
        ),
        ArmSpec(
            arm_id="rejection_100",
            label="Standard Rejection Threshold (1.00% dd-cfDNA)",
            condition="rejection",
            generator_condition=f"transplant_{preset.organ}_unrelated",
            role="test",
            n_replicates=n_rep,
            description="Standard clinical rejection threshold (1.00% dd-cfDNA, unrelated donor).",
            fraction=0.0100,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "unrelated",
                "dd_cfdna_fraction": 0.0100,
                "expected_positive_050": True,
                "expected_positive_100": True,
            },
        ),
        ArmSpec(
            arm_id="rejection_300",
            label="Clear Rejection (3.00% dd-cfDNA)",
            condition="rejection",
            generator_condition=f"transplant_{preset.organ}_unrelated",
            role="test",
            n_replicates=n_rep,
            description="High-signal acute rejection arm (3.00% dd-cfDNA, unrelated donor).",
            fraction=0.0300,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "unrelated",
                "dd_cfdna_fraction": 0.0300,
                "expected_positive_050": True,
                "expected_positive_100": True,
            },
        ),
        ArmSpec(
            arm_id="related_ibd_100",
            label="Related Full-Sibling IBD Stress Test (1.00% dd-cfDNA)",
            condition="rejection_related_ibd",
            generator_condition=f"transplant_{preset.organ}_full_sibling",
            role="test",
            n_replicates=n_rep,
            description=(
                "Living-related full-sibling donor (25% IBD=0, 50% IBD=1, 25% IBD=2) at 1.00% dd-cfDNA "
                "to quantify downward bias in IBD-naive donor-free callers."
            ),
            fraction=0.0100,
            target=preset.organ,
            metadata={
                "organ": preset.organ,
                "relatedness": "full_sibling",
                "dd_cfdna_fraction": 0.0100,
                "expected_positive_050": True,
                "expected_positive_100": True,
            },
        ),
    ]


def smoke_arms(
    *,
    organ: str = DEFAULT_ORGAN,
    replicates_per_arm: int = SMOKE_REPLICATES_PER_ARM,
) -> list[ArmSpec]:
    """Compact 6-arm deterministic matrix (default 12 samples) for fast smoke verification."""
    return full_clinical_arms(organ=organ, replicates_per_arm=replicates_per_arm)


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
    organ: str = DEFAULT_ORGAN,
    n_fragments: int | None = None,
    plan_rng_seed: int = PLAN_RNG_SEED,
    id_prefix: str = ID_PREFIX,
    backend: str = "cpu",
    chunk_size: int = 100_000,
    on_target_rate: float = DEFAULT_ON_TARGET_RATE,
    capture_dispersion_cv: float = DEFAULT_CAPTURE_DISPERSION_CV,
    reference_path: str | None = None,
    synthetic_genome: bool | None = None,
    created_at_utc: str | None = None,
    arms: Sequence[ArmSpec] | None = None,
) -> Manifest:
    """Build a deterministic, seed-locked Transplant Bench v1 manifest."""
    if mode not in {"full_spec", "full", "smoke"}:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'full_spec', 'full', or 'smoke')")

    use_arms = (
        list(arms)
        if arms is not None
        else (smoke_arms(organ=organ) if mode == "smoke" else full_clinical_arms(organ=organ))
    )
    depth = int(n_fragments) if n_fragments is not None else (SMOKE_DEPTH if mode == "smoke" else FULL_DEPTH)
    is_synthetic = (mode == "smoke") if synthetic_genome is None else bool(synthetic_genome)

    samples = expand_and_shuffle_arms(
        use_arms,
        plan_rng_seed=plan_rng_seed,
        id_prefix=id_prefix,
        n_fragments=depth,
    )

    counts: dict[str, int] = {
        "total_samples": len(samples),
        "test_total": sum(1 for s in samples if s.role == "test"),
        "unrelated_total": sum(
            1 for s in samples if str(s.metadata.get("relatedness", "unrelated")) == "unrelated"
        ),
        "related_ibd_total": sum(
            1 for s in samples if str(s.metadata.get("relatedness", "unrelated")) != "unrelated"
        ),
    }
    for arm in use_arms:
        counts[f"arm_{arm.arm_id}"] = sum(1 for s in samples if s.arm_id == arm.arm_id)

    expected_on_target_depth = round((depth * float(on_target_rate)) / float(PANEL_N_SNPS), 1)
    preset = get_organ_preset(organ)

    generator_meta: dict[str, Any] = {
        "factory": FACTORY_NAME,
        "engine": ENGINE_NAME,
        "cfdna_gen_version": CFDNA_GEN_PIN_VERSION,
        "repo_commit": _git_head(_repo_root()),
        "preset": PRESET_NAME,
        "profile_name": PROFILE_NAME,
        "organ": preset.organ,
        "recipient_mode_bp": preset.recipient_mode_bp,
        "donor_mode_bp": preset.donor_mode_bp,
        "read_length": READ_LENGTH,
        "paired_end": PAIRED_END,
        "enable_latents": ENABLE_LATENTS,
        "backend": backend,
        "chunk_size": int(chunk_size),
        "fragments_per_sample": depth,
        "panel_n_snps": PANEL_N_SNPS,
        "panel_file": "config/transplant/snps_grch38_1k.tsv.gz",
        "on_target_rate": float(on_target_rate),
        "capture_dispersion_cv": float(capture_dispersion_cv),
        "expected_mean_on_target_depth": expected_on_target_depth,
        "borderline_threshold": THRESHOLD_BORDERLINE,
        "rejection_threshold": THRESHOLD_REJECTION,
        "reference_genome": "synthetic_human_16mb" if is_synthetic else (reference_path or "GRCh38_primary"),
        "synthetic_genome": is_synthetic,
    }

    notes = [
        (
            f"In silico synthetic transplant dd-cfDNA benchmark generated with cfdna-gen v{CFDNA_GEN_PIN_VERSION} "
            f"FastCfDNAEngine using targeted hybrid capture across {PANEL_N_SNPS:,} curated GRCh38 autosomal SNPs."
        ),
        (
            f"Sample IDs ({id_prefix}-0001..{id_prefix}-{len(samples):04d}) are seed-shuffled so filenames "
            "and Illumina-like read headers leak zero dd-cfDNA fraction, arm, organ, or relatedness metadata."
        ),
        (
            "Arm related_ibd_100 simulates 1.00% dd-cfDNA from a full-sibling donor (25% IBD=0, 50% IBD=1, 25% IBD=2) "
            "to benchmark downward estimation bias in IBD-naive donor-free callers."
        ),
    ]
    if is_synthetic:
        notes.append(
            "SMOKE MODE: generated on cfdna-gen's explicit 16 Mb synthetic genome at reduced targeted depth "
            "(~80x on-target across 1,000 SNPs) for fast local verification; run --mode full on GRCh38 for publication depth (~800x)."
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


__all__ = [
    "FULL_REPLICATES_PER_ARM",
    "SMOKE_REPLICATES_PER_ARM",
    "build_manifest",
    "full_clinical_arms",
    "smoke_arms",
]

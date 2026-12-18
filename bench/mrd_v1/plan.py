"""Deterministic dataset matrix & manifest builder for MRD Bench v1.

Built directly on ``bench.core.plan.expand_and_shuffle_arms`` (zero duplicated
harness code). Locks all 6 benchmark arms, opaque sample IDs (``MB1-0001..``),
unique 31-bit RNG seeds, and commercially clean 50-gene GRCh38 panel provenance.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.core.plan import ArmSpec, Manifest, expand_and_shuffle_arms
from bench.mrd_v1 import (
    BENCH_VERSION,
    CFDNA_GEN_VERSION,
    CHIP_YAML_REL,
    ENGINE_NAME,
    FACTORY_NAME,
    FGBIO_READ_STRUCTURE,
    FULL_MOLECULES,
    ID_PREFIX,
    PAIRED_END,
    PANEL_BED_REL,
    PLAN_RNG_SEED,
    PRESET_NAME,
    PROFILE_NAME,
    READ_LENGTH,
    SCHEMA_VERSION,
    SMOKE_MOLECULES,
    SOMATIC_TSV_REL,
    UMI_LENGTH,
    UMI_SPACER,
)

# Smoke mode tracks 8 diverse somatic hotspots (6 SNVs + 2 indels: 15-bp del, 4-bp ins)
# plus 6 CHIP confounders covering all 6 canonical/shared CHIP genes (DNMT3A, TET2,
# ASXL1, PPM1D, TP53, JAK2) so every biophysical phenomenon is exercised quickly.
SMOKE_SOMATIC_IDS: tuple[str, ...] = (
    "SOM_KRAS_G12D",
    "SOM_BRAF_V600E",
    "SOM_EGFR_L858R",
    "SOM_EGFR_EX19DEL",
    "SOM_PIK3CA_E545K",
    "SOM_TP53_R175H",
    "SOM_NRAS_Q61R",
    "SOM_NPM1_EX12INS4",
)

SMOKE_CHIP_IDS: tuple[str, ...] = (
    "CHIP_DNMT3A_R882H",
    "CHIP_TET2_Q1548X",
    "CHIP_ASXL1_G646WFS",
    "CHIP_PPM1D_R458X",
    "CHIP_TP53_R248W",
    "CHIP_JAK2_V617F",
)

# Realistic plasma CHIP VAF assignments inside [0.5%, 2.0%] for neg_chip_confounder
CHIP_CONFOUNDER_VAFS: dict[str, float] = {
    "CHIP_DNMT3A_R882H": 0.015,
    "CHIP_DNMT3A_R882C": 0.010,
    "CHIP_TET2_Q1548X": 0.012,
    "CHIP_TET2_FS_DEL2": 0.008,
    "CHIP_ASXL1_G646WFS": 0.010,
    "CHIP_PPM1D_R458X": 0.009,
    "CHIP_TP53_R248W": 0.014,
    "CHIP_JAK2_V617F": 0.018,
}


def full_mrd_arms() -> list[ArmSpec]:
    """Canonical 30-sample MRD Bench v1 clinical validation matrix (6 arms x 5 replicates)."""
    return [
        ArmSpec(
            arm_id="neg_clean",
            label="Clean Negative Control (0.0% ctDNA, no CHIP)",
            condition="MRD_NEGATIVE",
            generator_condition="neg_clean",
            role="test",
            n_replicates=5,
            description="Pure background error floor control (0.0% ctDNA, no CHIP confounders).",
            fraction=0.0,
            target=None,
            metadata={"tumor_vaf": 0.0, "has_chip": False},
        ),
        ArmSpec(
            arm_id="neg_chip_confounder",
            label="CHIP Confounder Negative Control (0.0% ctDNA + 0.5-2.0% CHIP)",
            condition="MRD_NEGATIVE",
            generator_condition="neg_chip_confounder",
            role="test",
            n_replicates=5,
            description=(
                "0.0% ctDNA with recurrent hematopoietic CHIP confounders "
                "(DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2) at 0.5%-2.0% VAF (~167 bp length)."
            ),
            fraction=0.0,
            target="CHIP",
            metadata={"tumor_vaf": 0.0, "has_chip": True, "chip_vaf_range": [0.005, 0.020]},
        ),
        ArmSpec(
            arm_id="mrd_vaf_100",
            label="MRD Positive (1.0% VAF ctDNA)",
            condition="MRD_POSITIVE",
            generator_condition="mrd_vaf_100",
            role="test",
            n_replicates=5,
            description="High-signal positive MRD arm at 1.0% target somatic VAF (~145 bp ctDNA).",
            fraction=0.01,
            target="somatic_panel",
            metadata={"tumor_vaf": 0.01, "has_chip": False},
        ),
        ArmSpec(
            arm_id="mrd_vaf_010",
            label="MRD Positive (0.1% VAF ctDNA)",
            condition="MRD_POSITIVE",
            generator_condition="mrd_vaf_010",
            role="test",
            n_replicates=5,
            description="Standard clinical MRD positive arm at 0.1% target somatic VAF.",
            fraction=0.001,
            target="somatic_panel",
            metadata={"tumor_vaf": 0.001, "has_chip": False},
        ),
        ArmSpec(
            arm_id="mrd_vaf_005",
            label="MRD Clinical Boundary (0.05% VAF ctDNA)",
            condition="MRD_POSITIVE",
            generator_condition="mrd_vaf_005",
            role="test",
            n_replicates=5,
            description="Clinical MRD boundary sensitivity arm at 0.05% target somatic VAF.",
            fraction=0.0005,
            target="somatic_panel",
            metadata={"tumor_vaf": 0.0005, "has_chip": False},
        ),
        ArmSpec(
            arm_id="mrd_vaf_001",
            label="MRD Ultra-Low Duplex LoD (0.01% VAF ctDNA)",
            condition="MRD_POSITIVE",
            generator_condition="mrd_vaf_001",
            role="test",
            n_replicates=5,
            description="Ultra-low duplex limit-of-detection arm at 0.01% (1e-4) target somatic VAF.",
            fraction=0.0001,
            target="somatic_panel",
            metadata={"tumor_vaf": 0.0001, "has_chip": False},
        ),
    ]


def smoke_mrd_arms() -> list[ArmSpec]:
    """Compact 12-sample smoke matrix covering all 6 MRD arms (2 replicates each)."""
    out: list[ArmSpec] = []
    for arm in full_mrd_arms():
        out.append(
            ArmSpec(
                arm_id=arm.arm_id,
                label=arm.label,
                condition=arm.condition,
                generator_condition=arm.generator_condition,
                role=arm.role,
                n_replicates=2,
                description=arm.description,
                fraction=arm.fraction,
                target=arm.target,
                metadata=dict(arm.metadata),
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
    n_molecules: int | None = None,
    plan_rng_seed: int = PLAN_RNG_SEED,
    id_prefix: str = ID_PREFIX,
    backend: str = "cpu",
    reference_path: str | None = None,
    synthetic_genome: bool | None = None,
    created_at_utc: str | None = None,
    arms: list[ArmSpec] | None = None,
) -> Manifest:
    """Build a deterministic, seed-locked MRD Bench v1 manifest via ``bench.core.plan``."""
    if mode not in {"full_spec", "full", "smoke"}:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'full_spec', 'full', or 'smoke')")

    use_arms = arms if arms is not None else (smoke_mrd_arms() if mode == "smoke" else full_mrd_arms())
    depth = int(n_molecules) if n_molecules is not None else (SMOKE_MOLECULES if mode == "smoke" else FULL_MOLECULES)
    is_synthetic = (mode == "smoke") if synthetic_genome is None else bool(synthetic_genome)

    samples = expand_and_shuffle_arms(
        use_arms,
        plan_rng_seed=int(plan_rng_seed),
        id_prefix=id_prefix,
        n_fragments=depth,
    )

    counts: dict[str, int] = {
        "total_samples": len(samples),
        "test_total": sum(1 for s in samples if s.role == "test"),
        "mrd_negative_total": sum(1 for s in samples if s.condition == "MRD_NEGATIVE"),
        "mrd_positive_total": sum(1 for s in samples if s.condition == "MRD_POSITIVE"),
    }
    for arm in use_arms:
        counts[f"arm_{arm.arm_id}"] = sum(1 for s in samples if s.arm_id == arm.arm_id)

    generator_meta: dict[str, Any] = {
        "factory": FACTORY_NAME,
        "engine": ENGINE_NAME,
        "cfdna_gen_version": CFDNA_GEN_VERSION,
        "repo_commit": _git_head(_repo_root()),
        "preset": PRESET_NAME,
        "profile_name": PROFILE_NAME,
        "read_length": READ_LENGTH,
        "paired_end": PAIRED_END,
        "umi_length": UMI_LENGTH,
        "umi_spacer": UMI_SPACER,
        "fgbio_read_structure": FGBIO_READ_STRUCTURE,
        "molecules_per_sample": depth,
        "backend": backend,
        "reference_genome": "synthetic_panel_genome" if is_synthetic else (reference_path or "GRCh38"),
        "synthetic_genome": is_synthetic,
        "panel_bed": PANEL_BED_REL,
        "somatic_variants_tsv": SOMATIC_TSV_REL,
        "chip_confounders_yaml": CHIP_YAML_REL,
        "commercial_license_clean": True,
        "smoke_somatic_ids": list(SMOKE_SOMATIC_IDS),
        "smoke_chip_ids": list(SMOKE_CHIP_IDS),
    }

    notes = [
        "In silico synthetic oncology ctDNA / MRD duplex UMI benchmark generated with cfdna-gen.",
        "Commercially clean 50-gene GRCh38 panel sourced strictly from ClinVar / TCGA MC3 / SEQC2 (zero COSMIC data).",
        f"Sample IDs ({id_prefix}-0001..{id_prefix}-{len(samples):04d}) are seed-shuffled so blinded FASTQs leak zero VAF, CHIP, or arm labels.",
    ]
    if is_synthetic:
        notes.append(
            "SMOKE MODE: generated on compact panel-aligned synthetic genome across 8 tracked somatic loci + 6 CHIP confounder loci at reduced molecule depth for fast local verification."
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
    "SMOKE_SOMATIC_IDS",
    "SMOKE_CHIP_IDS",
    "CHIP_CONFOUNDER_VAFS",
    "full_mrd_arms",
    "smoke_mrd_arms",
    "build_manifest",
]

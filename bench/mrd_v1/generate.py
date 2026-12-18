"""Deterministic MRD Bench v1 dataset generation, blinding, leak audit, and checksums.

Delegates all blinding audit, SHA-256 verification, and determinism checks to
``bench.core.audit`` and ``bench.core.checksums`` (zero duplicated harness code).
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bench.core.audit import (
    check_blinded_directory_no_leaks,
    check_fastq_pair_no_leaks,
)
from bench.core.checksums import (
    sha256_file,
    sha256_gzip_content,
    to_posix_rel,
    verify_manifest_checksums,
)
from bench.core.checksums import verify_sample_determinism as _core_verify_sample_determinism
from bench.core.plan import Manifest, SampleArtifacts, SampleEntry, save_manifest
from bench.mrd_v1.plan import CHIP_CONFOUNDER_VAFS, SMOKE_CHIP_IDS, SMOKE_SOMATIC_IDS
from cfdna_gen.core.damage import DamageConfig
from cfdna_gen.core.overlays.somatic import SomaticVariant
from cfdna_gen.core.umi import DuplexUMIConfig
from cfdna_gen.domains.oncology import (
    OncologyMixtureConfig,
    OncologyMRDGenerator,
    OncologyPanel,
    make_oncology_generator,
)

MRD_EXTRA_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "tumor",
    "ctdna",
    "chip",
    "mrd",
    "vaf",
    "somatic",
    "confounder",
    "neg_clean",
    "neg_chip",
    "dnmt3a",
    "tet2",
    "asxl1",
    "ppm1d",
    "tp53",
    "jak2",
    "kras",
    "braf",
    "egfr",
    "pik3ca",
)


def _move_if_exists(src: Path, dst: Path) -> Path | None:
    if not src.is_file():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))
    return dst


def build_sample_mixture(
    entry: SampleEntry,
    *,
    somatic_catalog: Sequence[SomaticVariant],
    chip_catalog: Sequence[SomaticVariant],
    full_panel: OncologyPanel,
    smoke_subset: bool,
) -> tuple[OncologyMixtureConfig, OncologyPanel]:
    """Construct the exact 3-contributor mixture and active capture panel for ``entry``."""
    meta = entry.metadata or {}
    tumor_vaf = float(meta.get("tumor_vaf", entry.fraction))
    has_chip = bool(meta.get("has_chip", entry.arm_id == "neg_chip_confounder"))

    if smoke_subset:
        som_id_set = set(SMOKE_SOMATIC_IDS)
        chip_id_set = set(SMOKE_CHIP_IDS)
        som_pool = [v for v in somatic_catalog if v.variant_id in som_id_set]
        chip_pool = [v for v in chip_catalog if v.variant_id in chip_id_set]
        active_panel = full_panel.regions_covering_variants(
            som_pool + chip_pool,
            include_background_regions=2,
        )
    else:
        som_pool = list(somatic_catalog)
        chip_pool = list(chip_catalog)
        active_panel = full_panel

    active_somatic = [v.with_vaf(tumor_vaf) for v in som_pool] if tumor_vaf > 0.0 else []
    active_chip: list[SomaticVariant] = []
    if has_chip:
        for v in chip_pool:
            chip_vaf = float(CHIP_CONFOUNDER_VAFS.get(v.variant_id, v.vaf))
            active_chip.append(v.with_vaf(chip_vaf))

    mixture = OncologyMixtureConfig(
        tumor_vaf=tumor_vaf,
        somatic_variants=active_somatic,
        chip_variants=active_chip,
        condition_name=entry.arm_id,
    )
    return mixture, active_panel


def default_mrd_umi_config() -> DuplexUMIConfig:
    """Locked duplex UMI + PCR family configuration for MRD Bench v1."""
    return DuplexUMIConfig(
        umi_length=4,
        spacer="AT",
        family_size_dist="negbin",
        mean_strand_family_size=2.6,
        strand_dispersion=1.8,
        strand_asymmetry_alpha=2.2,
        pcr_error_rate=2.5e-4,
        early_pcr_error_rate=5.0e-5,
    )


def default_mrd_damage_config() -> DamageConfig:
    """Locked pre-PCR DNA damage floor configuration matching SEQC2 duplex floors."""
    return DamageConfig(
        oxog_rate=3.0e-4,
        deam_end_rate=2.0e-3,
        deam_interior_rate=1.5e-4,
        deam_end_decay_bp=4.0,
        duplex_floor_rate=3.0e-6,
    )


def generate_benchmark_dataset(
    manifest: Manifest,
    *,
    out_dir: str | Path,
    reference: str | Path | None = None,
    synthetic: bool | None = None,
    backend: str = "cpu",
    max_leak_check_records: int | None = None,
    umi_config: DuplexUMIConfig | None = None,
    damage_config: DamageConfig | None = None,
) -> tuple[Manifest, OncologyMRDGenerator, list[SomaticVariant], list[SomaticVariant], dict[str, Any]]:
    """Materialize every sample in ``manifest`` with strict blinding, leak checks & SHA-256."""
    root = Path(out_dir)
    blinded_root = root / "blinded"
    truth_root = root / "truth"
    staging_root = root / "_staging"
    blinded_root.mkdir(parents=True, exist_ok=True)
    truth_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    use_synthetic = (
        bool(manifest.generator.get("synthetic_genome")) if synthetic is None else bool(synthetic)
    )
    smoke_subset = manifest.run_mode == "smoke" or use_synthetic

    gen, somatic_catalog, chip_catalog, chip_meta = make_oncology_generator(
        reference=None if use_synthetic else reference,
        synthetic=use_synthetic,
        umi_config=umi_config or default_mrd_umi_config(),
        damage_config=damage_config or default_mrd_damage_config(),
        backend=backend,
    )

    manifest.generator["synthetic_genome"] = use_synthetic
    manifest.generator["backend"] = backend
    manifest.generator["genome_source"] = str(gen.genome.source)

    manifest_file = root / "manifest.json"
    leak_failures: list[dict[str, Any]] = []

    try:
        for idx, entry in enumerate(manifest.samples, start=1):
            t0 = time.perf_counter()
            mixture, active_panel = build_sample_mixture(
                entry,
                somatic_catalog=somatic_catalog,
                chip_catalog=chip_catalog,
                full_panel=gen.panel,
                smoke_subset=smoke_subset,
            )

            sample_stage = staging_root / entry.sample_id
            if sample_stage.exists():
                shutil.rmtree(sample_stage)
            sample_stage.mkdir(parents=True, exist_ok=True)

            try:
                res = gen.generate_fastq(
                    mixture,
                    output_dir=sample_stage,
                    sample_id=entry.sample_id,
                    n_molecules=int(entry.n_fragments),
                    seed=int(entry.seed),
                    active_panel=active_panel,
                )

                sample_blinded = blinded_root / entry.sample_id
                sample_truth = truth_root / entry.sample_id
                sample_blinded.mkdir(parents=True, exist_ok=True)
                sample_truth.mkdir(parents=True, exist_ok=True)

                r1_dst = _move_if_exists(res.r1_path, sample_blinded / res.r1_path.name)
                r2_dst = _move_if_exists(res.r2_path, sample_blinded / res.r2_path.name)
                truth_dst = _move_if_exists(res.truth_path, sample_truth / res.truth_path.name)
                meta_dst = _move_if_exists(res.metadata_path, sample_truth / res.metadata_path.name)
            finally:
                shutil.rmtree(sample_stage, ignore_errors=True)

            if r1_dst is None or r2_dst is None:
                raise RuntimeError(f"Expected R1/R2 FASTQ missing for {entry.sample_id}")

            extra_tokens = (
                *MRD_EXTRA_FORBIDDEN_TOKENS,
                entry.arm_id,
                entry.condition,
                entry.generator_condition,
            )
            leak_res = check_fastq_pair_no_leaks(
                r1_dst,
                r2_dst,
                sample_id=entry.sample_id,
                expected_read_length=int(gen.profile.read_length),
                extra_forbidden_tokens=extra_tokens,
                max_records=max_leak_check_records,
            )
            if not leak_res.passed:
                leak_failures.append(leak_res.to_dict())

            entry.leak_check_passed = bool(leak_res.passed)
            entry.status = "generated"
            entry.artifacts = SampleArtifacts(
                r1_path=to_posix_rel(r1_dst, root),
                r2_path=to_posix_rel(r2_dst, root),
                r1_sha256=sha256_file(r1_dst),
                r2_sha256=sha256_file(r2_dst),
                r1_content_sha256=sha256_gzip_content(r1_dst),
                r2_content_sha256=sha256_gzip_content(r2_dst),
                r1_bytes=r1_dst.stat().st_size,
                r2_bytes=r2_dst.stat().st_size,
                truth_path=to_posix_rel(truth_dst, root),
                truth_sha256=sha256_file(truth_dst) if truth_dst else None,
                engine_metadata_path=to_posix_rel(meta_dst, root),
            )
            entry.qc = {
                "n_molecules": res.n_molecules,
                "n_read_pairs": res.n_read_pairs,
                "contributors": res.metadata["contributors"],
                "duplex_umi_stats": res.metadata["duplex_umi_stats"],
                "damage_stats": res.metadata["damage_stats"],
                "somatic_variants": res.metadata["somatic_variants"],
                "chip_variants": res.metadata["chip_variants"],
            }

            elapsed = round(time.perf_counter() - t0, 2)
            print(
                f"[mrd-generate] ({idx}/{len(manifest.samples)}) {entry.sample_id} "
                f"({entry.arm_id}, {res.n_molecules:,} mols -> {res.n_read_pairs:,} pairs) "
                f"in {elapsed}s | leak_pass={entry.leak_check_passed}",
                flush=True,
            )
            save_manifest(manifest, manifest_file)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    samples_checked = sum(1 for s in manifest.samples if s.leak_check_passed is not None)
    samples_passed = sum(1 for s in manifest.samples if s.leak_check_passed is True)
    dir_check = check_blinded_directory_no_leaks(
        blinded_root,
        expected_sample_ids=[s.sample_id for s in manifest.samples],
        extra_forbidden_tokens=MRD_EXTRA_FORBIDDEN_TOKENS,
    )
    all_passed = bool(
        dir_check.passed
        and samples_checked == len(manifest.samples)
        and samples_passed == samples_checked
        and not leak_failures
    )
    manifest.leak_check_summary = {
        "samples_checked": samples_checked,
        "samples_passed": samples_passed,
        "blinded_dir_passed": dir_check.passed,
        "blinded_dir_errors": dir_check.errors,
        "sample_failures": leak_failures,
        "all_passed": all_passed,
    }
    if not all_passed:
        raise RuntimeError(f"MRD Bench v1 label-leak audit FAILED: {manifest.leak_check_summary}")

    save_manifest(manifest, manifest_file)
    return manifest, gen, somatic_catalog, chip_catalog, chip_meta


def verify_sample_determinism(
    entry: SampleEntry,
    *,
    work_dir: str | Path,
    reference: str | Path | None = None,
    synthetic: bool = True,
    backend: str = "cpu",
    n_molecules_override: int | None = None,
    smoke_subset: bool = True,
) -> dict[str, Any]:
    """Generate one MRD sample twice independently and prove byte-exact R1/R2 SHA-256 identity."""

    def _gen_one(sample: SampleEntry, run_dir: Path, n_mols: int) -> Mapping[str, Any]:
        gen, som_cat, chip_cat, _ = make_oncology_generator(
            reference=None if synthetic else reference,
            synthetic=synthetic,
            umi_config=default_mrd_umi_config(),
            damage_config=default_mrd_damage_config(),
            backend=backend,
        )
        try:
            mixture, active_panel = build_sample_mixture(
                sample,
                somatic_catalog=som_cat,
                chip_catalog=chip_cat,
                full_panel=gen.panel,
                smoke_subset=smoke_subset,
            )
            res = gen.generate_fastq(
                mixture,
                output_dir=run_dir,
                sample_id=sample.sample_id,
                n_molecules=int(n_mols),
                seed=int(sample.seed),
                active_panel=active_panel,
            )
            return {"r1_path": res.r1_path, "r2_path": res.r2_path}
        finally:
            gen.close()

    det = _core_verify_sample_determinism(
        entry,
        work_dir=work_dir,
        generate_fn=_gen_one,
        n_fragments_override=n_molecules_override,
    )
    det["backend"] = backend
    return det


__all__ = [
    "MRD_EXTRA_FORBIDDEN_TOKENS",
    "build_sample_mixture",
    "default_mrd_umi_config",
    "default_mrd_damage_config",
    "generate_benchmark_dataset",
    "verify_manifest_checksums",
    "verify_sample_determinism",
]

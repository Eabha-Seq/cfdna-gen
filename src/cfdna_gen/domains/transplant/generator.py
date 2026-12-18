"""Transplant dd-cfDNA sample generator built on ``FastCfDNAEngine``.

Integrates:
- Curated 1,000-SNP autosomal panel (:mod:`cfdna_gen.domains.transplant.panel`)
- Diploid donor/recipient genotype & Mendelian IBD model (:mod:`cfdna_gen.domains.transplant.genotypes`)
- Targeted hybrid-capture enrichment & per-target dispersion (:mod:`cfdna_gen.core.capture`)
- Vectorized GPU/CPU ``searchsorted`` SNP allele overlay (:mod:`cfdna_gen.core.overlays.snp`)
- Organ-specific fragmentomics presets for Kidney, Heart, and Liver (:mod:`cfdna_gen.domains.transplant.profiles`)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from cfdna_gen._version import __version__
from cfdna_gen.core.capture import CaptureConfig, TargetedCaptureSampler
from cfdna_gen.core.engine import FastCfDNAEngine
from cfdna_gen.core.genome import GRCH38_CONTIG_LENGTHS, PackedGenome
from cfdna_gen.core.hooks import ConditionHooks
from cfdna_gen.core.overlays.snp import DiploidSNPOverlay, DiploidSNPTable
from cfdna_gen.core.profile import FragmentomicsProfile
from cfdna_gen.core.reference import resolve_reference
from cfdna_gen.domains.transplant.genotypes import (
    DonorRecipientGenotypes,
    simulate_donor_recipient_genotypes,
)
from cfdna_gen.domains.transplant.panel import (
    SNPPanel,
    load_default_snp_panel,
    project_panel_to_genome,
)
from cfdna_gen.domains.transplant.profiles import (
    OrganPreset,
    build_transplant_hooks,
    get_organ_preset,
)

ENGINE_NAME = "FastCfDNAEngine"
ENGINE_VERSION = __version__
FACTORY = "cfdna_gen.domains.transplant.generator.make_transplant_generator"
SYNTHETIC_SMOKE_TOTAL_BP = 16_000_000


@dataclass
class TransplantSamplePlan:
    """Complete deterministic plan for one transplant dd-cfDNA sample."""

    organ: str
    preset: OrganPreset
    dd_cfdna_fraction: float
    relatedness: str
    seed: int
    panel: SNPPanel
    genotypes: DonorRecipientGenotypes
    recipient_table: DiploidSNPTable
    donor_table: DiploidSNPTable
    capture_sampler: TargetedCaptureSampler
    capture_summary: dict[str, Any]
    hooks: ConditionHooks


def _synthetic_transplant_genome(
    *,
    total_bp: int = SYNTHETIC_SMOKE_TOTAL_BP,
    seed: int = 12345,
) -> PackedGenome:
    """Build a deterministic multi-chromosome synthetic genome sized for the 1k SNP panel."""
    ref_tot = sum(GRCH38_CONTIG_LENGTHS.values())
    contig_lengths = {
        c: max(180_000, int(round(length / ref_tot * total_bp)))
        for c, length in GRCH38_CONTIG_LENGTHS.items()
    }
    return PackedGenome.synthetic_human(contig_lengths=contig_lengths, seed=seed)


def _configure_transplant_profile(
    *,
    read_length: int = 150,
    paired: bool = True,
) -> FragmentomicsProfile:
    """Create a clean NovaSeq PE150 biophysical profile tailored for targeted capture."""
    profile = FragmentomicsProfile.default_biophysical(
        platform="novaseq_pe150",
        read_length=read_length,
        paired=paired,
        warn=False,
    )
    # Disable WGS bin-coverage waves & female chrY floor so RegionalDosage capture
    # enrichment is mathematically exact.
    profile.bin_weights = {}
    profile.bin_cov_basis = {}
    profile.bin_cov_std = np.zeros(0, dtype=np.float64)
    profile.bin_mean_p = {}
    profile.chrom_survival_weights = {}
    profile.female_chry_floor = 0.0
    return profile


class TransplantSampleGenerator:
    """Targeted hybrid-capture transplant dd-cfDNA generator backed by ``FastCfDNAEngine``."""

    def __init__(
        self,
        engine: FastCfDNAEngine,
        panel: SNPPanel,
        *,
        capture_config: Optional[CaptureConfig] = None,
        read_length: int = 150,
        paired: bool = True,
        overlay_device: str = "cpu",
    ) -> None:
        self.engine = engine
        self.base_panel = panel
        self.panel = project_panel_to_genome(panel, engine.genome)
        self.capture_config = capture_config if capture_config is not None else CaptureConfig()
        self.read_length = int(read_length)
        self.paired = bool(paired)
        self.overlay_device = str(overlay_device)

    def close(self) -> None:
        self.engine.release_gpu_cache()

    def __enter__(self) -> "TransplantSampleGenerator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def plan_sample(
        self,
        *,
        dd_cfdna_fraction: float,
        organ: str = "kidney",
        relatedness: str = "unrelated",
        seed: int = 42,
        capture_config: Optional[CaptureConfig] = None,
        recipient_sex: str = "female",
        donor_sex: str = "female",
    ) -> TransplantSamplePlan:
        """Build deterministic genotypes, bait capture, SNP overlays, and ConditionHooks."""
        preset = get_organ_preset(organ)
        cfg = capture_config if capture_config is not None else self.capture_config

        # Derive independent deterministic child seeds for genotypes & capture dispersion
        geno_seed = (int(seed) * 1_000_003 + 17) & 0x7FFFFFFF
        cap_seed = (int(seed) * 1_000_033 + 31) & 0x7FFFFFFF

        genotypes = simulate_donor_recipient_genotypes(
            self.panel.af,
            relatedness=relatedness,
            seed=geno_seed,
        )
        rec_table, don_table = genotypes.to_allele_tables(self.panel, self.engine.genome)

        rec_overlay = DiploidSNPOverlay(rec_table, self.engine.genome, device=self.overlay_device)
        don_overlay = DiploidSNPOverlay(don_table, self.engine.genome, device=self.overlay_device)

        capture_sampler = TargetedCaptureSampler.from_snp_sites(
            chroms=self.panel.chroms,
            pos0s=self.panel.pos0,
            names=self.panel.snp_ids,
            config=cfg,
            seed=cap_seed,
        )
        sex_cf = {"X": 1.0, "Y": 0.0} if str(recipient_sex).lower() == "female" else {"X": 0.5, "Y": 0.5}
        dosages, capture_summary = capture_sampler.build_regional_dosages(
            self.engine.genome,
            chrom_factors=sex_cf,
            ploidy=2,
        )

        hooks = build_transplant_hooks(
            dd_cfdna_fraction=dd_cfdna_fraction,
            organ=preset.organ,
            relatedness=relatedness,
            profile=self.engine.profile,
            recipient_overlay=rec_overlay,
            donor_overlay=don_overlay,
            regional_dosage=dosages,
            recipient_sex=recipient_sex,
            donor_sex=donor_sex,
            extra_metadata={
                "panel_n_snps": len(self.panel),
                "genotype_summary": genotypes.genotype_summary(),
                "capture_summary": capture_summary,
            },
        )
        return TransplantSamplePlan(
            organ=preset.organ,
            preset=preset,
            dd_cfdna_fraction=float(dd_cfdna_fraction),
            relatedness=relatedness,
            seed=int(seed),
            panel=self.panel,
            genotypes=genotypes,
            recipient_table=rec_table,
            donor_table=don_table,
            capture_sampler=capture_sampler,
            capture_summary=capture_summary,
            hooks=hooks,
        )

    def generate_fragments(
        self,
        *,
        dd_cfdna_fraction: float = 0.01,
        organ: str = "kidney",
        relatedness: str = "unrelated",
        n_fragments: int = 2_000,
        seed: int = 42,
        capture_config: Optional[CaptureConfig] = None,
    ) -> dict[str, Any]:
        """Generate transplant cfDNA fragments in memory with full ground-truth metadata."""
        plan = self.plan_sample(
            dd_cfdna_fraction=dd_cfdna_fraction,
            organ=organ,
            relatedness=relatedness,
            seed=seed,
            capture_config=capture_config,
        )
        rendered = self.engine.generate_fragments(
            n_fragments=int(n_fragments),
            hooks=plan.hooks,
            seed=int(seed),
            enable_latents=False,
        )
        capture_qc = plan.capture_sampler.compute_capture_metrics(
            self.engine.genome,
            rendered["gpos"],
            rendered["lengths"],
        )
        rendered["plan"] = plan
        rendered["capture_qc"] = capture_qc
        rendered["engine"] = ENGINE_NAME
        rendered["engine_version"] = ENGINE_VERSION
        return rendered

    def generate_fastq(
        self,
        output_dir: Union[str, Path],
        sample_id: str,
        *,
        dd_cfdna_fraction: float = 0.01,
        organ: str = "kidney",
        relatedness: str = "unrelated",
        n_fragments: int = 100_000,
        seed: int = 42,
        chunk_size: int = 100_000,
        capture_config: Optional[CaptureConfig] = None,
    ) -> dict[str, Any]:
        """Generate deterministic transplant PE150 FASTQ.GZ + truth sidecar + metadata."""
        plan = self.plan_sample(
            dd_cfdna_fraction=dd_cfdna_fraction,
            organ=organ,
            relatedness=relatedness,
            seed=seed,
            capture_config=capture_config,
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result = self.engine.generate_fastq(
            n_fragments=int(n_fragments),
            output_dir=out,
            sample_id=sample_id,
            hooks=plan.hooks,
            seed=int(seed),
            enable_latents=False,
            workers=1,
            chunk_size=int(chunk_size),
            compress=True,
        )
        engine_meta = json.loads(result.metadata_path.read_text(encoding="utf-8"))
        contributors = {
            row["name"]: int(row["count"]) for row in engine_meta.get("contributors", [])
        }
        n_donor = contributors.get("donor", 0)
        n_recipient = contributors.get("recipient", 0)
        n_total = int(result.n_fragments)

        return {
            "sample_id": sample_id,
            "organ": plan.organ,
            "relatedness": plan.relatedness,
            "dd_cfdna_fraction": float(dd_cfdna_fraction),
            "realized_dd_cfdna_fraction": (n_donor / n_total) if n_total else 0.0,
            "n_fragments": n_total,
            "n_donor": n_donor,
            "n_recipient": n_recipient,
            "mean_fragment_length": result.stats.get("mean_fragment_length"),
            "r1_path": str(result.r1_path),
            "r2_path": str(result.r2_path) if result.r2_path else None,
            "truth_path": str(result.truth_path) if result.truth_path else None,
            "engine_metadata_path": str(result.metadata_path),
            "r1_sha256": result.r1_sha256,
            "r2_sha256": result.r2_sha256,
            "genotype_summary": plan.genotypes.genotype_summary(),
            "capture_summary": plan.capture_summary,
            "factory": FACTORY,
            "engine": ENGINE_NAME,
            "engine_version": ENGINE_VERSION,
            "seed": int(seed),
            "read_length": self.read_length,
            "paired_end": self.paired,
        }


def make_transplant_generator(
    reference: Optional[Union[str, Path]] = None,
    *,
    panel: Optional[SNPPanel] = None,
    capture_config: Optional[CaptureConfig] = None,
    backend: str = "cpu",
    device: Optional[str] = None,
    read_length: int = 150,
    paired: bool = True,
    synthetic: bool = False,
    synthetic_total_bp: int = SYNTHETIC_SMOKE_TOTAL_BP,
    overlay_device: Optional[str] = None,
) -> TransplantSampleGenerator:
    """Factory creating a ready-to-run :class:`TransplantSampleGenerator`.

    Args:
        reference: Path to GRCh38 FASTA or packed ``.npy`` (ignored when ``synthetic=True``).
        panel: Optional custom :class:`SNPPanel` (defaults to bundled 1k GRCh38 gnomAD v4.1 panel).
        capture_config: Optional :class:`CaptureConfig` overriding on-target rate / dispersion.
        backend: ``"cpu"``, ``"cuda"``, or ``"auto"``.
        device: Optional explicit PyTorch CUDA device string (e.g. ``"cuda:0"``).
        read_length: Read length in bp (default ``150``).
        paired: Paired-end flag (default ``True``).
        synthetic: Explicit opt-in to the compact synthetic smoke genome.
        synthetic_total_bp: Total length of synthetic genome when ``synthetic=True``.
        overlay_device: Device for :class:`DiploidSNPOverlay` (defaults to matching backend).
    """
    if synthetic and reference is not None:
        raise ValueError("synthetic=True does not take an explicit reference path")

    if synthetic:
        genome = _synthetic_transplant_genome(total_bp=synthetic_total_bp, seed=12345)
        source = genome.source
    else:
        genome = resolve_reference(reference)
        source = genome.source

    use_panel = panel if panel is not None else load_default_snp_panel()
    profile = _configure_transplant_profile(read_length=read_length, paired=paired)
    engine = FastCfDNAEngine(genome=genome, profile=profile, backend=backend, device=device)
    engine.genome_source = source  # type: ignore[attr-defined]

    ov_dev = overlay_device
    if ov_dev is None:
        ov_dev = str(engine.device) if engine.backend == "cuda" and engine.device is not None else "cpu"

    return TransplantSampleGenerator(
        engine=engine,
        panel=use_panel,
        capture_config=capture_config,
        read_length=read_length,
        paired=paired,
        overlay_device=ov_dev,
    )


__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FACTORY",
    "SYNTHETIC_SMOKE_TOTAL_BP",
    "TransplantSampleGenerator",
    "TransplantSamplePlan",
    "make_transplant_generator",
]

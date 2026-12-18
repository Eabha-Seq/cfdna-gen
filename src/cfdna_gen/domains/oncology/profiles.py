"""3-contributor oncology ctDNA / MRD biophysical plasma mixture profiles.

Models realistic solid-tumor liquid biopsy plasma as a validated 3-contributor
mixture built on Wave 0's :class:`cfdna_gen.core.hooks.ContributorSpec`:

1. **Normal hematopoietic cfDNA (``normal_hematopoietic``):**
   Mono-nucleosomal peak at ~167 bp (wild-type patient germline).
2. **Tumor ctDNA (``tumor_ctdna``):**
   Shortened fragment-length distribution (~143-148 bp peak, default 145 bp)
   with enhanced 10.4 bp sub-nucleosomal sawtooth and reduced DNASE1L3 CC-end
   share, carrying somatic SNVs and 1-30 bp indels at target plasma VAF down
   to 0.01% (1e-4).
3. **CHIP confounder contributor (``chip_hematopoietic``):**
   Hematopoietic fragment-length distribution (~167 bp peak — *not* shortened
   like tumor ctDNA) carrying recurrent clonal hematopoiesis variants
   (*DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2*) at realistic plasma VAFs
   (0.2%-5.0%).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from cfdna_gen.core.contributors import validate_contributors
from cfdna_gen.core.genome import PackedGenome
from cfdna_gen.core.hooks import ConditionHooks, ContributorSpec, FocusRegion
from cfdna_gen.core.overlays.somatic import SomaticOverlayHook, SomaticVariant
from cfdna_gen.core.profile import FragmentomicsProfile, _biophysical_length_ladder
from cfdna_gen.domains.oncology.panels import OncologyPanel

NORMAL_HEMATOPOIETIC_MODE_BP = 167.0
TUMOR_CTDNA_MODE_BP = 145.0  # Squarely inside the ~143-148 bp ctDNA peak window
CHIP_HEMATOPOIETIC_MODE_BP = 167.0  # Hematopoietic origin — NOT shortened like ctDNA

CONTRIB_NORMAL = "normal_hematopoietic"
CONTRIB_TUMOR = "tumor_ctdna"
CONTRIB_CHIP = "chip_hematopoietic"


@dataclass
class OncologyMixtureConfig:
    """Biophysical specification of a 3-contributor oncology ctDNA / MRD plasma sample."""

    tumor_vaf: float = 0.0  # target plasma VAF of clonal tumor somatic variants (0.0 or down to 1e-4)
    tumor_fraction: float | None = None  # ctDNA DNA fraction; defaults to 2 * tumor_vaf (het diploid)
    chip_fraction: float | None = None  # CHIP DNA fraction; defaults to 2 * max(chip VAFs)
    somatic_variants: Sequence[SomaticVariant] = field(default_factory=tuple)
    chip_variants: Sequence[SomaticVariant] = field(default_factory=tuple)
    normal_length_mode_bp: float = NORMAL_HEMATOPOIETIC_MODE_BP
    tumor_length_mode_bp: float = TUMOR_CTDNA_MODE_BP
    chip_length_mode_bp: float = CHIP_HEMATOPOIETIC_MODE_BP
    condition_name: str = "oncology_mrd"
    tumor_ploidy_alt_fraction: float = 0.5  # het somatic variant carrier fraction within tumor DNA

    def resolved_fractions(self) -> tuple[float, float, float]:
        """Return validated ``(normal_fraction, tumor_fraction, chip_fraction)`` summing to 1.0."""
        vaf = float(self.tumor_vaf)
        if not math.isfinite(vaf) or vaf < 0.0 or vaf > 1.0:
            raise ValueError(f"tumor_vaf must be in [0.0, 1.0], got {self.tumor_vaf}")

        if self.tumor_fraction is not None:
            f_tumor = float(self.tumor_fraction)
        elif vaf > 0.0:
            alt_f = max(float(self.tumor_ploidy_alt_fraction), 1e-4)
            # Ensure tumor contributor has enough molecules to support target plasma VAF
            # (with 2x het diploid ratio, and minimum 2.5x headroom at ultra-low VAF).
            f_tumor = min(0.85, max(vaf / alt_f, vaf * 2.5))
        else:
            f_tumor = 0.0

        if self.chip_fraction is not None:
            f_chip = float(self.chip_fraction)
        elif self.chip_variants:
            max_chip_vaf = max((float(v.vaf) for v in self.chip_variants), default=0.0)
            f_chip = min(0.25, max(max_chip_vaf * 2.5, 0.0)) if max_chip_vaf > 0.0 else 0.0
        else:
            f_chip = 0.0

        if f_tumor < 0.0 or f_chip < 0.0 or (f_tumor + f_chip) > 1.0 + 1e-9:
            raise ValueError(
                f"Invalid oncology mixture fractions: tumor={f_tumor:.6f}, chip={f_chip:.6f}"
            )
        f_normal = max(0.0, 1.0 - f_tumor - f_chip)
        return f_normal, f_tumor, f_chip


def make_oncology_length_ladders(
    profile: FragmentomicsProfile,
    *,
    normal_mode_bp: float = NORMAL_HEMATOPOIETIC_MODE_BP,
    tumor_mode_bp: float = TUMOR_CTDNA_MODE_BP,
    chip_mode_bp: float = CHIP_HEMATOPOIETIC_MODE_BP,
) -> dict[str, np.ndarray]:
    """Build exact ``profile.len_values``-aligned fragment-length probability ladders.

    - ``normal_hematopoietic``: ~167 bp mono-nucleosomal peak
    - ``tumor_ctdna``: shortened ~143-148 bp peak with enhanced 10.4 bp sawtooth
    - ``chip_hematopoietic``: ~167 bp hematopoietic peak (identical to normal cfDNA)
    """
    lv = profile.len_values
    min_l = int(lv[0])
    max_l = int(lv[-1])

    _, w_norm = _biophysical_length_ladder(
        mode=float(normal_mode_bp),
        sigma=16.5,
        dinuc_weight=0.004,
        sawtooth_amp=0.085,
        right_shoulder=0.14,
        min_len=min_l,
        max_len=max_l,
    )
    _, w_tumor = _biophysical_length_ladder(
        mode=float(tumor_mode_bp),
        sigma=14.5,
        dinuc_weight=0.002,
        sawtooth_amp=0.16,
        right_shoulder=0.06,
        min_len=min_l,
        max_len=max_l,
    )
    _, w_chip = _biophysical_length_ladder(
        mode=float(chip_mode_bp),
        sigma=16.5,
        dinuc_weight=0.004,
        sawtooth_amp=0.085,
        right_shoulder=0.14,
        min_len=min_l,
        max_len=max_l,
    )
    return {
        CONTRIB_NORMAL: w_norm,
        CONTRIB_TUMOR: w_tumor,
        CONTRIB_CHIP: w_chip,
    }


def make_oncology_contributors(
    config: OncologyMixtureConfig,
    profile: FragmentomicsProfile,
    *,
    genome: PackedGenome | None = None,
    seed: int = 42,
    attach_overlay_hooks: bool = True,
) -> list[ContributorSpec]:
    """Construct validated 3-contributor oncology plasma mixture specs."""
    f_norm, f_tumor, f_chip = config.resolved_fractions()
    ladders = make_oncology_length_ladders(
        profile,
        normal_mode_bp=config.normal_length_mode_bp,
        tumor_mode_bp=config.tumor_length_mode_bp,
        chip_mode_bp=config.chip_length_mode_bp,
    )

    tumor_overlay = (
        SomaticOverlayHook(
            config.somatic_variants,
            genome,
            contributor_fraction=max(f_tumor, 1e-9),
            seed=seed + 101,
        )
        if (attach_overlay_hooks and genome is not None and config.somatic_variants and f_tumor > 0.0)
        else None
    )
    chip_overlay = (
        SomaticOverlayHook(
            config.chip_variants,
            genome,
            contributor_fraction=max(f_chip, 1e-9),
            seed=seed + 202,
        )
        if (attach_overlay_hooks and genome is not None and config.chip_variants and f_chip > 0.0)
        else None
    )

    contribs = [
        ContributorSpec(
            name=CONTRIB_NORMAL,
            fraction=f_norm,
            role="maternal",
            length_profile="maternal",
            ploidy=2,
            chrom_factors={"X": 1.0, "Y": 0.0},
            haplotype_slot=0,
            length_weights=tuple(ladders[CONTRIB_NORMAL].tolist()),
            metadata={"origin": "hematopoietic_normal", "expected_mode_bp": config.normal_length_mode_bp},
        ),
        ContributorSpec(
            name=CONTRIB_TUMOR,
            fraction=f_tumor,
            role="ctdna",
            length_profile="ctdna",
            ploidy=2,
            chrom_factors={"X": 1.0, "Y": 0.0},
            haplotype_slot=4,  # Shares patient diploid germline (H1, H2)
            length_weights=tuple(ladders[CONTRIB_TUMOR].tolist()),
            haplotype_overlay=tumor_overlay,
            metadata={"origin": "tumor_ctdna", "expected_mode_bp": config.tumor_length_mode_bp},
        ),
        ContributorSpec(
            name=CONTRIB_CHIP,
            fraction=f_chip,
            role="chip",
            length_profile="maternal",  # Hematopoietic — NOT shortened like tumor ctDNA
            ploidy=2,
            chrom_factors={"X": 1.0, "Y": 0.0},
            haplotype_slot=0,  # Shares patient diploid germline (H1, H2)
            length_weights=tuple(ladders[CONTRIB_CHIP].tolist()),
            haplotype_overlay=chip_overlay,
            metadata={"origin": "hematopoietic_chip", "expected_mode_bp": config.chip_length_mode_bp},
        ),
    ]
    validate_contributors(contribs)
    return contribs


def build_oncology_hooks(
    config: OncologyMixtureConfig,
    profile: FragmentomicsProfile,
    *,
    panel: OncologyPanel | None = None,
    genome: PackedGenome | None = None,
    seed: int = 42,
    panel_capture_fraction: float = 1.0,
    attach_overlay_hooks: bool = True,
) -> ConditionHooks:
    """Build a Wave 0 :class:`ConditionHooks` for the 3-contributor oncology MRD model."""
    contribs = make_oncology_contributors(
        config,
        profile,
        genome=genome,
        seed=seed,
        attach_overlay_hooks=attach_overlay_hooks,
    )
    focus: list[FocusRegion] = []
    if panel is not None and panel.regions and panel_capture_fraction > 0.0:
        tot_bp = max(1, panel.total_target_bp)
        for r in panel.regions:
            frac = float(panel_capture_fraction) * (r.length / float(tot_bp))
            focus.append(FocusRegion(chrom=r.chrom, start=r.start, end=r.end, fraction=frac))

    return ConditionHooks(
        condition_name=config.condition_name,
        fetal_sex="female",
        fetal_fraction=float(contribs[1].fraction),
        contributors=contribs,
        focus_regions=focus,
        metadata={
            "domain": "oncology_mrd",
            "tumor_vaf": float(config.tumor_vaf),
            "n_somatic_variants": len(config.somatic_variants),
            "n_chip_variants": len(config.chip_variants),
        },
    )


def make_oncology_profile(
    *,
    read_length: int = 150,
    paired: bool = True,
    germline_haploid_snp_rate: float = 0.000915,
) -> FragmentomicsProfile:
    """Build the locked NovaSeq PE150 biophysical profile configured for duplex oncology MRD."""
    prof = FragmentomicsProfile._build_biophysical(
        platform="novaseq_pe150",
        read_length=int(read_length),
        paired=bool(paired),
    )
    prof.name = "oncology_mrd_novaseq_pe150"
    prof.dup_mean = 0.0  # Duplicates are modeled explicitly via DuplexUMIConfig PCR families
    prof.unmapped_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.polyg_rate = 0.0
    prof.polyg_early_rate = 0.0
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_rate = 0.0
    prof.pileup_rate = 0.0
    prof.germline_haploid_snp_rate = float(germline_haploid_snp_rate)
    return prof


__all__ = [
    "NORMAL_HEMATOPOIETIC_MODE_BP",
    "TUMOR_CTDNA_MODE_BP",
    "CHIP_HEMATOPOIETIC_MODE_BP",
    "CONTRIB_NORMAL",
    "CONTRIB_TUMOR",
    "CONTRIB_CHIP",
    "OncologyMixtureConfig",
    "make_oncology_length_ladders",
    "make_oncology_contributors",
    "build_oncology_hooks",
    "make_oncology_profile",
]

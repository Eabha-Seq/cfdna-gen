"""Organ-specific transplant dd-cfDNA fragmentomics presets & contributor builders.

Configures 2-contributor :class:`ContributorSpec` plasma mixtures for solid-organ
transplantation (**Kidney**, **Heart**, and **Liver**):

- **Recipient cfDNA (hematopoietic background):** canonical ~167 bp mono-nucleosomal
  peak with 10.4 bp rotational sawtooth and dinucleosome tail.
- **Donor dd-cfDNA (graft-derived):** shorter organ-specific fragment-length
  distribution (~135–145 bp mono-nucleosomal peak), reflecting open chromatin
  and apoptotic/necrotic nuclease digestion of graft parenchyma:
    - ``kidney``: ~142 bp donor peak (~25 bp shortening)
    - ``heart``:  ~138 bp donor peak (~29 bp shortening)
    - ``liver``:  ~145 bp donor peak (~22 bp shortening)
- Supports arbitrary donor fraction ``dd_cfdna_fraction`` across ``0.00%`` to
  ``10.0%`` (and up to ``1.0`` for stress testing).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from cfdna_gen.core.contributors import validate_contributors
from cfdna_gen.core.hooks import ConditionHooks, ContributorSpec, RegionalDosage
from cfdna_gen.core.profile import FragmentomicsProfile, _biophysical_length_ladder


@dataclass(frozen=True)
class OrganPreset:
    """Biophysical fragment-length & clinical-threshold preset for one transplant organ."""

    organ: str
    display_name: str
    recipient_mode_bp: float
    recipient_sigma_bp: float
    recipient_dinuc_weight: float
    recipient_sawtooth_amp: float
    recipient_right_shoulder: float
    donor_mode_bp: float
    donor_sigma_bp: float
    donor_dinuc_weight: float
    donor_sawtooth_amp: float
    donor_right_shoulder: float
    borderline_threshold: float
    rejection_threshold: float
    description: str

    def recipient_length_weights(self, len_values: np.ndarray) -> np.ndarray:
        """Compute normalized recipient fragment-length PMF aligned to ``len_values``."""
        lv, w = _biophysical_length_ladder(
            mode=self.recipient_mode_bp,
            sigma=self.recipient_sigma_bp,
            dinuc_weight=self.recipient_dinuc_weight,
            sawtooth_amp=self.recipient_sawtooth_amp,
            right_shoulder=self.recipient_right_shoulder,
            min_len=int(len_values[0]),
            max_len=int(len_values[-1]),
        )
        if len(lv) != len(len_values) or not np.array_equal(lv, len_values):
            w = np.interp(len_values.astype(np.float64), lv.astype(np.float64), w)
            w = np.maximum(w, 1e-12)
            w /= w.sum()
        return w

    def donor_length_weights(self, len_values: np.ndarray) -> np.ndarray:
        """Compute normalized organ-specific donor dd-cfDNA fragment-length PMF."""
        lv, w = _biophysical_length_ladder(
            mode=self.donor_mode_bp,
            sigma=self.donor_sigma_bp,
            dinuc_weight=self.donor_dinuc_weight,
            sawtooth_amp=self.donor_sawtooth_amp,
            right_shoulder=self.donor_right_shoulder,
            min_len=int(len_values[0]),
            max_len=int(len_values[-1]),
        )
        if len(lv) != len(len_values) or not np.array_equal(lv, len_values):
            w = np.interp(len_values.astype(np.float64), lv.astype(np.float64), w)
            w = np.maximum(w, 1e-12)
            w /= w.sum()
        return w


ORGAN_PRESETS: dict[str, OrganPreset] = {
    "kidney": OrganPreset(
        organ="kidney",
        display_name="Kidney Allograft",
        recipient_mode_bp=167.0,
        recipient_sigma_bp=16.5,
        recipient_dinuc_weight=0.004,
        recipient_sawtooth_amp=0.085,
        recipient_right_shoulder=0.14,
        donor_mode_bp=142.0,
        donor_sigma_bp=15.0,
        donor_dinuc_weight=0.0018,
        donor_sawtooth_amp=0.14,
        donor_right_shoulder=0.07,
        borderline_threshold=0.005,
        rejection_threshold=0.010,
        description="Kidney transplant plasma mixture (recipient ~167 bp; renal allograft dd-cfDNA ~142 bp).",
    ),
    "heart": OrganPreset(
        organ="heart",
        display_name="Heart Allograft",
        recipient_mode_bp=167.0,
        recipient_sigma_bp=16.5,
        recipient_dinuc_weight=0.004,
        recipient_sawtooth_amp=0.085,
        recipient_right_shoulder=0.14,
        donor_mode_bp=138.0,
        donor_sigma_bp=15.5,
        donor_dinuc_weight=0.0015,
        donor_sawtooth_amp=0.08,
        donor_right_shoulder=0.06,
        borderline_threshold=0.0015,
        rejection_threshold=0.0020,
        description="Heart transplant plasma mixture (recipient ~167 bp; cardiomyocyte dd-cfDNA ~138 bp).",
    ),
    "liver": OrganPreset(
        organ="liver",
        display_name="Liver Allograft",
        recipient_mode_bp=167.0,
        recipient_sigma_bp=16.5,
        recipient_dinuc_weight=0.004,
        recipient_sawtooth_amp=0.085,
        recipient_right_shoulder=0.14,
        donor_mode_bp=145.0,
        donor_sigma_bp=15.5,
        donor_dinuc_weight=0.0025,
        donor_sawtooth_amp=0.13,
        donor_right_shoulder=0.09,
        borderline_threshold=0.050,
        rejection_threshold=0.100,
        description="Liver transplant plasma mixture (recipient ~167 bp; hepatocyte dd-cfDNA ~145 bp).",
    ),
}

VALID_ORGANS: tuple[str, ...] = tuple(ORGAN_PRESETS.keys())


def get_organ_preset(organ: str) -> OrganPreset:
    """Resolve an :class:`OrganPreset` by organ name (``kidney``, ``heart``, ``liver``)."""
    key = str(organ).strip().lower()
    if key not in ORGAN_PRESETS:
        raise ValueError(f"Unsupported transplant organ {organ!r}; expected one of {VALID_ORGANS}")
    return ORGAN_PRESETS[key]


def make_transplant_contributors(
    dd_cfdna_fraction: float,
    *,
    organ: str = "kidney",
    profile: Optional[FragmentomicsProfile] = None,
    recipient_overlay: Optional[Any] = None,
    donor_overlay: Optional[Any] = None,
    regional_dosage: Optional[Sequence[RegionalDosage]] = None,
    recipient_sex: str = "female",
    donor_sex: str = "female",
    recipient_metadata: Optional[Dict[str, Any]] = None,
    donor_metadata: Optional[Dict[str, Any]] = None,
) -> List[ContributorSpec]:
    """Build a validated 2-contributor (recipient + donor) transplant plasma mixture.

    Args:
        dd_cfdna_fraction: Donor-derived cfDNA fraction in ``[0.0, 1.0]``
            (clinical range ``0.00%`` to ``10.0%``; ``0.0`` represents a healthy
            zero-donor negative control).
        organ: One of ``"kidney"``, ``"heart"``, or ``"liver"``.
        profile: Optional :class:`FragmentomicsProfile` providing ``len_values``
            (defaults to standard ``50..520`` bp ladder).
        recipient_overlay: Optional :class:`ContributorOverlayHook` for recipient SNP alleles.
        donor_overlay: Optional :class:`ContributorOverlayHook` for donor SNP alleles.
        regional_dosage: Optional shared targeted-capture :class:`RegionalDosage` intervals
            applied identically to recipient and donor contributors.
        recipient_sex: ``"female"`` or ``"male"`` sex-chromosome dosage.
        donor_sex: ``"female"`` or ``"male"`` sex-chromosome dosage.
    """
    frac = float(dd_cfdna_fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"dd_cfdna_fraction must be in [0.0, 1.0], got {dd_cfdna_fraction!r}")

    preset = get_organ_preset(organ)
    len_values = (
        np.asarray(profile.len_values, dtype=np.int32)
        if profile is not None
        else np.arange(50, 521, dtype=np.int32)
    )
    rec_w = preset.recipient_length_weights(len_values)
    don_w = preset.donor_length_weights(len_values)

    def _sex_cf(sex: str) -> Dict[str, float]:
        s = str(sex).strip().lower()
        if s == "female":
            return {"X": 1.0, "Y": 0.0}
        if s == "male":
            return {"X": 0.5, "Y": 0.5}
        raise ValueError(f"sex must be 'female' or 'male', got {sex!r}")

    shared_dosage = list(regional_dosage) if regional_dosage is not None else []
    rec_meta = {"organ": preset.organ, **(recipient_metadata or {})}
    don_meta = {"organ": preset.organ, "dd_cfdna_fraction": frac, **(donor_metadata or {})}

    contributors = [
        ContributorSpec(
            name="recipient",
            fraction=1.0 - frac,
            role="recipient",
            length_profile="maternal",
            ploidy=2,
            chrom_factors=_sex_cf(recipient_sex),
            regional_dosage=list(shared_dosage),
            haplotype_slot=0,
            length_weights=tuple(float(x) for x in rec_w),
            haplotype_overlay=recipient_overlay,
            metadata=rec_meta,
        ),
        ContributorSpec(
            name="donor",
            fraction=frac,
            role="donor",
            length_profile="fetal",
            ploidy=2,
            chrom_factors=_sex_cf(donor_sex),
            regional_dosage=list(shared_dosage),
            haplotype_slot=1,
            length_weights=tuple(float(x) for x in don_w),
            haplotype_overlay=donor_overlay,
            metadata=don_meta,
        ),
    ]
    validate_contributors(contributors)
    return contributors


def build_transplant_hooks(
    dd_cfdna_fraction: float,
    *,
    organ: str = "kidney",
    relatedness: str = "unrelated",
    profile: Optional[FragmentomicsProfile] = None,
    recipient_overlay: Optional[Any] = None,
    donor_overlay: Optional[Any] = None,
    regional_dosage: Optional[Sequence[RegionalDosage]] = None,
    recipient_sex: str = "female",
    donor_sex: str = "female",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> ConditionHooks:
    """Assemble a complete :class:`ConditionHooks` specification for transplant cfDNA."""
    preset = get_organ_preset(organ)
    contribs = make_transplant_contributors(
        dd_cfdna_fraction,
        organ=preset.organ,
        profile=profile,
        recipient_overlay=recipient_overlay,
        donor_overlay=donor_overlay,
        regional_dosage=regional_dosage,
        recipient_sex=recipient_sex,
        donor_sex=donor_sex,
    )
    meta: Dict[str, Any] = {
        "domain": "transplant",
        "organ": preset.organ,
        "dd_cfdna_fraction": float(dd_cfdna_fraction),
        "relatedness": str(relatedness),
        "recipient_mode_bp": preset.recipient_mode_bp,
        "donor_mode_bp": preset.donor_mode_bp,
        **(extra_metadata or {}),
    }
    hooks = ConditionHooks(
        condition_name=f"transplant_{preset.organ}_{relatedness}",
        fetal_sex=donor_sex,
        fetal_fraction=float(dd_cfdna_fraction),
        contributors=contribs,
        metadata=meta,
    )
    hooks.validate()
    return hooks


__all__ = [
    "ORGAN_PRESETS",
    "OrganPreset",
    "VALID_ORGANS",
    "build_transplant_hooks",
    "get_organ_preset",
    "make_transplant_contributors",
]

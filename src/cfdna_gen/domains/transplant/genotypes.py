"""Diploid donor/recipient genotype & exact Mendelian IBD simulator for transplant dd-cfDNA.

Supports the three clinical donor relatedness regimes:
- ``"unrelated"``: standard deceased or unrelated living donor (independent Hardy-Weinberg draws;
  IBD=0 at 100% of loci).
- ``"parent_child"``: parent-to-child or child-to-parent living donor (exact IBD=1 at 100% of loci;
  zero opposite-homozygote loci).
- ``"full_sibling"``: full-sibling living donor simulated via explicit Mendelian transmission from
  two diploid parents (exact probabilities: 25% IBD=0, 50% IBD=1, 25% IBD=2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Tuple

import numpy as np

from cfdna_gen.core.genome import PackedGenome
from cfdna_gen.core.overlays.snp import DiploidSNPTable
from cfdna_gen.domains.transplant.panel import SNPPanel

RelatednessMode = Literal["unrelated", "parent_child", "full_sibling"]
VALID_RELATEDNESS_MODES: tuple[str, ...] = ("unrelated", "parent_child", "full_sibling")


def theoretical_ibd_fractions(relatedness: str) -> dict[str, float]:
    """Return theoretical Mendelian IBD state probabilities for ``relatedness``."""
    mode = str(relatedness).strip().lower()
    if mode == "unrelated":
        return {"ibd0": 1.0, "ibd1": 0.0, "ibd2": 0.0}
    if mode == "parent_child":
        return {"ibd0": 0.0, "ibd1": 1.0, "ibd2": 0.0}
    if mode == "full_sibling":
        return {"ibd0": 0.25, "ibd1": 0.50, "ibd2": 0.25}
    raise ValueError(
        f"Unsupported relatedness mode {relatedness!r}; expected one of {VALID_RELATEDNESS_MODES}"
    )


@dataclass(frozen=True)
class DonorRecipientGenotypes:
    """Phased diploid recipient and donor genotypes with per-locus Mendelian IBD state.

    Binary haplotype encodings: ``0`` = reference allele (REF), ``1`` = alternate allele (ALT).
    Diploid dosages ``recipient_gt`` / ``donor_gt`` lie in ``{0 (0/0), 1 (0/1), 2 (1/1)}``.
    """

    recipient_hap0: np.ndarray
    recipient_hap1: np.ndarray
    donor_hap0: np.ndarray
    donor_hap1: np.ndarray
    ibd_state: np.ndarray
    relatedness: str
    seed: int

    def __post_init__(self) -> None:
        r0 = np.ascontiguousarray(self.recipient_hap0, dtype=np.uint8)
        r1 = np.ascontiguousarray(self.recipient_hap1, dtype=np.uint8)
        d0 = np.ascontiguousarray(self.donor_hap0, dtype=np.uint8)
        d1 = np.ascontiguousarray(self.donor_hap1, dtype=np.uint8)
        ibd = np.ascontiguousarray(self.ibd_state, dtype=np.uint8)
        if not (r0.ndim == 1 and r0.shape == r1.shape == d0.shape == d1.shape == ibd.shape):
            raise ValueError("All genotype & IBD arrays must be 1D with identical length")
        object.__setattr__(self, "recipient_hap0", r0)
        object.__setattr__(self, "recipient_hap1", r1)
        object.__setattr__(self, "donor_hap0", d0)
        object.__setattr__(self, "donor_hap1", d1)
        object.__setattr__(self, "ibd_state", ibd)

    def __len__(self) -> int:
        return int(self.recipient_hap0.shape[0])

    @property
    def recipient_gt(self) -> np.ndarray:
        """Diploid recipient alternate allele dosage in ``{0, 1, 2}``."""
        return (self.recipient_hap0 + self.recipient_hap1).astype(np.uint8)

    @property
    def donor_gt(self) -> np.ndarray:
        """Diploid donor alternate allele dosage in ``{0, 1, 2}``."""
        return (self.donor_hap0 + self.donor_hap1).astype(np.uint8)

    @property
    def recipient_hom_mask(self) -> np.ndarray:
        """Boolean mask of recipient homozygous loci (``0/0`` or ``1/1``)."""
        rg = self.recipient_gt
        return (rg == 0) | (rg == 2)

    @property
    def opposite_hom_mask(self) -> np.ndarray:
        """Boolean mask of opposite-homozygote loci (``(0/0, 1/1)`` or ``(1/1, 0/0)``)."""
        rg = self.recipient_gt
        dg = self.donor_gt
        return ((rg == 0) & (dg == 2)) | ((rg == 2) & (dg == 0))

    @property
    def informative_hom_mask(self) -> np.ndarray:
        """Boolean mask of recipient-homozygous loci where donor carries >=1 non-recipient allele."""
        rg = self.recipient_gt
        dg = self.donor_gt
        return ((rg == 0) & (dg >= 1)) | ((rg == 2) & (dg <= 1))

    @property
    def informative_het_donor_mask(self) -> np.ndarray:
        """Boolean mask of recipient-homozygous loci where donor is heterozygous (``0/1``)."""
        rg = self.recipient_gt
        dg = self.donor_gt
        return ((rg == 0) | (rg == 2)) & (dg == 1)

    def ibd_fractions(self) -> dict[str, float]:
        """Empirical IBD=0, IBD=1, and IBD=2 fractions across all panel loci."""
        n = len(self)
        if n == 0:
            return {"ibd0": 0.0, "ibd1": 0.0, "ibd2": 0.0}
        return {
            "ibd0": float(np.count_nonzero(self.ibd_state == 0)) / float(n),
            "ibd1": float(np.count_nonzero(self.ibd_state == 1)) / float(n),
            "ibd2": float(np.count_nonzero(self.ibd_state == 2)) / float(n),
        }

    def genotype_summary(self) -> dict[str, Any]:
        """Compact summary of genotype classes, informative loci, and IBD sharing."""
        n = len(self)
        rg = self.recipient_gt
        dg = self.donor_gt
        ibd = self.ibd_fractions()
        return {
            "n_loci": n,
            "relatedness": self.relatedness,
            "seed": int(self.seed),
            "recipient_hom_count": int(np.count_nonzero(self.recipient_hom_mask)),
            "recipient_het_count": int(np.count_nonzero(rg == 1)),
            "informative_hom_count": int(np.count_nonzero(self.informative_hom_mask)),
            "informative_het_donor_count": int(np.count_nonzero(self.informative_het_donor_mask)),
            "opposite_hom_count": int(np.count_nonzero(self.opposite_hom_mask)),
            "donor_hom_ref_count": int(np.count_nonzero(dg == 0)),
            "donor_het_count": int(np.count_nonzero(dg == 1)),
            "donor_hom_alt_count": int(np.count_nonzero(dg == 2)),
            "ibd0_fraction": round(ibd["ibd0"], 6),
            "ibd1_fraction": round(ibd["ibd1"], 6),
            "ibd2_fraction": round(ibd["ibd2"], 6),
        }

    def to_allele_tables(
        self,
        panel: SNPPanel,
        genome: PackedGenome,
    ) -> Tuple[DiploidSNPTable, DiploidSNPTable]:
        """Convert binary genotypes into sorted nucleotide :class:`DiploidSNPTable` pairs.

        Returns:
            ``(recipient_table, donor_table)`` sorted by ascending global genome coordinate.
        """
        if len(panel) != len(self):
            raise ValueError(
                f"Panel size ({len(panel)}) does not match genotype length ({len(self)})"
            )
        gpos = panel.global_positions(genome)
        rec_table = DiploidSNPTable.from_genotypes(
            gpos=gpos,
            ref_codes=panel.ref_codes,
            alt_codes=panel.alt_codes,
            hap0_is_alt=self.recipient_hap0,
            hap1_is_alt=self.recipient_hap1,
        )
        don_table = DiploidSNPTable.from_genotypes(
            gpos=gpos,
            ref_codes=panel.ref_codes,
            alt_codes=panel.alt_codes,
            hap0_is_alt=self.donor_hap0,
            hap1_is_alt=self.donor_hap1,
        )
        return rec_table, don_table


def simulate_donor_recipient_genotypes(
    allele_freqs: np.ndarray | list[float],
    *,
    relatedness: str = "unrelated",
    seed: int = 42,
) -> DonorRecipientGenotypes:
    """Simulate phased diploid recipient and donor genotypes under exact Mendelian IBD.

    Args:
        allele_freqs: Population alternate allele frequencies ``p_i in (0, 1)`` for each locus.
        relatedness: One of ``"unrelated"``, ``"parent_child"``, or ``"full_sibling"``.
        seed: Deterministic integer RNG seed.
    """
    mode = str(relatedness).strip().lower()
    if mode not in VALID_RELATEDNESS_MODES:
        raise ValueError(
            f"Unsupported relatedness mode {relatedness!r}; expected one of {VALID_RELATEDNESS_MODES}"
        )

    af = np.asarray(allele_freqs, dtype=np.float64).ravel()
    if af.size == 0:
        raise ValueError("allele_freqs must be non-empty")
    if not np.all(np.isfinite(af)) or np.any(af < 0.0) or np.any(af > 1.0):
        raise ValueError("allele_freqs must be finite values in [0.0, 1.0]")

    n = int(af.size)
    rng = np.random.default_rng(int(seed))

    if mode == "unrelated":
        r0 = (rng.random(n) < af).astype(np.uint8)
        r1 = (rng.random(n) < af).astype(np.uint8)
        d0 = (rng.random(n) < af).astype(np.uint8)
        d1 = (rng.random(n) < af).astype(np.uint8)
        ibd = np.zeros(n, dtype=np.uint8)
    elif mode == "parent_child":
        # Recipient has two independent founder haplotypes; donor shares exactly 1 IBD
        # chromosome at every locus (exact Mendelian parent-offspring transmission).
        r0 = (rng.random(n) < af).astype(np.uint8)
        r1 = (rng.random(n) < af).astype(np.uint8)
        pick_r = rng.integers(0, 2, size=n, dtype=np.uint8)
        shared_allele = np.where(pick_r == 0, r0, r1).astype(np.uint8)
        unshared_allele = (rng.random(n) < af).astype(np.uint8)
        swap_d = rng.integers(0, 2, size=n, dtype=np.uint8)
        d0 = np.where(swap_d == 0, shared_allele, unshared_allele).astype(np.uint8)
        d1 = np.where(swap_d == 0, unshared_allele, shared_allele).astype(np.uint8)
        ibd = np.ones(n, dtype=np.uint8)
    else:  # full_sibling
        # Explicit diploid parental founders: Mother (m0, m1) and Father (p0, p1)
        m0 = (rng.random(n) < af).astype(np.uint8)
        m1 = (rng.random(n) < af).astype(np.uint8)
        p0 = (rng.random(n) < af).astype(np.uint8)
        p1 = (rng.random(n) < af).astype(np.uint8)

        # Independent Mendelian meiosis for recipient and full-sibling donor
        rec_m_idx = rng.integers(0, 2, size=n, dtype=np.uint8)
        rec_p_idx = rng.integers(0, 2, size=n, dtype=np.uint8)
        don_m_idx = rng.integers(0, 2, size=n, dtype=np.uint8)
        don_p_idx = rng.integers(0, 2, size=n, dtype=np.uint8)

        r0 = np.where(rec_m_idx == 0, m0, m1).astype(np.uint8)
        r1 = np.where(rec_p_idx == 0, p0, p1).astype(np.uint8)
        d0 = np.where(don_m_idx == 0, m0, m1).astype(np.uint8)
        d1 = np.where(don_p_idx == 0, p0, p1).astype(np.uint8)
        ibd = ((rec_m_idx == don_m_idx).astype(np.uint8) + (rec_p_idx == don_p_idx).astype(np.uint8)).astype(
            np.uint8
        )

    return DonorRecipientGenotypes(
        recipient_hap0=r0,
        recipient_hap1=r1,
        donor_hap0=d0,
        donor_hap1=d1,
        ibd_state=ibd,
        relatedness=mode,
        seed=int(seed),
    )


__all__ = [
    "DonorRecipientGenotypes",
    "RelatednessMode",
    "VALID_RELATEDNESS_MODES",
    "simulate_donor_recipient_genotypes",
    "theoretical_ibd_fractions",
]

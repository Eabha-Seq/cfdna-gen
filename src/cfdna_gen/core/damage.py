"""Calibrated pre-PCR DNA damage floor for duplex cfDNA sequencing.

Models strand-specific pre-PCR DNA lesions applied to original double-stranded
molecules *before* PCR amplification:

1. **8-oxoG oxidative damage (`G>T` on Watson, `C>A` in reference coordinates
   on Crick):** Occurs on a single strand prior to PCR, so all PCR copies of
   that strand (and therefore SSCS) inherit the lesion, while true duplex
   consensus (DCS) compares Watson (`AB`) and Crick (`BA`) strands and rejects
   the single-strand artifact.
2. **End-repair cytosine deamination (`C>T` on Watson, `G>A` in reference
   coordinates on Crick):** Exponentially elevated near fragment 5' and 3'
   ends (characteristic of cfDNA overhangs and library end-repair). Retained
   by SSCS; filtered out by DCS.
3. **Calibrated double-strand duplex error floor (`~1e-6` to `1e-5`):** Models
   rare double-strand pre-PCR lesions (e.g. 5'-overhang end-repair fill-in
   copying a lesion onto both strands) matching empirical SEQC2 duplex error
   floors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .genome import COMPLEMENT_LUT

# Base encoding: A=0, C=1, G=2, T=3, N=4
_ALT_SUBSTITUTIONS = np.array(
    [
        [1, 2, 3],  # A -> C, G, T
        [0, 2, 3],  # C -> A, G, T
        [0, 1, 3],  # G -> A, C, T
        [0, 1, 2],  # T -> A, C, G
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class DamageConfig:
    """Biophysical parameters for pre-PCR single-strand and duplex DNA damage."""

    # Pre-PCR single-strand 8-oxoG rate per G base on each strand (G>T on Watson, C>A on Crick)
    oxog_rate: float = 3.0e-4
    # Pre-PCR single-strand cytosine deamination rate per C base at d=0 from fragment end
    deam_end_rate: float = 2.0e-3
    # Pre-PCR single-strand interior cytosine deamination rate per C base
    deam_interior_rate: float = 1.5e-4
    # Exponential decay scale (bp) for fragment-end cytosine deamination
    deam_end_decay_bp: float = 4.0
    # Calibrated SEQC2 double-strand residual error floor (per base across all ACGT, ~1e-6 to 1e-5)
    duplex_floor_rate: float = 3.0e-6
    # Mild elevation of double-strand end-repair fill-in within <= 5 bp of ends (mean-preserving)
    duplex_end_boost: float = 2.0
    # Distance threshold (bp) used for end vs interior telemetry reporting
    end_window_bp: int = 5

    def __post_init__(self) -> None:
        if self.oxog_rate < 0.0 or self.oxog_rate > 0.25:
            raise ValueError(f"oxog_rate must be in [0, 0.25], got {self.oxog_rate}")
        if self.deam_end_rate < 0.0 or self.deam_end_rate > 0.5:
            raise ValueError(f"deam_end_rate must be in [0, 0.5], got {self.deam_end_rate}")
        if self.deam_interior_rate < 0.0 or self.deam_interior_rate > 0.25:
            raise ValueError(f"deam_interior_rate must be in [0, 0.25], got {self.deam_interior_rate}")
        if self.deam_end_decay_bp <= 0.0:
            raise ValueError(f"deam_end_decay_bp must be > 0, got {self.deam_end_decay_bp}")
        if self.duplex_floor_rate < 0.0 or self.duplex_floor_rate > 0.05:
            raise ValueError(f"duplex_floor_rate must be in [0, 0.05], got {self.duplex_floor_rate}")


@dataclass
class DamageStats:
    """Summary counts and empirical rates from a pre-PCR damage pass."""

    n_molecules: int
    total_valid_bases: int
    total_end_bases: int
    total_interior_bases: int
    watson_oxog_events: int  # G>T on Watson (ref G>T on AB)
    crick_oxog_events: int  # G>T on Crick (ref C>A on BA)
    watson_deam_events: int  # C>T on Watson (ref C>T on AB)
    crick_deam_events: int  # C>T on Crick (ref G>A on BA)
    deam_end_events: int
    deam_interior_events: int
    duplex_floor_events: int

    @property
    def total_oxog_events(self) -> int:
        return self.watson_oxog_events + self.crick_oxog_events

    @property
    def total_deam_events(self) -> int:
        return self.watson_deam_events + self.crick_deam_events

    @property
    def single_strand_damage_rate(self) -> float:
        """Mean per-strand-base pre-PCR single-strand damage rate (2 strands per molecule)."""
        denom = 2 * self.total_valid_bases
        if denom <= 0:
            return 0.0
        return (self.total_oxog_events + self.total_deam_events) / float(denom)

    @property
    def duplex_floor_empirical_rate(self) -> float:
        if self.total_valid_bases <= 0:
            return 0.0
        return self.duplex_floor_events / float(self.total_valid_bases)

    @property
    def deam_end_rate_empirical(self) -> float:
        denom = 2 * self.total_end_bases
        return (self.deam_end_events / float(denom)) if denom > 0 else 0.0

    @property
    def deam_interior_rate_empirical(self) -> float:
        denom = 2 * self.total_interior_bases
        return (self.deam_interior_events / float(denom)) if denom > 0 else 0.0

    @property
    def deam_end_enrichment(self) -> float:
        interior = self.deam_interior_rate_empirical
        if interior <= 0.0:
            return 0.0
        return self.deam_end_rate_empirical / interior

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_molecules": self.n_molecules,
            "total_valid_bases": self.total_valid_bases,
            "watson_oxog_events": self.watson_oxog_events,
            "crick_oxog_events": self.crick_oxog_events,
            "watson_deam_events": self.watson_deam_events,
            "crick_deam_events": self.crick_deam_events,
            "deam_end_events": self.deam_end_events,
            "deam_interior_events": self.deam_interior_events,
            "duplex_floor_events": self.duplex_floor_events,
            "single_strand_damage_rate": self.single_strand_damage_rate,
            "duplex_floor_empirical_rate": self.duplex_floor_empirical_rate,
            "deam_end_enrichment": self.deam_end_enrichment,
        }


def apply_pre_pcr_damage(
    watson_mol: np.ndarray,
    crick_on_ref_mol: np.ndarray,
    eff_lengths: np.ndarray,
    config: DamageConfig,
    rng: np.random.Generator,
    *,
    chunk_molecules: int = 4096,
) -> tuple[np.ndarray, np.ndarray, DamageStats]:
    """Apply calibrated pre-PCR single-strand and double-strand DNA damage in-place on copies.

    Representation:
        ``watson_mol[i, p]`` is the nucleotide on the Watson (`+`) strand at offset ``p``
        (``0 <= p < eff_lengths[i]``).
        ``crick_on_ref_mol[i, p]`` is the actual nucleotide on the Crick (`-`) strand
        paired opposite ``watson_mol[i, p]`` (before damage, ``COMPLEMENT_LUT[watson_mol]``).

    Single-strand lesions:
        - Watson 8-oxoG: ``watson == G (2) -> T (3)`` (observed as ``G>T`` on `AB` reads;
          Crick remains ``C`` so `BA` reads see reference ``G``).
        - Crick 8-oxoG: ``crick == G (2) -> T (3)`` (observed as ``C>A`` on `BA` reads in
          reference `+` coordinates; Watson remains ``C`` so `AB` reads see reference ``C``).
        - Watson deamination: ``watson == C (1) -> T (3)`` (observed as ``C>T`` on `AB`).
        - Crick deamination: ``crick == C (1) -> T (3)`` (observed as ``G>A`` on `BA`).

    Double-strand lesions (SEQC2 duplex error floor):
        - Mutates ``watson[i, p] -> alt`` AND ``crick[i, p] -> COMPLEMENT_LUT[alt]`` so
          both `AB` and `BA` strands agree on the rare double-strand artifact.
    """
    w_out = watson_mol.copy()
    c_out = crick_on_ref_mol.copy()
    lens = np.asarray(eff_lengths, dtype=np.int64)
    n_mol = int(w_out.shape[0])
    width = int(w_out.shape[1]) if n_mol > 0 else 0

    if n_mol == 0 or width == 0:
        return (
            w_out,
            c_out,
            DamageStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        )

    col_idx = np.arange(width, dtype=np.int64)[None, :]
    decay_lut = np.exp(-np.arange(width + 1, dtype=np.float32) / np.float32(config.deam_end_decay_bp))
    deam_p_by_dist = np.clip(
        np.float32(config.deam_interior_rate) + np.float32(config.deam_end_rate) * decay_lut,
        0.0,
        1.0,
    )
    end_win = int(config.end_window_bp)

    total_valid = 0
    total_end = 0
    total_interior = 0
    w_oxog = 0
    c_oxog = 0
    w_deam = 0
    c_deam = 0
    deam_end_cnt = 0
    deam_int_cnt = 0
    ds_cnt = 0

    step = max(1, int(chunk_molecules))
    oxog_p = np.float32(config.oxog_rate)
    ds_base = float(config.duplex_floor_rate)
    ds_boost = max(1.0, float(config.duplex_end_boost))

    for start in range(0, n_mol, step):
        end = min(n_mol, start + step)
        w_blk = w_out[start:end]
        c_blk = c_out[start:end]
        l_blk = lens[start:end]

        in_mol = col_idx < l_blk[:, None]
        valid = in_mol & (w_blk < 4) & (c_blk < 4)
        n_val_blk = int(np.count_nonzero(valid))
        if n_val_blk == 0:
            continue

        dist = np.minimum(col_idx, np.maximum(0, (l_blk[:, None] - 1) - col_idx))
        is_end = valid & (dist < end_win)
        n_end_blk = int(np.count_nonzero(is_end))
        total_valid += n_val_blk
        total_end += n_end_blk
        total_interior += n_val_blk - n_end_blk

        # 1. Pre-PCR single-strand 8-oxoG (G -> T independently on Watson and Crick)
        if config.oxog_rate > 0.0:
            w_is_g = valid & (w_blk == 2)
            if np.any(w_is_g):
                gi, gj = np.nonzero(w_is_g)
                hit = rng.random(len(gi), dtype=np.float32) < oxog_p
                if np.any(hit):
                    w_blk[gi[hit], gj[hit]] = 3  # G -> T on Watson
                    w_oxog += int(np.count_nonzero(hit))

            c_is_g = valid & (c_blk == 2)
            if np.any(c_is_g):
                gi, gj = np.nonzero(c_is_g)
                hit = rng.random(len(gi), dtype=np.float32) < oxog_p
                if np.any(hit):
                    c_blk[gi[hit], gj[hit]] = 3  # G -> T on Crick (ref C>A)
                    c_oxog += int(np.count_nonzero(hit))

        # 2. Pre-PCR single-strand end-enriched cytosine deamination (C -> T on Watson & Crick)
        if config.deam_end_rate > 0.0 or config.deam_interior_rate > 0.0:
            w_is_c = valid & (w_blk == 1)
            if np.any(w_is_c):
                ci, cj = np.nonzero(w_is_c)
                d_c = dist[ci, cj]
                p_c = deam_p_by_dist[d_c]
                hit = rng.random(len(ci), dtype=np.float32) < p_c
                if np.any(hit):
                    hi, hj = ci[hit], cj[hit]
                    w_blk[hi, hj] = 3  # C -> T on Watson
                    n_h = len(hi)
                    w_deam += n_h
                    n_he = int(np.count_nonzero(d_c[hit] < end_win))
                    deam_end_cnt += n_he
                    deam_int_cnt += n_h - n_he

            c_is_c = valid & (c_blk == 1)
            if np.any(c_is_c):
                ci, cj = np.nonzero(c_is_c)
                d_c = dist[ci, cj]
                p_c = deam_p_by_dist[d_c]
                hit = rng.random(len(ci), dtype=np.float32) < p_c
                if np.any(hit):
                    hi, hj = ci[hit], cj[hit]
                    c_blk[hi, hj] = 3  # C -> T on Crick (ref G>A)
                    n_h = len(hi)
                    c_deam += n_h
                    n_he = int(np.count_nonzero(d_c[hit] < end_win))
                    deam_end_cnt += n_he
                    deam_int_cnt += n_h - n_he

        # 3. Calibrated SEQC2 double-strand residual error floor (mean-preserving end boost)
        if ds_base > 0.0:
            frac_end = n_end_blk / float(n_val_blk)
            norm_denom = frac_end * ds_boost + (1.0 - frac_end)
            p_int_ds = ds_base / max(norm_denom, 1e-12)
            p_end_ds = min(1.0, p_int_ds * ds_boost)

            # Exact sparse Binomial draw on interior and end pools (fast and exact at 1e-6!)
            n_int_blk = n_val_blk - n_end_blk
            k_end = int(rng.binomial(n_end_blk, p_end_ds)) if n_end_blk > 0 else 0
            k_int = int(rng.binomial(n_int_blk, p_int_ds)) if n_int_blk > 0 else 0

            if k_end > 0:
                ei, ej = np.nonzero(is_end)
                sel = rng.choice(len(ei), size=min(k_end, len(ei)), replace=False)
                si, sj = ei[sel], ej[sel]
                ref_b = w_blk[si, sj]
                alt_choice = rng.integers(0, 3, size=len(si))
                alt_b = _ALT_SUBSTITUTIONS[ref_b, alt_choice]
                w_blk[si, sj] = alt_b
                c_blk[si, sj] = COMPLEMENT_LUT[alt_b]
                ds_cnt += len(si)

            if k_int > 0:
                is_int = valid & (~is_end)
                ii, ij = np.nonzero(is_int)
                sel = rng.choice(len(ii), size=min(k_int, len(ii)), replace=False)
                si, sj = ii[sel], ij[sel]
                ref_b = w_blk[si, sj]
                alt_choice = rng.integers(0, 3, size=len(si))
                alt_b = _ALT_SUBSTITUTIONS[ref_b, alt_choice]
                w_blk[si, sj] = alt_b
                c_blk[si, sj] = COMPLEMENT_LUT[alt_b]
                ds_cnt += len(si)

        w_out[start:end] = w_blk
        c_out[start:end] = c_blk

    stats = DamageStats(
        n_molecules=n_mol,
        total_valid_bases=total_valid,
        total_end_bases=total_end,
        total_interior_bases=total_interior,
        watson_oxog_events=w_oxog,
        crick_oxog_events=c_oxog,
        watson_deam_events=w_deam,
        crick_deam_events=c_deam,
        deam_end_events=deam_end_cnt,
        deam_interior_events=deam_int_cnt,
        duplex_floor_events=ds_cnt,
    )
    return w_out, c_out, stats


__all__ = [
    "DamageConfig",
    "DamageStats",
    "apply_pre_pcr_damage",
]

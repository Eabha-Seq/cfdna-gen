"""
Position sampler for assigning genomic positions to generated cfDNA fragments.

Samples positions from coverage-weighted bins, ensuring realistic spatial
distribution across the genome based on condition-modified coverage profiles.
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
import numpy as np
from dataclasses import dataclass
from loguru import logger

from cfdna_gen.domains.nipt.assembly_gaps import (
    GAP_BIN_OVERLAP,
    assembly_gaps,
    overlap_length,
    snap_position_out_of_gap,
    usable_intervals,
)

# Illumina/PCR peak. Old linear weights *raised* GC-rich bins and oversampled chr19.
GC_OPTIMUM = 0.40
GC_BIAS_K = 8.0
AUTOSOMES = [str(i) for i in range(1, 23)]


# GRCh38 chromosome sizes (matching bin_extractor.py)
CHROM_SIZES = {
    '1': 248956422, '2': 242193529, '3': 198295559, '4': 190214555,
    '5': 181538259, '6': 170805979, '7': 159345973, '8': 145138636,
    '9': 138394717, '10': 133797422, '11': 135086622, '12': 133275309,
    '13': 114364328, '14': 107043718, '15': 101991189, '16': 90338345,
    '17': 83257441, '18': 80373285, '19': 58617616, '20': 64444167,
    '21': 46709983, '22': 50818468, 'X': 156040895, 'Y': 57227415,
}

CHROM_ORDER = [str(i) for i in range(1, 23)] + ['X', 'Y']

# Default number of bins at 1MB resolution
N_BINS = 3102


def _load_autosome_sample_targets() -> Dict[str, float]:
    here = Path(__file__).resolve()
    candidates = (
        here.parent / "assets" / "autosome_sample_targets.json",
        here.parents[2] / "data" / "coverage_model" / "autosome_sample_targets.json",
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text())
        raw = payload.get("autosomes") or {}
        targets = {str(k): float(v) for k, v in raw.items() if float(v) > 0}
        total = sum(targets.get(c, 0.0) for c in AUTOSOMES)
        if total <= 0:
            return {}
        return {c: targets[c] / total for c in AUTOSOMES if c in targets}
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.debug(f"Could not load autosome sample targets: {exc}")
        return {}


@dataclass
class BinInfo:
    """Information about a genomic bin."""
    chromosome: str
    start: int
    end: int
    bin_idx: int
    gc_content: float = 0.5

    @property
    def size(self) -> int:
        return self.end - self.start


class PositionSampler:
    """
    Sample genomic positions for cfDNA fragments based on coverage weights.

    Uses 1MB genomic bins to assign positions. Coverage weights can be
    modified by conditions (aneuploidies, microdeletions) before sampling.
    """

    def __init__(
        self,
        bin_size: int = 1_000_000,
        gc_by_bin: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize position sampler.

        Args:
            bin_size: Size of each genomic bin in base pairs
            gc_by_bin: Optional GC content per bin (loaded from ReferenceGC)
            seed: Random seed for reproducibility
        """
        self.bin_size = bin_size
        self.rng = np.random.RandomState(seed)
        self._autosome_targets = _load_autosome_sample_targets()

        # Build bin information
        self.bins: List[BinInfo] = []
        self.chrom_to_bins: Dict[str, List[int]] = {c: [] for c in CHROM_ORDER}

        bin_idx = 0
        for chrom in CHROM_ORDER:
            chrom_size = CHROM_SIZES[chrom]
            for start in range(0, chrom_size, bin_size):
                end = min(start + bin_size, chrom_size)
                gc = gc_by_bin[bin_idx] if gc_by_bin is not None else 0.5

                self.bins.append(BinInfo(
                    chromosome=chrom,
                    start=start,
                    end=end,
                    bin_idx=bin_idx,
                    gc_content=gc,
                ))
                self.chrom_to_bins[chrom].append(bin_idx)
                bin_idx += 1

        self.n_bins = len(self.bins)

        # Precompute chromosome bin ranges for fast lookup
        self._chrom_bin_ranges: Dict[str, Tuple[int, int]] = {}
        start_idx = 0
        for chrom in CHROM_ORDER:
            n_chrom_bins = len(self.chrom_to_bins[chrom])
            self._chrom_bin_ranges[chrom] = (start_idx, start_idx + n_chrom_bins)
            start_idx += n_chrom_bins

        # Arrays for vectorized sampling (1M+ fragments)
        self._bin_starts = np.fromiter(
            (b.start for b in self.bins), dtype=np.int64, count=self.n_bins
        )
        self._bin_sizes = np.fromiter(
            (b.size for b in self.bins), dtype=np.int64, count=self.n_bins
        )
        self._bin_chroms = np.array([b.chromosome for b in self.bins], dtype=object)
        self._bin_chrom_sizes = np.fromiter(
            (CHROM_SIZES[b.chromosome] for b in self.bins),
            dtype=np.int64,
            count=self.n_bins,
        )
        gap_mask = np.zeros(self.n_bins, dtype=bool)
        for i, bin_info in enumerate(self.bins):
            gaps = assembly_gaps(bin_info.chromosome)
            if not gaps:
                continue
            overlap = overlap_length(bin_info.start, bin_info.end, gaps)
            if overlap / max(bin_info.size, 1) >= GAP_BIN_OVERLAP:
                gap_mask[i] = True
        self._bin_is_gap = gap_mask
        self._usable_by_chrom: Dict[str, List[Tuple[int, int]]] = {
            chrom: usable_intervals(chrom, CHROM_SIZES[chrom]) for chrom in CHROM_ORDER
        }

        logger.info(
            f"PositionSampler initialized with {self.n_bins} bins "
            f"({bin_size/1e6:.0f}MB each, {int(gap_mask.sum())} assembly-gap bins)"
        )

    def reseed(self, seed: int) -> None:
        """Replace the instance RNG. Call once per sample; do not share streams."""
        self.rng = np.random.RandomState(int(seed) % (2**32))

    def _active_rng(self, rng: Optional[np.random.Generator] = None):
        return self.rng if rng is None else rng

    @classmethod
    def from_reference_gc(
        cls,
        gc_file: str,
        bin_size: int = 1_000_000,
        seed: Optional[int] = None,
    ) -> "PositionSampler":
        """
        Create sampler with GC content from precomputed file.

        Args:
            gc_file: Path to .npy file with GC content per bin
            bin_size: Bin size in base pairs
            seed: Random seed

        Returns:
            PositionSampler instance
        """
        gc_by_bin = np.load(gc_file)
        return cls(bin_size=bin_size, gc_by_bin=gc_by_bin, seed=seed)

    def get_baseline_weights(self) -> np.ndarray:
        """
        Get baseline coverage weights based on bin sizes, GC bias, and mappability.

        Applies three layers:
        1. Size-proportional (larger bins → more coverage)
        2. GC bias (PCR amplification favors ~40% GC, penalizes extremes)
        3. Mappability (known segdup/LCR regions get reduced weight)

        Returns:
            Normalized weights array [n_bins]
        """
        weights = np.array([b.size for b in self.bins], dtype=np.float32)

        # Apply GC bias weights
        gc_weights = self._compute_gc_bias_weights()
        weights *= gc_weights

        # Apply mappability weights
        map_weights = self._compute_mappability_weights()
        weights *= map_weights
        weights = weights / weights.sum()
        return self._apply_autosome_targets(weights)

    def get_size_only_weights(self) -> np.ndarray:
        """Get weights based only on bin sizes (no GC/mappability correction)."""
        weights = np.array([b.size for b in self.bins], dtype=np.float32)
        return weights / weights.sum()

    def _compute_gc_bias_weights(self) -> np.ndarray:
        """Compute per-bin GC bias weights simulating PCR amplification bias.

        Unimodal around 40% GC (PCR / Illumina). The previous linear form
        increased weight with GC, which oversampled chr19 and chr17.

        Fragments from extreme AT- or GC-rich bins are down-weighted.
        """
        gc_arr = np.array([b.gc_content for b in self.bins], dtype=np.float64)
        gc_weights = 1.0 - GC_BIAS_K * (gc_arr - GC_OPTIMUM) ** 2
        return np.clip(gc_weights, 0.35, 1.0).astype(np.float32)

    def _apply_autosome_targets(self, weights: np.ndarray) -> np.ndarray:
        """Rescale each autosome so sampled shares match unique-map reality.

        Targets are pre-MAPQ sample shares: real MAPQ>=30 fraction divided by
        observed MAPQ survival, so after align+MAPQ>=30 the mix matches real
        cfDNA (chr19 down, large autosomes up).
        """
        targets = self._autosome_targets
        if not targets:
            return weights
        w = np.asarray(weights, dtype=np.float64).copy()
        auto_mass = 0.0
        spans = {}
        for chrom in AUTOSOMES:
            start, end = self.get_chromosome_bins(chrom)
            spans[chrom] = (start, end)
            auto_mass += float(w[start:end].sum())
        if auto_mass <= 0:
            return weights
        for chrom in AUTOSOMES:
            target = targets.get(chrom)
            if target is None or target <= 0:
                continue
            start, end = spans[chrom]
            current = float(w[start:end].sum())
            if current <= 0:
                continue
            w[start:end] *= (float(target) * auto_mass) / current
        total = float(w.sum())
        if total <= 0:
            return weights
        return (w / total).astype(weights.dtype)

    def _compute_mappability_weights(self) -> np.ndarray:
        """Compute per-bin mappability weights from known low-mappability regions.

        Reduces sampling weight for bins overlapping segmental duplications
        and LCR regions where reads multi-map and don't contribute to
        detection signal. This makes synthetic coverage profiles match
        real post-alignment coverage patterns.
        """
        weights = np.ones(self.n_bins, dtype=np.float32)

        for region_name, (chrom, start, end, map_weight) in _KNOWN_LOW_MAPPABILITY.items():
            overlapping = self.get_region_bins(chrom, start, end)
            for bin_idx in overlapping:
                # Apply the worst (lowest) weight if multiple regions overlap
                weights[bin_idx] = min(weights[bin_idx], map_weight)

        n_affected = int(np.sum(weights < 1.0))
        if n_affected > 0:
            logger.debug(f"Mappability weights applied to {n_affected} bins")

        return weights

    def get_chromosome_bins(self, chrom: str) -> Tuple[int, int]:
        """
        Get bin index range for a chromosome.

        Args:
            chrom: Chromosome name (e.g., "21", "X")

        Returns:
            (start_bin_idx, end_bin_idx) tuple
        """
        return self._chrom_bin_ranges[chrom]

    def get_bin_gc(self, bin_idx: int) -> float:
        """Get GC content for a specific bin."""
        return self.bins[bin_idx].gc_content

    def sample_positions(
        self,
        n_fragments: int,
        coverage_weights: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[str, int, str, int]]:
        """
        Sample genomic positions for fragments.

        Args:
            n_fragments: Number of fragments to sample positions for
            coverage_weights: Bin-level coverage weights [n_bins], normalized or not
                             If None, uses baseline weights from bin sizes
            rng: Explicit Generator / RandomState. Defaults to ``self.rng``.

        Returns:
            List of (chromosome, position, strand, bin_idx) tuples
        """
        if coverage_weights is None:
            coverage_weights = self.get_baseline_weights()
        else:
            # Normalize weights
            coverage_weights = np.array(coverage_weights, dtype=np.float64)
            total = coverage_weights.sum()
            if total > 0:
                coverage_weights = coverage_weights / total
            else:
                coverage_weights = self.get_baseline_weights()

        coverage_weights = self.redistribute_assembly_gap_weights(coverage_weights)

        # Sample bins according to coverage weights
        bin_indices = self._active_rng(rng).choice(
            self.n_bins,
            size=n_fragments,
            replace=True,
            p=coverage_weights,
        )
        return self._positions_from_bins(bin_indices, rng=rng)

    def sample_positions_by_bin(
        self,
        bin_counts: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[str, int, str, int]]:
        """
        Sample positions with exact counts per bin.

        Useful when you need precise control over coverage distribution.

        Args:
            bin_counts: Number of fragments per bin [n_bins]

        Returns:
            List of (chromosome, position, strand, bin_idx) tuples
        """
        positions = []
        active = self._active_rng(rng)

        for bin_idx, count in enumerate(bin_counts):
            if count <= 0:
                continue

            bin_info = self.bins[bin_idx]
            count = int(count)

            # Generate positions within bin
            if hasattr(active, "integers"):
                offsets = active.integers(0, bin_info.size, size=count)
            else:
                offsets = active.randint(0, bin_info.size, size=count)
            strands = active.choice(["+", "-"], size=count)

            for offset, strand in zip(offsets, strands):
                positions.append((
                    bin_info.chromosome,
                    bin_info.start + offset,
                    strand,
                    bin_idx,
                ))

        # Shuffle to mix chromosomes
        active.shuffle(positions)

        return positions

    def sample_positions_for_fetal_maternal(
        self,
        n_fragments: int,
        fetal_fraction: float,
        coverage_weights: np.ndarray,
        fetal_coverage_modifier: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        maternal_coverage_modifier: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[str, int, str, int]], List[bool]]:
        """
        Sample positions with fetal/maternal origin tracking.

        For conditions like aneuploidies, fetal fragments should have
        modified coverage on affected chromosomes.

        Args:
            n_fragments: Total fragments to generate
            fetal_fraction: Fraction of fragments from fetal origin
            coverage_weights: Baseline coverage weights [n_bins]
            fetal_coverage_modifier: Optional per-bin multiplier for fetal fragments
                                    (e.g., 1.5 for chr21 in T21)
            rng: Explicit Generator / RandomState. Defaults to ``self.rng``.

        Returns:
            Tuple of:
              - List of (chromosome, position, strand, bin_idx) tuples
              - List of is_fetal booleans
        """
        chroms, positions_i, plus, bin_idxs, is_fetal = (
            self.sample_positions_for_fetal_maternal_arrays(
                n_fragments=n_fragments,
                fetal_fraction=fetal_fraction,
                coverage_weights=coverage_weights,
                fetal_coverage_modifier=fetal_coverage_modifier,
                rng=rng,
                maternal_coverage_modifier=maternal_coverage_modifier,
            )
        )
        strands = np.where(plus, "+", "-")
        packed = list(
            zip(
                chroms.tolist(),
                positions_i.tolist(),
                strands.tolist(),
                bin_idxs.tolist(),
            )
        )
        return packed, is_fetal.tolist()

    def sample_positions_for_fetal_maternal_arrays(
        self,
        n_fragments: int,
        fetal_fraction: float,
        coverage_weights: np.ndarray,
        fetal_coverage_modifier: Optional[np.ndarray] = None,
        include_chroms: bool = True,
        rng: Optional[np.random.Generator] = None,
        maternal_coverage_modifier: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Array form for 16M-fragment plans. No Python tuples.

        Returns ``(chroms, positions, plus_strand, bin_idx, is_fetal)``.
        ``plus_strand`` is True for ``+``. Pass ``include_chroms=False`` to
        skip the 16M object-string gather; look chroms up from ``bin_idx``.
        """
        return self._sample_fetal_maternal_arrays(
            n_fragments,
            fetal_fraction,
            coverage_weights,
            fetal_coverage_modifier,
            include_chroms=include_chroms,
            rng=rng,
            maternal_coverage_modifier=maternal_coverage_modifier,
        )

    def _sample_fetal_maternal_arrays(
        self,
        n_fragments: int,
        fetal_fraction: float,
        coverage_weights: np.ndarray,
        fetal_coverage_modifier: Optional[np.ndarray],
        include_chroms: bool,
        rng: Optional[np.random.Generator] = None,
        maternal_coverage_modifier: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Shared implementation for list + array fetal/maternal sampling."""
        n_fetal = int(n_fragments * fetal_fraction)
        n_maternal = n_fragments - n_fetal
        active = self._active_rng(rng)

        maternal_raw = np.array(coverage_weights, dtype=np.float64)
        if maternal_coverage_modifier is not None:
            maternal_raw = maternal_raw * np.asarray(maternal_coverage_modifier, dtype=np.float64)
        maternal_weights = self.redistribute_assembly_gap_weights(maternal_raw)
        maternal_bins = active.choice(
            self.n_bins, size=n_maternal, replace=True, p=maternal_weights
        )

        fetal_weights = np.array(coverage_weights, dtype=np.float64)
        if fetal_coverage_modifier is not None:
            fetal_weights = fetal_weights * fetal_coverage_modifier
        fetal_weights = self.redistribute_assembly_gap_weights(fetal_weights)
        fetal_bins = active.choice(
            self.n_bins, size=n_fetal, replace=True, p=fetal_weights
        )

        all_bins = np.concatenate([maternal_bins, fetal_bins]).astype(np.int32, copy=False)
        is_fetal = np.zeros(n_fragments, dtype=bool)
        if n_fetal:
            is_fetal[n_maternal:] = True

        offsets, plus = self._offsets_and_plus(all_bins, rng=rng)
        positions_i = self._bin_starts[all_bins] + offsets
        positions_i, all_bins = self._snap_gap_loci(all_bins, positions_i, rng=rng)

        perm = active.permutation(n_fragments)
        chroms = self._bin_chroms[all_bins][perm] if include_chroms else None
        return (
            chroms,
            positions_i[perm],
            plus[perm],
            all_bins[perm],
            is_fetal[perm],
        )

    def redistribute_assembly_gap_weights(self, weights: np.ndarray) -> np.ndarray:
        """Zero assembly-gap bins and drop that mass.

        PR #18 stopped sampling N-runs so headers no longer advertise loci the
        AR model cannot condition on. Keeping per-chrom mass then dumped
        15–25% extra weight onto acrocentric q-arms (13/14/15/21/22), which
        outranks mixed T21 (``1 + 0.5×FF``) on WisecondorX panels built from
        real or pre-PR18 coverage.

        Real cfDNA scales with mappable length. Fetal T21 is still 1.5× on
        remaining chr21 bins, so among mappable sequence mixed chr21 stays
        ``1 + 0.5×FF``.
        """
        w = np.asarray(weights, dtype=np.float64).copy()
        if w.size != self.n_bins:
            raise ValueError(
                f"coverage weights length {w.size} != n_bins {self.n_bins}"
            )
        gap = self._bin_is_gap
        w[gap] = 0.0
        total = float(w.sum())
        if total <= 0:
            fallback = np.where(gap, 0.0, 1.0)
            fallback_sum = float(fallback.sum())
            if fallback_sum <= 0:
                raise ValueError("No usable bins remain after assembly-gap exclusion")
            return (fallback / fallback_sum).astype(np.float64)
        return w / total

    def scale_autosomes_to_dropped_baseline(self, weights: np.ndarray) -> np.ndarray:
        """Put JSON autosome *read* shares onto remaining (non-gap) bins.

        Gap-drop must not shrink chr21 below Lun unique-map. The JSON is the
        intended fraction of autosome fragments, all on mappable sequence —
        the same space WisecondorX (MAPQ≥1) and Lun idxstats use.

        Call this on the diploid profile *before* the fetal 1.5× modifier.
        """
        w = np.asarray(weights, dtype=np.float64).copy()
        if w.size != self.n_bins:
            raise ValueError(
                f"coverage weights length {w.size} != n_bins {self.n_bins}"
            )
        w[self._bin_is_gap] = 0.0
        targets = self._autosome_targets
        spans = {chrom: self.get_chromosome_bins(chrom) for chrom in AUTOSOMES}
        w_auto = sum(float(w[start:end].sum()) for start, end in spans.values())
        if w_auto <= 0 or not targets:
            total = float(w.sum())
            if total <= 0:
                raise ValueError("No usable autosome mass after assembly-gap exclusion")
            return w / total
        for chrom in AUTOSOMES:
            target = targets.get(chrom)
            if target is None or target <= 0:
                continue
            start, end = spans[chrom]
            current = float(w[start:end].sum())
            if current <= 0:
                continue
            w[start:end] *= (float(target) * w_auto) / current
        total = float(w.sum())
        if total <= 0:
            raise ValueError("Autosome rescaling removed all mass")
        return w / total

    def bin_index_for(self, chrom: str, pos: int) -> int:
        """1 Mb bin index for a chromosome coordinate."""
        start, end = self.get_chromosome_bins(str(chrom))
        rel = int(pos) // self.bin_size
        return int(min(start + rel, end - 1))

    def _snap_gap_loci(
        self,
        bin_idxs: np.ndarray,
        positions: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Move starts that still sit in a gap (mixed bins / window overlap)."""
        pos = np.asarray(positions, dtype=np.int64).copy()
        bins = np.asarray(bin_idxs, dtype=np.int32).copy()
        if pos.size == 0:
            return pos, bins
        chroms = self._bin_chroms[bins]
        for chrom in CHROM_ORDER:
            gaps = assembly_gaps(chrom)
            if not gaps:
                continue
            idx = np.flatnonzero(chroms == chrom)
            if idx.size == 0:
                continue
            chrom_pos = pos[idx]
            in_gap = np.zeros(idx.size, dtype=bool)
            for gap_s, gap_e in gaps:
                in_gap |= (chrom_pos >= gap_s) & (chrom_pos < gap_e)
            if not in_gap.any():
                continue
            n_move = int(in_gap.sum())
            new_pos = np.empty(n_move, dtype=np.int64)
            chrom_size = CHROM_SIZES[chrom]
            active = self._active_rng(rng)
            for i in range(n_move):
                new_pos[i] = snap_position_out_of_gap(
                    chrom, int(chrom_pos[in_gap][i]), 1, chrom_size, active
                )
            dest = idx[in_gap]
            pos[dest] = new_pos
            bins[dest] = np.fromiter(
                (self.bin_index_for(chrom, int(p)) for p in new_pos),
                dtype=np.int32,
                count=n_move,
            )
        return pos, bins

    def _offsets_and_plus(
        self,
        bin_indices: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized in-bin offset and plus-strand mask. Offset support matches randint(0, size)."""
        n = int(bin_indices.size)
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
        sizes = self._bin_sizes[bin_indices]
        active = self._active_rng(rng)
        # RandomState.random is [0, 1), so this stays in [0, size)
        offsets = (active.random(n) * sizes).astype(np.int64)
        plus = active.random(n) < 0.5
        return offsets, plus

    def _offsets_and_strands(
        self,
        bin_indices: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        offsets, plus = self._offsets_and_plus(bin_indices, rng=rng)
        return offsets, np.where(plus, "+", "-")

    def _positions_from_bins(
        self,
        bin_indices: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[str, int, str, int]]:
        offsets, strands = self._offsets_and_strands(bin_indices, rng=rng)
        positions_i = self._bin_starts[bin_indices] + offsets
        positions_i, bin_indices = self._snap_gap_loci(
            bin_indices, positions_i, rng=rng
        )
        return list(
            zip(
                self._bin_chroms[bin_indices].tolist(),
                positions_i.tolist(),
                strands.tolist(),
                np.asarray(bin_indices, dtype=np.int64).tolist(),
            )
        )

    def get_target_gc_for_positions(
        self,
        positions: List[Tuple[str, int, str, int]],
    ) -> np.ndarray:
        """
        Get target GC content for each position based on its bin.

        Args:
            positions: List of (chromosome, position, strand, bin_idx) tuples

        Returns:
            Array of GC content values [n_positions]
        """
        return np.array([self.bins[pos[3]].gc_content for pos in positions])

    def positions_to_bin_counts(
        self,
        positions: List[Tuple[str, int, str, int]],
    ) -> np.ndarray:
        """
        Convert positions to bin-level counts.

        Args:
            positions: List of (chromosome, position, strand, bin_idx) tuples

        Returns:
            Bin counts array [n_bins]
        """
        counts = np.zeros(self.n_bins, dtype=np.int32)
        for _, _, _, bin_idx in positions:
            counts[bin_idx] += 1
        return counts

    def get_region_bins(
        self,
        chrom: str,
        start: int,
        end: int,
    ) -> List[int]:
        """
        Get bin indices overlapping a genomic region.

        Args:
            chrom: Chromosome name
            start: Region start position
            end: Region end position

        Returns:
            List of overlapping bin indices
        """
        overlapping = []
        for bin_idx in self.chrom_to_bins.get(chrom, []):
            bin_info = self.bins[bin_idx]
            # Check overlap
            if bin_info.start < end and bin_info.end > start:
                overlapping.append(bin_idx)
        return overlapping


def create_aneuploidy_modifier(
    sampler: PositionSampler,
    aneuploidy: str,
) -> np.ndarray:
    """Scale one chromosome and leave every other bin at 1.

    Compatibility helper for short keys (``T21``, ``45,X``). The factor is
    the karyotype copy number divided by 2. Sex baseline (female Y = 0,
    male X = 0.5) is applied by ``create_condition_modifier``, not here.
    """
    from cfdna_gen.domains.nipt.conditions.karyotype import parse_karyotype

    modifier = np.ones(sampler.n_bins, dtype=np.float64)
    key = aneuploidy.strip()
    legacy = {
        "45,X": ("X", "45,X"),
        "XXX": ("X", "47,XXX"),
        "XXY": ("X", "47,XXY"),
        "XYY": ("Y", "47,XYY"),
    }
    if key in legacy:
        chrom, text = legacy[key]
    elif key.startswith("T") and key[1:].isdigit():
        chrom = key[1:]
        text = f"47,XX,+{chrom}"
    else:
        logger.warning(f"Unknown aneuploidy: {aneuploidy}")
        return modifier
    copies = parse_karyotype(text)
    start_idx, end_idx = sampler.get_chromosome_bins(chrom)
    modifier[start_idx:end_idx] = copies[chrom] / 2.0
    return modifier


def apply_region_copy_factor(
    sampler: PositionSampler,
    chrom: str,
    start: int,
    end: int,
    copy_factor: float,
    modifier: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Lerp bin weights toward ``copy_factor`` by usable overlap fraction.

    A 10 kb deletion in a 1 Mb bin becomes ~0.995×, not 0.5× on the whole
    megabase (that fake 1 Mb hole is how SMA/HBA used to look like WX events).
    Fully overlapped bins still get ``copy_factor``. Assembly-gap overlap is
    dropped from the numerator so N-runs do not fake CNV mass.
    """
    if modifier is None:
        modifier = np.ones(sampler.n_bins, dtype=np.float64)
    chrom = str(chrom).replace("chr", "")
    region_start, region_end = int(start), int(end)
    if region_end <= region_start:
        return modifier
    gaps = assembly_gaps(chrom)
    for bin_idx in sampler.get_region_bins(chrom, region_start, region_end):
        info = sampler.bins[bin_idx]
        overlap_start = max(info.start, region_start)
        overlap_end = min(info.end, region_end)
        overlap = overlap_end - overlap_start
        if overlap <= 0:
            continue
        usable = overlap - overlap_length(overlap_start, overlap_end, gaps)
        if usable <= 0:
            continue
        frac = usable / max(info.size, 1)
        if frac <= 0:
            continue
        current = float(modifier[bin_idx])
        # Lerp from the chromosome factor already on this bin. From ones,
        # this is the historical 1 + (factor - 1) * overlap.
        modifier[bin_idx] = current + (float(copy_factor) - current) * frac
    return modifier


def create_microdeletion_modifier(
    sampler: PositionSampler,
    chrom: str,
    start: int,
    end: int,
) -> np.ndarray:
    """
    Create coverage modifier for microdeletion.

    Args:
        sampler: PositionSampler instance
        chrom: Chromosome of deletion
        start: Deletion start position
        end: Deletion end position

    Returns:
        Coverage modifier array [n_bins], values < 1 for deleted region
    """
    return apply_region_copy_factor(sampler, chrom, start, end, 0.5)


# Known low-mappability regions (GRCh38, Ensembl naming = no 'chr' prefix)
# Format: name -> (chrom, start, end, mappability_weight)
# Weight < 1.0 reduces fragment sampling; based on segdup/LCR content.
# Sources: UCSC segdup track, Genome Reference Consortium known issues.
_KNOWN_LOW_MAPPABILITY = {
    # 22q11.2 LCR blocks (DiGeorge region)
    "LCR22A": ("22", 18_640_000, 19_030_000, 0.30),
    "LCR22B": ("22", 20_060_000, 20_290_000, 0.70),
    "LCR22C": ("22", 21_060_000, 21_200_000, 0.40),
    "LCR22D": ("22", 21_460_000, 21_900_000, 0.55),
    # 15q11-13 (Prader-Willi/Angelman region BP1-BP3)
    "15q11_BP1": ("15", 22_750_000, 23_100_000, 0.40),
    "15q11_BP2": ("15", 23_600_000, 23_900_000, 0.40),
    "15q11_BP3": ("15", 28_400_000, 28_700_000, 0.50),
    # 7q11.23 (Williams syndrome LCR blocks)
    "7q11_LCR_A": ("7", 72_700_000, 73_100_000, 0.35),
    "7q11_LCR_B": ("7", 73_800_000, 74_200_000, 0.35),
    # 17p11.2 (Smith-Magenis / Potocki-Lupski proximal/distal LCRs)
    "17p11_prox": ("17", 16_700_000, 17_200_000, 0.45),
    "17p11_dist": ("17", 20_100_000, 20_500_000, 0.45),
    # Pericentromeric regions (all chromosomes have reduced mappability near centromeres)
    # Only listing the worst offenders with large segdup clusters
    "1_pericen": ("1", 121_500_000, 125_000_000, 0.50),
    "9_pericen": ("9", 43_000_000, 45_500_000, 0.40),
    "16_pericen": ("16", 34_600_000, 38_000_000, 0.45),
    # Subtelomeric segdup clusters
    "1p_subtel": ("1", 0, 2_000_000, 0.60),
    "16p_subtel": ("16", 0, 2_000_000, 0.55),
}


# Common microdeletion regions (GRCh38)
MICRODELETION_REGIONS = {
    "22q11.2": ("22", 18_600_000, 21_800_000),   # DiGeorge syndrome
    "5p-": ("5", 0, 20_000_000),                  # Cri du Chat
    "15q11-13": ("15", 22_000_000, 28_000_000),   # Prader-Willi/Angelman
    "7q11.23": ("7", 72_700_000, 74_200_000),     # Williams syndrome
    "1p36": ("1", 0, 10_000_000),                 # 1p36 deletion
    "4p-": ("4", 0, 5_000_000),                   # Wolf-Hirschhorn
    "17p11.2": ("17", 16_700_000, 20_500_000),    # Smith-Magenis
    "17q21.31": ("17", 43_700_000, 44_200_000),   # Koolen-de Vries
}

"""Pre-alignment bin counts from a generator truth sidecar.

WisecondorX scores reads per genomic bin. The engine already records each
fragment's contig and start, so the dev loop can build those counts without
BWA. A survival mask, fit once from a single aligned panel, scales bins for
reads the aligner would drop. It does not move reads into a different bin.
"""

from __future__ import annotations

import gzip
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .genome import normalize_contig_name

_TRUTH_HEADER = "read_id"


@dataclass(frozen=True)
class BinCounts:
    """Start counts on a fixed contig and bin-size layout."""

    chrom_names: tuple[str, ...]
    chrom_lengths: np.ndarray
    bin_size: int
    bin_offsets: np.ndarray
    counts: np.ndarray
    survival_applied: bool = False

    @property
    def n_bins(self) -> int:
        return int(self.counts.shape[0])


def bin_layout(
    chrom_lengths: Sequence[int], bin_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bin_offsets, bins_per_chrom)`` for a concatenated bin vector."""
    if bin_size < 1:
        raise ValueError(f"bin_size must be >= 1, got {bin_size}")
    lengths = np.asarray(list(chrom_lengths), dtype=np.int64)
    if lengths.ndim != 1:
        raise ValueError("chrom_lengths must be a 1-d sequence")
    if np.any(lengths < 1):
        raise ValueError("contig lengths must be >= 1")
    bins_per = (lengths + int(bin_size) - 1) // int(bin_size)
    offsets = np.zeros(lengths.shape[0], dtype=np.int64)
    if lengths.shape[0] > 1:
        offsets[1:] = np.cumsum(bins_per[:-1])
    return offsets, bins_per


def count_starts(
    chroms: Sequence[str],
    pos0: Sequence[int],
    chrom_names: Sequence[str],
    chrom_lengths: Sequence[int],
    bin_size: int,
) -> np.ndarray:
    """Count fragment starts into bins ordered by ``chrom_names``.

    ``pos0`` is the 0-based start recorded in the truth sidecar, which is the
    same coordinate WisecondorX uses when it bins a mapped read.
    """
    names = tuple(normalize_contig_name(str(n)) for n in chrom_names)
    if len(names) != len(chrom_lengths):
        raise ValueError("chrom_names and chrom_lengths differ in length")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate contig names in layout: {names}")
    offsets, bins_per = bin_layout(chrom_lengths, bin_size)
    total = int(bins_per.sum()) if bins_per.size else 0
    counts = np.zeros(total, dtype=np.float64)

    chrom_arr = [normalize_contig_name(str(c)) for c in chroms]
    pos = np.asarray(list(pos0), dtype=np.int64)
    if len(chrom_arr) != int(pos.shape[0]):
        raise ValueError("chroms and pos0 differ in length")
    if pos.size == 0:
        return counts
    if np.any(pos < 0):
        raise ValueError("fragment start is negative")

    index = {name: i for i, name in enumerate(names)}
    codes = np.empty(pos.shape[0], dtype=np.int32)
    for i, name in enumerate(chrom_arr):
        try:
            codes[i] = index[name]
        except KeyError:
            raise KeyError(f"Contig {name!r} is not in the bin layout") from None

    lengths = np.asarray(list(chrom_lengths), dtype=np.int64)
    if np.any(pos >= lengths[codes]):
        raise ValueError("fragment start is past the contig end")
    np.add.at(counts, offsets[codes] + pos // int(bin_size), 1.0)
    return counts


def iter_truth_lines(path: Path):
    """Yield text lines from a plain or gzip truth sidecar.

    The engine writes the header and each chunk as separate gzip members.
    ``gzip.open`` concatenates those members into one stream.
    """
    path = Path(path)
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="ascii", newline="\n") as handle:
            yield from handle
    else:
        with path.open("r", encoding="ascii", newline="\n") as handle:
            yield from handle


def read_truth_starts(path: Path) -> tuple[list[str], np.ndarray]:
    """Read contig names and 0-based starts from a truth sidecar."""
    chroms: list[str] = []
    positions: list[int] = []
    for raw in iter_truth_lines(path):
        line = raw.strip()
        if not line or line.startswith(_TRUTH_HEADER):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"truth row has fewer than 3 columns: {line!r}")
        chroms.append(parts[1])
        positions.append(int(parts[2]))
    return chroms, np.asarray(positions, dtype=np.int64)


def bin_truth_file(
    path: Path,
    chrom_names: Sequence[str],
    chrom_lengths: Sequence[int],
    bin_size: int,
    survival: np.ndarray | None = None,
) -> BinCounts:
    """Bin a truth sidecar, optionally scaling by a survival mask."""
    chroms, pos0 = read_truth_starts(path)
    counts = count_starts(chroms, pos0, chrom_names, chrom_lengths, bin_size)
    applied = False
    if survival is not None:
        counts = apply_survival_mask(counts, survival)
        applied = True
    offsets, _bins_per = bin_layout(chrom_lengths, bin_size)
    return BinCounts(
        chrom_names=tuple(normalize_contig_name(str(n)) for n in chrom_names),
        chrom_lengths=np.asarray(list(chrom_lengths), dtype=np.int64),
        bin_size=int(bin_size),
        bin_offsets=offsets,
        counts=counts,
        survival_applied=applied,
    )


def fit_survival_mask(truth_counts: np.ndarray, aligned_counts: np.ndarray) -> np.ndarray:
    """Per-bin fraction of truth starts that remain after alignment.

    Values are clipped to ``[0, 1]``. A bin with no truth starts stays at 1,
    so later samples are not dropped there. Ratios above 1, from reads that
    landed in a bin the truth did not use, are clipped to 1. The mask therefore
    models loss only. It does not reproduce cross-bin misplacement.
    """
    truth = np.asarray(truth_counts, dtype=np.float64)
    aligned = np.asarray(aligned_counts, dtype=np.float64)
    if truth.shape != aligned.shape:
        raise ValueError(f"count shapes differ: {truth.shape} vs {aligned.shape}")
    if truth.ndim != 1:
        raise ValueError("counts must be a 1-d bin vector")
    if np.any(truth < 0) or np.any(aligned < 0):
        raise ValueError("counts must be >= 0")
    ratio = np.ones(truth.shape, dtype=np.float64)
    present = truth > 0
    ratio[present] = aligned[present] / truth[present]
    return np.clip(ratio, 0.0, 1.0)


def apply_survival_mask(counts: np.ndarray, survival: np.ndarray) -> np.ndarray:
    """Scale bin counts by a survival mask in ``[0, 1]``."""
    scaled = np.asarray(counts, dtype=np.float64)
    mask = np.asarray(survival, dtype=np.float64)
    if scaled.shape != mask.shape:
        raise ValueError(f"mask shape {mask.shape} != counts shape {scaled.shape}")
    if np.any(mask < 0.0) or np.any(mask > 1.0):
        raise ValueError("survival mask values must lie in [0, 1]")
    return scaled * mask


def save_bin_counts(table: BinCounts, path: Path) -> Path:
    """Write bin counts to a compressed ``.npz`` file."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    np.savez_compressed(
        path,
        counts=np.asarray(table.counts, dtype=np.float64),
        chrom_lengths=np.asarray(table.chrom_lengths, dtype=np.int64),
        bin_offsets=np.asarray(table.bin_offsets, dtype=np.int64),
        bin_size=np.int64(table.bin_size),
        survival_applied=np.bool_(table.survival_applied),
        chrom_names=np.asarray(table.chrom_names),
    )
    return path


def load_bin_counts(path: Path) -> BinCounts:
    """Load bin counts written by :func:`save_bin_counts`."""
    with np.load(path, allow_pickle=False) as blob:
        names = tuple(str(x) for x in blob["chrom_names"].tolist())
        return BinCounts(
            chrom_names=names,
            chrom_lengths=np.asarray(blob["chrom_lengths"], dtype=np.int64),
            bin_size=int(blob["bin_size"]),
            bin_offsets=np.asarray(blob["bin_offsets"], dtype=np.int64),
            counts=np.asarray(blob["counts"], dtype=np.float64),
            survival_applied=bool(blob["survival_applied"]),
        )


def save_survival_mask(
    mask: np.ndarray,
    chrom_names: Sequence[str],
    chrom_lengths: Sequence[int],
    bin_size: int,
    path: Path,
) -> Path:
    """Write a survival mask together with the layout it was fit on."""
    offsets, bins_per = bin_layout(chrom_lengths, bin_size)
    expected = int(bins_per.sum()) if bins_per.size else 0
    values = np.asarray(mask, dtype=np.float64)
    if values.shape != (expected,):
        raise ValueError(f"mask length {values.shape[0]} != layout length {expected}")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("survival mask values must lie in [0, 1]")
    table = BinCounts(
        chrom_names=tuple(normalize_contig_name(str(n)) for n in chrom_names),
        chrom_lengths=np.asarray(list(chrom_lengths), dtype=np.int64),
        bin_size=int(bin_size),
        bin_offsets=offsets,
        counts=values,
        survival_applied=False,
    )
    return save_bin_counts(table, path)


def load_survival_mask(path: Path) -> np.ndarray:
    """Return the survival vector from a mask file."""
    return load_bin_counts(path).counts

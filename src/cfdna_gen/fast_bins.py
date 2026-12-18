"""Dev-only bin counts from a truth sidecar.

WisecondorX ``convert`` keeps reads with MAPQ >= 1 and drops a read whose
start repeats the previous kept start. The fast path does not run BWA. It
counts truth starts into the same bin grid and scales them by a survival mask
fit at the promotion depth and duplicate rate.

The mask models loss. It does not move a read into another bin.

Promotion runs must use a real alignment. This module refuses to build a
promotion result from the fast path.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .genome import normalize_contig_name

# Stated once. Callers cannot override these when applying a mask.
DEPTH_REL_TOL = 0.01
DUP_ABS_TOL = 0.002

_WX_CHROM = {str(i): str(i) for i in range(1, 23)}
_WX_CHROM.update({"X": "23", "Y": "24", "23": "23", "24": "24"})


class FastPathError(RuntimeError):
    """The fast path was misused, or a mask does not match the sample."""


def wx_n_bins(length: int, binsize: int) -> int:
    """Bin count used by WisecondorX convert: floor(length / binsize) + 1."""
    if length < 1 or binsize < 1:
        raise FastPathError("length and binsize must be >= 1")
    return int(length / float(binsize) + 1)


def wx_chrom_key(name: str) -> str:
    """Map a contig name onto WisecondorX keys (X -> 23, Y -> 24)."""
    norm = normalize_contig_name(name).upper()
    if norm not in _WX_CHROM:
        raise FastPathError(f"contig {name!r} is not a WisecondorX chromosome")
    return _WX_CHROM[norm]


def count_truth_starts(
    chroms: Sequence[str],
    pos0: Sequence[int],
    chrom_lengths: Mapping[str, int],
    binsize: int,
) -> dict[str, np.ndarray]:
    """Count 0-based truth starts on the WisecondorX bin grid."""
    lengths = {wx_chrom_key(name): int(length) for name, length in chrom_lengths.items()}
    counts = {key: np.zeros(wx_n_bins(length, binsize), dtype=np.float64) for key, length in lengths.items()}
    if len(chroms) != len(pos0):
        raise FastPathError("chroms and pos0 differ in length")
    for chrom, pos in zip(chroms, pos0, strict=True):
        key = wx_chrom_key(chrom)
        if key not in counts:
            raise FastPathError(f"contig {chrom!r} is missing from chrom_lengths")
        start = int(pos)
        length = lengths[key]
        if start < 0 or start >= length:
            raise FastPathError(f"start {start} is outside contig {key} (length {length})")
        counts[key][int(start / float(binsize))] += 1.0
    return counts


def read_truth_starts(path: Path) -> tuple[list[str], list[int]]:
    """Read contig and 0-based start from a truth sidecar, including multi-member gzip."""
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    chroms: list[str] = []
    positions: list[int] = []
    with opener(path, "rt", encoding="ascii", newline="\n") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("read_id"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise FastPathError(f"truth row has fewer than 3 columns: {line!r}")
            chroms.append(parts[1])
            positions.append(int(parts[2]))
    return chroms, positions


def _check_layout(
    *,
    left_depth: int,
    right_depth: int,
    left_dup: float,
    right_dup: float,
    left_layout: Mapping[str, object],
    right_layout: Mapping[str, object],
    what: str,
) -> None:
    if right_depth <= 0:
        raise FastPathError("depth must be > 0")
    rel = abs(int(left_depth) - int(right_depth)) / float(right_depth)
    if rel > DEPTH_REL_TOL:
        raise FastPathError(
            f"{what}: depth {left_depth} differs from {right_depth} "
            f"by {rel:.4f}, tolerance is {DEPTH_REL_TOL}"
        )
    if abs(float(left_dup) - float(right_dup)) > DUP_ABS_TOL:
        raise FastPathError(
            f"{what}: duplicate rate {left_dup} differs from {right_dup} "
            f"by more than {DUP_ABS_TOL}"
        )
    for field in ("read_length", "paired", "reference_build"):
        if left_layout.get(field) != right_layout.get(field):
            raise FastPathError(
                f"{what}: read layout field {field} is {left_layout.get(field)!r} "
                f"versus {right_layout.get(field)!r}"
            )


def fit_survival_mask(
    truth_counts: Mapping[str, np.ndarray],
    aligned_counts: Mapping[str, np.ndarray],
    *,
    sample_depth: int,
    sample_dup_rate: float,
    promotion_depth: int,
    promotion_dup_rate: float,
    read_length: int,
    paired: bool,
    reference_build: str,
    source_bam_ids: Sequence[str],
) -> dict[str, object]:
    """Fit a per-bin survival mask at the promotion depth and duplicate rate.

    Ratios above 1 are clipped to 1. Bins with no truth starts stay at 1.
    """
    layout = {
        "read_length": int(read_length),
        "paired": bool(paired),
        "reference_build": str(reference_build),
    }
    _check_layout(
        left_depth=sample_depth,
        right_depth=promotion_depth,
        left_dup=sample_dup_rate,
        right_dup=promotion_dup_rate,
        left_layout=layout,
        right_layout=layout,
        what="refusing to fit a mask away from the promotion setup",
    )
    if not source_bam_ids:
        raise FastPathError("a survival mask must record the source BAM ids")
    if set(truth_counts) != set(aligned_counts):
        raise FastPathError("truth and aligned chromosomes differ")
    survival: dict[str, np.ndarray] = {}
    for key, truth in truth_counts.items():
        aligned = np.asarray(aligned_counts[key], dtype=np.float64)
        base = np.asarray(truth, dtype=np.float64)
        if base.shape != aligned.shape:
            raise FastPathError(f"chromosome {key} shapes differ")
        if np.any(base < 0) or np.any(aligned < 0):
            raise FastPathError("counts must be >= 0")
        ratio = np.ones(base.shape, dtype=np.float64)
        present = base > 0
        ratio[present] = aligned[present] / base[present]
        survival[key] = np.clip(ratio, 0.0, 1.0)
    return {
        "survival": survival,
        "depth": int(promotion_depth),
        "dup_rate": float(promotion_dup_rate),
        "read_length": int(read_length),
        "paired": bool(paired),
        "reference_build": str(reference_build),
        "source_bam_ids": tuple(str(item) for item in source_bam_ids),
        "binsize": None,
    }


def apply_survival_mask(
    truth_counts: Mapping[str, np.ndarray],
    mask: Mapping[str, object],
    *,
    depth: int,
    dup_rate: float,
    read_length: int,
    paired: bool,
    reference_build: str,
) -> dict[str, np.ndarray]:
    """Scale truth counts. Refuse when depth or layout is outside tolerance."""
    layout = {
        "read_length": int(read_length),
        "paired": bool(paired),
        "reference_build": str(reference_build),
    }
    mask_layout = {
        "read_length": mask["read_length"],
        "paired": mask["paired"],
        "reference_build": mask["reference_build"],
    }
    _check_layout(
        left_depth=depth,
        right_depth=int(mask["depth"]),
        left_dup=dup_rate,
        right_dup=float(mask["dup_rate"]),
        left_layout=layout,
        right_layout=mask_layout,
        what="refusing to apply a survival mask",
    )
    survival = mask["survival"]
    if not isinstance(survival, Mapping):
        raise FastPathError("mask survival payload is missing")
    if set(truth_counts) != set(survival):
        raise FastPathError("truth chromosomes and mask chromosomes differ")
    scaled: dict[str, np.ndarray] = {}
    for key, truth in truth_counts.items():
        base = np.asarray(truth, dtype=np.float64)
        factor = np.asarray(survival[key], dtype=np.float64)
        if base.shape != factor.shape:
            raise FastPathError(f"chromosome {key} mask shape differs from counts")
        if np.any(factor < 0.0) or np.any(factor > 1.0):
            raise FastPathError("survival values must lie in [0, 1]")
        scaled[key] = base * factor
    return scaled


def _object_scalar(value: object) -> np.ndarray:
    """A 0-d object array, which is how WisecondorX stores dicts inside ``.npz``."""
    arr = np.empty((), dtype=object)
    arr[()] = value
    return arr


def save_survival_mask(mask: Mapping[str, object], path: Path, *, binsize: int) -> Path:
    """Write the mask and the provenance required to refuse a mismatch."""
    path = Path(path)
    survival = mask["survival"]
    if not isinstance(survival, Mapping):
        raise FastPathError("mask survival payload is missing")
    source_ids = np.asarray(list(mask["source_bam_ids"]))
    np.savez_compressed(
        path,
        binsize=np.int64(binsize),
        survival=_object_scalar(dict(survival)),
        depth=np.int64(mask["depth"]),
        dup_rate=np.float64(mask["dup_rate"]),
        read_length=np.int64(mask["read_length"]),
        paired=np.bool_(mask["paired"]),
        reference_build=np.asarray(str(mask["reference_build"])),
        source_bam_ids=source_ids,
    )
    return path


def load_survival_mask(path: Path) -> dict[str, object]:
    """Load a mask written by :func:`save_survival_mask`."""
    with np.load(path, allow_pickle=True) as blob:
        survival = blob["survival"].item()
        source = tuple(str(item) for item in blob["source_bam_ids"].tolist())
        return {
            "survival": {str(key): np.asarray(value, dtype=np.float64) for key, value in survival.items()},
            "depth": int(blob["depth"]),
            "dup_rate": float(blob["dup_rate"]),
            "read_length": int(blob["read_length"]),
            "paired": bool(blob["paired"]),
            "reference_build": str(blob["reference_build"]),
            "source_bam_ids": source,
            "binsize": int(blob["binsize"]),
        }


@dataclass(frozen=True)
class WxCounts:
    """In-memory WisecondorX convert payload."""

    binsize: int
    sample: dict[str, np.ndarray]
    dev_only: bool


def write_wx_npz(counts: WxCounts, path: Path, *, purpose: str) -> Path:
    """Write a WisecondorX ``.npz``.

    ``purpose`` must be ``dev``. Promotion has to come from a real alignment,
    which this writer does not produce.
    """
    if purpose != "dev":
        raise FastPathError("promotion path must always use real alignment; the fast path is dev-only")
    if not counts.dev_only:
        raise FastPathError("fast-path npz must be labelled dev-only")
    quality = {
        "mapped": int(round(sum(float(np.sum(arr)) for arr in counts.sample.values()))),
        "unmapped": 0,
        "no_coordinate": 0,
        "filter_rmdup": 0,
        "filter_mapq": 0,
        "pre_retro": 0,
        "post_retro": int(round(sum(float(np.sum(arr)) for arr in counts.sample.values()))),
        "pair_fail": 0,
        "note": "dev-only fast path, not an aligner",
    }
    np.savez_compressed(
        path,
        binsize=np.int64(counts.binsize),
        sample=_object_scalar(counts.sample),
        quality=_object_scalar(quality),
        dev_only=np.bool_(True),
    )
    return Path(path)


def read_wx_npz(path: Path, *, purpose: str) -> WxCounts:
    """Load a convert ``.npz``.

    A dev-only file cannot be opened as a promotion result.
    """
    with np.load(path, allow_pickle=True) as blob:
        dev_only = bool(blob["dev_only"]) if "dev_only" in blob.files else False
        if purpose == "promotion" and dev_only:
            raise FastPathError(
                "promotion path must always use real alignment; refusing a dev-only fast-path npz"
            )
        if purpose == "promotion" and "dev_only" not in blob.files:
            pass
        elif purpose not in {"dev", "promotion"}:
            raise FastPathError("purpose must be 'dev' or 'promotion'")
        sample = blob["sample"].item()
        return WxCounts(
            binsize=int(blob["binsize"]),
            sample={str(key): np.asarray(value, dtype=np.float64) for key, value in sample.items()},
            dev_only=dev_only,
        )


def dev_counts_from_truth(
    truth_path: Path,
    chrom_lengths: Mapping[str, int],
    binsize: int,
    mask: Mapping[str, object],
    *,
    depth: int,
    dup_rate: float,
    read_length: int,
    paired: bool,
    reference_build: str,
) -> WxCounts:
    """Build a dev-only WisecondorX payload from a truth sidecar and a mask."""
    chroms, pos0 = read_truth_starts(truth_path)
    truth = count_truth_starts(chroms, pos0, chrom_lengths, binsize)
    if int(mask.get("binsize") or binsize) != int(binsize):
        raise FastPathError(
            f"mask binsize {mask.get('binsize')} does not match requested binsize {binsize}"
        )
    scaled = apply_survival_mask(
        truth,
        mask,
        depth=depth,
        dup_rate=dup_rate,
        read_length=read_length,
        paired=paired,
        reference_build=reference_build,
    )
    return WxCounts(binsize=int(binsize), sample=scaled, dev_only=True)

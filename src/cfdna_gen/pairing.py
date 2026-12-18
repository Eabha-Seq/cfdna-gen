"""Calibration-only bin-pairing diagnostic.

The sample list has to be a subset of the calibration ids. There is no
argument for a held-out set, so the diagnostic cannot be pointed at one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .fast_bins import FastPathError


def chromosome_ratio(sample: Mapping[str, np.ndarray], chrom: str) -> float:
    """Mean bin count on ``chrom`` divided by the mean bin count on the other autosomes."""
    if chrom not in sample:
        raise FastPathError(f"chromosome {chrom} is missing")
    num = float(np.mean(np.asarray(sample[chrom], dtype=np.float64)))
    others = []
    for key, values in sample.items():
        if key == chrom or key in {"23", "24"}:
            continue
        if not key.isdigit() or not 1 <= int(key) <= 22:
            continue
        others.append(float(np.mean(np.asarray(values, dtype=np.float64))))
    if not others:
        raise FastPathError("ratio needs at least one other autosome")
    den = float(np.mean(others))
    if den == 0.0:
        raise FastPathError("other autosomes have mean count 0")
    return num / den


def pairing_diagnostic(
    sample_ids: Sequence[str],
    counts_by_id: Mapping[str, Mapping[str, np.ndarray]],
    calibration_ids: Sequence[str],
    *,
    n_neighbours: int = 5,
) -> dict[str, float]:
    """chr21 reference-bin neighbour concordance and ratio.mean standard deviation.

    Concordance is the mean, over chr21 bins, of the mean correlation with the
    ``n_neighbours`` most correlated bins on other autosomes. Correlation is
    across the calibration samples only.
    """
    allowed = set(calibration_ids)
    blocked = [sid for sid in sample_ids if sid not in allowed]
    if blocked:
        raise FastPathError(
            "bin pairing diagnostic accepts calibration ids only, refused: " + ", ".join(blocked)
        )
    if len(sample_ids) < 2:
        raise FastPathError("neighbour concordance needs at least two calibration samples")
    missing = [sid for sid in sample_ids if sid not in counts_by_id]
    if missing:
        raise FastPathError("missing counts for: " + ", ".join(missing))

    ratios = [chromosome_ratio(counts_by_id[sid], "21") for sid in sample_ids]
    ratio_sd = float(np.std(np.asarray(ratios, dtype=np.float64), ddof=1))

    first = counts_by_id[sample_ids[0]]
    if "21" not in first:
        raise FastPathError("chromosome 21 is missing")
    chrom_order = [key for key in first if key.isdigit() and 1 <= int(key) <= 22]
    if "21" not in chrom_order:
        raise FastPathError("chromosome 21 is not in the autosome set")

    columns: list[np.ndarray] = []
    owners: list[str] = []
    for key in chrom_order:
        width = len(np.asarray(first[key]))
        for bin_index in range(width):
            column = np.array(
                [float(np.asarray(counts_by_id[sid][key])[bin_index]) for sid in sample_ids],
                dtype=np.float64,
            )
            columns.append(column)
            owners.append(key)
    matrix = np.column_stack(columns)
    chr21_idx = [i for i, owner in enumerate(owners) if owner == "21"]
    other_idx = [i for i, owner in enumerate(owners) if owner != "21"]
    if not other_idx:
        raise FastPathError("neighbour concordance needs bins on another autosome")
    n_take = min(int(n_neighbours), len(other_idx))
    scores: list[float] = []
    for idx in chr21_idx:
        corrs: list[float] = []
        target = matrix[:, idx]
        if float(np.std(target)) == 0.0:
            continue
        for other in other_idx:
            partner = matrix[:, other]
            if float(np.std(partner)) == 0.0:
                continue
            corrs.append(float(np.corrcoef(target, partner)[0, 1]))
        if not corrs:
            continue
        corrs.sort(reverse=True)
        scores.append(float(np.mean(corrs[:n_take])))
    if not scores:
        raise FastPathError("no variable chr21 bin to score")
    return {
        "chr21_ratio_mean_sd": ratio_sd,
        "chr21_neighbour_concordance": float(np.mean(scores)),
    }

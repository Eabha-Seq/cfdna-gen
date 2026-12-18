"""Compare dev-only fast-path bins with an aligned panel.

Calibration ids only. Tolerances are constants in this file, not arguments,
so a run cannot tighten or loosen them. The script reports agreement. It does
not change a mask or a threshold.

The fast path is dev-only. Promotion coverage has to be a real alignment.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .fast_bins import WxCounts, read_wx_npz
from .pairing import chromosome_ratio

# Pre-stated agreement bounds. Do not expose these as flags.
BIN_ABS_TOL = 1.0
BIN_REL_TOL = 0.05
RATIO_ABS_TOL = {"13": 0.02, "18": 0.02, "21": 0.02}
RATIO_CHROMS = ("13", "18", "21")


class ValidationError(RuntimeError):
    """The comparison was asked to look outside the calibration ids."""


def _bin_agrees(fast: np.ndarray, aligned: np.ndarray) -> bool:
    if fast.shape != aligned.shape:
        return False
    limit = np.maximum(BIN_ABS_TOL, BIN_REL_TOL * np.abs(aligned))
    return bool(np.all(np.abs(fast - aligned) <= limit))


def compare_samples(
    fast: WxCounts,
    aligned: WxCounts,
) -> dict[str, object]:
    """Agreement of bin counts and chr13/chr18/chr21 ratio.mean."""
    if fast.binsize != aligned.binsize:
        raise ValidationError(f"binsize {fast.binsize} != {aligned.binsize}")
    if not fast.dev_only:
        raise ValidationError("the fast-path file is not labelled dev-only")
    keys = sorted(set(fast.sample) | set(aligned.sample))
    bins_ok = True
    for key in keys:
        if key not in fast.sample or key not in aligned.sample:
            bins_ok = False
            break
        if not _bin_agrees(fast.sample[key], aligned.sample[key]):
            bins_ok = False
            break
    ratios: dict[str, dict[str, float]] = {}
    ratios_ok = True
    for chrom in RATIO_CHROMS:
        fast_ratio = chromosome_ratio(fast.sample, chrom)
        aligned_ratio = chromosome_ratio(aligned.sample, chrom)
        delta = abs(fast_ratio - aligned_ratio)
        ratios[chrom] = {"fast": fast_ratio, "aligned": aligned_ratio, "abs_delta": delta}
        if delta > RATIO_ABS_TOL[chrom]:
            ratios_ok = False
    return {
        "bins_agree": bins_ok,
        "ratios_agree": ratios_ok,
        "agree": bins_ok and ratios_ok,
        "ratios": ratios,
        "bin_abs_tol": BIN_ABS_TOL,
        "bin_rel_tol": BIN_REL_TOL,
        "ratio_abs_tol": dict(RATIO_ABS_TOL),
        "dev_only": True,
    }


def compare_panels(
    fast_dir: Path,
    aligned_dir: Path,
    calibration_ids: Sequence[str],
) -> dict[str, object]:
    """Compare ``{sample_id}.npz`` pairs. Refuse an id that is not a calibration id."""
    allowed = set(calibration_ids)
    per_sample: dict[str, object] = {}
    overall = True
    fast_ids = sorted(path.name[: -len(".npz")] for path in Path(fast_dir).glob("*.npz"))
    if not fast_ids:
        raise ValidationError(f"no npz files in {fast_dir}")
    for sample_id in fast_ids:
        if sample_id not in allowed:
            raise ValidationError(
                f"refusing {sample_id}: fast-path validation is restricted to calibration ids"
            )
        fast = read_wx_npz(Path(fast_dir) / f"{sample_id}.npz", purpose="dev")
        aligned_path = Path(aligned_dir) / f"{sample_id}.npz"
        if not aligned_path.is_file():
            raise ValidationError(f"aligned npz missing for calibration id {sample_id}")
        aligned = read_wx_npz(aligned_path, purpose="dev")
        report = compare_samples(fast, aligned)
        per_sample[sample_id] = report
        overall = overall and bool(report["agree"])
    return {"agree": overall, "samples": per_sample, "dev_only": True}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry. Prints a JSON report and returns 0 when every sample agrees."""
    parser = argparse.ArgumentParser(description="Dev-only fast-path agreement check. Calibration ids only.")
    parser.add_argument("--fast-dir", type=Path, required=True)
    parser.add_argument("--aligned-dir", type=Path, required=True)
    parser.add_argument("--cal-manifest", type=Path, required=True, help="JSON with calibration_ids")
    args = parser.parse_args(argv)
    manifest = json.loads(args.cal_manifest.read_text(encoding="utf-8"))
    ids = manifest.get("calibration_ids")
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValidationError("cal manifest must contain a list of calibration_ids")
    report = compare_panels(args.fast_dir, args.aligned_dir, ids)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if report["agree"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        sys.stderr.write(str(exc) + "\n")
        raise SystemExit(2) from exc

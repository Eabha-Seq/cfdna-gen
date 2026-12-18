"""Same-engine WisecondorX panel helpers for product ``aligned_ar``.

Product defaults match the 2026-09-09 protocol (not leftover 5 kb panels):

* ``convert --binsize 100000``
* ``newref --nipt --yfrac 0.005`` (female NIPT)
* ``predict`` vs that panel; chromosome z from ``_statistics.txt`` column 4

A panel is **tied to engine + checkpoint + FF + sex + depth + binsize**.
Rebuild when the checkpoint changes. Do not score product packs against
Lun / leftover ``euploid_reference.npz`` / fetch-only panels.

Ops still run ``newref`` on pop-os/RunPod; this module writes the versioned
panel + manifest. See ``docs/trisomy-clearance.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "eabhaseq.wx_euploid_panel.v1"
PRODUCT_ENGINE = "aligned_ar"
PRODUCT_FACTORY = "src.nipt.aligned_nipt.make_aligned_generator"
PRODUCT_CHECKPOINT_ID = "epoch_5"
PRODUCT_BINSIZE = 100_000
PRODUCT_YFRAC = 0.005
PRODUCT_SEX = "female"
PRODUCT_NIPT = True
DEFAULT_VOLUME_PANEL_ROOT = "data/wisecondorx/panels"
AUTOSOMES = tuple(str(i) for i in range(1, 23))
STATS_HEADER_PREFIXES = (
    "chr",
    "Gender",
    "Number",
    "Standard",
    "Median",
    "Copy",
)


def panel_id(
    *,
    engine: str = PRODUCT_ENGINE,
    checkpoint_id: str = PRODUCT_CHECKPOINT_ID,
    fetal_fraction: float = 0.08,
    depth: int = 4_000_000,
    sex: str = PRODUCT_SEX,
    binsize: int = PRODUCT_BINSIZE,
) -> str:
    """Stable directory/id: ``aligned_ar_epoch5_ff08_4m_female_100kb``."""
    ff_pct = int(round(float(fetal_fraction) * 100))
    depth_m = max(1, int(round(int(depth) / 1_000_000)))
    binsize_kb = max(1, int(binsize) // 1000)
    ckpt = "".join(ch for ch in str(checkpoint_id) if ch.isalnum())
    return f"{engine}_{ckpt}_ff{ff_pct:02d}_{depth_m}m_{sex}_{binsize_kb}kb"


def default_panel_dir(panel: str | None = None) -> Path:
    name = panel or panel_id()
    env = os.environ.get("EABHASEQ_WX_PANEL_ROOT")
    root = Path(env) if env else Path(DEFAULT_VOLUME_PANEL_ROOT)
    return root / name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_id_from_path(path: str | Path | None) -> str:
    if not path:
        return PRODUCT_CHECKPOINT_ID
    stem = Path(path).stem
    return stem or PRODUCT_CHECKPOINT_ID


def _norm_chrom(value: str) -> str:
    return str(value).strip().removeprefix("chr")


def parse_statistics_text(text: str) -> dict[str, float]:
    """Parse WisecondorX ``_statistics.txt`` (z in column 4)."""
    result: dict[str, float] = {}
    for raw in text.splitlines():
        parts = raw.strip().split("\t")
        if len(parts) < 4:
            continue
        label = parts[0]
        if any(label.startswith(prefix) for prefix in STATS_HEADER_PREFIXES):
            continue
        try:
            zscore = float(parts[3])
        except (TypeError, ValueError):
            continue
        if zscore != zscore:  # NaN
            continue
        result[_norm_chrom(label)] = zscore
    return result


def parse_bins_bed_text(text: str) -> dict[str, float]:
    """Average non-NaN bin z-scores from ``_bins.bed`` (column 6)."""
    values: dict[str, list[float]] = {}
    for raw in text.splitlines():
        parts = raw.strip().split("\t")
        if len(parts) < 6 or parts[0] == "chr":
            continue
        try:
            zscore = float(parts[5])
        except (TypeError, ValueError):
            continue
        if zscore != zscore:
            continue
        values.setdefault(_norm_chrom(parts[0]), []).append(zscore)
    return {chrom: sum(zs) / len(zs) for chrom, zs in values.items() if zs}


def parse_wisecondorx_zscores(out_id: str | Path) -> dict[str, float]:
    """Prefer ``{out_id}_statistics.txt``; fall back to ``{out_id}_bins.bed``."""
    out_id = str(out_id)
    stats = Path(f"{out_id}_statistics.txt")
    if stats.is_file():
        parsed = parse_statistics_text(stats.read_text())
        if parsed:
            return parsed
    bins = Path(f"{out_id}_bins.bed")
    if bins.is_file():
        return parse_bins_bed_text(bins.read_text())
    return {}


def autosome_zscores(zscores: Mapping[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for chrom in AUTOSOMES:
        if chrom in zscores:
            out[chrom] = float(zscores[chrom])
            continue
        prefixed = f"chr{chrom}"
        if prefixed in zscores:
            out[chrom] = float(zscores[prefixed])
    return out


def autosome_ranks(zscores: Mapping[str, float]) -> list[tuple[str, float, int]]:
    """Highest z is rank 1 (absolute WX call, not Δz)."""
    autos = autosome_zscores(zscores)
    ordered = sorted(autos.items(), key=lambda item: item[1], reverse=True)
    return [(chrom, z, rank) for rank, (chrom, z) in enumerate(ordered, start=1)]


def affected_chrom_rank(zscores: Mapping[str, float], chrom: str) -> tuple[int | None, float | None]:
    target = _norm_chrom(chrom)
    for name, zscore, rank in autosome_ranks(zscores):
        if name == target:
            return rank, zscore
    return None, None


def build_manifest(
    *,
    panel_path: Path,
    inputs: Sequence[Path],
    engine: str = PRODUCT_ENGINE,
    factory: str = PRODUCT_FACTORY,
    checkpoint: str | None = None,
    checkpoint_id: str | None = None,
    fetal_fraction: float = 0.08,
    depth: int = 4_000_000,
    sex: str = PRODUCT_SEX,
    binsize: int = PRODUCT_BINSIZE,
    nipt: bool = PRODUCT_NIPT,
    yfrac: float = PRODUCT_YFRAC,
    n_samples: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ckpt_id = checkpoint_id or checkpoint_id_from_path(checkpoint)
    ident = panel_id(
        engine=engine,
        checkpoint_id=ckpt_id,
        fetal_fraction=fetal_fraction,
        depth=depth,
        sex=sex,
        binsize=binsize,
    )
    input_rows = []
    for path in inputs:
        row: dict[str, Any] = {"path": str(path)}
        if Path(path).is_file():
            row["sha256"] = sha256_file(Path(path))
        input_rows.append(row)
    panel_sha = sha256_file(panel_path) if Path(panel_path).is_file() else None
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "panel_id": ident,
        "engine": engine,
        "factory": factory,
        "checkpoint": checkpoint,
        "checkpoint_id": ckpt_id,
        "fetal_fraction": float(fetal_fraction),
        "depth": int(depth),
        "sex": sex,
        "binsize": int(binsize),
        "nipt": bool(nipt),
        "yfrac": float(yfrac),
        "n_samples": int(n_samples if n_samples is not None else len(inputs)),
        "date": date.today().isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": input_rows,
        "panel_path": str(panel_path),
        "panel_sha256": panel_sha,
        "volume_dest": str(default_panel_dir(ident) / "euploid_reference.npz"),
        "tied_to": "engine+checkpoint+FF+sex+depth+binsize",
        "rebuild_when": "checkpoint or generate mix changes",
        "notes": (
            "Same-engine NIPT euploid panel for product aligned_ar. "
            "Absolute rank-1 vs this panel is the trisomy C gate. "
            "Not a clinical / IVDR panel."
        ),
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def write_manifest(manifest: Mapping[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def _run(cmd: Sequence[str], *, dry_run: bool = False) -> subprocess.CompletedProcess[str]:
    if dry_run:
        return subprocess.CompletedProcess(list(cmd), 0, stdout=" ".join(cmd), stderr="")
    return subprocess.run(list(cmd), check=True, capture_output=True, text=True)


def convert_bam(
    bam_path: Path,
    npz_path: Path,
    *,
    binsize: int = PRODUCT_BINSIZE,
    dry_run: bool = False,
) -> Path:
    npz_path = Path(npz_path)
    if npz_path.is_file() and not dry_run:
        return npz_path
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        ["wisecondorx", "convert", str(bam_path), str(npz_path), "--binsize", str(binsize)],
        dry_run=dry_run,
    )
    return npz_path


def newref(
    npz_paths: Sequence[Path],
    ref_path: Path,
    *,
    cpus: int = 8,
    nipt: bool = PRODUCT_NIPT,
    yfrac: float = PRODUCT_YFRAC,
    dry_run: bool = False,
) -> Path:
    ref_path = Path(ref_path)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["wisecondorx", "newref", *[str(p) for p in npz_paths], str(ref_path), "--cpus", str(cpus)]
    if nipt:
        cmd.append("--nipt")
    cmd.extend(["--yfrac", str(yfrac)])
    _run(cmd, dry_run=dry_run)
    return ref_path


def predict(
    npz_path: Path,
    ref_path: Path,
    out_id: Path,
    *,
    zscore: float = 3.0,
    dry_run: bool = False,
) -> Path:
    out_id = Path(out_id)
    out_id.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "wisecondorx",
            "predict",
            str(npz_path),
            str(ref_path),
            str(out_id),
            "--bed",
            "--zscore",
            str(zscore),
        ],
        dry_run=dry_run,
    )
    return out_id


def collect_inputs(paths: Iterable[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(sorted(path.glob("*.bam")))
            found.extend(sorted(path.glob("*.npz")))
            continue
        if path.is_file():
            found.append(path)
    # Prefer unique stems (bam + matching npz → keep both; builder converts bam)
    return found


def build_euploid_panel(
    inputs: Sequence[Path],
    output_dir: Path,
    *,
    engine: str = PRODUCT_ENGINE,
    checkpoint: str | None = None,
    checkpoint_id: str | None = None,
    fetal_fraction: float = 0.08,
    depth: int = 4_000_000,
    sex: str = PRODUCT_SEX,
    binsize: int = PRODUCT_BINSIZE,
    nipt: bool = PRODUCT_NIPT,
    yfrac: float = PRODUCT_YFRAC,
    cpus: int = 8,
    dry_run: bool = False,
    min_samples: int = 10,
) -> dict[str, Any]:
    """Convert product-path euploid BAM/NPZ → versioned ``newref`` panel + manifest.

    Does not generate the euploid cohort. Engineer supplies N≥10 aligned_ar
    BAMs (or already-converted NPZs) on pop-os / RunPod.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved: list[Path] = []
    for path in inputs:
        suffix = path.suffix.lower()
        if suffix == ".npz":
            resolved.append(path)
        elif suffix == ".bam":
            npz = output_dir / "npz" / f"{path.stem}.npz"
            convert_bam(path, npz, binsize=binsize, dry_run=dry_run)
            resolved.append(npz)
        else:
            raise ValueError(f"Unsupported panel input (want .bam or .npz): {path}")
    if len(resolved) < min_samples and not dry_run:
        raise ValueError(
            f"Need ≥{min_samples} euploid BAM/NPZ inputs for a NIPT panel; got {len(resolved)}"
        )
    if dry_run and not resolved:
        resolved = [Path(f"placeholder_{i}.npz") for i in range(min_samples)]
    panel_path = output_dir / "euploid_reference.npz"
    if dry_run:
        newref(resolved, panel_path, cpus=cpus, nipt=nipt, yfrac=yfrac, dry_run=True)
        if not panel_path.is_file():
            panel_path.write_bytes(b"")
    else:
        newref(resolved, panel_path, cpus=cpus, nipt=nipt, yfrac=yfrac, dry_run=False)
    manifest = build_manifest(
        panel_path=panel_path,
        inputs=list(inputs) if inputs else resolved,
        engine=engine,
        checkpoint=checkpoint,
        checkpoint_id=checkpoint_id,
        fetal_fraction=fetal_fraction,
        depth=depth,
        sex=sex,
        binsize=binsize,
        nipt=nipt,
        yfrac=yfrac,
        n_samples=len(resolved),
    )
    write_manifest(manifest, output_dir / "manifest.json")
    return manifest

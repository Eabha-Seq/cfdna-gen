"""WisecondorX v1.2.9 caller wrapper and Z-score parser for NIPT Bench v1.

Strictly label-blind: constructs ``CallerInput`` records via
``build_blinded_inputs(manifest, work_root)`` and scores test samples using the
pre-registered call rule ``bench.nipt_v1.call_rule.decide_call``.

Supports three execution modes:
1. Pre-computed outputs (``wx_out_dir`` provided).
2. Live CLI pipeline (``bwa``, ``samtools``, ``wisecondorx`` on ``PATH``).
3. Native cross-platform pipeline (``bwa mem`` streaming directly into
   100 kb WisecondorX ``.npz`` bins in Python + native Python
   ``wisecondorx`` v1.2.9 ``newref`` / ``predict``, requiring neither
   ``samtools``, ``pysam``, nor ``Rscript``).

Reuses exact output parsing (``*_statistics.txt`` col 4 and ``*_bins.bed``
col 6 fallback) from ``cfdna_gen.domains.nipt.wisecondorx``.
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from bench.nipt_v1 import (
    GRCH38_RELATIVE_PATH,
    WISECONDORX_GIT_TAG,
    WISECONDORX_YFRAC,
    WISECONDORX_ZSCORE,
    WX_BINSIZE,
)
from bench.nipt_v1.call_rule import (
    AUTOSOMES,
    CALL_RULE_ID,
    decide_call,
    normalize_autosome_z,
    reported_target_z,
)
from bench.nipt_v1.callers.base import CallerInput, build_blinded_inputs
from bench.nipt_v1.schema import (
    CallerPrediction,
    CallerRunOutput,
    Manifest,
    SampleEntry,
    save_caller_output,
    sha256_file,
    to_posix_rel,
)
from cfdna_gen.domains.nipt.wisecondorx import (
    parse_bins_bed_text,
    parse_statistics_text,
    parse_wisecondorx_zscores,
)

CALLER_NAME = "wisecondorx"
CALLER_VERSION = WISECONDORX_GIT_TAG

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BWA_INDEX_REL = Path(
    "data/tools/bwa_index/GCA_000001405.15_GRCh38_no_alt_analysis_set.fna"
)
_VALID_CHROMS = frozenset(str(i) for i in range(1, 25))
_CACHE_MISS = object()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Pure command builders
# ---------------------------------------------------------------------------


def align_commands(
    reference: str | Path,
    r1: str | Path,
    r2: str | Path | None,
    bam_out: str | Path,
    threads: int = 8,
) -> list[list[str]]:
    """Return ``[bwa_mem_cmd, samtools_sort_cmd, samtools_index_cmd]``."""
    bwa_cmd = [
        "bwa",
        "mem",
        "-t",
        str(int(threads)),
        "-M",
        str(reference),
        str(r1),
    ]
    if r2 is not None:
        bwa_cmd.append(str(r2))
    sort_cmd = [
        "samtools",
        "sort",
        "-@",
        str(int(threads)),
        "-o",
        str(bam_out),
        "-",
    ]
    index_cmd = ["samtools", "index", str(bam_out)]
    return [bwa_cmd, sort_cmd, index_cmd]


def convert_command(
    bam: str | Path,
    npz: str | Path,
    binsize: int = WX_BINSIZE,
) -> list[str]:
    """Return ``wisecondorx convert`` argv list."""
    return [
        "wisecondorx",
        "convert",
        str(bam),
        str(npz),
        "--binsize",
        str(int(binsize)),
    ]


def newref_command(
    ref_npzs: Sequence[str | Path],
    ref_out: str | Path,
    threads: int = 8,
    yfrac: float = WISECONDORX_YFRAC,
) -> list[str]:
    """Return ``wisecondorx newref --nipt`` argv list."""
    return [
        "wisecondorx",
        "newref",
        *[str(p) for p in ref_npzs],
        str(ref_out),
        "--cpus",
        str(int(threads)),
        "--nipt",
        "--yfrac",
        str(float(yfrac)),
    ]


def predict_command(
    npz: str | Path,
    ref_npz: str | Path,
    out_prefix: str | Path,
    zscore: float = WISECONDORX_ZSCORE,
) -> list[str]:
    """Return ``wisecondorx predict --bed`` argv list."""
    return [
        "wisecondorx",
        "predict",
        str(npz),
        str(ref_npz),
        str(out_prefix),
        "--bed",
        "--zscore",
        str(float(zscore)),
    ]


# ---------------------------------------------------------------------------
# Binary / index discovery helpers
# ---------------------------------------------------------------------------


def _resolve_reference_fasta(
    manifest: Manifest,
    work_root: Path,
    reference_fasta: str | Path | None,
) -> Path | None:
    candidates: list[Path] = []
    if reference_fasta is not None:
        p = Path(reference_fasta)
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(work_root / p)
            candidates.append(_REPO_ROOT / p)
    manifest_ref = manifest.generator.get("reference_path")
    if manifest_ref:
        p = Path(str(manifest_ref))
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(work_root / p)
            candidates.append(_REPO_ROOT / p)
    default_p = Path(GRCH38_RELATIVE_PATH)
    candidates.extend([default_p, work_root / default_p, _REPO_ROOT / default_p])

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_bwa_bin(
    work_root: Path,
    bwa_bin: str | Path | None = None,
) -> Path | None:
    if bwa_bin is not None:
        p = Path(bwa_bin)
        if p.is_file():
            return p
        if not p.is_absolute():
            for base in (work_root, _REPO_ROOT):
                cand = base / p
                if cand.is_file():
                    return cand
        found = shutil.which(str(bwa_bin))
        if found:
            return Path(found)

    found = shutil.which("bwa")
    if found:
        return Path(found)

    for cand in (
        work_root / "data" / "tools" / "bwa.exe",
        _REPO_ROOT / "data" / "tools" / "bwa.exe",
        work_root / "data" / "tools" / "bwa",
        _REPO_ROOT / "data" / "tools" / "bwa",
    ):
        if cand.is_file():
            return cand
    return None


def _has_bwa_index(prefix: Path) -> bool:
    return Path(f"{prefix}.bwt").is_file()


def _resolve_bwa_index(
    manifest: Manifest,
    work_root: Path,
    bwa_index: str | Path | None = None,
    reference_fasta: str | Path | None = None,
) -> Path | None:
    if bwa_index is not None:
        p = Path(bwa_index)
        cands = [p]
        if not p.is_absolute():
            cands.extend([work_root / p, _REPO_ROOT / p])
        for cand in cands:
            if _has_bwa_index(cand):
                return cand
        return None

    ref_cand = _resolve_reference_fasta(manifest, work_root, reference_fasta)
    if ref_cand is not None and _has_bwa_index(ref_cand):
        return ref_cand

    for cand in (
        work_root / _DEFAULT_BWA_INDEX_REL,
        _REPO_ROOT / _DEFAULT_BWA_INDEX_REL,
    ):
        if _has_bwa_index(cand):
            return cand
    return None


def _wx_python_available() -> bool:
    try:
        import wisecondorx.newref_control  # noqa: F401
        import wisecondorx.newref_tools  # noqa: F401
        import wisecondorx.overall_tools  # noqa: F401
        import wisecondorx.predict_control  # noqa: F401
        import wisecondorx.predict_output  # noqa: F401
        import wisecondorx.predict_tools  # noqa: F401

        return True
    except Exception:
        return False


def _is_nonempty_file(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Streaming BWA -> WisecondorX .npz converter (cross-platform, no samtools/pysam)
# ---------------------------------------------------------------------------


def _normalize_sam_chrom(sn_bytes: bytes) -> str | None:
    name = sn_bytes.decode("ascii", errors="ignore")
    if name[:3].lower() == "chr":
        name = name[3:]
    if name == "X":
        return "23"
    if name == "Y":
        return "24"
    if name in _VALID_CHROMS:
        return name
    return None


def align_fastq_to_wx_npz(
    r1_path: str | Path,
    r2_path: str | Path | None,
    npz_out: str | Path,
    *,
    bwa_bin: str | Path,
    bwa_index: str | Path,
    threads: int = 16,
    binsize: int = WX_BINSIZE,
) -> dict[str, Any]:
    """Stream ``bwa mem`` SAM stdout directly into a WisecondorX ``.npz`` file."""
    r1 = Path(r1_path)
    r2 = Path(r2_path) if r2_path is not None else None
    out_path = Path(npz_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_sz = int(binsize)

    cmd = [
        str(bwa_bin),
        "mem",
        "-t",
        str(max(1, int(threads))),
        "-M",
        str(bwa_index),
        str(r1),
    ]
    if r2 is not None:
        cmd.append(str(r2))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    stderr_chunks: list[bytes] = []
    stderr_bytes = 0

    def _drain_stderr() -> None:
        nonlocal stderr_bytes
        assert proc.stderr is not None
        try:
            while True:
                chunk = proc.stderr.read(65536)
                if not chunk:
                    break
                stderr_chunks.append(chunk)
                stderr_bytes += len(chunk)
                while stderr_bytes > 262144 and stderr_chunks:
                    removed = stderr_chunks.pop(0)
                    stderr_bytes -= len(removed)
        finally:
            proc.stderr.close()

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    chr_lengths: dict[str, int] = {}
    pos_arrays: dict[str, array[int]] = {str(i): array("i") for i in range(1, 25)}
    pnext_arrays: dict[str, array[int]] = {str(i): array("i") for i in range(1, 25)}
    mapq_arrays: dict[str, array[int]] = {str(i): array("B") for i in range(1, 25)}
    rname_cache: dict[bytes, Any] = {}

    mapped = 0
    unmapped = 0
    pair_fail = 0
    mapq30 = 0

    try:
        for line in proc.stdout:
            if not line:
                continue
            if line[0] == 64:  # '@'
                if line.startswith(b"@SQ\t"):
                    sn_bytes: bytes | None = None
                    ln_val: int | None = None
                    for field in line.rstrip(b"\r\n").split(b"\t")[1:]:
                        if field.startswith(b"SN:"):
                            sn_bytes = field[3:]
                        elif field.startswith(b"LN:"):
                            ln_val = int(field[3:])
                    if sn_bytes is not None and ln_val is not None:
                        chrom = _normalize_sam_chrom(sn_bytes)
                        if chrom is not None:
                            chr_lengths[chrom] = ln_val
                continue

            parts = line.split(b"\t", 8)
            if len(parts) < 8:
                continue
            flag = int(parts[1])
            if flag & 0x900:
                continue
            rname_raw = parts[2]
            pos1 = int(parts[3])
            if (flag & 0x4) or pos1 <= 0 or rname_raw == b"*":
                unmapped += 1
                continue

            mapped += 1
            mapq = int(parts[4])
            if mapq >= 30:
                mapq30 += 1

            chrom = rname_cache.get(rname_raw, _CACHE_MISS)
            if chrom is _CACHE_MISS:
                chrom = _normalize_sam_chrom(rname_raw)
                rname_cache[rname_raw] = chrom
            if chrom is None:
                continue

            if flag & 0x1:
                if not (flag & 0x2):
                    pair_fail += 1
                    continue
                pnext1 = int(parts[7])
            else:
                pnext1 = 0

            pos_arrays[chrom].append(pos1 - 1)
            pnext_arrays[chrom].append(pnext1 if pnext1 >= 0 else 0)
            mapq_arrays[chrom].append(255 if mapq > 255 else (0 if mapq < 0 else mapq))
    except Exception:
        proc.kill()
        proc.stdout.close()
        proc.wait()
        stderr_thread.join(timeout=5.0)
        raise

    proc.stdout.close()
    rc = proc.wait()
    stderr_thread.join(timeout=10.0)
    if rc != 0:
        err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        raise RuntimeError(f"bwa mem failed (exit {rc}) for {r1}: {err_text[-2000:]}")

    bins_per_chr: dict[str, np.ndarray] = {}
    filter_rmdup = 0
    filter_mapq = 0
    pre_retro = 0
    post_retro = 0

    for idx in range(1, 25):
        chrom = str(idx)
        pos_buf = pos_arrays[chrom]
        pnext_buf = pnext_arrays[chrom]
        mapq_buf = mapq_arrays[chrom]
        n_reads_chr = len(pos_buf)
        pre_retro += n_reads_chr

        if n_reads_chr == 0:
            n_bins = int(chr_lengths[chrom] / float(bin_sz) + 1) if chrom in chr_lengths else 0
            bins_per_chr[chrom] = np.zeros(n_bins, dtype=np.int32)
            pos_arrays[chrom] = array("i")
            pnext_arrays[chrom] = array("i")
            mapq_arrays[chrom] = array("B")
            continue

        pos_np = np.frombuffer(pos_buf, dtype=np.int32)
        pnext_np = np.frombuffer(pnext_buf, dtype=np.int32)
        mapq_np = np.frombuffer(mapq_buf, dtype=np.uint8)

        keys = (pos_np.astype(np.uint64) << np.uint64(32)) | (
            pnext_np.astype(np.uint32).astype(np.uint64)
        )
        order = np.argsort(keys, kind="mergesort")
        keys_sorted = keys[order]
        pos_sorted = pos_np[order]
        mapq_sorted = mapq_np[order]

        is_dup = np.empty(n_reads_chr, dtype=bool)
        is_dup[0] = False
        is_dup[1:] = keys_sorted[1:] == keys_sorted[:-1]
        n_dup = int(np.count_nonzero(is_dup))
        filter_rmdup += n_dup

        keep_nd = ~is_dup
        filter_mapq += int(np.count_nonzero(keep_nd & (mapq_sorted < 1)))
        kept_pos = pos_sorted[keep_nd & (mapq_sorted >= 1)]

        if chrom in chr_lengths:
            n_bins = int(chr_lengths[chrom] / float(bin_sz) + 1)
        else:
            n_bins = int(int(pos_sorted.max()) // bin_sz + 1)

        if n_bins > 0 and kept_pos.size > 0:
            bins = kept_pos // bin_sz
            valid_bins = bins[(bins >= 0) & (bins < n_bins)]
            counts = np.bincount(valid_bins, minlength=n_bins).astype(np.int32)
        else:
            counts = np.zeros(max(0, n_bins), dtype=np.int32)

        bins_per_chr[chrom] = counts
        post_retro += int(counts.sum())

        pos_arrays[chrom] = array("i")
        pnext_arrays[chrom] = array("i")
        mapq_arrays[chrom] = array("B")

    qual_info: dict[str, int] = {
        "mapped": mapped,
        "unmapped": unmapped,
        "no_coordinate": 0,
        "pair_fail": pair_fail,
        "mapq30": mapq30,
        "filter_mapq": filter_mapq,
        "filter_rmdup": filter_rmdup,
        "pre_retro": pre_retro,
        "post_retro": post_retro,
    }

    tmp_npz = out_path.with_name(f".{out_path.name}.tmp")
    try:
        with tmp_npz.open("wb") as fh:
            np.savez_compressed(
                fh,
                binsize=bin_sz,
                sample=bins_per_chr,
                quality=qual_info,
            )
        os.replace(tmp_npz, out_path)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)

    return qual_info


# ---------------------------------------------------------------------------
# Native Python WisecondorX v1.2.9 execution helpers (no pysam / no Rscript)
# ---------------------------------------------------------------------------


def _run_wx_newref_part_in_memory(
    args: SimpleNamespace,
    cpus: int,
) -> dict[str, Any]:
    """Windows-safe equivalent of ``wisecondorx.newref_control.tool_newref_main``."""
    from wisecondorx.newref_tools import get_reference

    with np.load(args.prepfile, encoding="latin1", allow_pickle=True) as npzdata_prep:
        binsize = npzdata_prep["binsize"].item()
        gender = str(npzdata_prep["gender"].item())
        mask = npzdata_prep["mask"].copy()
        bins_per_chr = npzdata_prep["bins_per_chr"].copy()
        masked_bins_per_chr = npzdata_prep["masked_bins_per_chr"].copy()
        masked_bins_per_chr_cum = npzdata_prep["masked_bins_per_chr_cum"].copy()
        pca_corrected_data = npzdata_prep["pca_corrected_data"].copy()
        pca_components = npzdata_prep["pca_components"].copy()
        pca_mean = npzdata_prep["pca_mean"].copy()

    try:
        os.remove(args.prepfile)
    except OSError:
        pass

    n_parts = max(1, int(cpus))

    def _run_part(part_idx: int) -> tuple[Any, Any, Any]:
        return get_reference(
            pca_corrected_data,
            masked_bins_per_chr,
            masked_bins_per_chr_cum,
            ref_size=args.refsize,
            part=part_idx,
            split_parts=n_parts,
        )

    if n_parts == 1:
        part_results = [_run_part(1)]
    else:
        with ThreadPoolExecutor(max_workers=n_parts) as executor:
            part_results = list(executor.map(_run_part, range(1, n_parts + 1)))

    big_indexes: list[Any] = []
    big_distances: list[Any] = []
    big_null_ratios: list[Any] = []
    for idx_part, dist_part, nr_part in part_results:
        big_indexes.extend(idx_part)
        big_distances.extend(dist_part)
        big_null_ratios.extend(nr_part)

    return {
        "binsize": binsize,
        "gender": gender,
        "mask": mask,
        "bins_per_chr": bins_per_chr,
        "masked_bins_per_chr": masked_bins_per_chr,
        "masked_bins_per_chr_cum": masked_bins_per_chr_cum,
        "pca_components": pca_components,
        "pca_mean": pca_mean,
        "indexes": np.array(big_indexes),
        "distances": np.array(big_distances),
        "null_ratios": np.array(big_null_ratios),
    }


def _run_wx_newref_python(
    ref_npzs: Sequence[str | Path],
    ref_out: str | Path,
    *,
    binsize: int = WX_BINSIZE,
    yfrac: float = WISECONDORX_YFRAC,
    cpus: int = 16,
    nipt: bool = True,
) -> Path:
    """Execute WisecondorX ``newref`` directly via internal Python modules."""
    from wisecondorx.newref_control import tool_newref_prep
    from wisecondorx.newref_tools import get_mask, train_gender_model
    from wisecondorx.overall_tools import gender_correct, scale_sample

    if yfrac is not None and (float(yfrac) < 0.0 or float(yfrac) > 1.0):
        raise ValueError(f"yfrac must be in [0, 1], got {yfrac!r}")

    ref_out_path = Path(ref_out)
    ref_out_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = str(ref_out_path)
    if base_path.endswith(".npz"):
        base_path = base_path[:-4]

    args = SimpleNamespace(
        infiles=[str(Path(p)) for p in ref_npzs],
        outfile=str(ref_out_path),
        binsize=int(binsize),
        yfrac=None if yfrac is None else float(yfrac),
        nipt=bool(nipt),
        cpus=max(1, int(cpus)),
        refsize=300,
        plotyfrac=None,
        ploty=None,
        normdup=False,
        basepath=base_path,
        prepfile=f"{base_path}_prep.npz",
        partfile=f"{base_path}_part",
    )

    samples_list: list[dict[str, np.ndarray]] = []
    for infile in args.infiles:
        with np.load(infile, encoding="latin1", allow_pickle=True) as npzdata:
            sample = npzdata["sample"].item()
            sample_binsize = int(npzdata["binsize"])
        samples_list.append(scale_sample(sample, sample_binsize, args.binsize))

    samples = np.array(samples_list, dtype=object)
    genders, trained_cutoff = train_gender_model(args, samples)

    if genders.count("F") < 5 and args.nipt:
        args.nipt = False
    if not args.nipt:
        for idx, sample in enumerate(samples):
            samples[idx] = gender_correct(sample, genders[idx])

    total_mask, bins_per_chr = get_mask(samples)
    if genders.count("F") > 4:
        mask_f, _ = get_mask(samples[np.array(genders) == "F"])
        total_mask = total_mask & mask_f
    if genders.count("M") > 4 and not args.nipt:
        mask_m, _ = get_mask(samples[np.array(genders) == "M"])
        total_mask = total_mask & mask_m

    if len(genders) <= 9:
        raise ValueError(
            f"WisecondorX newref requires at least 10 reference samples, got {len(genders)}."
        )

    parts_to_merge: list[dict[str, Any]] = []
    tool_newref_prep(args, samples, "A", total_mask, bins_per_chr)
    parts_to_merge.append(_run_wx_newref_part_in_memory(args, args.cpus))

    if genders.count("F") > 4:
        tool_newref_prep(
            args, samples[np.array(genders) == "F"], "F", total_mask, bins_per_chr
        )
        parts_to_merge.append(_run_wx_newref_part_in_memory(args, 1))

    if not args.nipt and genders.count("M") > 4:
        tool_newref_prep(
            args, samples[np.array(genders) == "M"], "M", total_mask, bins_per_chr
        )
        parts_to_merge.append(_run_wx_newref_part_in_memory(args, 1))

    final_ref: dict[str, Any] = {"has_female": False, "has_male": False}
    for part in parts_to_merge:
        gender = str(part["gender"])
        for component, value in part.items():
            if component == "gender":
                continue
            if gender == "F":
                final_ref["has_female"] = True
                final_ref[f"{component}.F"] = value
            elif gender == "M":
                final_ref["has_male"] = True
                final_ref[f"{component}.M"] = value
            else:
                final_ref[str(component)] = value
    final_ref["is_nipt"] = args.nipt
    final_ref["trained_cutoff"] = trained_cutoff

    tmp_ref = ref_out_path.with_name(f".{ref_out_path.name}.tmp.npz")
    np.savez_compressed(tmp_ref, **final_ref)
    os.replace(tmp_ref, ref_out_path)
    return ref_out_path


def _write_chr_statistics_file_no_cbs(rem_input: dict[str, Any], results: dict[str, Any]) -> None:
    """Write ``{outid}_statistics.txt`` matching WisecondorX ``predict_output.py`` without R/CBS."""
    from wisecondorx.overall_tools import get_z_score

    results_r = results["results_r"]
    results_w = results["results_w"]
    chr_ratio_means: list[Any] = []
    chr_ratio_medians: list[Any] = []

    for ch_idx in range(len(results_r)):
        w_arr = np.asarray(results_w[ch_idx], dtype=float)
        r_arr = np.asarray(results_r[ch_idx], dtype=float)
        if np.sum(w_arr) > 0:
            chr_ratio_means.append(np.ma.average(r_arr, weights=w_arr))
        else:
            chr_ratio_means.append(float("nan"))
        nz = [x for x in r_arr if x != 0]
        chr_ratio_medians.append(np.median(nz) if nz else float("nan"))

    results_c_chr = [
        [ch_idx, 0, int(rem_input["bins_per_chr"][ch_idx]) - 1, chr_ratio_means[ch_idx]]
        for ch_idx in range(len(results_r))
    ]
    chr_z_scores = get_z_score(results_c_chr, results)

    stats_path = Path(f"{rem_input['args'].outid}_statistics.txt")
    with stats_path.open("w", encoding="utf-8") as stats_file:
        stats_file.write("chr\tratio.mean\tratio.median\tzscore\n")
        for ch_idx in range(len(results_r)):
            chr_name = str(ch_idx + 1)
            if chr_name == "23":
                chr_name = "X"
            elif chr_name == "24":
                chr_name = "Y"
            row = [
                chr_name,
                chr_ratio_means[ch_idx],
                chr_ratio_medians[ch_idx],
                chr_z_scores[ch_idx],
            ]
            stats_file.write("\t".join(str(x) for x in row) + "\n")

        stats_file.write(
            f"Gender based on --yfrac (or manually overridden by --gender): {rem_input['gender']}\n"
        )
        stats_file.write(f"Number of reads: {rem_input['n_reads']}\n")
        stats_file.write(
            "Standard deviation of the ratios per chromosome: "
            f"{round(float(np.nanstd(np.asarray(chr_ratio_means, dtype=float))), 5)}\n"
        )
        stats_file.write(
            "Median segment variance per bin (doi: 10.1093/nar/gky1263): nan\n"
        )
        stats_file.write(
            "Copy number profile abnormality (CPA) score (doi: 10.1186/s13073-020-00735-4): nan\n"
        )


def _run_wx_predict_python(
    sample_npz: str | Path,
    ref_npz: str | Path,
    out_prefix: str | Path,
    *,
    zscore: float = WISECONDORX_ZSCORE,
    minrefbins: int = 150,
    maskrepeats: int = 5,
    blacklist: str | Path | None = None,
) -> dict[str, Any]:
    """Execute WisecondorX ``predict`` directly via internal Python modules."""
    import wisecondorx.predict_control as wx_pc
    from wisecondorx.overall_tools import gender_correct, scale_sample
    from wisecondorx.predict_control import get_post_processed_result, normalize
    from wisecondorx.predict_output import _generate_bins_bed, generate_output_tables
    from wisecondorx.predict_tools import (
        apply_blacklist,
        exec_cbs,
        log_trans,
        predict_gender,
    )

    out_prefix_path = Path(out_prefix)
    out_prefix_path.parent.mkdir(parents=True, exist_ok=True)

    args = SimpleNamespace(
        infile=str(Path(sample_npz)),
        reference=str(Path(ref_npz)),
        outid=str(out_prefix_path),
        minrefbins=int(minrefbins),
        maskrepeats=int(maskrepeats),
        alpha=1e-4,
        zscore=float(zscore),
        beta=None,
        blacklist=None if blacklist is None else str(blacklist),
        gender=None,
        ylim="def",
        bed=True,
        plot=False,
        cairo=False,
        add_plot_title=False,
        seed=None,
    )

    ref_file = np.load(args.reference, encoding="latin1", allow_pickle=True)
    sample_file = np.load(args.infile, encoding="latin1", allow_pickle=True)
    try:
        sample = sample_file["sample"].item()
        n_reads = sum(int(np.sum(sample[k])) for k in sample.keys())
        sample = scale_sample(
            sample, int(sample_file["binsize"].item()), int(ref_file["binsize"])
        )

        gender = predict_gender(sample, ref_file["trained_cutoff"])
        if not ref_file["is_nipt"]:
            if args.gender:
                gender = args.gender
            sample = gender_correct(sample, gender)
            ref_gender = gender
        else:
            if args.gender:
                gender = args.gender
            ref_gender = "F"

        results_r, results_z, results_w, ref_sizes, m_lr, m_z = normalize(
            args, sample, ref_file, "A"
        )

        if not ref_file["is_nipt"]:
            if not ref_file["has_male"] and gender == "M":
                ref_gender = "F"
            elif not ref_file["has_female"] and gender == "F":
                ref_gender = "M"

        null_ratios_aut_per_bin = ref_file["null_ratios"]
        null_ratios_gon_per_bin = ref_file[f"null_ratios.{ref_gender}"][
            len(null_ratios_aut_per_bin) :
        ]

        results_r_2, results_z_2, results_w_2, ref_sizes_2, _, _ = normalize(
            args, sample, ref_file, ref_gender
        )

        rem_input = {
            "args": args,
            "wd": str(Path(wx_pc.__file__).resolve().parent),
            "binsize": int(ref_file["binsize"]),
            "n_reads": n_reads,
            "ref_gender": ref_gender,
            "gender": gender,
            "mask": ref_file[f"mask.{ref_gender}"],
            "bins_per_chr": ref_file[f"bins_per_chr.{ref_gender}"],
            "masked_bins_per_chr": ref_file[f"masked_bins_per_chr.{ref_gender}"],
            "masked_bins_per_chr_cum": ref_file[f"masked_bins_per_chr_cum.{ref_gender}"],
        }
    finally:
        sample_file.close()
        ref_file.close()

    results_r = np.append(results_r, results_r_2)
    results_z = np.append(results_z, results_z_2) - m_z
    results_w = np.append(
        results_w * np.nanmean(results_w_2), results_w_2 * np.nanmean(results_w)
    )
    results_w = results_w / np.nanmean(results_w)

    if np.isnan(results_w).any() or np.isinf(results_w).any():
        results_w = np.ones(len(results_w))

    ref_sizes = np.append(ref_sizes, ref_sizes_2)
    null_ratios = np.array(
        [x.tolist() for x in null_ratios_aut_per_bin]
        + [x.tolist() for x in null_ratios_gon_per_bin],
        dtype=object,
    )

    results: dict[str, Any] = {
        "results_r": results_r,
        "results_z": results_z,
        "results_w": results_w,
        "results_nr": null_ratios,
    }
    for key in list(results.keys()):
        results[key] = get_post_processed_result(args, results[key], ref_sizes, rem_input)

    log_trans(results, m_lr)

    if args.blacklist:
        apply_blacklist(rem_input, results)

    if shutil.which("Rscript") is not None:
        results["results_c"] = exec_cbs(rem_input, results)
        generate_output_tables(rem_input, results)
        cbs_mode = "rscript_cbs"
    else:
        results["results_c"] = []
        _generate_bins_bed(rem_input, results)
        _write_chr_statistics_file_no_cbs(rem_input, results)
        cbs_mode = "skipped_no_rscript"

    return {
        "cbs_mode": cbs_mode,
        "gender": gender,
        "ref_gender": ref_gender,
        "n_reads": n_reads,
    }


# ---------------------------------------------------------------------------
# Subprocess execution & output helpers
# ---------------------------------------------------------------------------


def _run_align_pipeline(
    reference: Path,
    r1: Path,
    r2: Path | None,
    bam_out: Path,
    threads: int,
) -> None:
    bam_out.parent.mkdir(parents=True, exist_ok=True)
    bwa_cmd, sort_cmd, index_cmd = align_commands(reference, r1, r2, bam_out, threads=threads)
    bwa_proc = subprocess.Popen(bwa_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert bwa_proc.stdout is not None
    sort_proc = subprocess.Popen(
        sort_cmd,
        stdin=bwa_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    bwa_proc.stdout.close()
    _, sort_err = sort_proc.communicate()
    bwa_err = bwa_proc.stderr.read() if bwa_proc.stderr is not None else b""
    if bwa_proc.stderr is not None:
        bwa_proc.stderr.close()
    bwa_rc = bwa_proc.wait()
    if bwa_rc != 0:
        raise RuntimeError(f"bwa mem failed ({bwa_rc}): {bwa_err.decode(errors='replace')}")
    if sort_proc.returncode != 0:
        raise RuntimeError(f"samtools sort failed ({sort_proc.returncode}): {sort_err.decode(errors='replace')}")
    subprocess.run(index_cmd, check=True, capture_output=True, text=True)


def _find_predict_prefix(wx_dir: Path, sample_id: str) -> Path:
    direct = wx_dir / sample_id
    if Path(f"{direct}_statistics.txt").is_file() or Path(f"{direct}_bins.bed").is_file():
        return direct
    nested = wx_dir / sample_id / sample_id
    if Path(f"{nested}_statistics.txt").is_file() or Path(f"{nested}_bins.bed").is_file():
        return nested
    return direct


def _prediction_from_prefix(
    sample_id: str,
    out_prefix: Path,
    *,
    input_source: str,
    zscore_threshold: float,
    runtime_seconds: float | None = None,
    extra_details: dict[str, Any] | None = None,
) -> CallerPrediction:
    raw_zscores = parse_wisecondorx_zscores(out_prefix)
    norm_z = normalize_autosome_z(raw_zscores)
    call, top_chrom, top_z = decide_call(norm_z, euploid_z_max=zscore_threshold)
    clean_z = {
        c: float(norm_z[c])
        for c in AUTOSOMES
        if c in norm_z and math.isfinite(float(norm_z[c]))
    }
    stats_file = Path(f"{out_prefix}_statistics.txt")
    bins_file = Path(f"{out_prefix}_bins.bed")
    details: dict[str, Any] = {
        "out_prefix": str(out_prefix.as_posix()),
        "statistics_file_present": stats_file.is_file(),
        "bins_bed_file_present": bins_file.is_file(),
    }
    if extra_details:
        details.update(extra_details)
    if raw_zscores:
        details["raw_parsed_chroms"] = {str(k): float(v) for k, v in raw_zscores.items()}

    return CallerPrediction(
        sample_id=sample_id,
        caller=CALLER_NAME,
        call=call,
        zscores=clean_z,
        target_z=reported_target_z(norm_z),
        top_chrom=top_chrom,
        top_z=top_z,
        input_source=input_source,
        runtime_seconds=None if runtime_seconds is None else round(runtime_seconds, 4),
        details=details,
    )


def _unavailable_output(
    *,
    panel_ids: list[str],
    params: dict[str, Any],
    notes: list[str],
    output_path: str | Path | None,
) -> CallerRunOutput:
    out = CallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="unavailable",
        call_rule=CALL_RULE_ID,
        input_source="wisecondorx_live",
        reference_panel_ids=panel_ids,
        parameters=params,
        generated_at_utc=_utc_now(),
        notes=notes,
        predictions=[],
    )
    if output_path is not None:
        save_caller_output(out, output_path)
    return out


def _run_mode_2a_cli(
    *,
    blinded_inputs: list[CallerInput],
    panel_inputs: list[CallerInput],
    test_inputs: list[CallerInput],
    panel_ids: list[str],
    entry_by_id: dict[str, SampleEntry],
    root: Path,
    ref_path: Path | None,
    threads: int,
    binsize: int,
    yfrac: float,
    zscore: float,
    base_params: dict[str, Any],
    output_path: str | Path | None,
) -> CallerRunOutput:
    if ref_path is not None:
        bwt_path = Path(f"{ref_path}.bwt")
        if not bwt_path.is_file():
            subprocess.run(["bwa", "index", str(ref_path)], check=True, capture_output=True, text=True)

    wx_root = root / "wisecondorx"
    npz_dir = wx_root / "npz"
    predict_dir = wx_root / "predict"
    bam_dir = root / "bams"
    npz_dir.mkdir(parents=True, exist_ok=True)
    predict_dir.mkdir(parents=True, exist_ok=True)

    sample_npzs: dict[str, Path] = {}
    sample_runtimes: dict[str, float] = {}

    for ci in blinded_inputs:
        t0 = time.perf_counter()
        entry = entry_by_id[ci.sample_id]

        if ci.wx_npz_path is not None and ci.wx_npz_path.is_file():
            sample_npzs[ci.sample_id] = ci.wx_npz_path
            sample_runtimes[ci.sample_id] = time.perf_counter() - t0
            continue

        bam_path = ci.bam_path
        if bam_path is None or not bam_path.is_file():
            if ci.r1_path is None or not ci.r1_path.is_file():
                raise FileNotFoundError(f"FASTQ R1 missing for {ci.sample_id}: {ci.r1_path}")
            assert ref_path is not None
            bam_path = bam_dir / f"{ci.sample_id}.bam"
            _run_align_pipeline(ref_path, ci.r1_path, ci.r2_path, bam_path, threads=threads)
            entry.artifacts.bam_path = to_posix_rel(bam_path, root)
            entry.artifacts.bam_sha256 = sha256_file(bam_path)

        npz_path = npz_dir / f"{ci.sample_id}.npz"
        if not npz_path.is_file():
            subprocess.run(
                convert_command(bam_path, npz_path, binsize=binsize),
                check=True,
                capture_output=True,
                text=True,
            )
        entry.artifacts.wx_npz_path = to_posix_rel(npz_path, root)
        entry.artifacts.wx_npz_sha256 = sha256_file(npz_path)
        sample_npzs[ci.sample_id] = npz_path
        sample_runtimes[ci.sample_id] = time.perf_counter() - t0

    ref_npz = wx_root / "euploid_reference.npz"
    panel_npz_list = [sample_npzs[ci.sample_id] for ci in panel_inputs]
    subprocess.run(
        newref_command(panel_npz_list, ref_npz, threads=threads, yfrac=yfrac),
        check=True,
        capture_output=True,
        text=True,
    )

    predictions: list[CallerPrediction] = []
    for ci in test_inputs:
        t0 = time.perf_counter()
        out_prefix = predict_dir / ci.sample_id
        subprocess.run(
            predict_command(sample_npzs[ci.sample_id], ref_npz, out_prefix, zscore=zscore),
            check=True,
            capture_output=True,
            text=True,
        )
        total_rt = sample_runtimes.get(ci.sample_id, 0.0) + (time.perf_counter() - t0)
        predictions.append(
            _prediction_from_prefix(
                ci.sample_id,
                out_prefix,
                input_source="wisecondorx_live",
                zscore_threshold=zscore,
                runtime_seconds=total_rt,
            )
        )

    out = CallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="completed",
        call_rule=CALL_RULE_ID,
        input_source="wisecondorx_live",
        reference_panel_ids=panel_ids,
        parameters={
            **base_params,
            "reference_fasta": ref_path.as_posix() if ref_path is not None else None,
            "panel_npz_path": to_posix_rel(ref_npz, root),
        },
        generated_at_utc=_utc_now(),
        predictions=predictions,
    )
    if output_path is not None:
        save_caller_output(out, output_path)
    return out


def _run_mode_2b_native(
    *,
    blinded_inputs: list[CallerInput],
    panel_inputs: list[CallerInput],
    test_inputs: list[CallerInput],
    panel_ids: list[str],
    entry_by_id: dict[str, SampleEntry],
    root: Path,
    bwa_bin: Path | None,
    bwa_index: Path | None,
    threads: int,
    align_workers: int,
    resume: bool,
    binsize: int,
    yfrac: float,
    zscore: float,
    base_params: dict[str, Any],
    output_path: str | Path | None,
) -> CallerRunOutput:
    input_source = "bwa_mem_stream_wisecondorx_v129"
    wx_work = root / "callers" / "wisecondorx_work"
    npz_dir = wx_work / "npz"
    predict_dir = wx_work / "predict"
    npz_dir.mkdir(parents=True, exist_ok=True)
    predict_dir.mkdir(parents=True, exist_ok=True)

    sample_npzs: dict[str, Path] = {}
    sample_runtimes: dict[str, float] = {}
    to_align: list[tuple[CallerInput, Path]] = []
    panel_id_set = set(panel_ids)
    any_panel_aligned = False

    for ci in blinded_inputs:
        t0 = time.perf_counter()
        if resume and _is_nonempty_file(ci.wx_npz_path):
            assert ci.wx_npz_path is not None
            sample_npzs[ci.sample_id] = ci.wx_npz_path
            sample_runtimes[ci.sample_id] = time.perf_counter() - t0
            continue

        npz_path = npz_dir / f"{ci.sample_id}.npz"
        if resume and _is_nonempty_file(npz_path):
            sample_npzs[ci.sample_id] = npz_path
            sample_runtimes[ci.sample_id] = time.perf_counter() - t0
            continue

        if ci.r1_path is None or not ci.r1_path.is_file():
            raise FileNotFoundError(f"FASTQ R1 missing for {ci.sample_id}: {ci.r1_path}")
        if bwa_bin is None or bwa_index is None:
            raise RuntimeError("bwa_bin and bwa_index are required to align missing NPZ samples.")
        if ci.sample_id in panel_id_set:
            any_panel_aligned = True
        to_align.append((ci, npz_path))

    workers = max(1, int(align_workers))
    bwa_threads = max(1, int(threads) // workers)

    def _align_one(item: tuple[CallerInput, Path]) -> tuple[str, Path, float]:
        ci, dest = item
        assert ci.r1_path is not None
        assert bwa_bin is not None
        assert bwa_index is not None
        t0 = time.perf_counter()
        align_fastq_to_wx_npz(
            ci.r1_path,
            ci.r2_path,
            dest,
            bwa_bin=bwa_bin,
            bwa_index=bwa_index,
            threads=bwa_threads,
            binsize=binsize,
        )
        return ci.sample_id, dest, time.perf_counter() - t0

    if to_align:
        total_align = len(to_align)
        done_align = 0
        print(
            f"[wisecondorx] aligning {total_align} samples "
            f"(workers={workers}, bwa_threads={bwa_threads}, already_done={len(sample_npzs)})",
            flush=True,
        )
        if workers == 1 or total_align == 1:
            for item in to_align:
                sid, dest, rt = _align_one(item)
                sample_npzs[sid] = dest
                sample_runtimes[sid] = rt
                done_align += 1
                print(
                    f"[wisecondorx] ({done_align}/{total_align}) {sid} aligned -> {dest.name} in {rt:.1f}s",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_align_one, item): item[0].sample_id for item in to_align}
                for fut in as_completed(fut_map):
                    sid, dest, rt = fut.result()
                    sample_npzs[sid] = dest
                    sample_runtimes[sid] = rt
                    done_align += 1
                    print(
                        f"[wisecondorx] ({done_align}/{total_align}) {sid} aligned -> {dest.name} in {rt:.1f}s",
                        flush=True,
                    )

    for ci in blinded_inputs:
        npz_path = sample_npzs[ci.sample_id]
        entry = entry_by_id[ci.sample_id]
        entry.artifacts.wx_npz_path = to_posix_rel(npz_path, root)
        entry.artifacts.wx_npz_sha256 = sha256_file(npz_path)

    ref_npz = wx_work / "euploid_reference.npz"
    panel_npz_list = [sample_npzs[ci.sample_id] for ci in panel_inputs]

    def _inspect_wx_ref(path: Path) -> dict[str, Any] | None:
        if not _is_nonempty_file(path):
            return None
        try:
            with np.load(path, encoding="latin1", allow_pickle=True) as ref_data:
                nr = ref_data["null_ratios"]
                n_samples = int(nr.shape[1]) if getattr(nr, "ndim", 0) >= 2 else 0
                return {
                    "wx_ref_is_nipt": bool(ref_data["is_nipt"]),
                    "wx_ref_has_female": bool(ref_data["has_female"]),
                    "wx_ref_has_male": bool(ref_data["has_male"]),
                    "wx_ref_trained_cutoff": float(ref_data["trained_cutoff"]),
                    "wx_ref_n_samples": n_samples,
                }
        except Exception:
            return None

    existing_ref_meta = _inspect_wx_ref(ref_npz) if resume else None
    ref_compatible = (
        existing_ref_meta is not None
        and not any_panel_aligned
        and existing_ref_meta["wx_ref_n_samples"] == len(panel_npz_list)
        and existing_ref_meta["wx_ref_is_nipt"] is True
        and abs(existing_ref_meta["wx_ref_trained_cutoff"] - float(yfrac)) < 1e-9
    )

    ref_rebuilt = False
    if not (resume and ref_compatible):
        t_ref = time.perf_counter()
        print(
            f"[wisecondorx] building euploid reference panel from {len(panel_npz_list)} samples "
            f"(nipt=True, yfrac={yfrac}, cpus={threads})...",
            flush=True,
        )
        _run_wx_newref_python(
            panel_npz_list,
            ref_npz,
            binsize=binsize,
            yfrac=yfrac,
            cpus=threads,
            nipt=True,
        )
        ref_meta = _inspect_wx_ref(ref_npz) or {}
        print(
            f"[wisecondorx] built {ref_npz.name} in {time.perf_counter() - t_ref:.1f}s "
            f"(n={ref_meta.get('wx_ref_n_samples')}, is_nipt={ref_meta.get('wx_ref_is_nipt')}, "
            f"yfrac={ref_meta.get('wx_ref_trained_cutoff')})",
            flush=True,
        )
        ref_rebuilt = True
    else:
        ref_meta = existing_ref_meta or {}

    predictions: list[CallerPrediction] = []
    cbs_modes_seen: set[str] = set()
    total_tests = len(test_inputs)
    for test_idx, ci in enumerate(test_inputs, start=1):
        t0 = time.perf_counter()
        out_prefix = predict_dir / ci.sample_id
        stats_file = Path(f"{out_prefix}_statistics.txt")
        if resume and not ref_rebuilt and _is_nonempty_file(stats_file):
            cbs_mode = "rscript_cbs" if shutil.which("Rscript") is not None else "skipped_no_rscript"
        else:
            pred_meta = _run_wx_predict_python(
                sample_npzs[ci.sample_id],
                ref_npz,
                out_prefix,
                zscore=zscore,
            )
            cbs_mode = str(pred_meta.get("cbs_mode", "unknown"))
            print(
                f"[wisecondorx] predict ({test_idx}/{total_tests}) {ci.sample_id} done in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        cbs_modes_seen.add(cbs_mode)
        total_rt = sample_runtimes.get(ci.sample_id, 0.0) + (time.perf_counter() - t0)
        predictions.append(
            _prediction_from_prefix(
                ci.sample_id,
                out_prefix,
                input_source=input_source,
                zscore_threshold=zscore,
                runtime_seconds=total_rt,
                extra_details={"cbs_mode": cbs_mode},
            )
        )

    if len(cbs_modes_seen) == 1:
        overall_cbs_mode = next(iter(cbs_modes_seen))
    elif cbs_modes_seen:
        overall_cbs_mode = ",".join(sorted(cbs_modes_seen))
    else:
        overall_cbs_mode = "skipped_no_rscript" if shutil.which("Rscript") is None else "rscript_cbs"

    out = CallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="completed",
        call_rule=CALL_RULE_ID,
        input_source=input_source,
        reference_panel_ids=panel_ids,
        parameters={
            **base_params,
            **ref_meta,
            "bwa_bin": bwa_bin.as_posix() if bwa_bin is not None else None,
            "bwa_index": bwa_index.as_posix() if bwa_index is not None else None,
            "align_workers": workers,
            "bwa_threads_per_worker": bwa_threads,
            "resume": bool(resume),
            "cbs_mode": overall_cbs_mode,
            "panel_npz_path": to_posix_rel(ref_npz, root),
        },
        generated_at_utc=_utc_now(),
        predictions=predictions,
    )
    if output_path is not None:
        save_caller_output(out, output_path)
    return out


def run_wisecondorx_caller(
    manifest: Manifest,
    *,
    work_root: str | Path,
    output_path: str | Path | None = None,
    wx_out_dir: str | Path | None = None,
    reference_fasta: str | Path | None = None,
    threads: int = 8,
    binsize: int = WX_BINSIZE,
    yfrac: float = WISECONDORX_YFRAC,
    zscore: float = WISECONDORX_ZSCORE,
    bwa_bin: str | Path | None = None,
    bwa_index: str | Path | None = None,
    align_workers: int = 1,
    resume: bool = True,
) -> CallerRunOutput:
    """Run or parse ``WisecondorX v1.2.9`` strictly from blinded sample inputs."""
    root = Path(work_root)
    blinded_inputs = build_blinded_inputs(manifest, root)
    entry_by_id: dict[str, SampleEntry] = {e.sample_id: e for e in manifest.samples}
    panel_inputs = [ci for ci in blinded_inputs if ci.role == "reference_panel"]
    test_inputs = [ci for ci in blinded_inputs if ci.role == "test"]
    panel_ids = [ci.sample_id for ci in panel_inputs]

    base_params: dict[str, Any] = {
        "binsize": int(binsize),
        "nipt": True,
        "yfrac": float(yfrac),
        "zscore": float(zscore),
        "threads": int(threads),
    }

    if wx_out_dir is not None:
        wx_dir = Path(wx_out_dir)
        predictions = [
            _prediction_from_prefix(
                ci.sample_id,
                _find_predict_prefix(wx_dir, ci.sample_id),
                input_source="wisecondorx_precomputed",
                zscore_threshold=zscore,
            )
            for ci in test_inputs
        ]
        out = CallerRunOutput(
            caller=CALLER_NAME,
            caller_version=CALLER_VERSION,
            status="completed",
            call_rule=CALL_RULE_ID,
            input_source="wisecondorx_precomputed",
            reference_panel_ids=panel_ids,
            parameters={**base_params, "wx_out_dir": wx_dir.as_posix()},
            generated_at_utc=_utc_now(),
            predictions=predictions,
        )
        if output_path is not None:
            save_caller_output(out, output_path)
        return out

    if not panel_inputs:
        raise ValueError("Manifest contains no role == 'reference_panel' samples.")

    needs_bam = any(
        (not _is_nonempty_file(ci.wx_npz_path)) and (not _is_nonempty_file(ci.bam_path))
        for ci in blinded_inputs
    )

    cli_required = ("bwa", "samtools", "wisecondorx")
    if all(shutil.which(b) is not None for b in cli_required):
        ref_path: Path | None = None
        if needs_bam:
            ref_path = _resolve_reference_fasta(manifest, root, reference_fasta)
            if ref_path is None:
                return _unavailable_output(
                    panel_ids=panel_ids,
                    params={**base_params, "missing_reference": True},
                    notes=[
                        "Alignment is required for samples without BAM/NPZ artifacts, "
                        "but no reference FASTA was found on disk.",
                        "Pass reference_fasta=<path> or run inside the benchmark container "
                        "(bench/nipt_v1/docker/Dockerfile and bench/nipt_v1/docker/run_full_runpod.sh).",
                    ],
                    output_path=output_path,
                )
        return _run_mode_2a_cli(
            blinded_inputs=blinded_inputs,
            panel_inputs=panel_inputs,
            test_inputs=test_inputs,
            panel_ids=panel_ids,
            entry_by_id=entry_by_id,
            root=root,
            ref_path=ref_path,
            threads=threads,
            binsize=binsize,
            yfrac=yfrac,
            zscore=zscore,
            base_params=base_params,
            output_path=output_path,
        )

    is_synthetic = bool(manifest.generator.get("synthetic_genome"))
    resolved_bwa = _resolve_bwa_bin(root, bwa_bin)
    resolved_index = _resolve_bwa_index(manifest, root, bwa_index, reference_fasta)
    wx_importable = _wx_python_available()

    wx_work_npz_dir = root / "callers" / "wisecondorx_work" / "npz"
    still_needs_align = any(
        not (
            (resume and _is_nonempty_file(ci.wx_npz_path))
            or (resume and _is_nonempty_file(wx_work_npz_dir / f"{ci.sample_id}.npz"))
        )
        for ci in blinded_inputs
    )

    if (
        not is_synthetic
        and wx_importable
        and (not still_needs_align or (resolved_bwa is not None and resolved_index is not None))
    ):
        return _run_mode_2b_native(
            blinded_inputs=blinded_inputs,
            panel_inputs=panel_inputs,
            test_inputs=test_inputs,
            panel_ids=panel_ids,
            entry_by_id=entry_by_id,
            root=root,
            bwa_bin=resolved_bwa,
            bwa_index=resolved_index,
            threads=threads,
            align_workers=align_workers,
            resume=resume,
            binsize=binsize,
            yfrac=yfrac,
            zscore=zscore,
            base_params=base_params,
            output_path=output_path,
        )

    missing_bins = [b for b in ("bwa", "samtools", "wisecondorx") if shutil.which(b) is None]
    missing_native: list[str] = []
    if is_synthetic:
        missing_native.append("synthetic_genome_unsupported_for_grch38_bwa")
    if not wx_importable:
        missing_native.append("wisecondorx_python_package")
    if still_needs_align and resolved_bwa is None:
        missing_native.append("bwa_bin")
    if still_needs_align and resolved_index is None:
        missing_native.append("bwa_index")

    return _unavailable_output(
        panel_ids=panel_ids,
        params={
            **base_params,
            "missing_binaries": missing_bins,
            "missing_native_requirements": missing_native,
        },
        notes=[
            f"Missing CLI binaries on PATH: {', '.join(missing_bins) or 'none'}.",
            f"Native Mode 2B unavailable ({', '.join(missing_native) or 'unknown'}).",
            "Provide bwa + BWA index + importable wisecondorx package (non-synthetic genome), "
            "run inside the Linux container, or provide wx_out_dir=<dir> to parse pre-computed outputs.",
        ],
        output_path=output_path,
    )


__all__ = [
    "CALLER_NAME",
    "CALLER_VERSION",
    "align_commands",
    "align_fastq_to_wx_npz",
    "convert_command",
    "newref_command",
    "parse_bins_bed_text",
    "parse_statistics_text",
    "parse_wisecondorx_zscores",
    "predict_command",
    "run_wisecondorx_caller",
]

"""Deterministic dataset generation, blinding, SHA-256 checksums, and leak checks for Transplant Bench v1.

Reuses :mod:`bench.core.audit` and :mod:`bench.core.checksums` directly.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import shutil
import time
from typing import Any

from bench.core.audit import (
    check_blinded_directory_no_leaks,
    check_fastq_pair_no_leaks,
)
from bench.core.checksums import (
    sha256_file,
    sha256_gzip_content,
    to_posix_rel,
    verify_manifest_checksums,
    verify_sample_determinism as _core_verify_sample_determinism,
)
from bench.core.plan import Manifest, SampleArtifacts, SampleEntry, load_manifest, save_manifest
from bench.transplant_v1 import (
    DEFAULT_CAPTURE_DISPERSION_CV,
    DEFAULT_ON_TARGET_RATE,
    DEFAULT_ORGAN,
    TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
)
from bench.transplant_v1.qc import compute_sample_qc
from cfdna_gen.core.capture import CaptureConfig
from cfdna_gen.core.cuda_hygiene import (
    pin_worker_cuda_device,
    release_cuda_cache,
    spawn_context,
)

_WORKER_GEN: Any = None
_WORKER_KEY: tuple[Any, ...] | None = None
_WORKER_PINNED_DEVICE: str | None = None


def _init_worker_device(device_queue: Any) -> None:
    global _WORKER_PINNED_DEVICE
    dev = device_queue.get()
    _WORKER_PINNED_DEVICE = pin_worker_cuda_device(dev)


def _move_if_exists(src: Path, dst: Path) -> Path | None:
    if not src.is_file():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))
    return dst


def _get_worker_generator(
    *,
    reference: str | None,
    backend: str,
    device: str | None,
    read_length: int,
    paired: bool,
    synthetic: bool,
    on_target_rate: float,
    capture_dispersion_cv: float,
) -> Any:
    global _WORKER_GEN, _WORKER_KEY
    key = (
        reference,
        backend,
        device,
        read_length,
        paired,
        synthetic,
        round(on_target_rate, 6),
        round(capture_dispersion_cv, 6),
    )
    if _WORKER_GEN is not None and _WORKER_KEY == key:
        return _WORKER_GEN
    if _WORKER_GEN is not None:
        try:
            _WORKER_GEN.close()
        except Exception:
            pass
    from cfdna_gen.domains.transplant import make_transplant_generator

    _WORKER_GEN = make_transplant_generator(
        reference=reference,
        capture_config=CaptureConfig(
            on_target_rate=on_target_rate,
            dispersion_cv=capture_dispersion_cv,
        ),
        backend=backend,
        device=device,
        read_length=read_length,
        paired=paired,
        synthetic=synthetic,
    )
    _WORKER_KEY = key
    return _WORKER_GEN


def _generate_one_sample_task(task: dict[str, Any]) -> dict[str, Any]:
    """Generate, blind, leak-check, hash, and QC one transplant sample."""
    t0 = time.perf_counter()
    entry = SampleEntry.from_dict(task["entry"])
    root = Path(task["out_dir"])
    blinded_root = root / "blinded"
    truth_root = root / "truth"
    staging_root = root / "_staging"

    active_device = _WORKER_PINNED_DEVICE if task["device"] is None else task["device"]
    gen = _get_worker_generator(
        reference=task["reference"],
        backend=task["backend"],
        device=active_device,
        read_length=int(task["read_length"]),
        paired=bool(task["paired"]),
        synthetic=bool(task["synthetic"]),
        on_target_rate=float(task["on_target_rate"]),
        capture_dispersion_cv=float(task["capture_dispersion_cv"]),
    )

    organ = str(entry.metadata.get("organ") or entry.target or DEFAULT_ORGAN)
    relatedness = str(entry.metadata.get("relatedness") or "unrelated")
    dd_frac = float(entry.metadata.get("dd_cfdna_fraction", entry.fraction))

    sample_stage = staging_root / entry.sample_id
    if sample_stage.exists():
        shutil.rmtree(sample_stage)
    sample_stage.mkdir(parents=True, exist_ok=True)

    try:
        stats = gen.generate_fastq(
            output_dir=sample_stage,
            sample_id=entry.sample_id,
            dd_cfdna_fraction=dd_frac,
            organ=organ,
            relatedness=relatedness,
            n_fragments=entry.n_fragments,
            seed=entry.seed,
            chunk_size=min(int(task["chunk_size"]), entry.n_fragments),
        )

        sample_blinded = blinded_root / entry.sample_id
        sample_truth = truth_root / entry.sample_id
        sample_blinded.mkdir(parents=True, exist_ok=True)
        sample_truth.mkdir(parents=True, exist_ok=True)

        r1_src = Path(stats["r1_path"])
        r2_src = Path(stats["r2_path"]) if stats.get("r2_path") else None
        r1_dst = _move_if_exists(r1_src, sample_blinded / r1_src.name)
        r2_dst = _move_if_exists(r2_src, sample_blinded / r2_src.name) if r2_src else None

        truth_src = Path(stats["truth_path"]) if stats.get("truth_path") else None
        truth_dst = (
            _move_if_exists(truth_src, sample_truth / truth_src.name)
            if (truth_src is not None and truth_src.is_file())
            else None
        )

        meta_src = Path(stats["engine_metadata_path"])
        meta_dst = _move_if_exists(meta_src, sample_truth / meta_src.name) if meta_src.is_file() else None
    finally:
        shutil.rmtree(sample_stage, ignore_errors=True)
        if task["backend"] == "cuda":
            release_cuda_cache(active_device)

    if r1_dst is None or (task["paired"] and r2_dst is None):
        raise RuntimeError(f"Expected FASTQ outputs missing for {entry.sample_id}")

    extra_tokens = [
        *TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
        entry.condition,
        entry.generator_condition,
        entry.arm_id,
        organ,
        relatedness,
    ]
    leak_res = check_fastq_pair_no_leaks(
        r1_dst,
        r2_dst,
        sample_id=entry.sample_id,
        expected_read_length=int(task["read_length"]),
        extra_forbidden_tokens=extra_tokens,
        max_records=task["max_leak_check_records"],
    )

    artifacts = SampleArtifacts(
        r1_path=to_posix_rel(r1_dst, root),
        r2_path=to_posix_rel(r2_dst, root),
        r1_sha256=sha256_file(r1_dst),
        r2_sha256=sha256_file(r2_dst) if r2_dst else None,
        r1_content_sha256=sha256_gzip_content(r1_dst),
        r2_content_sha256=sha256_gzip_content(r2_dst) if r2_dst else None,
        r1_bytes=r1_dst.stat().st_size,
        r2_bytes=r2_dst.stat().st_size if r2_dst else None,
        truth_path=to_posix_rel(truth_dst, root),
        truth_sha256=sha256_file(truth_dst) if truth_dst else None,
        engine_metadata_path=to_posix_rel(meta_dst, root),
    )

    qc = None
    if task["compute_qc"]:
        qc = compute_sample_qc(
            r1_dst,
            r2_dst,
            truth_dst,
            genome=gen.engine.genome,
            panel=gen.panel,
            max_fastq_reads=int(task["max_qc_fastq_reads"]),
        )
        qc["genotype_summary"] = stats.get("genotype_summary")

    return {
        "sample_id": entry.sample_id,
        "leak_res": leak_res.to_dict(),
        "artifacts": artifacts.to_dict(),
        "qc": qc,
        "genome_source": str(getattr(gen.engine, "genome_source", "unknown")),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _can_resume_sample(entry: SampleEntry, root: Path) -> bool:
    if entry.status != "generated" or entry.leak_check_passed is not True:
        return False
    if not entry.artifacts.r1_path or not entry.artifacts.r1_sha256:
        return False
    r1 = root / entry.artifacts.r1_path
    if not r1.is_file() or r1.stat().st_size == 0:
        return False
    if entry.artifacts.r2_path:
        r2 = root / entry.artifacts.r2_path
        if not r2.is_file() or r2.stat().st_size == 0:
            return False
    return True


def generate_benchmark_dataset(
    manifest: Manifest,
    *,
    out_dir: str | Path,
    reference: str | Path | None = None,
    synthetic: bool | None = None,
    backend: str | None = None,
    device: str | None = None,
    gen_workers: int = 1,
    resume: bool = False,
    max_leak_check_records: int | None = None,
    max_qc_fastq_reads: int = 20_000,
    compute_qc: bool = True,
) -> Manifest:
    """Materialize every sample in ``manifest`` deterministically and audit zero label leaks."""
    root = Path(out_dir)
    blinded_root = root / "blinded"
    truth_root = root / "truth"
    staging_root = root / "_staging"
    blinded_root.mkdir(parents=True, exist_ok=True)
    truth_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    manifest_file = root / "manifest.json"
    if resume and manifest_file.is_file():
        existing = load_manifest(manifest_file)
        existing_by_id = {s.sample_id: s for s in existing.samples}
        for idx, entry in enumerate(manifest.samples):
            prev = existing_by_id.get(entry.sample_id)
            if (
                prev is not None
                and prev.seed == entry.seed
                and prev.arm_id == entry.arm_id
                and prev.n_fragments == entry.n_fragments
                and abs(prev.fraction - entry.fraction) < 1e-9
                and _can_resume_sample(prev, root)
            ):
                manifest.samples[idx] = prev

    use_synthetic = bool(manifest.generator.get("synthetic_genome")) if synthetic is None else bool(synthetic)
    use_backend = backend or str(manifest.generator.get("backend", "cpu"))
    chunk_size = int(manifest.generator.get("chunk_size", 100_000))
    read_length = int(manifest.generator.get("read_length", 150))
    paired = bool(manifest.generator.get("paired_end", True))
    on_target_rate = float(manifest.generator.get("on_target_rate", DEFAULT_ON_TARGET_RATE))
    capture_dispersion_cv = float(
        manifest.generator.get("capture_dispersion_cv", DEFAULT_CAPTURE_DISPERSION_CV)
    )
    ref_str = None if use_synthetic else (str(reference) if reference is not None else None)

    manifest.generator["backend"] = use_backend
    manifest.generator["synthetic_genome"] = use_synthetic

    entry_by_id = {s.sample_id: s for s in manifest.samples}
    pending = [s for s in manifest.samples if not (resume and _can_resume_sample(s, root))]

    tasks = [
        {
            "entry": s.to_dict(),
            "out_dir": str(root),
            "reference": ref_str,
            "backend": use_backend,
            "device": device,
            "read_length": read_length,
            "paired": paired,
            "synthetic": use_synthetic,
            "chunk_size": chunk_size,
            "on_target_rate": on_target_rate,
            "capture_dispersion_cv": capture_dispersion_cv,
            "max_leak_check_records": max_leak_check_records,
            "max_qc_fastq_reads": max_qc_fastq_reads,
            "compute_qc": compute_qc,
        }
        for s in pending
    ]

    leak_failures: list[dict[str, Any]] = []
    done_count = len(manifest.samples) - len(pending)

    def _apply_result(res: dict[str, Any]) -> None:
        nonlocal done_count
        sid = res["sample_id"]
        entry = entry_by_id[sid]
        leak_dict = res["leak_res"]
        if not leak_dict["passed"]:
            leak_failures.append(leak_dict)
        entry.leak_check_passed = bool(leak_dict["passed"])
        entry.status = "generated"
        entry.artifacts = SampleArtifacts.from_dict(res["artifacts"])
        entry.qc = res["qc"]
        if res.get("genome_source"):
            manifest.generator["genome_source"] = res["genome_source"]
        done_count += 1
        print(
            f"[generate] ({done_count}/{len(manifest.samples)}) {sid} "
            f"({entry.arm_id}, {entry.n_fragments:,} frags) done in {res['elapsed_seconds']}s | "
            f"leak_pass={entry.leak_check_passed}",
            flush=True,
        )
        save_manifest(manifest, manifest_file)

    try:
        n_workers = max(1, int(gen_workers))
        if n_workers == 1 or len(tasks) <= 1:
            for task in tasks:
                _apply_result(_generate_one_sample_task(task))
        else:
            ctx = spawn_context()
            pool_kwargs: dict[str, Any] = {"max_workers": n_workers, "mp_context": ctx}
            if use_backend == "cuda" and device is None:
                import torch

                n_gpus = torch.cuda.device_count()
                if n_gpus >= 1:
                    mgr = ctx.Manager()
                    dev_q = mgr.Queue()
                    for w_idx in range(n_workers):
                        dev_q.put(f"cuda:{w_idx % n_gpus}")
                    pool_kwargs["initializer"] = _init_worker_device
                    pool_kwargs["initargs"] = (dev_q,)
            with ProcessPoolExecutor(**pool_kwargs) as pool:
                futs = [pool.submit(_generate_one_sample_task, t) for t in tasks]
                for fut in as_completed(futs):
                    _apply_result(fut.result())
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
        if use_backend == "cuda":
            release_cuda_cache(device)

    samples_checked = sum(1 for s in manifest.samples if s.leak_check_passed is not None)
    samples_passed = sum(1 for s in manifest.samples if s.leak_check_passed is True)

    dir_check = check_blinded_directory_no_leaks(
        blinded_root,
        expected_sample_ids=[s.sample_id for s in manifest.samples],
        extra_forbidden_tokens=TRANSPLANT_EXTRA_FORBIDDEN_TOKENS,
    )
    all_passed = bool(
        dir_check.passed
        and samples_checked == len(manifest.samples)
        and samples_passed == samples_checked
        and not leak_failures
    )
    manifest.leak_check_summary = {
        "samples_checked": samples_checked,
        "samples_passed": samples_passed,
        "blinded_dir_passed": dir_check.passed,
        "blinded_dir_errors": dir_check.errors,
        "sample_failures": leak_failures,
        "all_passed": all_passed,
    }

    if not all_passed:
        raise RuntimeError(
            f"Label-leak regression check FAILED: {manifest.leak_check_summary}"
        )

    save_manifest(manifest, manifest_file)
    return manifest


def verify_sample_determinism(
    entry: SampleEntry,
    *,
    work_dir: str | Path,
    reference: str | Path | None = None,
    synthetic: bool = True,
    backend: str = "cpu",
    on_target_rate: float = DEFAULT_ON_TARGET_RATE,
    capture_dispersion_cv: float = DEFAULT_CAPTURE_DISPERSION_CV,
    n_fragments_override: int | None = None,
) -> dict[str, Any]:
    """Generate one transplant sample twice independently and prove byte-exact R1/R2 identity."""
    from cfdna_gen.domains.transplant import make_transplant_generator

    organ = str(entry.metadata.get("organ") or entry.target or DEFAULT_ORGAN)
    relatedness = str(entry.metadata.get("relatedness") or "unrelated")
    dd_frac = float(entry.metadata.get("dd_cfdna_fraction", entry.fraction))

    def _gen_transplant_sample(sample: SampleEntry, run_dir: Path, n_frags: int) -> dict[str, Any]:
        gen = make_transplant_generator(
            reference=None if synthetic else (str(reference) if reference else None),
            capture_config=CaptureConfig(
                on_target_rate=on_target_rate,
                dispersion_cv=capture_dispersion_cv,
            ),
            backend=backend,
            read_length=150,
            paired=True,
            synthetic=synthetic,
        )
        try:
            return gen.generate_fastq(
                output_dir=run_dir,
                sample_id=sample.sample_id,
                dd_cfdna_fraction=dd_frac,
                organ=organ,
                relatedness=relatedness,
                n_fragments=n_frags,
                seed=sample.seed,
                chunk_size=min(100_000, n_frags),
            )
        finally:
            gen.close()

    res = _core_verify_sample_determinism(
        entry,
        work_dir=work_dir,
        generate_fn=_gen_transplant_sample,
        n_fragments_override=n_fragments_override,
    )
    res["backend"] = backend
    return res


__all__ = [
    "generate_benchmark_dataset",
    "verify_manifest_checksums",
    "verify_sample_determinism",
]

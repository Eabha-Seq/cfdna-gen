"""Deterministic dataset generation, blinding, SHA-256 checksums, and leak verification.

Uses ``cfdna_gen.domains.nipt.make_v26_generator`` (cfdna-gen
``FastCfDNAEngine`` on the locked ``novaseq_pe150`` preset) to materialize a
NIPT Bench v1 manifest into two strictly separated directories:

- ``<out_dir>/blinded/<sample_id>/`` — ONLY ``{sample_id}_R1.fastq.gz`` and
  ``{sample_id}_R2.fastq.gz``. Zero truth files, zero metadata files, zero label
  tokens in filenames or read headers.
- ``<out_dir>/truth/<sample_id>/`` — isolated ``{sample_id}.truth.tsv.gz`` and
  ``{sample_id}.metadata.json`` used strictly for biological QC sanity checks
  and ground-truth evaluation.

Supports multi-process sample-level parallelism (``gen_workers``) while keeping
each sample strictly single-worker (``workers=1``, ``enable_latents=False``) so
every sample's compressed and uncompressed FASTQ bytes remain 100% bit-identical
to single-process sequential generation.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import shutil
import time
from typing import Any

from bench.core.checksums import (
    verify_manifest_checksums,
    verify_sample_determinism as _core_verify_sample_determinism,
)
from bench.nipt_v1 import GRCH38_PUBLISHED_SHA256
from bench.nipt_v1.leak_check import check_blinded_directory_no_leaks, check_fastq_pair_no_leaks
from bench.nipt_v1.qc import compute_sample_qc
from bench.nipt_v1.schema import (
    Manifest,
    SampleArtifacts,
    SampleEntry,
    load_manifest,
    save_manifest,
    sha256_file,
    sha256_gzip_content,
    to_posix_rel,
)
from cfdna_gen.core.cuda_hygiene import (
    pin_worker_cuda_device,
    release_cuda_cache,
    spawn_context,
)

# Per-worker cached V26SampleGenerator so GRCh38 mmap + 107-condition registry
# are initialized once per process instead of once per sample.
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
) -> Any:
    global _WORKER_GEN, _WORKER_KEY
    key = (reference, backend, device, read_length, paired, synthetic)
    if _WORKER_GEN is not None and _WORKER_KEY == key:
        return _WORKER_GEN
    if _WORKER_GEN is not None:
        try:
            _WORKER_GEN.close()
        except Exception:
            pass
    from cfdna_gen.domains.nipt import make_v26_generator

    _WORKER_GEN = make_v26_generator(
        reference=reference,
        backend=backend,
        device=device,
        read_length=read_length,
        paired=paired,
        seed=0,
        synthetic=synthetic,
    )
    _WORKER_KEY = key
    return _WORKER_GEN


def _generate_one_sample_task(task: dict[str, Any]) -> dict[str, Any]:
    """Generate, blind, leak-check, hash, and QC one sample (safe in child process)."""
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
        read_length=task["read_length"],
        paired=task["paired"],
        synthetic=task["synthetic"],
    )

    sample_stage = staging_root / entry.sample_id
    if sample_stage.exists():
        shutil.rmtree(sample_stage)
    sample_stage.mkdir(parents=True, exist_ok=True)

    try:
        stats = gen.generate_fastq(
            condition_name=entry.generator_condition,
            output_dir=sample_stage,
            sample_id=entry.sample_id,
            fetal_fraction=entry.fetal_fraction,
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

        truth_src = sample_stage / f"{entry.sample_id}.truth.tsv.gz"
        if not truth_src.is_file():
            truth_src = sample_stage / f"{entry.sample_id}.truth.tsv"
        truth_dst = _move_if_exists(truth_src, sample_truth / truth_src.name) if truth_src.is_file() else None

        meta_src = Path(stats["engine_metadata_path"])
        meta_dst = _move_if_exists(meta_src, sample_truth / meta_src.name) if meta_src.is_file() else None
    finally:
        shutil.rmtree(sample_stage, ignore_errors=True)
        if task["backend"] == "cuda":
            release_cuda_cache(active_device)

    if r1_dst is None or (task["paired"] and r2_dst is None):
        raise RuntimeError(f"Expected FASTQ outputs missing for {entry.sample_id}")

    extra_tokens = [
        entry.condition,
        entry.generator_condition,
        entry.arm_id,
        entry.role,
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
            bin_size=int(task["bin_size"]),
            genome=gen.engine.genome,
            max_fastq_reads=int(task["max_qc_fastq_reads"]),
        )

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
    verify_reference_sha256: bool = False,
) -> Manifest:
    """Materialize every sample in ``manifest`` deterministically and verify zero leaks.

    When ``gen_workers > 1``, independent samples run concurrently across processes
    while keeping each sample single-worker (``workers=1``) so FASTQ outputs remain
    100% bit-identical to sequential generation.
    """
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
                and prev.condition == entry.condition
                and prev.n_fragments == entry.n_fragments
                and abs(prev.fetal_fraction - entry.fetal_fraction) < 1e-9
                and _can_resume_sample(prev, root)
            ):
                manifest.samples[idx] = prev

    use_synthetic = bool(manifest.generator.get("synthetic_genome")) if synthetic is None else bool(synthetic)
    use_backend = backend or str(manifest.generator.get("backend", "cpu"))
    chunk_size = int(manifest.generator.get("chunk_size", 100_000))
    read_length = int(manifest.generator.get("read_length", 150))
    paired = bool(manifest.generator.get("paired_end", True))
    bin_size = int(manifest.generator.get("bin_size", 1_000_000))

    ref_str = None if use_synthetic else (str(reference) if reference is not None else None)
    if not use_synthetic and ref_str and verify_reference_sha256:
        actual_ref_sha = sha256_file(ref_str)
        expected_ref_sha = manifest.generator.get("reference_sha256") or GRCH38_PUBLISHED_SHA256
        if actual_ref_sha != expected_ref_sha:
            raise ValueError(
                f"GRCh38 reference SHA-256 mismatch for {ref_str}: "
                f"got {actual_ref_sha}, expected {expected_ref_sha}"
            )
        manifest.generator["reference_sha256_verified"] = True

    manifest.generator["backend"] = use_backend
    manifest.generator["synthetic_genome"] = use_synthetic

    entry_by_id = {s.sample_id: s for s in manifest.samples}
    pending = [s for s in manifest.samples if not (resume and _can_resume_sample(s, root))]

    if not use_synthetic and pending and int(gen_workers) > 1:
        warm_gen = _get_worker_generator(
            reference=ref_str,
            backend="cpu",
            device=None,
            read_length=read_length,
            paired=paired,
            synthetic=False,
        )
        manifest.generator["genome_source"] = str(getattr(warm_gen.engine, "genome_source", "unknown"))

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
            "bin_size": bin_size,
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
    n_fragments_override: int | None = None,
) -> dict[str, Any]:
    """Generate one sample twice independently and prove byte-exact R1/R2 SHA-256 identity."""
    from cfdna_gen.domains.nipt import make_v26_generator

    def _generate_nipt_sample(sample: SampleEntry, run_dir: Path, n_frags: int) -> dict[str, Any]:
        gen = make_v26_generator(
            reference=None if synthetic else (str(reference) if reference else None),
            backend=backend,
            read_length=150,
            paired=True,
            seed=0,
            synthetic=synthetic,
        )
        try:
            return gen.generate_fastq(
                condition_name=sample.generator_condition,
                output_dir=run_dir,
                sample_id=sample.sample_id,
                fetal_fraction=sample.fetal_fraction,
                n_fragments=n_frags,
                seed=sample.seed,
                chunk_size=min(100_000, n_frags),
            )
        finally:
            gen.close()

    res = _core_verify_sample_determinism(
        entry,
        work_dir=work_dir,
        generate_fn=_generate_nipt_sample,
        n_fragments_override=n_fragments_override,
    )
    res["backend"] = backend
    return res


__all__ = [
    "generate_benchmark_dataset",
    "verify_manifest_checksums",
    "verify_sample_determinism",
]

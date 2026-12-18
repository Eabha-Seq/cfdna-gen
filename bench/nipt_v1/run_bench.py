"""Reproducible CLI harness for NIPT Bench v1.

Subcommands:
    plan                Write a deterministic, seed-locked manifest (default: canonical 100x4M GRCh38).
    generate            Generate deterministic FASTQ truth sets, run leak checks & QC, compute SHA-256s.
    call                Run strictly label-blind callers (zscore_baseline, wisecondorx) on blinded inputs.
    evaluate            Score caller outputs against manifest ground truth -> results.json.
    report              Render publication-ready NIPT_BENCH_V1.md from manifest.json + results.json.
    all                 End-to-end pipeline: plan -> generate -> call -> evaluate -> report.
    verify-checksums    Re-hash generated FASTQ/truth artifacts against manifest SHA-256 checksums.
    verify-determinism  Generate a sample twice independently and prove byte-exact R1/R2 identity.

Examples:
    # Fast local smoke verification on cfdna-gen synthetic genome:
    python -m bench.nipt_v1.run_bench all --mode smoke --out-dir bench/nipt_v1/smoke_out --publish-dir bench/nipt_v1

    # Write canonical 100-sample GRCh38 manifest specification:
    python -m bench.nipt_v1.run_bench plan --mode full_spec --out bench/nipt_v1/manifest.json

    # Full 100x4M GRCh38 run (Linux/RunPod with bwa, samtools, wisecondorx):
    python -m bench.nipt_v1.run_bench all --mode full \\
        --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \\
        --out-dir /workspace/nipt_bench_v1_run --threads 32 --publish-dir bench/nipt_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Sequence

from bench.nipt_v1 import FULL_DEPTH, PLAN_RNG_SEED, SMOKE_DEPTH
from bench.nipt_v1.callers import run_wisecondorx_caller, run_zscore_baseline
from bench.nipt_v1.evaluate import evaluate_benchmark
from bench.nipt_v1.generate import (
    generate_benchmark_dataset,
    verify_manifest_checksums,
    verify_sample_determinism,
)
from bench.nipt_v1.plan import build_manifest
from bench.nipt_v1.report import write_report
from bench.nipt_v1.schema import (
    CallerRunOutput,
    Manifest,
    load_caller_output,
    load_manifest,
    save_manifest,
)


def _parse_callers(raw: str) -> list[str]:
    names = [c.strip().lower() for c in raw.split(",") if c.strip()]
    valid = {"zscore_baseline", "wisecondorx"}
    unknown = [c for c in names if c not in valid]
    if unknown:
        raise ValueError(f"Unknown caller(s): {unknown}. Valid choices: {sorted(valid)}")
    return list(dict.fromkeys(names))


def _run_callers(
    manifest: Manifest,
    *,
    work_root: Path,
    caller_names: Sequence[str],
    reference: str | None = None,
    threads: int = 8,
    bin_size: int = 100_000,
    zscore_input_mode: str = "auto",
    wx_out_dir: str | None = None,
    bwa_bin: str | None = None,
    bwa_index: str | None = None,
    align_workers: int = 1,
    resume: bool = False,
) -> list[CallerRunOutput]:
    callers_dir = work_root / "callers"
    callers_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[CallerRunOutput] = []

    ordered = list(caller_names)
    if "wisecondorx" in ordered and "zscore_baseline" in ordered and not manifest.generator.get("synthetic_genome"):
        ordered = ["wisecondorx", "zscore_baseline"] + [
            c for c in ordered if c not in {"wisecondorx", "zscore_baseline"}
        ]

    for name in ordered:
        out_json = callers_dir / f"{name}_output.json"
        if name == "wisecondorx":
            res = run_wisecondorx_caller(
                manifest,
                work_root=work_root,
                output_path=out_json,
                reference_fasta=reference,
                threads=threads,
                wx_out_dir=wx_out_dir,
                bwa_bin=bwa_bin,
                bwa_index=bwa_index,
                align_workers=align_workers,
                resume=resume,
            )
            save_manifest(manifest, work_root / "manifest.json")
            outputs.append(res)
        elif name == "zscore_baseline":
            res = run_zscore_baseline(
                manifest,
                work_root=work_root,
                output_path=out_json,
                bin_size=bin_size,
                gc_correct=True,
                input_mode=zscore_input_mode,
                reference_fasta=reference,
            )
            outputs.append(res)

    return outputs


def cmd_plan(args: argparse.Namespace) -> int:
    manifest = build_manifest(
        mode=args.mode,
        n_fragments=args.n_fragments,
        plan_rng_seed=args.plan_seed,
        backend=args.backend,
        reference_path=args.reference,
        synthetic_genome=True if args.synthetic else (False if args.mode != "smoke" else True),
    )
    out_path = save_manifest(manifest, args.out)
    print(
        f"Wrote {manifest.run_mode} manifest ({manifest.counts['total_samples']} samples, "
        f"{manifest.generator['fragments_per_sample']:,} frags/sample) -> {out_path}"
    )
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.manifest and Path(args.manifest).is_file():
        manifest = load_manifest(args.manifest)
    else:
        manifest = build_manifest(
            mode=args.mode,
            n_fragments=args.n_fragments,
            plan_rng_seed=args.plan_seed,
            backend=args.backend,
            reference_path=args.reference,
            synthetic_genome=True if args.synthetic else (args.mode == "smoke"),
        )
    updated = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        reference=args.reference,
        synthetic=True if args.synthetic else None,
        backend=args.backend,
        gen_workers=args.gen_workers,
        resume=args.resume,
        max_leak_check_records=args.max_leak_records,
        compute_qc=not args.skip_qc,
        verify_reference_sha256=args.verify_reference_sha256,
    )
    print(
        f"Generated {len(updated.samples)} samples in {out_dir} | "
        f"leak_check all_passed={updated.leak_check_summary.get('all_passed')}"
    )
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    work_root = Path(args.work_root) if args.work_root else Path(args.manifest).resolve().parent
    caller_names = _parse_callers(args.callers)
    outputs = _run_callers(
        manifest,
        work_root=work_root,
        caller_names=caller_names,
        reference=args.reference,
        threads=args.threads,
        bin_size=args.bin_size,
        zscore_input_mode=args.zscore_input_mode,
        wx_out_dir=args.wx_out_dir,
        bwa_bin=args.bwa_bin,
        bwa_index=args.bwa_index,
        align_workers=args.align_workers,
        resume=args.resume,
    )
    for res in outputs:
        print(
            f"Caller {res.caller} ({res.caller_version}): status={res.status}, "
            f"predictions={len(res.predictions)}, input_source={res.input_source}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    caller_outputs = [load_caller_output(p) for p in args.caller_outputs]
    results = evaluate_benchmark(manifest, caller_outputs, output_path=args.out)
    print(f"Wrote results -> {args.out} (callers: {list(results['callers'].keys())})")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    out = write_report(manifest, results, args.out)
    print(f"Wrote report -> {out}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_synthetic = True if args.synthetic else (args.mode == "smoke")
    depth = args.n_fragments if args.n_fragments is not None else (SMOKE_DEPTH if args.mode == "smoke" else FULL_DEPTH)

    manifest = build_manifest(
        mode=args.mode,
        n_fragments=depth,
        plan_rng_seed=args.plan_seed,
        backend=args.backend,
        reference_path=args.reference,
        synthetic_genome=is_synthetic,
    )
    manifest = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        reference=args.reference,
        synthetic=is_synthetic,
        backend=args.backend,
        gen_workers=args.gen_workers,
        resume=args.resume,
        max_leak_check_records=args.max_leak_records,
        compute_qc=not args.skip_qc,
        verify_reference_sha256=args.verify_reference_sha256,
    )

    determinism_check = None
    if args.check_determinism:
        first_test = next((s for s in manifest.samples if s.role == "test"), manifest.samples[0])
        determinism_check = verify_sample_determinism(
            first_test,
            work_dir=out_dir / "_determinism_check",
            reference=args.reference,
            synthetic=is_synthetic,
            backend=args.backend,
            n_fragments_override=min(first_test.n_fragments, 5_000),
        )
        shutil.rmtree(out_dir / "_determinism_check", ignore_errors=True)
        if not determinism_check["byte_identical"]:
            raise RuntimeError(f"Determinism check FAILED: {determinism_check}")

    caller_names = _parse_callers(args.callers)
    caller_outputs = _run_callers(
        manifest,
        work_root=out_dir,
        caller_names=caller_names,
        reference=args.reference,
        threads=args.threads,
        bin_size=args.bin_size,
        zscore_input_mode=args.zscore_input_mode,
        wx_out_dir=args.wx_out_dir,
        bwa_bin=args.bwa_bin,
        bwa_index=args.bwa_index,
        align_workers=args.align_workers,
        resume=args.resume,
    )

    results_path = out_dir / "results.json"
    results = evaluate_benchmark(manifest, caller_outputs, output_path=results_path)
    if determinism_check is not None:
        results["determinism_check"] = determinism_check
        results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    report_path = out_dir / "NIPT_BENCH_V1.md"
    write_report(manifest, results, report_path)

    if args.publish_dir:
        pub = Path(args.publish_dir)
        pub.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_path, pub / "results.json")
        shutil.copy2(report_path, pub / "NIPT_BENCH_V1.md")
        if args.mode == "full":
            shutil.copy2(out_dir / "manifest.json", pub / "manifest.json")
        else:
            shutil.copy2(out_dir / "manifest.json", pub / "smoke_manifest.json")
            if not (pub / "manifest.json").is_file():
                save_manifest(build_manifest(mode="full_spec"), pub / "manifest.json")

    print(
        f"NIPT Bench v1 ({args.mode}) complete!\n"
        f"  Manifest: {out_dir / 'manifest.json'}\n"
        f"  Results:  {results_path}\n"
        f"  Report:   {report_path}"
    )
    return 0


def cmd_verify_checksums(args: argparse.Namespace) -> int:
    work_root = args.work_root or str(Path(args.manifest).resolve().parent)
    report = verify_manifest_checksums(
        args.manifest,
        work_root=work_root,
        check_content_sha256=not args.skip_content_hash,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_verify_determinism(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    sample = next((s for s in manifest.samples if s.sample_id == args.sample_id), manifest.samples[0])
    res = verify_sample_determinism(
        sample,
        work_dir=args.work_dir,
        reference=args.reference,
        synthetic=bool(args.synthetic or manifest.generator.get("synthetic_genome")),
        backend=args.backend,
        n_fragments_override=args.n_fragments,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["byte_identical"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.nipt_v1.run_bench",
        description="NIPT Bench v1: reproducible synthetic cfDNA aneuploidy benchmark harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Write deterministic seed-locked manifest.json")
    p_plan.add_argument("--mode", choices=["full_spec", "full", "smoke"], default="full_spec")
    p_plan.add_argument("--out", default="bench/nipt_v1/manifest.json")
    p_plan.add_argument("--n-fragments", type=int, default=None)
    p_plan.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_plan.add_argument("--backend", default="cpu")
    p_plan.add_argument("--reference", default=None)
    p_plan.add_argument("--synthetic", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_gen = sub.add_parser("generate", help="Generate blinded FASTQ truth sets + leak checks + SHA-256")
    p_gen.add_argument("--manifest", default=None, help="Existing manifest.json (optional)")
    p_gen.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_gen.add_argument("--out-dir", required=True)
    p_gen.add_argument("--n-fragments", type=int, default=None)
    p_gen.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_gen.add_argument("--backend", default="cpu")
    p_gen.add_argument("--reference", default=None)
    p_gen.add_argument("--synthetic", action="store_true")
    p_gen.add_argument("--max-leak-records", type=int, default=None)
    p_gen.add_argument("--skip-qc", action="store_true")
    p_gen.add_argument("--verify-reference-sha256", action="store_true")
    p_gen.add_argument("--gen-workers", type=int, default=1, help="Parallel sample-level generator processes")
    p_gen.add_argument("--resume", action="store_true", help="Skip already-generated samples in out-dir")
    p_gen.set_defaults(func=cmd_generate)

    p_call = sub.add_parser("call", help="Run strictly label-blind callers on generated blinded inputs")
    p_call.add_argument("--manifest", required=True)
    p_call.add_argument("--work-root", default=None)
    p_call.add_argument("--callers", default="zscore_baseline,wisecondorx")
    p_call.add_argument("--reference", default=None)
    p_call.add_argument("--threads", type=int, default=8)
    p_call.add_argument("--bin-size", type=int, default=100_000)
    p_call.add_argument("--zscore-input-mode", default="auto", choices=["auto", "wx_npz", "bam", "fastq_kmer"])
    p_call.add_argument("--wx-out-dir", default=None)
    p_call.add_argument("--bwa-bin", default=None, help="Path to bwa executable (auto-discovered if omitted)")
    p_call.add_argument("--bwa-index", default=None, help="Path prefix to BWA index (auto-discovered if omitted)")
    p_call.add_argument("--align-workers", type=int, default=1, help="Concurrent BWA alignment processes")
    p_call.add_argument("--resume", action="store_true", help="Reuse existing NPZ/WisecondorX artifacts")
    p_call.set_defaults(func=cmd_call)

    p_eval = sub.add_parser("evaluate", help="Aggregate caller predictions against manifest ground truth")
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--caller-outputs", nargs="+", required=True)
    p_eval.add_argument("--out", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="Render publication-ready NIPT_BENCH_V1.md")
    p_rep.add_argument("--manifest", required=True)
    p_rep.add_argument("--results", required=True)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=cmd_report)

    p_all = sub.add_parser("all", help="Run full end-to-end benchmark: plan -> generate -> call -> evaluate -> report")
    p_all.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_all.add_argument("--out-dir", required=True)
    p_all.add_argument("--publish-dir", default=None, help="Copy results.json & NIPT_BENCH_V1.md (and manifest on full) here")
    p_all.add_argument("--n-fragments", type=int, default=None)
    p_all.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_all.add_argument("--backend", default="cpu")
    p_all.add_argument("--reference", default=None)
    p_all.add_argument("--synthetic", action="store_true")
    p_all.add_argument("--callers", default="zscore_baseline,wisecondorx")
    p_all.add_argument("--threads", type=int, default=8)
    p_all.add_argument("--bin-size", type=int, default=100_000)
    p_all.add_argument("--zscore-input-mode", default="auto", choices=["auto", "wx_npz", "bam", "fastq_kmer"])
    p_all.add_argument("--wx-out-dir", default=None)
    p_all.add_argument("--max-leak-records", type=int, default=None)
    p_all.add_argument("--skip-qc", action="store_true")
    p_all.add_argument("--verify-reference-sha256", action="store_true")
    p_all.add_argument("--check-determinism", action="store_true")
    p_all.add_argument("--gen-workers", type=int, default=1, help="Parallel sample-level generator processes")
    p_all.add_argument("--bwa-bin", default=None, help="Path to bwa executable (auto-discovered if omitted)")
    p_all.add_argument("--bwa-index", default=None, help="Path prefix to BWA index (auto-discovered if omitted)")
    p_all.add_argument("--align-workers", type=int, default=1, help="Concurrent BWA alignment processes")
    p_all.add_argument("--resume", action="store_true", help="Resume from existing generated/aligned artifacts")
    p_all.set_defaults(func=cmd_all)

    p_chk = sub.add_parser("verify-checksums", help="Verify SHA-256 digests of generated benchmark artifacts")
    p_chk.add_argument("--manifest", required=True)
    p_chk.add_argument("--work-root", default=None)
    p_chk.add_argument("--skip-content-hash", action="store_true")
    p_chk.set_defaults(func=cmd_verify_checksums)

    p_det = sub.add_parser("verify-determinism", help="Double-run a sample and verify byte-exact SHA-256 match")
    p_det.add_argument("--manifest", required=True)
    p_det.add_argument("--work-dir", required=True)
    p_det.add_argument("--sample-id", default=None)
    p_det.add_argument("--reference", default=None)
    p_det.add_argument("--synthetic", action="store_true")
    p_det.add_argument("--backend", default="cpu")
    p_det.add_argument("--n-fragments", type=int, default=5_000)
    p_det.set_defaults(func=cmd_verify_determinism)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

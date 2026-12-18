"""Reproducible CLI harness for Transplant Bench v1.

Subcommands:
    plan                Write deterministic seed-locked manifest.json.
    generate            Generate blinded FASTQ truth sets, run leak checks & QC, compute SHA-256s.
    call                Run strictly label-blind dd-cfDNA callers (em_ddcfdna_baseline).
    evaluate            Score caller outputs against manifest ground truth -> results.json.
    report              Render TRANSPLANT_BENCH_V1.md from manifest.json + results.json.
    all                 End-to-end pipeline: plan -> generate -> verify -> call -> evaluate -> report.
    verify-checksums    Re-hash generated FASTQ/truth artifacts against manifest dual SHA-256 checksums.
    verify-determinism  Generate one sample twice independently and prove byte-exact R1/R2 identity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Sequence

from bench.core.plan import Manifest, load_manifest, save_manifest
from bench.transplant_v1 import (
    DEFAULT_ORGAN,
    FULL_DEPTH,
    PLAN_RNG_SEED,
    SMOKE_DEPTH,
)
from bench.transplant_v1.callers import run_em_ddcfdna_baseline
from bench.transplant_v1.evaluate import evaluate_benchmark
from bench.transplant_v1.generate import (
    generate_benchmark_dataset,
    verify_manifest_checksums,
    verify_sample_determinism,
)
from bench.transplant_v1.plan import build_manifest
from bench.transplant_v1.report import write_report
from bench.transplant_v1.schema import TransplantCallerRunOutput, load_caller_output


def _parse_callers(raw: str) -> list[str]:
    names = [c.strip().lower() for c in raw.split(",") if c.strip()]
    valid = {"em_ddcfdna_baseline"}
    unknown = [c for c in names if c not in valid]
    if unknown:
        raise ValueError(f"Unknown caller(s): {unknown}. Valid choices: {sorted(valid)}")
    return list(dict.fromkeys(names))


def _run_callers(
    manifest: Manifest,
    *,
    work_root: Path,
    caller_names: Sequence[str],
    input_mode: str = "auto",
    reference: str | None = None,
    min_base_q: int = 20,
    min_depth: int = 10,
) -> list[TransplantCallerRunOutput]:
    callers_dir = work_root / "callers"
    callers_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[TransplantCallerRunOutput] = []
    for name in caller_names:
        out_json = callers_dir / f"{name}_output.json"
        if name == "em_ddcfdna_baseline":
            res = run_em_ddcfdna_baseline(
                manifest,
                work_root=work_root,
                output_path=out_json,
                input_mode=input_mode,
                reference_path=reference,
                min_base_q=min_base_q,
                min_depth=min_depth,
            )
            outputs.append(res)
    return outputs


def cmd_plan(args: argparse.Namespace) -> int:
    manifest = build_manifest(
        mode=args.mode,
        organ=args.organ,
        n_fragments=args.n_fragments,
        plan_rng_seed=args.plan_seed,
        backend=args.backend,
        reference_path=args.reference,
        synthetic_genome=True if args.synthetic else (args.mode == "smoke"),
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
            organ=args.organ,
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
        input_mode=args.input_mode,
        reference=args.reference,
        min_base_q=args.min_base_q,
        min_depth=args.min_depth,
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
        organ=args.organ,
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
    )

    checksum_verification = verify_manifest_checksums(
        manifest,
        work_root=out_dir,
        check_content_sha256=True,
    )
    if not checksum_verification["ok"]:
        raise RuntimeError(f"Checksum verification FAILED: {checksum_verification}")

    determinism_check = None
    if args.check_determinism:
        first_pos = next((s for s in manifest.samples if s.fraction > 0.0), manifest.samples[0])
        determinism_check = verify_sample_determinism(
            first_pos,
            work_dir=out_dir / "_determinism_check",
            reference=args.reference,
            synthetic=is_synthetic,
            backend=args.backend,
            n_fragments_override=min(first_pos.n_fragments, 5_000),
        )
        shutil.rmtree(out_dir / "_determinism_check", ignore_errors=True)
        if not determinism_check["byte_identical"]:
            raise RuntimeError(f"Determinism check FAILED: {determinism_check}")

    caller_names = _parse_callers(args.callers)
    caller_outputs = _run_callers(
        manifest,
        work_root=out_dir,
        caller_names=caller_names,
        input_mode=args.input_mode,
        reference=args.reference,
        min_base_q=args.min_base_q,
        min_depth=args.min_depth,
    )

    results_path = out_dir / "results.json"
    results = evaluate_benchmark(
        manifest,
        caller_outputs,
        output_path=results_path,
        checksum_verification=checksum_verification,
        determinism_check=determinism_check,
    )

    report_path = out_dir / "TRANSPLANT_BENCH_V1.md"
    write_report(manifest, results, report_path)

    if args.publish_dir:
        pub = Path(args.publish_dir)
        pub.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_path, pub / "results.json")
        shutil.copy2(report_path, pub / "TRANSPLANT_BENCH_V1.md")
        if args.mode == "full":
            shutil.copy2(out_dir / "manifest.json", pub / "manifest.json")
        else:
            shutil.copy2(out_dir / "manifest.json", pub / "smoke_manifest.json")
            if not (pub / "manifest.json").is_file():
                save_manifest(build_manifest(mode="full_spec"), pub / "manifest.json")

    det_summary = (
        f"byte_identical={determinism_check['byte_identical']}"
        if determinism_check is not None
        else "skipped"
    )
    print(
        f"Transplant Bench v1 ({args.mode}) complete!\n"
        f"  Manifest:    {out_dir / 'manifest.json'}\n"
        f"  Results:     {results_path}\n"
        f"  Report:      {report_path}\n"
        f"  Leak check:  all_passed={manifest.leak_check_summary.get('all_passed')}\n"
        f"  Checksums:   ok={checksum_verification['ok']} "
        f"({checksum_verification['matched_digests']}/{checksum_verification['checked_digests']})\n"
        f"  Determinism: {det_summary}"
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
        prog="python -m bench.transplant_v1.run_bench",
        description="Transplant Bench v1: reproducible synthetic dd-cfDNA benchmark harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Write deterministic seed-locked manifest.json")
    p_plan.add_argument("--mode", choices=["full_spec", "full", "smoke"], default="full_spec")
    p_plan.add_argument("--organ", choices=["kidney", "heart", "liver"], default=DEFAULT_ORGAN)
    p_plan.add_argument("--out", default="bench/transplant_v1/manifest.json")
    p_plan.add_argument("--n-fragments", type=int, default=None)
    p_plan.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_plan.add_argument("--backend", default="cpu")
    p_plan.add_argument("--reference", default=None)
    p_plan.add_argument("--synthetic", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_gen = sub.add_parser("generate", help="Generate blinded FASTQ truth sets + leak checks + SHA-256")
    p_gen.add_argument("--manifest", default=None)
    p_gen.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_gen.add_argument("--organ", choices=["kidney", "heart", "liver"], default=DEFAULT_ORGAN)
    p_gen.add_argument("--out-dir", required=True)
    p_gen.add_argument("--n-fragments", type=int, default=None)
    p_gen.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_gen.add_argument("--backend", default="cpu")
    p_gen.add_argument("--reference", default=None)
    p_gen.add_argument("--synthetic", action="store_true")
    p_gen.add_argument("--max-leak-records", type=int, default=None)
    p_gen.add_argument("--skip-qc", action="store_true")
    p_gen.add_argument("--gen-workers", type=int, default=1)
    p_gen.add_argument("--resume", action="store_true")
    p_gen.set_defaults(func=cmd_generate)

    p_call = sub.add_parser("call", help="Run strictly label-blind dd-cfDNA callers")
    p_call.add_argument("--manifest", required=True)
    p_call.add_argument("--work-root", default=None)
    p_call.add_argument("--callers", default="em_ddcfdna_baseline")
    p_call.add_argument("--input-mode", default="auto", choices=["auto", "bam", "fastq_kmer"])
    p_call.add_argument("--reference", default=None)
    p_call.add_argument("--min-base-q", type=int, default=20)
    p_call.add_argument("--min-depth", type=int, default=10)
    p_call.set_defaults(func=cmd_call)

    p_eval = sub.add_parser("evaluate", help="Aggregate caller predictions against ground truth")
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--caller-outputs", nargs="+", required=True)
    p_eval.add_argument("--out", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="Render TRANSPLANT_BENCH_V1.md")
    p_rep.add_argument("--manifest", required=True)
    p_rep.add_argument("--results", required=True)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=cmd_report)

    p_all = sub.add_parser("all", help="Run end-to-end benchmark: plan -> generate -> call -> evaluate -> report")
    p_all.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_all.add_argument("--organ", choices=["kidney", "heart", "liver"], default=DEFAULT_ORGAN)
    p_all.add_argument("--out-dir", required=True)
    p_all.add_argument("--publish-dir", default=None)
    p_all.add_argument("--n-fragments", type=int, default=None)
    p_all.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_all.add_argument("--backend", default="cpu")
    p_all.add_argument("--reference", default=None)
    p_all.add_argument("--synthetic", action="store_true")
    p_all.add_argument("--callers", default="em_ddcfdna_baseline")
    p_all.add_argument("--input-mode", default="auto", choices=["auto", "bam", "fastq_kmer"])
    p_all.add_argument("--min-base-q", type=int, default=20)
    p_all.add_argument("--min-depth", type=int, default=10)
    p_all.add_argument("--max-leak-records", type=int, default=None)
    p_all.add_argument("--skip-qc", action="store_true")
    p_all.add_argument("--check-determinism", action="store_true")
    p_all.add_argument("--gen-workers", type=int, default=1)
    p_all.add_argument("--resume", action="store_true")
    p_all.set_defaults(func=cmd_all)

    p_chk = sub.add_parser("verify-checksums", help="Verify dual SHA-256 digests of generated artifacts")
    p_chk.add_argument("--manifest", required=True)
    p_chk.add_argument("--work-root", default=None)
    p_chk.add_argument("--skip-content-hash", action="store_true")
    p_chk.set_defaults(func=cmd_verify_checksums)

    p_det = sub.add_parser("verify-determinism", help="Double-run a sample and prove byte-exact SHA-256 match")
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

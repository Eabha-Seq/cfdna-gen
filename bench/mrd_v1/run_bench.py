"""Reproducible CLI harness for MRD Bench v1.

Subcommands:
    plan                Write deterministic seed-locked manifest.json.
    generate            Generate blinded duplex UMI FASTQs, run leak checks & dual SHA-256s.
    call                Run strictly label-blind callers (duplex_consensus_baseline, fgbio_mutect2).
    evaluate            Score caller outputs against manifest truth -> results.json.
    report              Render MRD_BENCH_V1.md from manifest.json + results.json.
    all                 End-to-end pipeline: plan -> generate -> call -> evaluate -> report.
    verify-checksums    Re-hash generated artifacts against manifest dual SHA-256 checksums.
    verify-determinism  Generate one sample twice independently and verify byte-exact identity.

Example:
    python -m bench.mrd_v1.run_bench all --mode smoke --out-dir bench/mrd_v1/smoke_out --check-determinism
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from bench.core.checksums import verify_manifest_checksums
from bench.core.plan import Manifest, load_manifest, save_manifest
from bench.mrd_v1 import FULL_MOLECULES, PLAN_RNG_SEED, SMOKE_MOLECULES
from bench.mrd_v1.callers import run_duplex_consensus_baseline, run_fgbio_mutect2_caller
from bench.mrd_v1.evaluate import evaluate_benchmark
from bench.mrd_v1.generate import (
    default_mrd_damage_config,
    default_mrd_umi_config,
    generate_benchmark_dataset,
    verify_sample_determinism,
)
from bench.mrd_v1.plan import SMOKE_CHIP_IDS, SMOKE_SOMATIC_IDS, build_manifest
from bench.mrd_v1.report import write_report
from bench.mrd_v1.schema import MRDCallerRunOutput, load_caller_output
from cfdna_gen.domains.oncology import make_oncology_generator


def _parse_callers(raw: str) -> list[str]:
    names = [c.strip().lower() for c in raw.split(",") if c.strip()]
    valid = {"duplex_consensus_baseline", "fgbio_mutect2"}
    unknown = [c for c in names if c not in valid]
    if unknown:
        raise ValueError(f"Unknown caller(s): {unknown}. Valid choices: {sorted(valid)}")
    return list(dict.fromkeys(names))


def _resolve_candidate_catalog(
    manifest: Manifest,
    som_catalog,
    chip_catalog,
    full_panel,
):
    is_smoke = manifest.run_mode == "smoke" or bool(manifest.generator.get("synthetic_genome"))
    if is_smoke:
        s_ids = set(manifest.generator.get("smoke_somatic_ids") or SMOKE_SOMATIC_IDS)
        c_ids = set(manifest.generator.get("smoke_chip_ids") or SMOKE_CHIP_IDS)
        cand_vars = [v for v in som_catalog if v.variant_id in s_ids] + [
            v for v in chip_catalog if v.variant_id in c_ids
        ]
        active_panel = full_panel.regions_covering_variants(cand_vars, include_background_regions=2)
    else:
        cand_vars = list(som_catalog) + list(chip_catalog)
        active_panel = full_panel
    return active_panel, cand_vars


def _run_callers(
    manifest: Manifest,
    *,
    work_root: Path,
    caller_names: Sequence[str],
    gen=None,
    som_catalog=None,
    chip_catalog=None,
    reference: str | None = None,
    threads: int = 4,
    precomputed_vcf_dir: str | None = None,
) -> list[MRDCallerRunOutput]:
    callers_dir = work_root / "callers"
    callers_dir.mkdir(parents=True, exist_ok=True)
    is_synth = bool(manifest.generator.get("synthetic_genome"))

    if gen is None or som_catalog is None or chip_catalog is None:
        gen, som_catalog, chip_catalog, _ = make_oncology_generator(
            reference=None if is_synth else reference,
            synthetic=is_synth,
            umi_config=default_mrd_umi_config(),
            damage_config=default_mrd_damage_config(),
        )

    active_panel, cand_vars = _resolve_candidate_catalog(manifest, som_catalog, chip_catalog, gen.panel)
    umi_len = int(manifest.generator.get("umi_length", 4))
    spacer_len = len(str(manifest.generator.get("umi_spacer", "AT")))

    outputs: list[MRDCallerRunOutput] = []
    for name in caller_names:
        out_json = callers_dir / f"{name}_output.json"
        if name == "duplex_consensus_baseline":
            res = run_duplex_consensus_baseline(
                manifest,
                work_root=work_root,
                genome=gen.genome,
                panel=active_panel,
                candidate_variants=cand_vars,
                output_path=out_json,
                umi_length=umi_len,
                spacer_length=spacer_len,
            )
            outputs.append(res)
        elif name == "fgbio_mutect2":
            res = run_fgbio_mutect2_caller(
                manifest,
                work_root=work_root,
                candidate_variants=cand_vars,
                reference_fasta=None if is_synth else reference,
                panel_bed=manifest.generator.get("panel_bed"),
                output_path=out_json,
                precomputed_vcf_dir=precomputed_vcf_dir,
                threads=threads,
            )
            outputs.append(res)
    return outputs


def cmd_plan(args: argparse.Namespace) -> int:
    manifest = build_manifest(
        mode=args.mode,
        n_molecules=args.n_molecules,
        plan_rng_seed=args.plan_seed,
        backend=args.backend,
        reference_path=args.reference,
        synthetic_genome=True if args.synthetic else (args.mode == "smoke"),
    )
    out_path = save_manifest(manifest, args.out)
    print(
        f"Wrote {manifest.run_mode} manifest ({manifest.counts['total_samples']} samples, "
        f"{manifest.generator['molecules_per_sample']:,} molecules/sample) -> {out_path}"
    )
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.manifest and Path(args.manifest).is_file():
        manifest: Manifest = load_manifest(args.manifest, manifest_cls=Manifest)
    else:
        manifest = build_manifest(
            mode=args.mode,
            n_molecules=args.n_molecules,
            plan_rng_seed=args.plan_seed,
            backend=args.backend,
            reference_path=args.reference,
            synthetic_genome=True if args.synthetic else (args.mode == "smoke"),
        )
    updated, _gen, _som, _chip, _meta = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        reference=args.reference,
        synthetic=True if args.synthetic else None,
        backend=args.backend,
        max_leak_check_records=args.max_leak_records,
    )
    print(
        f"Generated {len(updated.samples)} samples in {out_dir} | "
        f"leak_check all_passed={updated.leak_check_summary.get('all_passed')}"
    )
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    manifest: Manifest = load_manifest(args.manifest, manifest_cls=Manifest)
    work_root = Path(args.work_root) if args.work_root else Path(args.manifest).resolve().parent
    caller_names = _parse_callers(args.callers)
    outputs = _run_callers(
        manifest,
        work_root=work_root,
        caller_names=caller_names,
        reference=args.reference,
        threads=args.threads,
        precomputed_vcf_dir=args.precomputed_vcf_dir,
    )
    for res in outputs:
        print(
            f"Caller {res.caller} ({res.caller_version}): status={res.status}, "
            f"predictions={len(res.predictions)}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    manifest: Manifest = load_manifest(args.manifest, manifest_cls=Manifest)
    caller_outputs = [load_caller_output(p) for p in args.caller_outputs]
    work_root = Path(args.work_root) if args.work_root else Path(args.manifest).resolve().parent
    chk = verify_manifest_checksums(manifest, work_root=work_root, check_content_sha256=True)
    results = evaluate_benchmark(
        manifest,
        caller_outputs,
        checksum_verification=chk,
        output_path=args.out,
    )
    print(f"Wrote results -> {args.out} (callers: {list(results['callers'].keys())})")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    manifest: Manifest = load_manifest(args.manifest, manifest_cls=Manifest)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    out = write_report(manifest, results, args.out)
    print(f"Wrote report -> {out}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_synthetic = True if args.synthetic else (args.mode == "smoke")
    depth = (
        int(args.n_molecules)
        if args.n_molecules is not None
        else (SMOKE_MOLECULES if args.mode == "smoke" else FULL_MOLECULES)
    )

    manifest = build_manifest(
        mode=args.mode,
        n_molecules=depth,
        plan_rng_seed=args.plan_seed,
        backend=args.backend,
        reference_path=args.reference,
        synthetic_genome=is_synthetic,
    )
    manifest, gen, som_cat, chip_cat, _chip_meta = generate_benchmark_dataset(
        manifest,
        out_dir=out_dir,
        reference=args.reference,
        synthetic=is_synthetic,
        backend=args.backend,
        max_leak_check_records=args.max_leak_records,
    )

    chk = verify_manifest_checksums(manifest, work_root=out_dir, check_content_sha256=True)
    if not chk["ok"]:
        raise RuntimeError(f"Dual SHA-256 checksum verification FAILED: {chk}")

    determinism_check = None
    if args.check_determinism:
        first_sample = manifest.samples[0]
        det_dir = out_dir / "_determinism_check"
        determinism_check = verify_sample_determinism(
            first_sample,
            work_dir=det_dir,
            reference=args.reference,
            synthetic=is_synthetic,
            backend=args.backend,
            n_molecules_override=min(first_sample.n_fragments, 2_000),
            smoke_subset=(args.mode == "smoke" or is_synthetic),
        )
        shutil.rmtree(det_dir, ignore_errors=True)
        if not determinism_check["byte_identical"]:
            raise RuntimeError(f"Determinism check FAILED: {determinism_check}")

    caller_names = _parse_callers(args.callers)
    caller_outputs = _run_callers(
        manifest,
        work_root=out_dir,
        caller_names=caller_names,
        gen=gen,
        som_catalog=som_cat,
        chip_catalog=chip_cat,
        reference=args.reference,
        threads=args.threads,
        precomputed_vcf_dir=args.precomputed_vcf_dir,
    )

    results_path = out_dir / "results.json"
    results = evaluate_benchmark(
        manifest,
        caller_outputs,
        checksum_verification=chk,
        determinism_check=determinism_check,
        output_path=results_path,
    )
    report_path = out_dir / "MRD_BENCH_V1.md"
    write_report(manifest, results, report_path)

    if args.publish_dir:
        pub = Path(args.publish_dir)
        pub.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_path, pub / "results.json")
        shutil.copy2(report_path, pub / "MRD_BENCH_V1.md")
        if args.mode == "full":
            shutil.copy2(out_dir / "manifest.json", pub / "manifest.json")
        else:
            if not (pub / "manifest.json").is_file():
                save_manifest(build_manifest(mode="full_spec"), pub / "manifest.json")

    print(
        f"MRD Bench v1 ({args.mode}) complete!\n"
        f"  Manifest:    {out_dir / 'manifest.json'}\n"
        f"  Results:     {results_path}\n"
        f"  Report:      {report_path}\n"
        f"  Leak Audit:  all_passed={manifest.leak_check_summary.get('all_passed')}\n"
        f"  Checksums:   {chk['matched_digests']}/{chk['checked_digests']} verified (ok={chk['ok']})\n"
        f"  Determinism: {determinism_check['byte_identical'] if determinism_check else 'skipped'}"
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
    manifest: Manifest = load_manifest(args.manifest, manifest_cls=Manifest)
    sample = next((s for s in manifest.samples if s.sample_id == args.sample_id), manifest.samples[0])
    is_synth = bool(args.synthetic or manifest.generator.get("synthetic_genome"))
    res = verify_sample_determinism(
        sample,
        work_dir=args.work_dir,
        reference=args.reference,
        synthetic=is_synth,
        backend=args.backend,
        n_molecules_override=args.n_molecules,
        smoke_subset=(manifest.run_mode == "smoke" or is_synth),
    )
    print(json.dumps(res, indent=2))
    return 0 if res["byte_identical"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.mrd_v1.run_bench",
        description="MRD Bench v1: deterministic synthetic oncology ctDNA / MRD duplex UMI benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Write deterministic seed-locked manifest.json")
    p_plan.add_argument("--mode", choices=["full_spec", "full", "smoke"], default="full_spec")
    p_plan.add_argument("--out", default="bench/mrd_v1/manifest.json")
    p_plan.add_argument("--n-molecules", type=int, default=None)
    p_plan.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_plan.add_argument("--backend", default="cpu")
    p_plan.add_argument("--reference", default=None)
    p_plan.add_argument("--synthetic", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_gen = sub.add_parser("generate", help="Generate blinded duplex FASTQs + leak audit + SHA-256")
    p_gen.add_argument("--manifest", default=None)
    p_gen.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_gen.add_argument("--out-dir", required=True)
    p_gen.add_argument("--n-molecules", type=int, default=None)
    p_gen.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_gen.add_argument("--backend", default="cpu")
    p_gen.add_argument("--reference", default=None)
    p_gen.add_argument("--synthetic", action="store_true")
    p_gen.add_argument("--max-leak-records", type=int, default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_call = sub.add_parser("call", help="Run strictly label-blind MRD callers on blinded FASTQs")
    p_call.add_argument("--manifest", required=True)
    p_call.add_argument("--work-root", default=None)
    p_call.add_argument("--callers", default="duplex_consensus_baseline,fgbio_mutect2")
    p_call.add_argument("--reference", default=None)
    p_call.add_argument("--threads", type=int, default=4)
    p_call.add_argument("--precomputed-vcf-dir", default=None)
    p_call.set_defaults(func=cmd_call)

    p_eval = sub.add_parser("evaluate", help="Score caller outputs against manifest ground truth")
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--caller-outputs", nargs="+", required=True)
    p_eval.add_argument("--work-root", default=None)
    p_eval.add_argument("--out", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="Render MRD_BENCH_V1.md")
    p_rep.add_argument("--manifest", required=True)
    p_rep.add_argument("--results", required=True)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=cmd_report)

    p_all = sub.add_parser("all", help="Run full pipeline: plan -> generate -> call -> evaluate -> report")
    p_all.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    p_all.add_argument("--out-dir", required=True)
    p_all.add_argument("--publish-dir", default=None)
    p_all.add_argument("--n-molecules", type=int, default=None)
    p_all.add_argument("--plan-seed", type=int, default=PLAN_RNG_SEED)
    p_all.add_argument("--backend", default="cpu")
    p_all.add_argument("--reference", default=None)
    p_all.add_argument("--synthetic", action="store_true")
    p_all.add_argument("--callers", default="duplex_consensus_baseline,fgbio_mutect2")
    p_all.add_argument("--threads", type=int, default=4)
    p_all.add_argument("--precomputed-vcf-dir", default=None)
    p_all.add_argument("--max-leak-records", type=int, default=None)
    p_all.add_argument("--check-determinism", action="store_true")
    p_all.set_defaults(func=cmd_all)

    p_chk = sub.add_parser("verify-checksums", help="Verify dual SHA-256 digests of benchmark artifacts")
    p_chk.add_argument("--manifest", required=True)
    p_chk.add_argument("--work-root", default=None)
    p_chk.add_argument("--skip-content-hash", action="store_true")
    p_chk.set_defaults(func=cmd_verify_checksums)

    p_det = sub.add_parser("verify-determinism", help="Double-run one sample and verify byte-exact identity")
    p_det.add_argument("--manifest", required=True)
    p_det.add_argument("--work-dir", required=True)
    p_det.add_argument("--sample-id", default=None)
    p_det.add_argument("--reference", default=None)
    p_det.add_argument("--synthetic", action="store_true")
    p_det.add_argument("--backend", default="cpu")
    p_det.add_argument("--n-molecules", type=int, default=2_000)
    p_det.set_defaults(func=cmd_verify_determinism)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

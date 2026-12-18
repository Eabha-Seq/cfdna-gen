"""
Command-line interface for cfdna-gen (`cfdna-gen generate`, `cfdna-gen benchmark`).

The default `generate` and `benchmark` paths construct `FastCfDNAEngine` with
`FragmentomicsProfile.v26_default()`. That engine does not call the
autoregressive transformer.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from .._version import __version__
from ..align import plan_alignment, reads_to_align
from ..bin_counts import bin_truth_file, load_survival_mask, save_bin_counts
from ..core.engine import FastCfDNAEngine
from ..core.hooks import ConditionHooks
from ..core.profile import FragmentomicsProfile
from ..core.reference import ReferenceUnavailableError, resolve_reference


def _resolve_reference_fn():
    pkg = sys.modules.get("cfdna_gen.cli")
    if pkg is not None and hasattr(pkg, "resolve_reference"):
        return pkg.resolve_reference
    return resolve_reference


def _default_profile(platform: str | None, profile_path: Path | None) -> FragmentomicsProfile:
    """v2.6 profile unless the caller opts into a file or a legacy preset."""
    if profile_path is not None:
        return FragmentomicsProfile.load(profile_path)
    if platform is not None:
        warnings.warn(
            "cfdna-gen --platform selects the legacy uncalibrated preset "
            "(FragmentomicsProfile.default_biophysical). It is deprecated. "
            "Omit --platform to use FragmentomicsProfile.v26_default() with FastCfDNAEngine, "
            "or pass --profile to load a fragmentomics profile file.",
            DeprecationWarning,
            stacklevel=2,
        )
        return FragmentomicsProfile.default_biophysical(platform=platform, warn=False)
    return FragmentomicsProfile.v26_default()


def main(argv=None) -> int:
    warnings.filterwarnings("default", category=DeprecationWarning, module=r"cfdna_gen")
    parser = argparse.ArgumentParser(
        prog="cfdna-gen",
        description=(
            "Synthetic cell-free DNA fragmentomics generator. "
            "The default path is the v2.6 engine (FastCfDNAEngine) and its v2.6 profile. "
            "It does not call the autoregressive transformer."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cfdna-gen {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate paired-end or single-end euploid cfDNA FASTQ.GZ.")
    p_gen.add_argument("-n", "--fragments", type=int, default=100_000, help="Number of cfDNA fragments")
    p_gen.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    p_gen.add_argument("--sample-id", type=str, default="euploid", help="Sample ID prefix")
    p_gen.add_argument(
        "--reference",
        default=None,
        help=(
            "Reference to sample. Default: cached Ensembl GRCh38 primary assembly "
            "(downloaded and sha256-checked on first use). "
            "'synthetic' is an explicit offline smoke genome, not human reference sequence. "
            "Any other value is a local FASTA or packed .npy."
        ),
    )
    p_gen.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Fragmentomics profile .npz. Default: the shipped v2.6 profile.",
    )
    p_gen.add_argument(
        "--platform",
        type=str,
        default=None,
        help="Deprecated. Legacy uncalibrated platform preset (for example novaseq_pe150).",
    )
    p_gen.add_argument("--ff", type=float, default=0.10, help="Fetal fraction (0.0-0.5)")
    p_gen.add_argument("--fetal-sex", type=str, default="female", choices=["female", "male"])
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p_gen.add_argument("--workers", type=int, default=None)
    p_gen.add_argument("--no-truth", action="store_true", help="Skip writing .truth.tsv.gz sidecar")
    p_gen.add_argument(
        "--bins",
        action="store_true",
        help="Write pre-alignment bin counts from the truth sidecar. Does not run BWA.",
    )
    p_gen.add_argument(
        "--bin-size",
        type=int,
        action="append",
        dest="bin_sizes",
        default=None,
        help="Bin size in bp for --bins. Repeatable. Default: 1000000 and 100000.",
    )
    p_gen.add_argument(
        "--survival-mask",
        type=Path,
        default=None,
        help="Survival mask .npz applied to --bins. Models aligner loss, not misplaced reads.",
    )

    p_bins = sub.add_parser("bins", help="Bin an existing truth sidecar without aligning.")
    p_bins.add_argument("--truth", type=Path, required=True, help="Truth sidecar (.tsv or .tsv.gz)")
    p_bins.add_argument(
        "--lengths-json",
        type=Path,
        required=True,
        help='JSON object of contig name to length, e.g. {"1": 1000000}',
    )
    p_bins.add_argument("--bin-size", type=int, required=True, help="Bin size in bp")
    p_bins.add_argument("--survival-mask", type=Path, default=None)
    p_bins.add_argument("-o", "--out", type=Path, required=True)

    p_plan = sub.add_parser("align-plan", help="Print the BWA worker plan for this machine.")
    p_plan.add_argument("--cpus", type=int, default=None, help="Physical cores. Default: os.cpu_count()")
    p_plan.add_argument("--fragments", type=int, default=20_000_000, help="Library size used in the plan")

    p_bench = sub.add_parser("benchmark", help="Benchmark throughput on local CPU/GPU hardware.")
    p_bench.add_argument("-n", "--fragments", type=int, default=200_000)
    p_bench.add_argument(
        "--reference",
        default=None,
        help="Same as generate --reference. Default is GRCh38. 'synthetic' is the offline smoke genome.",
    )
    p_bench.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p_bench.add_argument(
        "--platform",
        type=str,
        default=None,
        help="Deprecated. Legacy uncalibrated platform preset.",
    )

    sub.add_parser(
        "bench",
        add_help=False,
        help="Run the NIPT v1 benchmark suite (forwards to bench.nipt_v1.run_bench).",
    )

    args, rest = parser.parse_known_args(argv)
    if args.cmd != "bench" and rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")

    if args.cmd == "generate":
        if args.bins and args.no_truth:
            parser.error("--bins needs the truth sidecar (drop --no-truth)")
        if args.survival_mask is not None and not args.bins:
            parser.error("--survival-mask requires --bins")
        bin_sizes = args.bin_sizes or [1_000_000, 100_000]
        if args.survival_mask is not None and len(bin_sizes) != 1:
            parser.error("--survival-mask applies to a single --bin-size")
        try:
            genome = _resolve_reference_fn()(args.reference)
        except ReferenceUnavailableError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        profile = _default_profile(args.platform, args.profile)
        engine = FastCfDNAEngine(genome=genome, profile=profile, backend=args.backend)
        hooks = ConditionHooks.euploid(fetal_fraction=args.ff, fetal_sex=args.fetal_sex)
        res = engine.generate_fastq(
            n_fragments=args.fragments,
            output_dir=args.out,
            sample_id=args.sample_id,
            hooks=hooks,
            seed=args.seed,
            write_truth=not args.no_truth,
            workers=args.workers,
        )
        bin_paths: list[str] = []
        if args.bins:
            if res.truth_path is None:
                parser.error("generate did not write a truth sidecar")
            mask = load_survival_mask(args.survival_mask) if args.survival_mask else None
            for size in bin_sizes:
                table = bin_truth_file(
                    res.truth_path,
                    genome.names,
                    genome.lengths.tolist(),
                    size,
                    survival=mask,
                )
                out = args.out / f"{args.sample_id}.bins.{size}.npz"
                bin_paths.append(str(save_bin_counts(table, out)))
        print(
            json.dumps(
                {
                    "sample_id": res.sample_id,
                    "engine": "FastCfDNAEngine",
                    "profile_name": profile.name,
                    "uses_transformer": False,
                    "genome_source": genome.source,
                    "backend": res.backend,
                    "n_fragments": res.n_fragments,
                    "wall_seconds": round(res.wall_seconds, 3),
                    "fragments_per_sec": round(res.fragments_per_sec, 1),
                    "r1_path": str(res.r1_path),
                    "r2_path": str(res.r2_path) if res.r2_path else None,
                    "truth_path": str(res.truth_path) if res.truth_path else None,
                    "bin_paths": bin_paths,
                    "reads_to_align": reads_to_align("bins" if args.bins else "promotion", res.n_fragments),
                    "stats": res.stats,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "bins":
        lengths_map = json.loads(args.lengths_json.read_text())
        names = list(lengths_map.keys())
        lengths = [int(lengths_map[name]) for name in names]
        mask = load_survival_mask(args.survival_mask) if args.survival_mask else None
        table = bin_truth_file(args.truth, names, lengths, args.bin_size, survival=mask)
        out = save_bin_counts(table, args.out)
        print(json.dumps({"out": str(out), "n_bins": table.n_bins, "n_starts": int(table.counts.sum())}))
        return 0

    if args.cmd == "align-plan":
        import os

        cpus = args.cpus if args.cpus is not None else (os.cpu_count() or 1)
        plan = plan_alignment(cpus)
        print(
            json.dumps(
                {
                    "cpus": cpus,
                    "n_workers": plan.n_workers,
                    "bwa_threads": plan.bwa_threads,
                    "sort_threads": plan.sort_threads,
                    "reads_to_align": {
                        "bins": reads_to_align("bins", args.fragments),
                        "qc": reads_to_align("qc", args.fragments),
                        "promotion": reads_to_align("promotion", args.fragments),
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "benchmark":
        import tempfile

        try:
            genome = _resolve_reference_fn()(args.reference)
        except ReferenceUnavailableError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        profile = _default_profile(args.platform, None)
        engine = FastCfDNAEngine(genome=genome, profile=profile, backend=args.backend)
        with tempfile.TemporaryDirectory() as td:
            res = engine.generate_fastq(
                n_fragments=args.fragments,
                output_dir=Path(td),
                sample_id="bench",
                seed=42,
                write_truth=False,
            )
        print(
            f"[{res.backend.upper()}] {res.n_fragments:,} {profile.name} fragments in "
            f"{res.wall_seconds:.2f}s -> {res.fragments_per_sec:,.0f} frag/s "
            f"(16M est: {16e6 / res.fragments_per_sec:.1f}s)"
        )
        return 0

    if args.cmd == "bench":
        from bench.nipt_v1.run_bench import main as bench_main

        ret = bench_main(rest)
        return 0 if ret is None else int(ret)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

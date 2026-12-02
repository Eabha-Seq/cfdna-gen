"""
Command-line interface for cfdna-gen v2 (`cfdna-gen generate`, `cfdna-gen benchmark`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import FastCfDNAEngine
from .genome import PackedGenome
from .hooks import ConditionHooks
from .profile import FragmentomicsProfile


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="cfdna-gen",
        description="Ultra-fast (100x-576x), 99%+ faithful synthetic euploid cfDNA generator.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate paired-end or single-end euploid cfDNA FASTQ.GZ.")
    p_gen.add_argument("-n", "--fragments", type=int, default=100_000, help="Number of cfDNA fragments")
    p_gen.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    p_gen.add_argument("--sample-id", type=str, default="euploid", help="Sample ID prefix")
    p_gen.add_argument("--reference", type=Path, default=None, help="GRCh38 FASTA or .cfdna.npy/.fragsim.npy")
    p_gen.add_argument("--profile", type=Path, default=None, help="Optional calibrated v2 .npz profile")
    p_gen.add_argument("--platform", type=str, default="novaseq_pe150", help="Preset platform")
    p_gen.add_argument("--ff", type=float, default=0.10, help="Fetal fraction (0.0-0.5)")
    p_gen.add_argument("--fetal-sex", type=str, default="female", choices=["female", "male"])
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p_gen.add_argument("--workers", type=int, default=None)
    p_gen.add_argument("--no-truth", action="store_true", help="Skip writing .truth.tsv.gz sidecar")

    p_bench = sub.add_parser("benchmark", help="Benchmark throughput on local CPU/GPU hardware.")
    p_bench.add_argument("-n", "--fragments", type=int, default=200_000)
    p_bench.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p_bench.add_argument("--platform", type=str, default="novaseq_pe150")

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        genome = PackedGenome.open(args.reference) if args.reference else PackedGenome.synthetic_human()
        profile = (
            FragmentomicsProfile.load(args.profile)
            if args.profile
            else FragmentomicsProfile.default_biophysical(platform=args.platform)
        )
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
        print(
            json.dumps(
                {
                    "sample_id": res.sample_id,
                    "backend": res.backend,
                    "n_fragments": res.n_fragments,
                    "wall_seconds": round(res.wall_seconds, 3),
                    "fragments_per_sec": round(res.fragments_per_sec, 1),
                    "r1_path": str(res.r1_path),
                    "r2_path": str(res.r2_path) if res.r2_path else None,
                    "stats": res.stats,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "benchmark":
        import tempfile

        genome = PackedGenome.synthetic_human(total_bp=16_000_000, seed=12345)
        profile = FragmentomicsProfile.default_biophysical(platform=args.platform)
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
            f"[{res.backend.upper()}] {res.n_fragments:,} {args.platform} fragments in "
            f"{res.wall_seconds:.2f}s -> {res.fragments_per_sec:,.0f} frag/s "
            f"(16M est: {16e6 / res.fragments_per_sec:.1f}s)"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

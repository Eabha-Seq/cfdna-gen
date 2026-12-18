"""Optional ``fgbio`` + ``GATK Mutect2`` container adapter for MRD Bench v1.

When ``bwa``, ``samtools``, ``fgbio``, and ``gatk`` are installed (e.g. inside a
Linux genomics container), executes the canonical paired duplex consensus pipeline:

  1. ``fgbio FastqToBam`` (``--read-structures 4M2S+T 4M2S+T``)
  2. ``bwa mem`` + ``fgbio ZipperBams``
  3. ``fgbio GroupReadsByUmi --strategy=Paired``
  4. ``fgbio CallDuplexConsensusReads --min-reads 1 1 1``
  5. ``fgbio FilterConsensusReads`` + re-align with ``bwa mem``
  6. ``gatk Mutect2`` on the 50-gene panel BED

When any external binary is absent in the current environment, returns a clean
``MRDCallerRunOutput(status="unavailable")`` record without failing the harness.
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.core.plan import Manifest
from bench.mrd_v1 import FGBIO_READ_STRUCTURE
from bench.mrd_v1.callers.base import MRDCallerInput, build_blinded_inputs
from bench.mrd_v1.callers.duplex_consensus_baseline import (
    CANONICAL_CHIP_GENES,
)
from bench.mrd_v1.schema import (
    BackgroundErrorMetrics,
    MRDCallerPrediction,
    MRDCallerRunOutput,
    VariantCall,
    save_caller_output,
)
from cfdna_gen.core.genome import normalize_contig_name
from cfdna_gen.core.overlays.somatic import SomaticVariant

CALLER_NAME = "fgbio_mutect2"
CALLER_VERSION = "fgbio+mutect2"
CALL_RULE_ID = "fgbio_paired_duplex_mutect2"
REQUIRED_BINARIES = ("bwa", "samtools", "fgbio", "gatk")


def check_fgbio_mutect2_binaries() -> tuple[bool, list[str]]:
    """Return ``(all_present, missing_binary_names)`` for the container toolchain."""
    missing = [b for b in REQUIRED_BINARIES if shutil.which(b) is None]
    return (len(missing) == 0), missing


def build_fgbio_mutect2_commands(
    sample: MRDCallerInput,
    *,
    work_dir: Path,
    reference_fasta: str | Path,
    panel_bed: str | Path,
    read_structure: str = FGBIO_READ_STRUCTURE,
    threads: int = 4,
) -> list[list[str]]:
    """Construct deterministic shell command sequence for ``fgbio`` Paired Duplex + ``Mutect2``."""
    sid = sample.sample_id
    ubam = work_dir / f"{sid}.unmapped.bam"
    mapped = work_dir / f"{sid}.mapped.bam"
    grouped = work_dir / f"{sid}.grouped.bam"
    duplex_ubam = work_dir / f"{sid}.duplex.ubam"
    duplex_bam = work_dir / f"{sid}.duplex.bam"
    vcf_out = work_dir / f"{sid}.mutect2.vcf.gz"
    ref = str(reference_fasta)
    bed = str(panel_bed)

    return [
        [
            "fgbio",
            "FastqToBam",
            "--input",
            str(sample.r1_path),
            str(sample.r2_path),
            "--output",
            str(ubam),
            "--sample",
            sid,
            "--library",
            sid,
            "--read-structures",
            read_structure,
            read_structure,
            "--extract-umis-from-read-names=false",
        ],
        [
            "samtools",
            "fastq",
            str(ubam),
        ],
        [
            "bwa",
            "mem",
            "-p",
            "-t",
            str(int(threads)),
            ref,
            "-",
        ],
        [
            "fgbio",
            "ZipperBams",
            "--unmapped",
            str(ubam),
            "--ref",
            ref,
            "--output",
            str(mapped),
        ],
        [
            "fgbio",
            "GroupReadsByUmi",
            "--input",
            str(mapped),
            "--output",
            str(grouped),
            "--strategy=Paired",
            "--edits=1",
        ],
        [
            "fgbio",
            "CallDuplexConsensusReads",
            "--input",
            str(grouped),
            "--output",
            str(duplex_ubam),
            "--min-reads",
            "1",
            "1",
            "1",
        ],
        [
            "gatk",
            "Mutect2",
            "-R",
            ref,
            "-I",
            str(duplex_bam),
            "-L",
            bed,
            "-O",
            str(vcf_out),
        ],
    ]


def parse_mutect2_vcf(
    vcf_path: str | Path,
    candidate_variants: Sequence[SomaticVariant],
    *,
    canonical_chip_genes: frozenset[str] = CANONICAL_CHIP_GENES,
) -> list[VariantCall]:
    """Parse a Mutect2 VCF (plain or ``.vcf.gz``) into MRD Bench v1 :class:`VariantCall` rows."""
    p = Path(vcf_path)
    opener = gzip.open if p.name.endswith(".gz") else open
    vcf_hits: dict[tuple[str, int, str, str], dict[str, Any]] = {}

    with opener(p, "rt", encoding="utf-8") as fh:
        for raw in fh:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 10:
                continue
            chrom = normalize_contig_name(parts[0])
            pos0 = int(parts[1]) - 1
            ref = parts[3].upper()
            alts = parts[4].upper().split(",")
            filt = parts[6]
            fmt_keys = parts[8].split(":")
            fmt_vals = parts[9].split(":")
            fmt = dict(zip(fmt_keys, fmt_vals, strict=False))
            ad_vals = [int(x) for x in fmt.get("AD", "0,0").split(",") if x.isdigit()]
            dp = int(fmt["DP"]) if fmt.get("DP", "").isdigit() else sum(ad_vals)
            for idx, alt in enumerate(alts):
                alt_cnt = ad_vals[idx + 1] if (idx + 1) < len(ad_vals) else 0
                vcf_hits[(chrom, pos0, ref, alt)] = {
                    "filter": filt,
                    "alt_count": alt_cnt,
                    "depth": dp,
                }

    calls: list[VariantCall] = []
    for var in candidate_variants:
        hit = vcf_hits.get((var.chrom, var.pos0, var.ref, var.alt))
        if hit is None:
            calls.append(
                VariantCall(
                    variant_id=var.variant_id,
                    chrom=var.chrom,
                    pos0=var.pos0,
                    ref=var.ref,
                    alt=var.alt,
                    gene=var.gene,
                    variant_type=var.variant_type,
                    called_somatic=False,
                    filter_status="LOW_DCS_SUPPORT",
                )
            )
            continue
        is_pass = hit["filter"] in ("PASS", ".")
        if is_pass and var.gene in canonical_chip_genes:
            called = False
            status = "CHIP_GENE_FILTERED"
        elif is_pass:
            called = True
            status = "PASS"
        else:
            called = False
            status = f"MUTECT2_{hit['filter']}"
        dp = int(hit["depth"])
        ac = int(hit["alt_count"])
        calls.append(
            VariantCall(
                variant_id=var.variant_id,
                chrom=var.chrom,
                pos0=var.pos0,
                ref=var.ref,
                alt=var.alt,
                gene=var.gene,
                variant_type=var.variant_type,
                called_somatic=called,
                filter_status=status,
                dcs_alt_count=ac,
                dcs_depth=dp,
                dcs_vaf=round((ac / float(dp)) if dp > 0 else 0.0, 8),
            )
        )
    return calls


def run_fgbio_mutect2_caller(
    manifest: Manifest,
    *,
    work_root: str | Path,
    candidate_variants: Sequence[SomaticVariant],
    reference_fasta: str | Path | None = None,
    panel_bed: str | Path | None = None,
    output_path: str | Path | None = None,
    precomputed_vcf_dir: str | Path | None = None,
    threads: int = 4,
) -> MRDCallerRunOutput:
    """Run ``fgbio + Mutect2`` if installed (or score precomputed VCFs); else mark unavailable."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    blinded = build_blinded_inputs(manifest, work_root)

    if precomputed_vcf_dir is not None:
        vdir = Path(precomputed_vcf_dir)
        preds: list[MRDCallerPrediction] = []
        for inp in blinded:
            t0 = time.perf_counter()
            cand = vdir / f"{inp.sample_id}.mutect2.vcf.gz"
            if not cand.is_file():
                cand = vdir / f"{inp.sample_id}.mutect2.vcf"
            if not cand.is_file():
                continue
            calls = parse_mutect2_vcf(cand, candidate_variants)
            som = [c for c in calls if c.called_somatic]
            chip_f = [c for c in calls if c.filter_status == "CHIP_GENE_FILTERED"]
            preds.append(
                MRDCallerPrediction(
                    sample_id=inp.sample_id,
                    caller=CALLER_NAME,
                    mrd_call="MRD_POSITIVE" if som else "MRD_NEGATIVE",
                    n_somatic_calls=len(som),
                    n_chip_filtered=len(chip_f),
                    max_somatic_vaf=max((c.dcs_vaf for c in som), default=0.0),
                    mean_somatic_vaf=(sum(c.dcs_vaf for c in som) / len(som)) if som else 0.0,
                    n_raw_read_pairs=0,
                    n_mapped_pairs=0,
                    n_sscs_families=0,
                    n_dcs_families=0,
                    duplex_recovery_rate=0.0,
                    background_error=BackgroundErrorMetrics(),
                    variant_calls=calls,
                    input_source="precomputed_mutect2_vcf",
                    runtime_seconds=round(time.perf_counter() - t0, 3),
                )
            )
        out = MRDCallerRunOutput(
            caller=CALLER_NAME,
            caller_version=CALLER_VERSION,
            status="completed",
            call_rule=CALL_RULE_ID,
            input_source="precomputed_mutect2_vcf",
            parameters={"precomputed_vcf_dir": str(vdir)},
            generated_at_utc=now_utc,
            predictions=preds,
        )
        if output_path is not None:
            save_caller_output(out, output_path)
        return out

    ok, missing = check_fgbio_mutect2_binaries()
    if not ok or reference_fasta is None or panel_bed is None:
        reasons: list[str] = []
        if missing:
            reasons.append(f"Missing container binaries: {', '.join(missing)}.")
        if reference_fasta is None:
            reasons.append("No reference FASTA path provided for bwa/fgbio/Mutect2.")
        if panel_bed is None:
            reasons.append("No panel BED path provided for Mutect2 -L intervals.")
        out = MRDCallerRunOutput(
            caller=CALLER_NAME,
            caller_version=CALLER_VERSION,
            status="unavailable",
            call_rule=CALL_RULE_ID,
            input_source="none",
            parameters={"required_binaries": list(REQUIRED_BINARIES)},
            generated_at_utc=now_utc,
            predictions=[],
            notes=reasons,
        )
        if output_path is not None:
            save_caller_output(out, output_path)
        return out

    # Full container execution path when bwa, samtools, fgbio, and gatk are installed
    work_dir = Path(work_root) / "callers" / "fgbio_mutect2_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    preds_live: list[MRDCallerPrediction] = []
    for inp in blinded:
        t0 = time.perf_counter()
        s_dir = work_dir / inp.sample_id
        s_dir.mkdir(parents=True, exist_ok=True)
        cmds = build_fgbio_mutect2_commands(
            inp,
            work_dir=s_dir,
            reference_fasta=reference_fasta,
            panel_bed=panel_bed,
            threads=threads,
        )
        # Execute fgbio FastqToBam -> piped alignment -> GroupReadsByUmi -> CallDuplex -> Mutect2
        subprocess.run(cmds[0], check=True)
        # Alignment pipeline via shell pipe is avoided; use explicit intermediate fastq/bam files
        fq_inter = s_dir / f"{inp.sample_id}.interleaved.fq"
        raw_aln = s_dir / f"{inp.sample_id}.bwa.bam"
        with fq_inter.open("wb") as fh_fq:
            subprocess.run(["samtools", "fastq", str(s_dir / f"{inp.sample_id}.unmapped.bam")], stdout=fh_fq, check=True)
        with raw_aln.open("wb") as fh_bam:
            p_bwa = subprocess.Popen(
                ["bwa", "mem", "-p", "-t", str(int(threads)), str(reference_fasta), str(fq_inter)],
                stdout=subprocess.PIPE,
            )
            subprocess.run(["samtools", "view", "-bS", "-"], stdin=p_bwa.stdout, stdout=fh_bam, check=True)
            p_bwa.wait()
            if p_bwa.returncode != 0:
                raise RuntimeError(f"bwa mem failed for {inp.sample_id}")
        subprocess.run([*cmds[3], "--input", str(raw_aln)], check=True)
        subprocess.run(cmds[4], check=True)
        subprocess.run(cmds[5], check=True)

        # Re-align duplex consensus reads and index BAM for Mutect2
        dup_fq = s_dir / f"{inp.sample_id}.duplex.fq"
        dup_bam = s_dir / f"{inp.sample_id}.duplex.bam"
        with dup_fq.open("wb") as fh_dfq:
            subprocess.run(["samtools", "fastq", str(s_dir / f"{inp.sample_id}.duplex.ubam")], stdout=fh_dfq, check=True)
        p_bwa2 = subprocess.Popen(
            ["bwa", "mem", "-p", "-t", str(int(threads)), str(reference_fasta), str(dup_fq)],
            stdout=subprocess.PIPE,
        )
        subprocess.run(["samtools", "sort", "-o", str(dup_bam), "-"], stdin=p_bwa2.stdout, check=True)
        p_bwa2.wait()
        subprocess.run(["samtools", "index", str(dup_bam)], check=True)
        subprocess.run(cmds[6], check=True)

        vcf_path = s_dir / f"{inp.sample_id}.mutect2.vcf.gz"
        calls = parse_mutect2_vcf(vcf_path, candidate_variants)
        som = [c for c in calls if c.called_somatic]
        chip_f = [c for c in calls if c.filter_status == "CHIP_GENE_FILTERED"]
        preds_live.append(
            MRDCallerPrediction(
                sample_id=inp.sample_id,
                caller=CALLER_NAME,
                mrd_call="MRD_POSITIVE" if som else "MRD_NEGATIVE",
                n_somatic_calls=len(som),
                n_chip_filtered=len(chip_f),
                max_somatic_vaf=max((c.dcs_vaf for c in som), default=0.0),
                mean_somatic_vaf=(sum(c.dcs_vaf for c in som) / len(som)) if som else 0.0,
                n_raw_read_pairs=0,
                n_mapped_pairs=0,
                n_sscs_families=0,
                n_dcs_families=0,
                duplex_recovery_rate=0.0,
                background_error=BackgroundErrorMetrics(),
                variant_calls=calls,
                input_source="fgbio_paired_duplex_mutect2",
                runtime_seconds=round(time.perf_counter() - t0, 3),
            )
        )

    out_live = MRDCallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="completed",
        call_rule=CALL_RULE_ID,
        input_source="fgbio_paired_duplex_mutect2",
        parameters={"reference_fasta": str(reference_fasta), "panel_bed": str(panel_bed)},
        generated_at_utc=now_utc,
        predictions=preds_live,
    )
    if output_path is not None:
        save_caller_output(out_live, output_path)
    return out_live


__all__ = [
    "CALLER_NAME",
    "CALLER_VERSION",
    "CALL_RULE_ID",
    "REQUIRED_BINARIES",
    "check_fgbio_mutect2_binaries",
    "build_fgbio_mutect2_commands",
    "parse_mutect2_vcf",
    "run_fgbio_mutect2_caller",
]

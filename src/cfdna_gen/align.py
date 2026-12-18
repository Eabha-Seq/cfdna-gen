"""How many reads to align, and how to run that alignment.

Generation is a few seconds per sample. The measured wall clock is
``bwa-mem2 | samtools sort``. Dev scoring should take the ``bins`` path and
align nothing. QC aligns at most 500,000 reads, the larger of the two
duplicate-rate budgets already used in v2.4. Promotion aligns the full
library.

On a 64-core machine the plan is two concurrent alignments at 32 BWA threads.
Four alignments at 26 threads oversubscribe the physical cores.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

# Duplicate-rate QC in the v2.4 report used 200k and 500k reads.
QC_READ_BUDGETS = (200_000, 500_000)


@dataclass(frozen=True)
class AlignmentPlan:
    """Concurrent BWA jobs that stay within the physical core count.

    ``sort_threads`` are for ``samtools sort -@`` and overlap the BWA threads.
    They are not subtracted from ``bwa_threads``.
    """

    n_workers: int
    bwa_threads: int
    sort_threads: int


def plan_alignment(cpu_count: int) -> AlignmentPlan:
    """Pick worker and thread counts for one workstation.

    64 cores -> 2 workers, 32 BWA threads, 4 sort threads.
    Below 32 cores a single alignment uses every core.
    """
    cores = int(cpu_count)
    if cores < 1:
        raise ValueError(f"cpu_count must be >= 1, got {cpu_count}")
    n_workers = 2 if cores >= 32 else 1
    bwa_threads = max(1, cores // n_workers)
    sort_threads = 4 if cores >= 16 else 1
    return AlignmentPlan(
        n_workers=n_workers,
        bwa_threads=bwa_threads,
        sort_threads=sort_threads,
    )


def reads_to_align(purpose: str, n_fragments: int) -> int:
    """Return how many reads still need BWA.

    ``bins`` aligns nothing. ``qc`` aligns ``min(n_fragments, 500_000)``.
    ``promotion`` aligns every fragment. Do not thin a promotion library:
    a shallower panel cushions Z-scores with Poisson noise.
    """
    n = int(n_fragments)
    if n < 0:
        raise ValueError(f"n_fragments must be >= 0, got {n_fragments}")
    if purpose == "bins":
        return 0
    if purpose == "qc":
        return min(n, QC_READ_BUDGETS[-1])
    if purpose == "promotion":
        return n
    raise ValueError("purpose must be 'bins', 'qc', or 'promotion', got " + repr(purpose))


def bwa_mem_argv(
    bwa: str,
    reference: str,
    *,
    threads: int,
    sample_id: str,
    fastq_r1: str | None = None,
    fastq_r2: str | None = None,
    read_group: str | None = None,
) -> list[str]:
    """Build a ``bwa mem`` argv.

    Leave both FASTQ paths empty to read uncompressed reads on stdin. The
    returned argv does not discard stderr and is meant to be piped into
    :func:`samtools_sort_argv`. ``bwa`` interprets ``\\t`` inside ``-R``.
    """
    if int(threads) < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if fastq_r2 is not None and fastq_r1 is None:
        raise ValueError("fastq_r2 requires fastq_r1")
    rg = read_group or (
        f"@RG\\tID:{sample_id}\\tSM:{sample_id}\\tPL:ILLUMINA\\tLB:synthetic"
    )
    argv = [bwa, "mem", "-t", str(int(threads)), "-M", "-R", rg, reference]
    if fastq_r1 is not None:
        argv.append(fastq_r1)
    if fastq_r2 is not None:
        argv.append(fastq_r2)
    return argv


def samtools_sort_argv(output_bam: str, *, threads: int) -> list[str]:
    """Build a ``samtools sort`` argv that reads SAM on stdin."""
    if int(threads) < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    return ["samtools", "sort", "-@", str(int(threads)), "-o", output_bam]


def samtools_index_argv(bam: str) -> list[str]:
    """Build a ``samtools index`` argv. Bin conversion does not need it."""
    return ["samtools", "index", bam]


def run_piped(
    left: Sequence[str],
    right: Sequence[str],
    *,
    index_argv: Sequence[str] | None = None,
) -> None:
    """Run ``left | right``, then an optional index command.

    ``index_argv`` defaults to ``None``. A WisecondorX ``.npz`` only needs the
    coordinate-sorted BAM, so the promotion path can skip the index.
    """
    left_proc = subprocess.Popen(list(left), stdout=subprocess.PIPE)
    if left_proc.stdout is None:
        raise RuntimeError("failed to open the pipe from the aligner")
    try:
        right_proc = subprocess.Popen(list(right), stdin=left_proc.stdout)
    except Exception:
        left_proc.kill()
        left_proc.wait()
        raise
    left_proc.stdout.close()
    right_rc = right_proc.wait()
    left_rc = left_proc.wait()
    if left_rc != 0:
        raise subprocess.CalledProcessError(left_rc, list(left))
    if right_rc != 0:
        raise subprocess.CalledProcessError(right_rc, list(right))
    if index_argv:
        subprocess.run(list(index_argv), check=True)

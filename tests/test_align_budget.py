"""Dev-loop bin counts and the BWA budget. No aligner required."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cfdna_gen.align import (
    QC_READ_BUDGETS,
    bwa_mem_argv,
    plan_alignment,
    reads_to_align,
    run_piped,
    samtools_index_argv,
    samtools_sort_argv,
)
from cfdna_gen.bin_counts import (
    apply_survival_mask,
    bin_truth_file,
    count_starts,
    fit_survival_mask,
    load_bin_counts,
    save_bin_counts,
    save_survival_mask,
)
from cfdna_gen.cli import main

NAMES = ("1", "2")
LENGTHS = (250, 100)


def test_count_starts_partial_last_bin_and_chr_prefix():
    chroms = ["chr1", "1", "2", "chr2"]
    pos0 = [0, 200, 50, 99]
    counts = count_starts(chroms, pos0, NAMES, LENGTHS, bin_size=100)
    # chr1: bins [0,100), [100,200), [200,250) -> starts at 0 and 200
    # chr2: bins [0,100), [100,100) empty length 100 -> one bin, starts at 50 and 99
    assert counts.tolist() == [1, 0, 1, 2]


def test_count_starts_rejects_bad_coordinates():
    with pytest.raises(ValueError, match="negative"):
        count_starts(["1"], [-1], NAMES, LENGTHS, 100)
    with pytest.raises(ValueError, match="past the contig"):
        count_starts(["1"], [250], NAMES, LENGTHS, 100)
    with pytest.raises(KeyError, match="3"):
        count_starts(["3"], [0], NAMES, LENGTHS, 100)


def test_truth_gzip_members_round_trip(tmp_path: Path):
    plain = "read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n1\tchr1\t10\t50\t+\tmaternal\n"
    chunk = "2\t2\t80\t40\t-\tfetal\n"
    path = tmp_path / "sample.truth.tsv.gz"
    with path.open("wb") as handle:
        handle.write(gzip.compress(plain.encode("ascii")))
        handle.write(gzip.compress(chunk.encode("ascii")))
    table = bin_truth_file(path, NAMES, LENGTHS, 100)
    assert table.counts.tolist() == [1, 0, 0, 1]
    assert table.chrom_names == ("1", "2")
    out = save_bin_counts(table, tmp_path / "bins.npz")
    loaded = load_bin_counts(out)
    assert loaded.counts.tolist() == table.counts.tolist()
    assert loaded.bin_size == 100
    assert loaded.survival_applied is False


def test_survival_mask_clips_gain_and_keeps_empty_bins():
    truth = np.array([10.0, 0.0, 4.0])
    aligned = np.array([8.0, 3.0, 9.0])
    mask = fit_survival_mask(truth, aligned)
    assert mask.tolist() == [0.8, 1.0, 1.0]
    scaled = apply_survival_mask(np.array([10.0, 5.0, 4.0]), mask)
    assert scaled.tolist() == [8.0, 5.0, 4.0]
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        apply_survival_mask(truth, np.array([0.5, 1.2, 0.0]))


def test_survival_mask_file_rejects_wrong_length(tmp_path: Path):
    with pytest.raises(ValueError, match="mask length"):
        save_survival_mask(np.ones(2), NAMES, LENGTHS, 100, tmp_path / "mask.npz")


def test_masked_truth_bins(tmp_path: Path):
    text = "read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n" + "".join(
        f"{i}\t1\t{i}\t10\t+\tmaternal\n" for i in range(10)
    )
    path = tmp_path / "t.tsv"
    path.write_text(text)
    mask = fit_survival_mask(np.array([10.0, 0.0, 0.0, 1.0]), np.array([5.0, 0.0, 0.0, 0.0]))
    table = bin_truth_file(path, NAMES, LENGTHS, 100, survival=mask)
    assert table.survival_applied is True
    assert table.counts[0] == 5.0
    assert table.counts[1:].tolist() == [0.0, 0.0, 0.0]


def test_plan_matches_64_core_budget():
    plan = plan_alignment(64)
    assert (plan.n_workers, plan.bwa_threads, plan.sort_threads) == (2, 32, 4)
    small = plan_alignment(8)
    assert (small.n_workers, small.bwa_threads, small.sort_threads) == (1, 8, 1)
    with pytest.raises(ValueError):
        plan_alignment(0)


def test_reads_to_align_skips_bwa_for_bins_and_caps_qc():
    assert QC_READ_BUDGETS == (200_000, 500_000)
    assert reads_to_align("bins", 20_000_000) == 0
    assert reads_to_align("qc", 20_000_000) == 500_000
    assert reads_to_align("qc", 1000) == 1000
    assert reads_to_align("promotion", 20_000_000) == 20_000_000
    with pytest.raises(ValueError):
        reads_to_align("auc", 10)


def test_bwa_argv_pipes_stdin_and_index_is_separate():
    argv = bwa_mem_argv("bwa-mem2", "ref.fa", threads=32, sample_id="s1")
    assert argv[:4] == ["bwa-mem2", "mem", "-t", "32"]
    assert "ref.fa" in argv
    assert not any(part.endswith(".fastq") for part in argv)
    paired = bwa_mem_argv(
        "bwa-mem2",
        "ref.fa",
        threads=4,
        sample_id="s1",
        fastq_r1="r1.fastq",
        fastq_r2="r2.fastq",
    )
    assert paired[-2:] == ["r1.fastq", "r2.fastq"]
    with pytest.raises(ValueError, match="fastq_r2"):
        bwa_mem_argv("bwa", "ref.fa", threads=1, sample_id="s", fastq_r2="r2.fastq")
    sort_argv = samtools_sort_argv("out.bam", threads=4)
    assert sort_argv == ["samtools", "sort", "-@", "4", "-o", "out.bam"]
    assert samtools_index_argv("out.bam") == ["samtools", "index", "out.bam"]


def test_run_piped_skips_index_unless_asked(tmp_path: Path):
    out = tmp_path / "piped.txt"
    left = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'hello')"]
    right = [
        sys.executable,
        "-c",
        "import pathlib, sys; pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
        str(out),
    ]
    run_piped(left, right)
    assert out.read_bytes() == b"hello"

    marker = tmp_path / "indexed"
    index = [
        sys.executable,
        "-c",
        "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('yes')",
        str(marker),
    ]
    run_piped(left, right, index_argv=index)
    assert marker.read_text() == "yes"

    with pytest.raises(subprocess.CalledProcessError):
        run_piped([sys.executable, "-c", "import sys; sys.exit(3)"], right)


def test_bins_cli_and_align_plan(tmp_path: Path):
    truth = tmp_path / "sample.truth.tsv"
    truth.write_text(
        "read_id\tchrom\tpos0\tlength\tstrand\tcontributor\n"
        "1\t1\t10\t20\t+\tmaternal\n"
        "2\t2\t10\t20\t+\tfetal\n"
    )
    lengths = tmp_path / "lengths.json"
    lengths.write_text(json.dumps({"1": 250, "2": 100}))
    out = tmp_path / "out.npz"
    assert main(["bins", "--truth", str(truth), "--lengths-json", str(lengths), "--bin-size", "100", "-o", str(out)]) == 0
    loaded = load_bin_counts(out)
    assert int(loaded.counts.sum()) == 2

    proc = subprocess.run(
        [sys.executable, "-m", "cfdna_gen.cli", "align-plan", "--cpus", "64", "--fragments", "1000"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["n_workers"] == 2
    assert plan["bwa_threads"] == 32
    assert plan["reads_to_align"] == {"bins": 0, "qc": 1000, "promotion": 1000}

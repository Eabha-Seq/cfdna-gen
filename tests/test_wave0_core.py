"""Unit tests for Wave 0 v2.7.0 shared core upgrades (contributors, gzip writer, CUDA hygiene, CLI)."""

from __future__ import annotations

import gzip
import hashlib
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from cfdna_gen.cli.main import main as cli_main
from cfdna_gen.core import (
    ConditionHooks,
    ContributorOverlayHook,
    ContributorSpec,
    DeterministicGzipStreamWriter,
    FastCfDNAEngine,
    FragmentomicsProfile,
    GenerationResult,
    PackedGenome,
    available_cuda_devices,
    compress_gzip_member,
    make_nipt_contributors,
    pin_worker_cuda_device,
    release_cuda_cache,
    spawn_context,
    validate_contributors,
)


def _tiny_genome(seed: int = 101) -> PackedGenome:
    return PackedGenome.synthetic_human(
        contig_lengths={"1": 120_000, "2": 120_000, "21": 80_000, "X": 80_000, "Y": 40_000},
        seed=seed,
    )


def test_core_reexports_and_validate_contributors():
    assert GenerationResult is not None
    c2 = make_nipt_contributors(0.12, fetal_sex="male")
    assert len(c2) == 2
    assert c2[0].name == "maternal" and c2[0].fraction == pytest.approx(0.88)
    assert c2[1].name == "fetal" and c2[1].fraction == pytest.approx(0.12)
    assert c2[1].chrom_factors == {"X": 0.5, "Y": 0.5}
    validate_contributors(c2)

    c3_triploid = make_nipt_contributors(0.10, fetal_ploidy=3)
    assert c3_triploid[1].ploidy == 3
    assert c3_triploid[1].haplotype_slot == 2

    c3 = [
        ContributorSpec(name="host", fraction=0.70, role="maternal", length_profile="maternal"),
        ContributorSpec(name="donor", fraction=0.20, role="fetal", length_profile="fetal"),
        ContributorSpec(name="ctdna_subclone", fraction=0.10, role="ctdna", length_profile="ctdna"),
    ]
    validate_contributors(c3)

    with pytest.raises(ValueError, match="non-empty"):
        validate_contributors([])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_contributors([ContributorSpec("dup", 0.5), ContributorSpec("dup", 0.5)])
    with pytest.raises(ValueError, match="negative"):
        validate_contributors([ContributorSpec("a", 1.2), ContributorSpec("b", -0.2)])
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_contributors([ContributorSpec("a", 0.5), ContributorSpec("b", 0.3)])
    with pytest.raises(ValueError, match="fetal_fraction"):
        make_nipt_contributors(1.5)
    with pytest.raises(ValueError, match="fetal_sex"):
        make_nipt_contributors(0.1, fetal_sex="unknown")


def test_contributor_length_weights_and_length_shift_bp(tmp_path: Path):
    genome = _tiny_genome(seed=11)
    prof = FragmentomicsProfile.v26_default()
    n_lv = len(prof.len_values)

    # Custom spike at length 210 bp
    spike = np.zeros(n_lv, dtype=np.float64)
    idx_210 = int(np.nonzero(prof.len_values == 210)[0][0])
    spike[idx_210] = 1.0

    c_custom = ContributorSpec(
        name="custom_spike",
        fraction=0.5,
        role="ctdna",
        length_profile="ctdna",
        length_weights=tuple(spike.tolist()),
        haplotype_slot=4,
    )
    c_shifted_up = ContributorSpec(
        name="shifted_up",
        fraction=0.25,
        role="maternal",
        length_profile="maternal",
        length_shift_bp=20.0,
        haplotype_slot=0,
    )
    c_shifted_dn = ContributorSpec(
        name="shifted_dn",
        fraction=0.25,
        role="fetal",
        length_profile="fetal",
        length_shift_bp=-20.0,
        haplotype_slot=1,
    )
    hooks = ConditionHooks(
        condition_name="three_way_lengths",
        contributors=[c_custom, c_shifted_up, c_shifted_dn],
    )

    with FastCfDNAEngine(genome=genome, profile=prof, backend="cpu") as eng:
        lv_c, cdf_c = eng._length_cdf("ctdna", contributor=c_custom)
        assert lv_c[idx_210] == 210
        assert cdf_c[idx_210 - 1] == 0.0
        assert cdf_c[idx_210] == pytest.approx(1.0)

        lv_b, cdf_b = eng._length_cdf("maternal")
        w_b = np.diff(np.concatenate([[0.0], cdf_b]))
        mean_b = float((lv_b * w_b).sum())

        lv_u, cdf_u = eng._length_cdf("maternal", contributor=c_shifted_up)
        w_u = np.diff(np.concatenate([[0.0], cdf_u]))
        mean_u = float((lv_u * w_u).sum())
        assert mean_u - mean_b == pytest.approx(20.0, abs=0.5)

        lv_d, cdf_d = eng._length_cdf("maternal", contributor=ContributorSpec("m", 1.0, length_shift_bp=-20.0))
        w_d = np.diff(np.concatenate([[0.0], cdf_d]))
        mean_d = float((lv_d * w_d).sum())
        assert mean_b - mean_d == pytest.approx(20.0, abs=0.5)

        frag_res = eng.generate_fragments(600, hooks=hooks, seed=7)
        cnames = np.array(frag_res["contributor_names"])
        lengths = frag_res["lengths"]
        spike_lens = lengths[cnames == "custom_spike"]
        assert len(spike_lens) == 300
        assert np.all(spike_lens == 210)
        assert float(lengths[cnames == "shifted_up"].mean()) > float(lengths[cnames == "shifted_dn"].mean()) + 25.0

        fq_res = eng.generate_fastq(
            400,
            output_dir=tmp_path / "three_contrib",
            sample_id="tri_mix",
            hooks=hooks,
            seed=7,
            enable_latents=False,
            workers=1,
        )
        assert fq_res.r1_path.is_file()
        assert fq_res.truth_path is not None and fq_res.truth_path.is_file()


def test_haplotype_overlay_hook_and_metadata_privacy(tmp_path: Path):
    genome = _tiny_genome(seed=22)
    prof = FragmentomicsProfile.v26_default()
    prof.polyg_rate = 0.0
    prof.polyg_early_rate = 0.0
    prof.unmapped_rate = 0.0
    prof.softclip_3p_rate = 0.0
    prof.repeat_pool_rate = 0.0
    prof.low_mapq_rate = 0.0

    calls: List[Dict[str, Any]] = []

    def overlay_hook(codes: np.ndarray, context: Dict[str, Any]) -> np.ndarray:
        calls.append(
            {
                "shape": codes.shape,
                "dtype": codes.dtype,
                "contributor": context["contributor"],
                "role": context["role"],
                "n_chroms": len(context["chrom_indices"]),
                "n_starts": len(context["starts"]),
                "end": context.get("end"),
            }
        )
        out = codes.copy()
        # Stamp deterministic 5-bp UMI/tag 'AAAAA' (code 0) at positions 0..4 for test verification
        out[:, :5] = 0
        return out

    assert isinstance(overlay_hook, ContributorOverlayHook)

    c_host = ContributorSpec(
        name="recipient",
        fraction=0.75,
        role="maternal",
        length_profile="maternal",
        haplotype_slot=0,
        metadata={"secret_diagnosis": "DO_NOT_LEAK"},
    )
    c_donor = ContributorSpec(
        name="donor_graft",
        fraction=0.25,
        role="ctdna",
        length_profile="ctdna",
        haplotype_slot=4,
        haplotype_overlay=overlay_hook,
        metadata={"donor_id": "SECRET_DONOR"},
    )
    hooks = ConditionHooks(condition_name="overlay_test", contributors=[c_host, c_donor])

    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")
    prepared = eng._prepare_maternal_carriers(hooks)
    assert prepared[1].haplotype_overlay is overlay_hook
    assert prepared[1].metadata == {"donor_id": "SECRET_DONOR"}

    frag = eng.generate_fragments(200, hooks=hooks, seed=19)
    assert len(calls) == 2  # left and right for donor_graft only
    for call in calls:
        assert call["contributor"] == "donor_graft"
        assert call["role"] == "ctdna"
        assert call["n_chroms"] == call["shape"][0]
        assert call["n_starts"] == call["shape"][0]
        assert call["dtype"] == np.uint8

    is_donor = np.array(frag["contributor_names"]) == "donor_graft"
    assert np.all(frag["r1_codes"][is_donor, :5] == 0)

    calls.clear()
    fq = eng.generate_fastq(
        200,
        output_dir=tmp_path / "overlay_fq",
        sample_id="ov_cpu",
        hooks=hooks,
        seed=19,
        enable_latents=False,
        workers=1,
    )
    assert len(calls) >= 2
    with gzip.open(fq.r1_path, "rt", encoding="ascii") as fh:
        raw_fq = fh.read()
    assert "SECRET_DONOR" not in raw_fq
    assert "DO_NOT_LEAK" not in raw_fq

    if torch.cuda.is_available():
        calls.clear()
        with FastCfDNAEngine(genome=genome, profile=prof, backend="cuda") as eng_gpu:
            fq_gpu = eng_gpu.generate_fastq(
                200,
                output_dir=tmp_path / "overlay_gpu",
                sample_id="ov_gpu",
                hooks=hooks,
                seed=19,
                enable_latents=False,
            )
            assert fq_gpu.r1_path.is_file()
            assert len(calls) >= 2


def test_deterministic_gzip_member_and_stream_writer(tmp_path: Path):
    payload_a = b"@SIM:1\nACGTACGT\n+\nIIIIIIII\n" * 50
    payload_b = b"@SIM:2\nTGCATGCA\n+\nHHHHHHHH\n" * 30

    m1 = compress_gzip_member(payload_a, level=1)
    m2 = compress_gzip_member(payload_a, level=1)
    assert m1 == m2
    # Fixed RFC 1952 header: ID1=1f, ID2=8b, CM=08, FLG=00, MTIME=00000000, XFL=00, OS=ff
    assert m1[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    assert gzip.decompress(m1) == payload_a

    p1 = tmp_path / "run1.fastq.gz"
    p2 = tmp_path / "run2.fastq.gz"
    with DeterministicGzipStreamWriter(p1, level=1) as w1:
        w1.write(payload_a)
        w1.write(payload_b)
    with DeterministicGzipStreamWriter(p2, level=1) as w2:
        w2.write(payload_a)
        w2.write(payload_b)

    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    assert b1 == b2
    assert gzip.decompress(b1) == payload_a + payload_b
    assert w1.compressed_bytes == len(b1)
    assert w1.uncompressed_bytes == len(payload_a) + len(payload_b)
    assert w1.compressed_sha256 == hashlib.sha256(b1).hexdigest()
    assert w1.uncompressed_sha256 == hashlib.sha256(payload_a + payload_b).hexdigest()

    # Empty stream creates a valid empty gzip file
    p_empty = tmp_path / "empty.fastq.gz"
    with DeterministicGzipStreamWriter(p_empty) as w_empty:
        pass
    assert gzip.decompress(p_empty.read_bytes()) == b""
    assert w_empty.uncompressed_bytes == 0
    assert w_empty.compressed_bytes > 0

    # Engine FASTQ output determinism across two independent runs
    genome = _tiny_genome(seed=33)
    eng = FastCfDNAEngine(genome=genome, backend="cpu")
    r_a = eng.generate_fastq(100, tmp_path / "det1", sample_id="s", seed=99, enable_latents=False, workers=1)
    r_b = eng.generate_fastq(100, tmp_path / "det2", sample_id="s", seed=99, enable_latents=False, workers=1)
    assert r_a.r1_sha256 == r_b.r1_sha256
    assert r_a.r1_path.read_bytes() == r_b.r1_path.read_bytes()


def test_cuda_hygiene_and_engine_context_manager():
    ctx = spawn_context()
    assert ctx.get_start_method() == "spawn"

    devs = available_cuda_devices()
    assert isinstance(devs, list)
    if torch.cuda.is_available():
        assert devs == [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        assert pin_worker_cuda_device("cuda:0") == "cuda:0"
    else:
        assert devs == []
        with pytest.raises(RuntimeError, match="CUDA"):
            pin_worker_cuda_device("cuda:0")

    assert pin_worker_cuda_device(None) is None
    assert pin_worker_cuda_device("cpu") == "cpu"
    release_cuda_cache("cpu")
    release_cuda_cache(None)

    genome = _tiny_genome(seed=44)
    with FastCfDNAEngine(genome=genome, backend="cpu") as eng:
        res = eng.generate_fragments(32, seed=5)
        assert len(res["sequences"]) == 32
        eng.release_gpu_cache()


def test_cli_bench_subcommand_forwards(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_bench_main(argv=None) -> int:
        seen["argv"] = list(argv or [])
        return 0

    bench_pkg = types.ModuleType("bench")
    nipt_pkg = types.ModuleType("bench.nipt_v1")
    run_bench_mod = types.ModuleType("bench.nipt_v1.run_bench")
    run_bench_mod.main = fake_bench_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bench", bench_pkg)
    monkeypatch.setitem(sys.modules, "bench.nipt_v1", nipt_pkg)
    monkeypatch.setitem(sys.modules, "bench.nipt_v1.run_bench", run_bench_mod)

    rc = cli_main(["bench", "--help", "--quick", "-n", "100"])
    assert rc == 0
    assert seen["argv"] == ["--help", "--quick", "-n", "100"]

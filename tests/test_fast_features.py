"""Unit tests for the FASTQ-level fast 862-feature path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen import (
    N_END7,
    ConditionHooks,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    compute_feature_counts_np,
    compute_feature_counts_torch,
    compute_feature_vector,
    compute_feature_vector_torch,
    extract_features_from_fastq,
    extract_features_from_rendered,
    feature_vector_from_counts,
    fit_joint_end7_comp_table,
)
from cfdna_gen.genome import COMPLEMENT_LUT, _ASCII_TO_CODE


def test_fastq_fast_features_matches_in_memory_exact(tmp_path):
    genome = PackedGenome.synthetic_human(total_bp=400_000, seed=101)
    profile = FragmentomicsProfile.default_biophysical("nextseq_se75")
    eng = FastCfDNAEngine(genome=genome, profile=profile, backend="cpu")
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)

    res_fq = eng.generate_fastq(
        n_fragments=20_000,
        output_dir=tmp_path,
        sample_id="ff_eq",
        hooks=hooks,
        seed=777,
        write_truth=True,
        enable_latents=False,
        workers=1,
        chunk_size=10_000,
        compress=False,
    )
    from_fq = extract_features_from_fastq(
        res_fq.r1_path,
        res_fq.truth_path,
        max_reads=20_000,
        sort_by_coord=False,
        compute_strand_split=True,
    )
    in_mem = eng.generate_fast_features(
        n_fragments=20_000,
        hooks=hooks,
        seed=777,
        enable_latents=False,
        chunk_size=10_000,
        max_reads=20_000,
        sort_by_coord=False,
        compute_strand_split=True,
    )

    np.testing.assert_allclose(from_fq["feat862"], in_mem["feat862"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(from_fq["feat862_plus"], in_mem["feat862_plus"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(from_fq["feat862_minus"], in_mem["feat862_minus"], atol=0.0, rtol=0.0)
    assert 0.45 < from_fq["plus_strand_frac"] < 0.55


def test_fast_features_ceil_stride_no_tail_truncation():
    """Verify sorted striding spans the full coordinate range without dropping the tail."""
    rng = np.random.default_rng(12)
    n = 1_000
    # First half A-rich (0), second half C-rich (1)
    r1 = np.zeros((n, 50), dtype=np.uint8)
    r1[n // 2 :] = 1
    chrom_ids = np.zeros(n, dtype=np.int32)
    pos0 = np.arange(n, dtype=np.int64) * 10
    # Request max_reads=300: ceil(1000/300)=4 -> selects 250 reads uniformly across [0, 1000)
    out = extract_features_from_rendered(
        r1, chrom_ids=chrom_ids, pos0=pos0, max_reads=300, sort_by_coord=True
    )
    # posbase[0, A=0] and posbase[0, C=1] should both be 0.50 (tail NOT truncated!)
    pb0_a = out["feat862"][256]
    pb0_c = out["feat862"][257]
    assert abs(pb0_a - 0.50) < 0.02
    assert abs(pb0_c - 0.50) < 0.02


def _assert_exact_count_parity(codes: np.ndarray, device: str, label: str) -> None:
    c_np = compute_feature_counts_np(codes, k=50)
    c_gpu = compute_feature_counts_torch(codes, k=50, device=device)
    assert c_gpu["n_valid"] == c_np["n_valid"], f"[{label}] n_valid mismatch"
    assert c_gpu["hp8"] == c_np["hp8"], f"[{label}] hp8 mismatch"
    assert c_gpu["hp12"] == c_np["hp12"], f"[{label}] hp12 mismatch"
    assert c_gpu["dup32_unique"] == c_np["dup32_unique"], f"[{label}] dup32_unique mismatch"
    for key in ("end4", "posbase", "gc_hist", "kmer4", "end_dinuc"):
        assert np.array_equal(c_gpu[key], c_np[key]), f"[{label}] integer count mismatch in {key}"
    v_cpu = compute_feature_vector(codes, k=50)
    v_from_c = feature_vector_from_counts(c_np)
    v_gpu = compute_feature_vector_torch(codes, k=50, device=device)
    np.testing.assert_allclose(v_from_c, v_cpu, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(v_gpu, v_cpu, atol=1e-15, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU parity gate")
def test_gpu_feature_counts_exact_parity_synth_and_cal30():
    """Parity gate: GPU integer feature counts match CPU identically on >=3 synthetic and >=3 CAL_30 samples."""
    device = "cuda:0"
    genome = PackedGenome.synthetic_human(total_bp=500_000, seed=2301)
    profile = FragmentomicsProfile.default_biophysical("nextseq_se75")
    profile.polyg_rate = 0.02
    profile.dup_mean = 0.05
    eng = FastCfDNAEngine(genome=genome, profile=profile, backend="cuda", device=device)
    hooks = ConditionHooks.euploid(fetal_sex="M", fetal_fraction=0.10)

    # 3 distinct synthetic samples (inject synthetic N rows + duplicate rows + all 4 starting bases A/C/G/T)
    for i in range(3):
        res = eng.generate_fragments(30_000, hooks=hooks, seed=2310 + i, enable_latents=False)
        codes = res["r1_codes"][:, :50].copy()
        codes[0, 5] = 4  # N base filtered identically
        codes[10:15] = codes[0:5]
        codes[10, 5] = 2  # explicit exact 32-bp duplicate starting with A/C/G/T
        codes[11] = codes[10]
        _assert_exact_count_parity(codes, device, f"synth_{i}")

    # 3 real CAL_30 samples (strictly CAL_30 split only, never DEV/EVAL) when local cache is mounted
    split_json = Path("/mnt/cc/v2_real_validation/v25_nextseq/presplit_screen_and_split.json")
    if split_json.exists():
        import pysam

        sp = json.loads(split_json.read_text(encoding="utf-8"))
        cal_entries = sp["splits"]["CAL_30"][:3]
        for entry in cal_entries:
            bam_p = Path(entry["bam_path"])
            if not bam_p.exists():
                continue
            buf = []
            with pysam.AlignmentFile(bam_p, "rb", threads=2) as af:
                for r in af.fetch(until_eof=True):
                    if r.is_secondary or r.is_supplementary:
                        continue
                    s = r.query_sequence
                    if s is None or len(s) < 50:
                        continue
                    raw = _ASCII_TO_CODE[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
                    if (not r.is_unmapped) and r.is_reverse:
                        raw = COMPLEMENT_LUT[raw[::-1]]
                    buf.append(raw[:50])
                    if len(buf) >= 25_000:
                        break
            cal_codes = np.asarray(buf, dtype=np.uint8)
            _assert_exact_count_parity(cal_codes, device, f"cal30_{entry['run_accession']}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA fast features test")
def test_cuda_generate_fast_features_matches_fastq_exact(tmp_path):
    """In-memory CUDA generate_fast_features matches CUDA generate_fastq -> FASTQ extractor identically."""
    genome = PackedGenome.synthetic_human(total_bp=500_000, seed=2302)
    profile = FragmentomicsProfile.default_biophysical("nextseq_se75")
    profile.end7_weights = np.linspace(0.5, 2.0, N_END7, dtype=np.float64)
    profile.polyg_rate = 0.01
    profile.unmapped_rate = 0.02
    eng = FastCfDNAEngine(genome=genome, profile=profile, backend="cuda", device="cuda:0")
    hooks = ConditionHooks.euploid(fetal_sex="F", fetal_fraction=0.10)

    res_fq = eng.generate_fastq(
        n_fragments=40_000,
        output_dir=tmp_path,
        sample_id="cuda_ff",
        hooks=hooks,
        seed=2321,
        write_truth=True,
        enable_latents=False,
        chunk_size=20_000,
        compress=False,
    )
    from_fq = extract_features_from_fastq(
        res_fq.r1_path,
        res_fq.truth_path,
        max_reads=10_000,
        sort_by_coord=False,
        compute_strand_split=True,
    )
    in_mem = eng.generate_fast_features(
        n_fragments=40_000,
        hooks=hooks,
        seed=2321,
        enable_latents=False,
        chunk_size=20_000,
        max_reads=10_000,
        sort_by_coord=False,
        compute_strand_split=True,
    )
    assert in_mem["n_unscored_reads"] == 0
    assert in_mem["n_used_500k"] == from_fq["n_used_500k"]
    np.testing.assert_allclose(in_mem["feat862"], from_fq["feat862"], atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(in_mem["feat862_plus"], from_fq["feat862_plus"], atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(in_mem["feat862_minus"], from_fq["feat862_minus"], atol=1e-15, rtol=0.0)
    assert abs(in_mem["dup32_200k_gw"] - from_fq["dup32_200k_gw"]) < 1e-15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU IPF test")
def test_gpu_ipf_matches_cpu_exact():
    """GPU float64 mixture-aware IPF matches CPU IPF to machine precision."""
    rng = np.random.default_rng(2330)
    q0 = rng.exponential(1.0, size=(N_END7, 93))
    q1 = rng.exponential(1.0, size=(N_END7, 93))
    re = rng.exponential(100.0, size=N_END7)
    rc = rng.exponential(1000.0, size=(31, 3))
    w7_c, wc_c, d_c = fit_joint_end7_comp_table(
        re, rc, {"genomic": q0, "repeat": q1}, {"genomic": 0.9, "repeat": 0.1}, n_iters=30, device="cpu"
    )
    w7_g, wc_g, d_g = fit_joint_end7_comp_table(
        re, rc, {"genomic": q0, "repeat": q1}, {"genomic": 0.9, "repeat": 0.1}, n_iters=30, device="cuda:0"
    )
    np.testing.assert_allclose(w7_g, w7_c, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(wc_g, wc_c, atol=1e-12, rtol=1e-12)
    assert abs(d_g["w_max_true"] - d_c["w_max_true"]) < 1e-12

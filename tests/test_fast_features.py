"""Unit tests for the FASTQ-level fast 862-feature path."""

from __future__ import annotations

import numpy as np

from cfdna_gen import (
    ConditionHooks,
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    extract_features_from_fastq,
    extract_features_from_rendered,
)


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

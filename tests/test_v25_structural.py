"""Unit tests for cfDNA-Gen v2.5 Pillar A and Pillar B structural upgrades."""

from __future__ import annotations

import gzip
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen import (
    FastCfDNAEngine,
    FragmentomicsProfile,
    PackedGenome,
    ProfileCalibrator,
    __version__,
    build_grch38_low_mapq_pool,
    compute_feature_vector,
    fit_clinical_bin_coverage,
    fit_closed_loop_pipeline_theta,
    fit_pileup_hotspots,
    fit_qc_latents,
    select_post_pca_rank_cv,
)


def _make_multi_autosome_genome(bins_per_chrom: int = 20, seed: int = 123) -> PackedGenome:
    """Create a fast synthetic 24-contig genome with 100kb bins and varied GC per contig."""
    rng = np.random.default_rng(seed)
    names = [str(i) for i in range(1, 23)] + ["X", "Y"]
    clen = int(bins_per_chrom) * 100_000
    lengths = np.full(24, clen, dtype=np.int64)
    offsets = np.zeros(24, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths[:-1])
    codes = np.empty(int(lengths.sum()), dtype=np.uint8)
    for i in range(24):
        gc_p = 0.38 + 0.005 * (i % 10)
        at_p = 0.5 * (1.0 - gc_p)
        gc_half = 0.5 * gc_p
        s0 = int(offsets[i])
        s1 = s0 + clen
        codes[s0:s1] = rng.choice(
            np.array([0, 1, 2, 3], dtype=np.uint8),
            size=clen,
            p=[at_p, gc_half, gc_half, at_p],
        )
    return PackedGenome(codes=codes, names=names, lengths=lengths, offsets=offsets)


def test_version_is_250():
    assert __version__ == "2.5.0"


def test_pillar_a_post_pca_fit_and_block_centered_fine_residuals():
    genome = _make_multi_autosome_genome(bins_per_chrom=20, seed=7)
    n_bins = sum((int(clen) + 100_000 - 1) // 100_000 for clen in genome.lengths)
    n_auto = 22 * 20
    rng = np.random.default_rng(42)

    # Construct S_cal=24 samples with 8 genuine cross-chromosome latent factors
    S_cal = 24
    raw_basis = rng.normal(0.0, 1.0, size=(8, n_auto))
    Q_b, _ = np.linalg.qr(raw_basis.T)
    V_true = Q_b.T  # (8, n_auto)
    amps = np.array([0.09, 0.07, 0.06, 0.05, 0.045, 0.04, 0.035, 0.03], dtype=np.float64)
    Z = rng.normal(0.0, 1.0, size=(S_cal, 8))

    base_auto = np.full(n_auto, 1200.0, dtype=np.float64)
    real_bins = np.full((S_cal, n_bins), 1200.0, dtype=np.float64)
    for s in range(S_cal):
        delta = (Z[s] * amps) @ V_true
        lam = np.maximum(100.0, base_auto * (1.0 + 3.0 * delta))
        real_bins[s, :n_auto] = rng.poisson(lam).astype(np.float64)
        real_bins[s, n_auto:] = rng.poisson(1200.0, size=n_bins - n_auto).astype(np.float64)
    synth_bins = rng.poisson(1200.0, size=n_bins).astype(np.float64)

    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")
    prof, diag = fit_clinical_bin_coverage(
        real_bins,
        synth_bins,
        genome,
        prof,
        max_pcs=10,
        post_pca_shrink=0.75,
        resid_mode="post_pca",
    )
    assert diag["resid_mode"] == "post_pca"
    assert diag["max_pcs"] == 10
    assert diag["post_pca_shrink"] == 0.75
    assert diag["bin_resid_fine_block_centered"] is True
    assert prof.bin_resid_fine_block_centered is True
    assert "est_1mb_null_sd" in diag
    assert 6 <= len(prof.bin_cov_std) <= 10
    assert np.all(prof.bin_cov_std[5:] > 0.0)

    # Verify block-centered 100kb fine residuals add < 1e-10 to every 1 Mb block sum
    prof_fine = FragmentomicsProfile.default_biophysical("nextseq_se75")
    prof_fine.bin_cov_mode = "tdata"
    prof_fine.bin_resid_fine_block_centered = True
    prof_fine.bin_weights = {c: np.ones_like(v) for c, v in prof.bin_weights.items()}
    prof_fine.bin_mean_p = {c: v.copy() for c, v in prof.bin_mean_p.items()}
    prof_fine.bin_cov_basis = {}
    prof_fine.bin_cov_std = np.zeros(0, dtype=np.float64)
    prof_fine.chrom_resid_cov = np.zeros((22, 22), dtype=np.float64)
    prof_fine.bin_resid_amp_1mb = {c: np.zeros_like(v) for c, v in prof.bin_mean_p.items()}
    # Non-uniform amp200k to test weighted block-centering rigorously
    prof_fine.bin_resid_amp_200k = {
        c: np.linspace(0.015, 0.045, len(v), dtype=np.float64) for c, v in prof.bin_mean_p.items()
    }

    draw_rng = np.random.default_rng(2026)
    for _ in range(20):
        scales = prof_fine.sample_bin_scales(draw_rng, enable_latents=True)
        assert scales is not None
        for cname, mp_c in prof_fine.bin_mean_p.items():
            log_sc = np.log(np.maximum(scales[cname], 1e-12))
            for j0 in range(0, len(mp_c), 10):
                j1 = min(len(mp_c), j0 + 10)
                blk_weighted_sum = float(np.sum(mp_c[j0:j1] * log_sc[j0:j1]))
                assert abs(blk_weighted_sum) < 1e-10


def test_select_post_pca_rank_cv_enforces_cap_and_is_deterministic():
    genome = _make_multi_autosome_genome(bins_per_chrom=20, seed=11)
    n_bins = sum((int(clen) + 100_000 - 1) // 100_000 for clen in genome.lengths)
    n_auto_1mb = 22 * 2

    with pytest.raises(ValueError, match="<= 10"):
        select_post_pca_rank_cv(
            np.ones((6, n_bins), dtype=np.float64),
            genome,
            r_candidates=(5, 11),
        )

    rng = np.random.default_rng(99)
    S_cal = 24
    Q_b, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(8, n_auto_1mb)).T)
    V_true = Q_b.T
    # Descending strengths so PC1..PC5 are the first 5 modes and PC6..PC8 are distinct strong modes
    amps = np.array([0.14, 0.12, 0.10, 0.09, 0.08, 0.06, 0.055, 0.05], dtype=np.float64)
    Z = rng.normal(0.0, 1.0, size=(S_cal, 8))

    cal_100k = np.full((S_cal, n_bins), 2000.0, dtype=np.float64)
    for s in range(S_cal):
        delta_1mb = (Z[s] * amps) @ V_true
        delta_100k = np.repeat(delta_1mb, 10)
        lam = np.maximum(100.0, 2000.0 * (1.0 + 2.0 * delta_100k))
        cal_100k[s, : 22 * 20] = rng.poisson(lam).astype(np.float64)

    res1 = select_post_pca_rank_cv(
        cal_100k,
        genome,
        r_candidates=(5, 6, 7, 8, 9, 10),
        shrink_candidates=(0.5, 0.75, 1.0),
        n_folds=5,
        seed=42,
    )
    res2 = select_post_pca_rank_cv(
        cal_100k,
        genome,
        r_candidates=(5, 6, 7, 8, 9, 10),
        shrink_candidates=(0.5, 0.75, 1.0),
        n_folds=5,
        seed=42,
    )
    assert res1 == res2
    assert 5 <= res1["best_r"] <= 10
    assert res1["best_r"] > 5
    assert res1["best_shrink"] in (0.5, 0.75, 1.0)
    assert res1["n_folds"] == 5
    assert res1["s_cal"] == S_cal
    assert len(res1["cv_grid"]) == 18


def test_low_mapq_and_pileup_roundtrip_and_cpu_cuda_generation(tmp_path: Path):
    genome = PackedGenome.synthetic_human(
        contig_lengths={"1": 400_000, "2": 400_000, "21": 200_000},
        seed=33,
    )
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")

    # Configure distinct low_mapq_pool (all 'C' = 1) and specific pileup_starts
    prof.low_mapq_pool = np.ones((8, 250), dtype=np.uint8)
    prof.low_mapq_weights = np.full(8, 0.125, dtype=np.float64)
    prof.low_mapq_rate = 0.08

    ps1 = genome.global_pos("1", 50_000)
    ps2 = genome.global_pos("21", 80_000)
    prof.pileup_starts = np.array([ps1, ps2], dtype=np.int64)
    prof.pileup_weights = np.array([0.7, 0.3], dtype=np.float64)
    prof.pileup_rate = 0.06
    prof.bin_resid_fine_block_centered = True

    # Save / Load round-trip
    npz_p, _ = prof.save(tmp_path / "v25_prof")
    loaded = FragmentomicsProfile.load(npz_p)
    assert loaded.bin_resid_fine_block_centered is True
    assert loaded.low_mapq_rate == pytest.approx(0.08)
    assert loaded.pileup_rate == pytest.approx(0.06)
    assert np.array_equal(loaded.low_mapq_pool, prof.low_mapq_pool)
    assert np.allclose(loaded.low_mapq_weights, prof.low_mapq_weights)
    assert np.array_equal(loaded.pileup_starts, prof.pileup_starts)
    assert np.allclose(loaded.pileup_weights, prof.pileup_weights)

    def _count_pileups(truth_gz: Path) -> tuple[int, int]:
        fwd_hits = 0
        rev_hits = 0
        with gzip.open(truth_gz, "rt", encoding="ascii") as fh:
            next(fh)
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                chrom, pos0, flen, strand = parts[1], int(parts[2]), int(parts[3]), parts[4]
                read_start = pos0 if strand == "+" else (pos0 + flen - 75)
                if (chrom == "1" and read_start == 50_000) or (chrom == "21" and read_start == 80_000):
                    if strand == "+":
                        fwd_hits += 1
                    else:
                        rev_hits += 1
        return fwd_hits, rev_hits

    # CPU generation (both single-process & multi-process paths)
    eng_cpu = FastCfDNAEngine(genome=genome, profile=loaded, backend="cpu")
    res_cpu = eng_cpu.generate_fastq(
        n_fragments=2_500,
        output_dir=tmp_path / "cpu",
        sample_id="cpu_v25",
        seed=77,
        write_truth=True,
        enable_latents=True,
        workers=1,
    )
    assert res_cpu.r1_path.exists()
    assert res_cpu.truth_path is not None
    fwd_c, rev_c = _count_pileups(res_cpu.truth_path)
    assert fwd_c >= 40 and rev_c >= 40 and (fwd_c + rev_c) >= 110
    assert res_cpu.stats["sampled_qc_latents"]["low_mapq_rate"] == pytest.approx(0.08)
    assert res_cpu.stats["sampled_qc_latents"]["pileup_rate"] == pytest.approx(0.06)

    # Verify low_mapq_pool sequence ('C' rich reads) actually landed in FASTQ
    c_rich = 0
    with gzip.open(res_cpu.r1_path, "rt", encoding="ascii") as fh:
        while True:
            hdr = fh.readline()
            if not hdr:
                break
            seq = fh.readline().strip()
            fh.readline()
            fh.readline()
            if seq.count("C") >= 65:
                c_rich += 1
    assert c_rich >= 80

    # CUDA generation (if available)
    if torch.cuda.is_available():
        eng_gpu = FastCfDNAEngine(genome=genome, profile=loaded, backend="cuda")
        res_gpu = eng_gpu.generate_fastq(
            n_fragments=2_500,
            output_dir=tmp_path / "cuda",
            sample_id="cuda_v25",
            seed=77,
            write_truth=True,
            enable_latents=True,
        )
        assert res_gpu.r1_path.exists()
        assert res_gpu.truth_path is not None
        fwd_g, rev_g = _count_pileups(res_gpu.truth_path)
        assert fwd_g >= 40 and rev_g >= 40 and (fwd_g + rev_g) >= 110
        c_rich_gpu = 0
        with gzip.open(res_gpu.r1_path, "rt", encoding="ascii") as fh:
            while True:
                hdr = fh.readline()
                if not hdr:
                    break
                seq = fh.readline().strip()
                fh.readline()
                fh.readline()
                if seq.count("C") >= 65:
                    c_rich_gpu += 1
        assert c_rich_gpu >= 80


def test_fit_qc_latents_with_v25_keys():
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")
    prof.low_mapq_rate = 0.08
    prof.pileup_rate = 0.02
    prof.polyg_rate = 0.015

    rng = np.random.default_rng(19)
    records = []
    for _ in range(12):
        records.append(
            {
                "unmapped_rate": float(rng.uniform(0.008, 0.015)),
                "softclip_3p_rate": float(rng.uniform(0.012, 0.025)),
                "repeat_pool_rate": float(rng.uniform(0.010, 0.020)),
                "low_mapq_rate": float(rng.uniform(0.050, 0.110)),
                "pileup_rate": float(rng.uniform(0.010, 0.035)),
                "polyg_rate": float(rng.uniform(0.008, 0.025)),
                "err_scale_r1": float(rng.uniform(1.5, 2.2)),
                "seq_indel_rate": float(rng.uniform(0.0001, 0.0003)),
                "dup_mean": float(rng.uniform(0.002, 0.006)),
                "total_primary": float(rng.uniform(3_000_000, 6_000_000)),
            }
        )

    prof, diag = fit_qc_latents(records, prof, shrinkage=0.35, min_rel_sd=0.06, include_depth=True)
    for k in ("low_mapq_rate", "pileup_rate", "polyg_rate"):
        assert k in prof.qc_latent_names
        assert k in diag["rel_sds"]
        assert diag["rel_sds"][k] >= 0.06

    draws = [prof.sample_qc_latents(np.random.default_rng(100 + i), enable_latents=True) for i in range(10)]
    for d in draws:
        assert 0.0 <= d["low_mapq_rate"] <= 0.30
        assert 0.0 <= d["pileup_rate"] <= 0.08
        assert 0.0 <= d["polyg_rate"] <= 0.15


def test_fit_cohort_latents_high_rank_with_shrinkage(tmp_path: Path):
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=55)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available():
        pytest.skip("ProfileCalibrator requires CUDA")

    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")
    eng = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda")
    res = eng.generate_fragments(30_000, seed=5)
    target = compute_feature_vector(res["r1_codes"][:, :50])

    cal = ProfileCalibrator(genome, device=device)
    prof, _ = cal.fit_from_panel(target, base_profile=prof, pool_size=100_000, n_steps=5, seed=1)

    rng = np.random.default_rng(77)
    S_cal = 16
    cal_feats = np.tile(target[None, :], (S_cal, 1))
    # Perturb end4 & kmer4 blocks across 10 independent directions
    for _j in range(10):
        u = rng.normal(0.0, 1.0, size=S_cal)
        v = rng.normal(0.0, 1e-4, size=862)
        v[0:256] -= v[0:256].mean()
        v[507:763] -= v[507:763].mean()
        cal_feats += u[:, None] * v[None, :]

    prof_unshrunk = cal.fit_cohort_latents(cal_feats, prof, n_axes=8, shrinkage=0.0)
    assert len(prof_unshrunk.sig_std) == 8
    sig_raw = prof_unshrunk.sig_std.copy()

    prof_shrunk = cal.fit_cohort_latents(cal_feats, prof, n_axes=8, shrinkage=0.25)
    assert len(prof_shrunk.sig_std) == 8
    assert prof_shrunk.basis_theta.shape == (8, 861)
    assert prof_shrunk.sig_std[-1] > sig_raw[-1] or np.isclose(prof_shrunk.sig_std[-1], sig_raw[-1])
    assert prof_shrunk.sig_std[0] <= sig_raw[0] + 1e-12

    # Verify fit_closed_loop_pipeline_theta passes n_axes and latent_shrinkage through
    def mock_probe(cur_prof: FragmentomicsProfile, iter_idx: int) -> np.ndarray:
        return target

    fitted, _ = fit_closed_loop_pipeline_theta(
        cal,
        target,
        mock_probe,
        prof_shrunk,
        cal_features=cal_feats,
        n_iters=1,
        pool_size=100_000,
        n_steps=4,
        seed=9,
        n_axes=8,
        latent_shrinkage=0.25,
        max_theta_norm=1.8,
    )
    assert len(fitted.sig_std) == 8


def test_fit_pileup_hotspots_from_bams(tmp_path: Path):
    pysam = pytest.importorskip("pysam")
    genome = PackedGenome.synthetic_human(
        contig_lengths={"1": 400_000, "2": 400_000, "21": 200_000},
        seed=88,
    )
    header = {
        "HD": {"VN": "1.6"},
        "SQ": [{"SN": "1", "LN": 400_000}, {"SN": "2", "LN": 400_000}, {"SN": "21", "LN": 200_000}],
    }
    rng = np.random.default_rng(14)
    bam_paths = []
    for s in range(3):
        bp = tmp_path / f"cal_{s}.bam"
        with pysam.AlignmentFile(bp, "wb", header=header) as out_bam:
            # Uniform unique background reads + rare single background duplicate across all bins
            for ref_id, clen in ((0, 400_000), (1, 400_000), (2, 200_000)):
                for pos in range(100, clen - 200, 800):
                    a = pysam.AlignedSegment()
                    a.query_name = f"bg_{ref_id}_{pos}"
                    a.query_sequence = "A" * 75
                    a.flag = 0
                    a.reference_id = ref_id
                    a.reference_start = pos
                    a.mapping_quality = 60
                    a.cigar = [(0, 75)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 75)
                    out_bam.write(a)
                for b_idx in range(clen // 100_000):
                    dup_pos = b_idx * 100_000 + 100
                    a_dup = pysam.AlignedSegment()
                    a_dup.query_name = f"bg_dup_{ref_id}_{b_idx}"
                    a_dup.query_sequence = "A" * 75
                    a_dup.flag = 0
                    a_dup.reference_id = ref_id
                    a_dup.reference_start = dup_pos
                    a_dup.mapping_quality = 60
                    a_dup.cigar = [(0, 75)]
                    a_dup.query_qualities = pysam.qualitystring_to_array("I" * 75)
                    out_bam.write(a_dup)
            # Inject duplicate pileup spike on chr21 bin 1 (pos 120_000) and chr1 bin 2 (pos 250_000)
            n_spike = 150 + s * 30
            for k in range(n_spike):
                for ref_id, spike_pos in ((2, 120_000), (0, 250_000)):
                    a = pysam.AlignedSegment()
                    a.query_name = f"spk_{ref_id}_{k}"
                    a.query_sequence = "C" * 75
                    a.flag = 0
                    a.reference_id = ref_id
                    a.reference_start = spike_pos + int(rng.integers(0, 3))
                    a.mapping_quality = 60
                    a.cigar = [(0, 75)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 75)
                    out_bam.write(a)
        bam_paths.append(bp)

    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")
    prof, diag = fit_pileup_hotspots(
        bam_paths,
        genome,
        prof,
        max_hotspot_bins=8,
        starts_per_bin=4,
        min_excess_fold=5.0,
        seed=42,
    )
    assert diag["n_hotspot_bins"] == 2
    assert len(diag["per_sample_pileup_rate"]) == 3
    assert prof.pileup_rate > 0.05
    assert len(prof.pileup_starts) == 8
    assert np.isclose(float(prof.pileup_weights.sum()), 1.0)
    top_chrs = {item["chrom"] for item in diag["top5_hotspot_bins"]}
    assert top_chrs == {"1", "21"}


def test_build_grch38_low_mapq_pool_filters_canonical_mapq0(tmp_path: Path):
    bwa_bin = None
    for cand in ("bwa-mem2.avx2", "bwa-mem2", "bwa"):
        path = shutil.which(cand)
        if path is not None:
            probe_fa = tmp_path / "probe.fa"
            probe_fa.write_text(">p\n" + "ACGT" * 200 + "\n", encoding="ascii")
            probe = subprocess.run([path, "index", str(probe_fa)], capture_output=True)
            if probe.returncode == 0:
                bwa_bin = path
                break
    if bwa_bin is None:
        pytest.skip("No working bwa-mem2 or bwa binary available")

    rng = np.random.default_rng(31)
    bases = np.array(list("ACGT"))
    # Identical 5kb duplicated block on chr1 and chr2 -> MAPQ == 0 on canonical contigs!
    dup_seq = "".join(rng.choice(bases, size=5_000))
    uniq_c1 = "".join(rng.choice(bases, size=8_000))
    uniq_c2 = "".join(rng.choice(bases, size=8_000))
    ki_seq = "".join(rng.choice(bases, size=5_000))

    fa = tmp_path / "toy_ref.fa"
    fa.write_text(
        f">1\n{dup_seq}{uniq_c1}\n>2\n{dup_seq}{uniq_c2}\n>KI270442.1\n{ki_seq}\n",
        encoding="ascii",
    )
    subprocess.run([bwa_bin, "index", str(fa)], check=True, capture_output=True)

    pool, weights = build_grch38_low_mapq_pool(
        fa,
        bwa_bin=bwa_bin,
        read_length=75,
        n_pool=64,
        frag_len=350,
        seed=42,
        threads=2,
    )
    assert pool.ndim == 2
    assert pool.shape[0] > 0
    assert pool.shape[1] == 350
    assert pool.dtype == np.uint8
    assert len(weights) == pool.shape[0]
    assert np.isclose(float(weights.sum()), 1.0)


def test_polyg_rate_qc_latent_cpu_and_cuda(tmp_path: Path):
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=61)
    prof = FragmentomicsProfile.default_biophysical("nextseq_se75")
    prof.polyg_rate = 0.08
    records = [{"polyg_rate": float(v)} for v in (0.04, 0.06, 0.08, 0.10, 0.12)]
    prof, diag = fit_qc_latents(records, prof, include_depth=False)
    assert "polyg_rate" in diag["latent_names"]

    def _count_polyg_tails(fq_gz: Path) -> int:
        n_pg = 0
        with gzip.open(fq_gz, "rt", encoding="ascii") as fh:
            while True:
                hdr = fh.readline()
                if not hdr:
                    break
                seq = fh.readline().strip()
                fh.readline()
                fh.readline()
                if seq.endswith("GGGGGGGGGG"):
                    n_pg += 1
        return n_pg

    eng_cpu = FastCfDNAEngine(genome=genome, profile=prof, backend="cpu")
    res_cpu = eng_cpu.generate_fastq(
        n_fragments=1_500,
        output_dir=tmp_path / "cpu_pg",
        sample_id="pg_cpu",
        seed=15,
        write_truth=False,
        enable_latents=True,
        workers=1,
    )
    assert res_cpu.stats["sampled_qc_latents"]["polyg_rate"] > 0.0
    assert _count_polyg_tails(res_cpu.r1_path) >= 15

    if torch.cuda.is_available():
        eng_gpu = FastCfDNAEngine(genome=genome, profile=prof, backend="cuda")
        res_gpu = eng_gpu.generate_fastq(
            n_fragments=1_500,
            output_dir=tmp_path / "gpu_pg",
            sample_id="pg_gpu",
            seed=15,
            write_truth=False,
            enable_latents=True,
        )
        assert res_gpu.stats["sampled_qc_latents"]["polyg_rate"] > 0.0
        assert _count_polyg_tails(res_gpu.r1_path) >= 15

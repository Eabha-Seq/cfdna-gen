"""Comprehensive unit & integration tests for the Transplant dd-cfDNA domain.

Covers:
1. Curated 1,000-SNP GRCh38 gnomAD v4.1 panel invariants & manifest integrity.
2. Diploid donor/recipient genotype simulation & exact Mendelian IBD ratios
   (unrelated, parent_child, full_sibling).
3. Deterministic vectorized GPU/CPU ``searchsorted`` SNP overlay (phasing,
   multi-SNP reads, N preservation, quality score integrity, CPU/CUDA parity).
4. Targeted hybrid-capture enrichment, off-target background, and dispersion.
5. Organ-specific fragmentomics presets (Kidney, Heart, Liver) and exact
   realized dd-cfDNA fractions across 0.00%..10.0%.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cfdna_gen.core.capture import CaptureConfig, TargetedCaptureSampler
from cfdna_gen.core.genome import COMPLEMENT_LUT, PackedGenome
from cfdna_gen.core.overlays.snp import (
    DiploidSNPOverlay,
    DiploidSNPTable,
    apply_diploid_snps_np,
    apply_diploid_snps_torch,
    apply_paired_snp_overlay_np,
    apply_paired_snp_overlay_torch,
)
from cfdna_gen.domains.transplant import (
    HLA_CHROM,
    HLA_EXCLUDE_END,
    HLA_EXCLUDE_START,
    ORGAN_PRESETS,
    get_organ_preset,
    load_default_snp_panel,
    make_transplant_contributors,
    make_transplant_generator,
    project_panel_to_genome,
    simulate_donor_recipient_genotypes,
    theoretical_ibd_fractions,
)


def _mini_genome(seed: int = 77) -> PackedGenome:
    return PackedGenome.synthetic_human(
        contig_lengths={
            "1": 250_000,
            "2": 220_000,
            "6": 200_000,
            "21": 180_000,
            "22": 180_000,
            "X": 180_000,
            "Y": 120_000,
        },
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 1. Curated 1,000-SNP GRCh38 Panel & Manifest Integrity
# ---------------------------------------------------------------------------


def test_curated_1k_snp_panel_invariants():
    panel = load_default_snp_panel()
    assert len(panel) == 1_000

    # All 22 autosomes present, no X/Y/MT
    chrom_set = set(panel.chroms)
    assert chrom_set == {str(i) for i in range(1, 23)}

    # Strictly biallelic ACGT, valid rsIDs, MAF strictly in [0.40, 0.50]
    for loc in panel.loci:
        assert loc.ref in {"A", "C", "G", "T"}
        assert loc.alt in {"A", "C", "G", "T"}
        assert loc.ref != loc.alt
        assert loc.rsid.startswith("rs")
        assert 0.40 <= loc.maf <= 0.50
        assert abs(loc.maf - min(loc.af, 1.0 - loc.af)) < 1e-5
        assert loc.an >= 100_000
        # Zero overlap with HLA / MHC exclusion window on chr6
        if loc.chrom == HLA_CHROM:
            assert not (HLA_EXCLUDE_START <= loc.pos0 < HLA_EXCLUDE_END)

    # Inter-SNP spacing >= 50 kb everywhere
    assert panel.min_spacing_bp() >= 50_000

    # Manifest SHA-256 & content SHA-256 verify against file on disk
    from cfdna_gen.domains.transplant.panel import default_panel_dir

    pdir = default_panel_dir()
    tsv_gz = pdir / "snps_grch38_1k.tsv.gz"
    man_file = pdir / "manifest.json"
    assert tsv_gz.is_file() and man_file.is_file()
    man = json.loads(man_file.read_text(encoding="utf-8"))
    raw_gz = tsv_gz.read_bytes()
    assert man["n_snps"] == 1_000
    assert man["panel_sha256"] == hashlib.sha256(raw_gz).hexdigest()
    assert man["panel_content_sha256"] == hashlib.sha256(gzip.decompress(raw_gz)).hexdigest()
    assert man["min_spacing_bp_observed"] >= 50_000


def test_project_panel_to_synthetic_genome():
    panel = load_default_snp_panel()
    genome = _mini_genome(seed=31)
    proj = project_panel_to_genome(panel, genome)
    assert len(proj) == len(panel) == 1_000
    assert proj.fits_genome(genome, margin_bp=550)
    matched, total = proj.verify_reference_alleles(genome)
    assert matched == total == 1_000
    # Population AFs preserved exactly
    assert np.allclose(sorted(proj.af), sorted(panel.af))


# ---------------------------------------------------------------------------
# 2. Diploid Genotypes & Exact Mendelian IBD Model
# ---------------------------------------------------------------------------


def test_mendelian_ibd_ratios_and_constraints():
    # Large marker count for tight statistical verification of exact Mendelian ratios
    rng = np.random.default_rng(123)
    af = rng.uniform(0.40, 0.50, size=20_000)

    # 1. Unrelated: 100% IBD=0, HWE genotype proportions, ~12.5% opposite homozygotes
    g_unrel = simulate_donor_recipient_genotypes(af, relatedness="unrelated", seed=42)
    g_unrel2 = simulate_donor_recipient_genotypes(af, relatedness="unrelated", seed=42)
    assert np.array_equal(g_unrel.recipient_gt, g_unrel2.recipient_gt)
    assert np.array_equal(g_unrel.donor_gt, g_unrel2.donor_gt)
    ibd_u = g_unrel.ibd_fractions()
    assert ibd_u == theoretical_ibd_fractions("unrelated")
    # Mean p ~ 0.45 -> E[hom_ref] = (0.55)^2 ~ 0.303, E[het] = 2*0.45*0.55 ~ 0.495, E[hom_alt] ~ 0.203
    assert 0.47 <= float(np.mean(g_unrel.recipient_gt == 1)) <= 0.52
    assert 0.10 <= float(np.mean(g_unrel.opposite_hom_mask)) <= 0.15

    # 2. Parent-child: EXACT 100% IBD=1 at every single locus, ZERO opposite homozygotes!
    g_pc = simulate_donor_recipient_genotypes(af, relatedness="parent_child", seed=42)
    ibd_pc = g_pc.ibd_fractions()
    assert ibd_pc == theoretical_ibd_fractions("parent_child")
    assert np.all(g_pc.ibd_state == 1)
    assert int(np.count_nonzero(g_pc.opposite_hom_mask)) == 0
    # At recipient homozygous sites, donor carries exactly 1 non-recipient allele with prob ~p (or 1-p)
    # -> informative hom rate is ~0.25 vs ~0.37 for unrelated
    assert 0.22 <= float(np.mean(g_pc.informative_hom_mask)) <= 0.28

    # 3. Full sibling: EXACT Mendelian 25% IBD=0, 50% IBD=1, 25% IBD=2
    g_sib = simulate_donor_recipient_genotypes(af, relatedness="full_sibling", seed=42)
    ibd_s = g_sib.ibd_fractions()
    theo_s = theoretical_ibd_fractions("full_sibling")
    assert ibd_s["ibd0"] == pytest.approx(theo_s["ibd0"], abs=0.015)
    assert ibd_s["ibd1"] == pytest.approx(theo_s["ibd1"], abs=0.015)
    assert ibd_s["ibd2"] == pytest.approx(theo_s["ibd2"], abs=0.015)
    # Whenever IBD == 2, recipient and donor genotypes are 100% identical!
    ibd2_mask = g_sib.ibd_state == 2
    assert np.array_equal(g_sib.recipient_gt[ibd2_mask], g_sib.donor_gt[ibd2_mask])
    # Whenever IBD >= 1, opposite homozygotes are IMPOSSIBLE!
    ibd_ge1 = g_sib.ibd_state >= 1
    assert not np.any(g_sib.opposite_hom_mask[ibd_ge1])
    # Whenever IBD == 0, opposite homozygotes occur at ~12.5% (same as unrelated)
    ibd0_mask = g_sib.ibd_state == 0
    assert 0.10 <= float(np.mean(g_sib.opposite_hom_mask[ibd0_mask])) <= 0.15

    with pytest.raises(ValueError, match="Unsupported relatedness"):
        simulate_donor_recipient_genotypes(af[:10], relatedness="cousin", seed=1)


# ---------------------------------------------------------------------------
# 3. GPU / CPU Vectorized searchsorted SNP Overlay (Phasing & Parity)
# ---------------------------------------------------------------------------


def test_snp_overlay_phasing_multi_snp_n_preservation_and_gpu_parity():
    # Construct synthetic reads spanning 3 closely spaced SNPs on one fragment:
    # SNP 0 @ pos 1000: 0/0 (A, A) -> forces A even if read currently had C
    # SNP 1 @ pos 1040: 0/1 (C, T) -> hap0=C(1), hap1=T(3)
    # SNP 2 @ pos 1110: 1/1 (G, G) -> forces G on both haplotypes
    table = DiploidSNPTable(
        gpos=np.array([1000, 1040, 1110], dtype=np.int64),
        hap0=np.array([0, 1, 2], dtype=np.uint8),
        hap1=np.array([0, 3, 2], dtype=np.uint8),
    )

    n = 64
    rl = 150
    rng = np.random.default_rng(99)
    # Fragment starts in [980, 1000], length 160 -> BOTH left [gp, gp+150) and right [gp+10, gp+160)
    # overlap SNP 1 (1040) and SNP 2 (1110)!
    frag_gpos = rng.integers(980, 1001, size=n, dtype=np.int64)
    frag_len = np.full(n, 160, dtype=np.int64)
    strand_bits = np.arange(n, dtype=np.int64)  # alternating hap0 (even) / hap1 (odd)

    left_in = np.full((n, rl), 1, dtype=np.uint8)   # baseline C
    right_in = np.full((n, rl), 2, dtype=np.uint8)  # baseline G (complement of C)
    # Plant an N (code 4) at SNP 0 on read 0 to verify N preservation
    off_s0_r0 = int(1000 - frag_gpos[0])
    left_in[0, off_s0_r0] = 4

    l_cpu, r_cpu = apply_paired_snp_overlay_np(
        left_in, right_in, frag_gpos, frag_len, strand_bits, table, total_genome_len=10_000
    )

    # Check N preserved on read 0
    assert int(l_cpu[0, off_s0_r0]) == 4

    # Check exact alleles & 100% read-pair phasing on every fragment
    for i in range(n):
        hap = int(strand_bits[i] & 1)
        gp = int(frag_gpos[i])
        rp = gp + int(frag_len[i]) - 1
        # SNP 0 (1000): 0/0 -> A (0) on left (except read 0 N)
        j0 = 1000 - gp
        if i > 0:
            assert int(l_cpu[i, j0]) == 0
        # SNP 1 (1040): 0/1 -> hap0=C(1), hap1=T(3) on left AND exact complement on right!
        exp1 = 1 if hap == 0 else 3
        jl1 = 1040 - gp
        jr1 = rp - 1040
        assert int(l_cpu[i, jl1]) == exp1
        assert int(r_cpu[i, jr1]) == int(COMPLEMENT_LUT[exp1])
        # SNP 2 (1110): 1/1 -> G(2) on left, C(1) on right
        jl2 = 1110 - gp
        jr2 = rp - 1110
        assert int(l_cpu[i, jl2]) == 2
        assert int(r_cpu[i, jr2]) == int(COMPLEMENT_LUT[2])

    # Bit-exact parity between CPU NumPy and PyTorch (CPU + CUDA if available)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_name in devices:
        dev = torch.device(dev_name)
        l_t = torch.from_numpy(left_in).to(dev)
        r_t = torch.from_numpy(right_in).to(dev)
        gp_t = torch.from_numpy(frag_gpos).to(dev)
        fl_t = torch.from_numpy(frag_len).to(dev)
        sb_t = torch.from_numpy(strand_bits).to(dev)
        sg_t = torch.from_numpy(table.gpos).to(dev)
        h0_t = torch.from_numpy(table.hap0).to(dev)
        h1_t = torch.from_numpy(table.hap1).to(dev)

        l_out_t, r_out_t = apply_paired_snp_overlay_torch(
            l_t, r_t, gp_t, fl_t, sb_t, sg_t, h0_t, h1_t, total_genome_len=10_000
        )
        assert np.array_equal(l_out_t.cpu().numpy(), l_cpu)
        assert np.array_equal(r_out_t.cpu().numpy(), r_cpu)

        # Also test standalone single-end vector is_forward mask parity
        st_bool = (strand_bits & 2) == 0
        p5_mix = np.where(st_bool, frag_gpos, frag_gpos + frag_len - 1)
        mix_np = apply_diploid_snps_np(
            left_in, p5_mix, st_bool, strand_bits & 1, table.gpos, table.hap0, table.hap1, fragment_lengths=frag_len
        )
        mix_t = apply_diploid_snps_torch(
            l_t,
            torch.from_numpy(p5_mix).to(dev),
            torch.from_numpy(st_bool).to(dev),
            (sb_t & 1),
            sg_t,
            h0_t,
            h1_t,
            fragment_lengths=fl_t,
        )
        assert np.array_equal(mix_t.cpu().numpy(), mix_np)

    # Also verify DiploidSNPOverlay ContributorOverlayHook callable interface on CPU & CUDA
    mini_g = _mini_genome(seed=7)
    for dev_spec in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        ov = DiploidSNPOverlay(table, mini_g, device=dev_spec)
        cidx, starts = mini_g.locate(frag_gpos)
        ctx_l = {
            "contributor": "donor",
            "role": "donor",
            "chrom_indices": cidx,
            "starts": starts,
            "fragment_lengths": frag_len,
            "strand_bits": strand_bits,
            "end": "left",
        }
        ctx_r = {**ctx_l, "end": "right"}
        assert np.array_equal(ov(left_in, ctx_l), l_cpu)
        assert np.array_equal(ov(right_in, ctx_r), r_cpu)


# ---------------------------------------------------------------------------
# 4. Targeted Bait-Capture Sampler (On-Target Enrichment + Dispersion)
# ---------------------------------------------------------------------------


def test_targeted_capture_enrichment_dispersion_and_gpu_sampler():
    genome = _mini_genome(seed=55)
    panel = project_panel_to_genome(load_default_snp_panel(), genome)

    cfg = CaptureConfig(on_target_rate=0.80, dispersion_cv=0.30)
    sampler = TargetedCaptureSampler.from_snp_sites(
        chroms=panel.chroms,
        pos0s=panel.pos0,
        names=panel.snp_ids,
        config=cfg,
        seed=101,
    )
    assert float(sampler.efficiencies.mean()) == pytest.approx(1.0, abs=1e-6)
    emp_cv = float(sampler.efficiencies.std(ddof=1) / sampler.efficiencies.mean())
    assert 0.22 <= emp_cv <= 0.38

    dosages, summary = sampler.build_regional_dosages(genome, chrom_factors={"X": 1.0, "Y": 0.0})
    assert summary["n_targets_resolved"] == 1_000
    assert summary["analytical_on_target_rate"] == pytest.approx(0.80, abs=1e-6)
    assert len(dosages) == 1_000

    # Direct CPU sampler
    rng = np.random.default_rng(7)
    gpos, is_on, tidx = sampler.sample_positions_np(genome, 20_000, rng)
    assert 0.78 <= float(is_on.mean()) <= 0.82
    assert np.all(tidx[~is_on] == -1)
    assert np.all(tidx[is_on] >= 0)
    metrics = sampler.compute_capture_metrics(genome, gpos, np.full(20_000, 155, dtype=np.int64))
    # On a compact ~1.3 Mb test genome with 1,000 targets, off-target fragments also have
    # non-trivial geometric overlap (~26% of genome) with padded [c-100, c+100] bait windows.
    expected_geo = 0.80 + 0.20 * min(1.0, (1_000 * (2 * cfg.eval_pad_bp + 155)) / genome.total_length)
    assert abs(metrics["on_target_rate"] - expected_geo) < 0.03
    assert metrics["mean_target_depth"] > 12.0

    # Direct GPU / Torch sampler
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen_t = torch.Generator(device=dev).manual_seed(7)
    gp_t, on_t, ti_t = sampler.sample_positions_torch(genome, 10_000, dev, generator=gen_t)
    assert gp_t.shape == (10_000,)
    assert 0.77 <= float(on_t.float().mean().item()) <= 0.83
    assert bool((ti_t[~on_t] == -1).all().item())


# ---------------------------------------------------------------------------
# 5. Organ Fragmentomics (Kidney, Heart, Liver) & Exact Realized dd-cfDNA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("organ", ["kidney", "heart", "liver"])
def test_organ_presets_fragmentomics_and_contributors(organ: str):
    preset = get_organ_preset(organ)
    assert 165.0 <= preset.recipient_mode_bp <= 169.0
    assert 135.0 <= preset.donor_mode_bp <= 145.0
    assert preset.donor_mode_bp < preset.recipient_mode_bp - 15.0

    contribs = make_transplant_contributors(0.025, organ=organ)
    assert len(contribs) == 2
    assert contribs[0].name == "recipient" and contribs[0].fraction == pytest.approx(0.975)
    assert contribs[1].name == "donor" and contribs[1].fraction == pytest.approx(0.025)
    assert contribs[0].length_weights is not None and contribs[1].length_weights is not None
    lv = np.arange(50, 521, dtype=np.int32)
    rec_peak = int(lv[int(np.argmax(contribs[0].length_weights))])
    don_peak = int(lv[int(np.argmax(contribs[1].length_weights))])
    assert 164 <= rec_peak <= 170
    assert 135 <= don_peak <= 147
    assert don_peak < rec_peak - 15


def test_organ_peak_ordering():
    # Heart (~138) < Kidney (~142) < Liver (~145) < Recipient (~167)
    assert ORGAN_PRESETS["heart"].donor_mode_bp < ORGAN_PRESETS["kidney"].donor_mode_bp
    assert ORGAN_PRESETS["kidney"].donor_mode_bp < ORGAN_PRESETS["liver"].donor_mode_bp
    assert ORGAN_PRESETS["liver"].donor_mode_bp < ORGAN_PRESETS["liver"].recipient_mode_bp


@pytest.mark.parametrize("dd_frac", [0.0000, 0.0015, 0.0050, 0.0100, 0.0300, 0.1000])
def test_exact_realized_dd_cfdna_fraction_and_shortening(dd_frac: float):
    with make_transplant_generator(synthetic=True, backend="cpu", synthetic_total_bp=8_000_000) as gen:
        n_frags = 4_000
        res = gen.generate_fragments(
            dd_cfdna_fraction=dd_frac,
            organ="kidney",
            relatedness="unrelated",
            n_fragments=n_frags,
            seed=2026,
        )
        names = np.array(res["contributor_names"])
        n_don = int(np.count_nonzero(names == "donor"))
        expected_don = int(round(n_frags * dd_frac))
        assert n_don == expected_don
        assert (n_don / n_frags) == pytest.approx(dd_frac, abs=1.0 / n_frags)

        # On-target rate matches capture config (~0.80)
        assert 0.72 <= res["capture_qc"]["on_target_rate"] <= 0.88

        # Donor fragments are meaningfully shorter than recipient fragments when donor count >= 20
        if n_don >= 20:
            lens = res["lengths"]
            rec_mean = float(lens[names == "recipient"].mean())
            don_mean = float(lens[names == "donor"].mean())
            assert rec_mean - don_mean >= 10.0


def test_transplant_generator_fastq_cpu_and_cuda_quality_and_determinism(tmp_path: Path):
    backends = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for backend in backends:
        with make_transplant_generator(
            synthetic=True, backend=backend, synthetic_total_bp=8_000_000
        ) as gen:
            r_a = gen.generate_fastq(
                tmp_path / f"{backend}_a",
                sample_id="TB1-TEST",
                dd_cfdna_fraction=0.03,
                organ="heart",
                relatedness="full_sibling",
                n_fragments=1_000,
                seed=1337,
            )
            r_b = gen.generate_fastq(
                tmp_path / f"{backend}_b",
                sample_id="TB1-TEST",
                dd_cfdna_fraction=0.03,
                organ="heart",
                relatedness="full_sibling",
                n_fragments=1_000,
                seed=1337,
            )
            assert r_a["realized_dd_cfdna_fraction"] == pytest.approx(0.03, abs=1e-4)
            assert Path(r_a["r1_path"]).read_bytes() == Path(r_b["r1_path"]).read_bytes()
            assert Path(r_a["r2_path"]).read_bytes() == Path(r_b["r2_path"]).read_bytes()

            # Verify valid FASTQ quality strings & exact read length (150 bp)
            with gzip.open(r_a["r1_path"], "rt", encoding="ascii") as fh:
                for _ in range(50):
                    hdr = fh.readline().strip()
                    seq = fh.readline().strip()
                    plus = fh.readline().strip()
                    qual = fh.readline().strip()
                    assert hdr.startswith("@LH001:")
                    assert len(seq) == 150 and len(qual) == 150
                    assert plus == "+"
                    # Phred+33 ASCII codes in valid printable range [33, 75]
                    q_arr = np.frombuffer(qual.encode("ascii"), dtype=np.uint8)
                    assert int(q_arr.min()) >= 33 and int(q_arr.max()) <= 75

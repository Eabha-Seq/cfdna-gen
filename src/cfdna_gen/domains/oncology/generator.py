"""Oncology ctDNA / MRD duplex UMI sequencing generator built on Wave 0 core.

Integrates:
  - Wave 0 ``FastCfDNAEngine`` length ladders, 5'-end cleavage motif weights,
    diploid patient germline haplotypes (``SampleHaplotypeTable``), and
    ``DeterministicGzipStreamWriter`` (RFC 1952 byte-identical FASTQ.GZ).
  - 3-contributor plasma mixture (``normal_hematopoietic`` ~167 bp,
    ``tumor_ctdna`` ~145 bp, ``chip_hematopoietic`` ~167 bp).
  - Pre-PCR somatic & CHIP SNV / 1-30 bp indel overlay (``core/overlays/somatic.py``).
  - Calibrated pre-PCR DNA damage floor: 8-oxoG (``G>T``/``C>A``), end-enriched
    cytosine deamination (``C>T``/``G>A``), and SEQC2 duplex floor (``core/damage.py``).
  - Paired inline duplex UMI tagging (``4M2S+T``, ``fgbio --strategy=Paired`` compatible),
    strand-asymmetric PCR families, and strand-specific PCR errors (``core/umi.py``).
  - Coupled Illumina NovaSeq PE150 Phred quality curves & Q-coupled SBS sequencing errors.
  - Opaque Illumina-like FASTQ headers (``@LH001:1:1101:000000000``) with zero label leaks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cfdna_gen._version import __version__
from cfdna_gen.core.damage import DamageConfig, DamageStats, apply_pre_pcr_damage
from cfdna_gen.core.engine import FastCfDNAEngine
from cfdna_gen.core.fastq_writer import DeterministicGzipStreamWriter
from cfdna_gen.core.genome import CODE_TO_ASCII, PackedGenome
from cfdna_gen.core.haplotypes import (
    _TI_LUT_NP,
    _TV1_LUT_NP,
    _TV2_LUT_NP,
    SampleHaplotypeTable,
    apply_copy_snps_window_np,
)
from cfdna_gen.core.overlays.somatic import (
    SomaticInjectionResult,
    SomaticVariant,
    inject_somatic_variants_molecules,
)
from cfdna_gen.core.profile import FragmentomicsProfile
from cfdna_gen.core.umi import (
    DuplexExpansionResult,
    DuplexUMIConfig,
    decode_umi_array,
    expand_duplex_pcr_reads,
)
from cfdna_gen.domains.oncology.panels import (
    OncologyPanel,
    PanelRegion,
    adapt_panel_to_genome,
    build_synthetic_panel_genome,
    load_chip_confounders_yaml,
    load_mrd_panel_bed,
    load_somatic_variants_tsv,
)
from cfdna_gen.domains.oncology.profiles import (
    CONTRIB_CHIP,
    CONTRIB_NORMAL,
    CONTRIB_TUMOR,
    OncologyMixtureConfig,
    build_oncology_hooks,
    make_oncology_profile,
)

ENGINE_NAME = "FastCfDNAEngine+OncologyDuplexMRD"
ENGINE_VERSION = __version__


@dataclass
class OncologySampleResult:
    """Artifacts and telemetry returned by :meth:`OncologyMRDGenerator.generate_fastq`."""

    sample_id: str
    r1_path: Path
    r2_path: Path
    truth_path: Path
    metadata_path: Path
    r1_sha256: str
    r2_sha256: str
    r1_content_sha256: str
    r2_content_sha256: str
    n_molecules: int
    n_read_pairs: int
    metadata: dict[str, Any]


def _length_summary(lengths: np.ndarray) -> dict[str, float | int | None]:
    if lengths.size == 0:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "mode_peak_bp": None,
            "frac_lt_150bp": None,
        }
    vals, counts = np.unique(lengths, return_counts=True)
    mode_bp = int(vals[int(np.argmax(counts))])
    return {
        "n": int(lengths.size),
        "mean": round(float(lengths.mean()), 2),
        "sd": round(float(lengths.std(ddof=1)), 2) if lengths.size > 1 else 0.0,
        "median": round(float(np.median(lengths)), 1),
        "mode_peak_bp": mode_bp,
        "frac_lt_150bp": round(float(np.mean(lengths < 150)), 4),
    }


def _sample_panel_molecules_for_contributor(
    *,
    n_target: int,
    regions: Sequence[PanelRegion],
    genome: PackedGenome,
    lv: np.ndarray,
    lcdf: np.ndarray,
    w_end4_lut: np.ndarray,
    rng: np.random.Generator,
    stratified_regions: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n_target`` cfDNA molecules overlapping ``regions`` with end-motif weighting.

    Returns ``(gpos, frag_len, region_indices)`` where every fragment ``[gpos, gpos + frag_len)``
    overlaps its assigned capture bait region with staggered biophysical breakpoints weighted
    by DNASE1L3/DFFB 5' 4-mer cleavage preferences (``w_end4_lut``).
    """
    if n_target <= 0 or not regions:
        z = np.empty(0, dtype=np.int64)
        return z, z, np.empty(0, dtype=np.int32)

    n_reg = len(regions)
    reg_g_starts = np.array(
        [genome.global_pos(r.chrom, r.start) for r in regions], dtype=np.int64
    )
    reg_lens = np.array([r.length for r in regions], dtype=np.int64)
    reg_g_ends = reg_g_starts + reg_lens
    reg_c_offs = np.array([genome.contig_offset(r.chrom) for r in regions], dtype=np.int64)
    reg_c_ends = reg_c_offs + np.array([genome.contig_length(r.chrom) for r in regions], dtype=np.int64)

    if stratified_regions:
        # Allocate target molecules proportionally to bait region length (uniform capture depth)
        weights = reg_lens.astype(np.float64) / float(reg_lens.sum())
        raw_expected = weights * float(n_target)
        counts = np.floor(raw_expected).astype(np.int64)
        rem = int(n_target - int(counts.sum()))
        if rem > 0:
            frac = raw_expected - counts
            f_sum = float(frac.sum())
            if f_sum > 1e-12:
                extra_idx = rng.choice(n_reg, size=rem, replace=False, p=frac / f_sum)
            else:
                extra_idx = rng.choice(n_reg, size=rem, replace=False)
            counts[extra_idx] += 1
        reg_ids = np.repeat(np.arange(n_reg, dtype=np.int32), counts)
        rng.shuffle(reg_ids)
    else:
        probs = reg_lens.astype(np.float64) / float(reg_lens.sum())
        reg_ids = rng.choice(n_reg, size=n_target, replace=True, p=probs).astype(np.int32)

    codes = genome.codes
    gpos_out = np.empty(n_target, dtype=np.int64)
    fl_out = np.empty(n_target, dtype=np.int64)

    # Oversample by 3x and accept with DNASE1L3 5' 4-mer end-motif preference LUT
    # (falls back cleanly only if a tiny region hits low weight, keeping exact region counts).
    need = np.arange(n_target, dtype=np.int64)
    for _attempt in range(12):
        k = len(need)
        if k == 0:
            break
        r_idx = reg_ids[need]
        fl_c = lv[np.minimum(np.searchsorted(lcdf, rng.random(k)), len(lv) - 1)].astype(np.int64)
        # Hybrid-capture bait pull-down profile: 120-bp RNA capture probes centered on each
        # target exon pull down cfDNA fragments whose midpoints concentrate around the bait
        # center (Gaussian sigma ~ reg_len / 5 clipped to [reg_start, reg_end)), giving
        # realistic staggered endpoints while concentrating coverage across hotspot codons.
        reg_centers = reg_g_starts[r_idx] + (reg_lens[r_idx] // 2)
        bait_sigma = np.maximum(20.0, reg_lens[r_idx].astype(np.float64) * 0.22)
        mid = np.rint(reg_centers + rng.normal(0.0, 1.0, size=k) * bait_sigma).astype(np.int64)
        mid = np.clip(mid, reg_g_starts[r_idx], reg_g_ends[r_idx] - 1)
        gs = mid - (fl_c // 2)
        min_gs = np.maximum(reg_c_offs[r_idx] + 4, reg_g_starts[r_idx] - fl_c + 16)
        max_gs = np.minimum(reg_c_ends[r_idx] - fl_c - 4, reg_g_ends[r_idx] - 16)
        gs = np.clip(gs, min_gs, np.maximum(min_gs, max_gs))

        # Evaluate 5' 4-mer end-motif acceptance probability
        b0 = codes[gs]
        b1 = codes[gs + 1]
        b2 = codes[gs + 2]
        b3 = codes[gs + 3]
        valid = (b0 < 4) & (b1 < 4) & (b2 < 4) & (b3 < 4)
        k4 = (
            (np.minimum(b0, 3).astype(np.int32) << 6)
            | (np.minimum(b1, 3).astype(np.int32) << 4)
            | (np.minimum(b2, 3).astype(np.int32) << 2)
            | np.minimum(b3, 3).astype(np.int32)
        )
        acc = valid & (rng.random(k) < w_end4_lut[k4])
        if np.any(acc):
            hit = need[acc]
            gpos_out[hit] = gs[acc]
            fl_out[hit] = fl_c[acc]
            need = need[~acc]

    if len(need) > 0:
        r_idx = reg_ids[need]
        fl_c = lv[np.minimum(np.searchsorted(lcdf, rng.random(len(need))), len(lv) - 1)].astype(np.int64)
        reg_centers = reg_g_starts[r_idx] + (reg_lens[r_idx] // 2)
        bait_sigma = np.maximum(20.0, reg_lens[r_idx].astype(np.float64) * 0.22)
        mid = np.rint(reg_centers + rng.normal(0.0, 1.0, size=len(need)) * bait_sigma).astype(np.int64)
        mid = np.clip(mid, reg_g_starts[r_idx], reg_g_ends[r_idx] - 1)
        gs = mid - (fl_c // 2)
        min_gs = np.maximum(reg_c_offs[r_idx] + 4, reg_g_starts[r_idx] - fl_c + 16)
        max_gs = np.minimum(reg_c_ends[r_idx] - fl_c - 4, reg_g_ends[r_idx] - 16)
        gpos_out[need] = np.clip(gs, min_gs, np.maximum(min_gs, max_gs))
        fl_out[need] = fl_c

    return gpos_out, fl_out, reg_ids


def _simulate_q_and_sbs_errors(
    codes: np.ndarray,
    q_mean: np.ndarray,
    *,
    prefix_len: int,
    err_scale: float,
    transition_prob: float,
    q_noise_std: float,
    q_ar1_rho: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate AR(1) Phred+33 qualities and strictly Q-coupled Illumina SBS substitution errors.

    Errors are applied on template bases ``[prefix_len:]`` (preserving UMI/spacer cleanly unless
    ``DuplexUMIConfig.umi_seq_error_rate > 0`` handled UMI errors during tagging).
    """
    n, rl = codes.shape
    if n == 0:
        return codes, np.empty((0, rl), dtype=np.uint8), 0

    out = codes.copy()
    # Vectorized AR(1) Phred quality profile per read (fast float32)
    q_curve = np.asarray(q_mean[:rl], dtype=np.float32)
    if len(q_curve) < rl:
        q_curve = np.pad(q_curve, (0, rl - len(q_curve)), mode="edge")

    noise = rng.normal(0.0, float(q_noise_std), size=(n, rl)).astype(np.float32)
    rho = np.float32(q_ar1_rho)
    scale_innov = np.float32(np.sqrt(max(0.0, 1.0 - float(rho) ** 2)))
    ar = np.empty_like(noise)
    ar[:, 0] = noise[:, 0]
    for j in range(1, rl):
        ar[:, j] = rho * ar[:, j - 1] + scale_innov * noise[:, j]

    q_vals = np.clip(np.rint(q_curve[None, :] + ar), 2.0, 41.0).astype(np.uint8)
    # High-quality ligation UMI + spacer prefix (matches NovaSeq cycle 1-6 Q>=35)
    if prefix_len > 0:
        q_vals[:, :prefix_len] = np.maximum(q_vals[:, :prefix_len], np.uint8(34))

    # Strictly Q-coupled substitution error probability p_err = err_scale * 10^(-Q/10)
    t_rl = rl - prefix_len
    err_count = 0
    if t_rl > 0 and err_scale > 0.0:
        q_tpl = q_vals[:, prefix_len:].astype(np.float32)
        p_err = np.clip(np.float32(err_scale) * np.power(np.float32(10.0), -q_tpl / np.float32(10.0)), 0.0, 0.25)
        is_err = (rng.random((n, t_rl), dtype=np.float32) < p_err) & (out[:, prefix_len:] < 4)
        if np.any(is_err):
            ei, ej = np.nonzero(is_err)
            cols = ej + prefix_len
            ref_b = out[ei, cols]
            u = rng.random(len(ei), dtype=np.float32)
            tp = np.float32(transition_prob)
            tv1_end = np.float32(transition_prob + 0.5 * (1.0 - transition_prob))
            alt_b = np.where(
                u < tp,
                _TI_LUT_NP[ref_b],
                np.where(u < tv1_end, _TV1_LUT_NP[ref_b], _TV2_LUT_NP[ref_b]),
            ).astype(np.uint8)
            out[ei, cols] = alt_b
            err_count = len(ei)

    q_ascii = (q_vals + np.uint8(33)).astype(np.uint8)
    return out, q_ascii, err_count


def _format_fastq_chunk_bytes(
    codes: np.ndarray,
    quals_ascii: np.ndarray,
    *,
    header_prefix: str,
    start_index: int,
) -> bytes:
    """Format a chunk of ``(N, R)`` uint8 base codes & Phred+33 ASCII quals into FASTQ bytes."""
    n, rl = codes.shape
    if n == 0:
        return b""
    seq_ascii = CODE_TO_ASCII[np.minimum(codes, 4)]
    lines: list[bytes] = []
    # Fast per-row assembly via tobytes slicing (avoids per-base Python loops)
    seq_bytes = seq_ascii.tobytes()
    qual_bytes = quals_ascii.tobytes()
    pref_b = header_prefix.encode("ascii")
    for i in range(n):
        off = i * rl
        idx_s = f"{start_index + i:09d}\n".encode("ascii")
        lines.append(pref_b)
        lines.append(idx_s)
        lines.append(seq_bytes[off : off + rl])
        lines.append(b"\n+\n")
        lines.append(qual_bytes[off : off + rl])
        lines.append(b"\n")
    return b"".join(lines)


class OncologyMRDGenerator:
    """Deterministic duplex UMI oncology ctDNA / MRD generator built on ``FastCfDNAEngine``."""

    def __init__(
        self,
        *,
        genome: PackedGenome,
        panel: OncologyPanel,
        profile: FragmentomicsProfile | None = None,
        umi_config: DuplexUMIConfig | None = None,
        damage_config: DamageConfig | None = None,
        backend: str = "cpu",
    ) -> None:
        self.genome = genome
        self.panel = panel
        self.profile = profile if profile is not None else make_oncology_profile()
        self.umi_config = umi_config if umi_config is not None else DuplexUMIConfig()
        self.damage_config = damage_config if damage_config is not None else DamageConfig()
        self.backend = backend
        self.engine = FastCfDNAEngine(genome=self.genome, profile=self.profile, backend=backend)

    def close(self) -> None:
        return None

    def generate_molecules(
        self,
        mixture: OncologyMixtureConfig,
        *,
        n_molecules: int,
        seed: int = 42,
        active_panel: OncologyPanel | None = None,
        allocation_mode: str = "exact",
    ) -> dict[str, Any]:
        """Generate pre-PCR original double-stranded molecules (post-somatic, post-damage)."""
        use_panel = active_panel if active_panel is not None else self.panel
        hooks = build_oncology_hooks(
            mixture,
            self.profile,
            panel=use_panel,
            genome=self.genome,
            seed=seed,
            attach_overlay_hooks=False,
        )
        contribs = hooks.contributors
        counts = self.engine._allocate_counts(int(n_molecules), contribs)
        rng = np.random.default_rng(int(seed))

        # Patient diploid germline haplotype table (shared across normal, tumor, and CHIP)
        hap_table = SampleHaplotypeTable(
            self.genome,
            int(seed),
            float(self.profile.germline_haploid_snp_rate),
            n_haplotypes=2,
        )
        hap_copies = hap_table.copy_tables_for_contributor(contribs[0], self.genome)

        # Mask germline SNPs off exact somatic/CHIP variant loci so no random germline SNP
        # collides with a planted test variant position.
        protected_gpos: set[int] = set()
        for v in list(mixture.somatic_variants) + list(mixture.chip_variants):
            if self.genome.has_contig(v.chrom):
                gs = self.genome.global_pos(v.chrom, v.pos0)
                for off in range(len(v.ref)):
                    protected_gpos.add(gs + off)
        if protected_gpos and any(len(cp) > 0 for cp, _ in hap_copies):
            prot_arr = np.array(sorted(protected_gpos), dtype=np.int64)
            cleaned_copies: list[tuple[np.ndarray, np.ndarray]] = []
            for cp, ca in hap_copies:
                if len(cp) == 0:
                    cleaned_copies.append((cp, ca))
                else:
                    keep = ~np.isin(cp, prot_arr)
                    cleaned_copies.append((cp[keep], ca[keep]))
            hap_copies = cleaned_copies

        gpos_parts: list[np.ndarray] = []
        fl_parts: list[np.ndarray] = []
        cid_parts: list[np.ndarray] = []
        reg_parts: list[np.ndarray] = []

        base_end4 = np.asarray(self.profile.theta[0:256], dtype=np.float64)
        for c_idx, (contrib, cnt) in enumerate(zip(contribs, counts, strict=True)):
            if cnt <= 0:
                continue
            lv, lcdf = self.engine._length_cdf(contrib.length_profile, contributor=contrib)
            t_e4 = base_end4.copy()
            if contrib.role == "ctdna":
                t_e4 += np.asarray(self.profile.ctdna_end4_shift, dtype=np.float64)
            w_end4_lut = np.exp(t_e4 - float(t_e4.max()))
            c_rng = np.random.default_rng(int(seed) + (c_idx + 1) * 7919)
            gp, fl, rids = _sample_panel_molecules_for_contributor(
                n_target=int(cnt),
                regions=use_panel.regions,
                genome=self.genome,
                lv=lv,
                lcdf=lcdf,
                w_end4_lut=w_end4_lut,
                rng=c_rng,
                stratified_regions=True,
            )
            gpos_parts.append(gp)
            fl_parts.append(fl)
            cid_parts.append(np.full(len(gp), c_idx, dtype=np.int32))
            reg_parts.append(rids)

        gpos = np.concatenate(gpos_parts) if gpos_parts else np.empty(0, dtype=np.int64)
        fl = np.concatenate(fl_parts) if fl_parts else np.empty(0, dtype=np.int64)
        cid = np.concatenate(cid_parts) if cid_parts else np.empty(0, dtype=np.int32)
        reg_idx = np.concatenate(reg_parts) if reg_parts else np.empty(0, dtype=np.int32)

        m = len(gpos)
        if m > 1:
            perm = rng.permutation(m)
            gpos, fl, cid, reg_idx = gpos[perm], fl[perm], cid[perm], reg_idx[perm]

        # Extract full double-stranded Watson molecule sequences from genome
        max_fl = int(fl.max()) if m > 0 else 0
        watson = np.full((m, max_fl), 4, dtype=np.uint8)
        if m > 0 and max_fl > 0:
            col = np.arange(max_fl, dtype=np.int64)[None, :]
            coords = np.clip(gpos[:, None] + col, 0, self.genome.total_length - 1)
            raw = self.genome.codes[coords]
            in_mol = col < fl[:, None]
            watson = np.where(in_mol, raw, np.uint8(4))

            # Apply diploid germline SNPs cleanly (half copy 0, half copy 1)
            copy_ids = rng.integers(0, len(hap_copies), size=m, dtype=np.int32)
            for ci_k, (sp_c, sa_c) in enumerate(hap_copies):
                if len(sp_c) == 0:
                    continue
                mc = copy_ids == ci_k
                if not np.any(mc):
                    continue
                mi = np.nonzero(mc)[0]
                part = watson[mi]
                apply_copy_snps_window_np(part, gpos[mi], np.ones(len(mi), dtype=bool), sp_c, sa_c)
                watson[mi] = part
            watson[~in_mol] = 4

        # Pre-PCR Somatic SNV/Indel injection on tumor_ctdna (cid == 1) and chip_hematopoietic (cid == 2)
        _f_norm, f_tumor, f_chip = mixture.resolved_fractions()
        som_res: SomaticInjectionResult = inject_somatic_variants_molecules(
            watson,
            gpos,
            fl,
            cid,
            target_contributor_id=1,
            variants=mixture.somatic_variants,
            genome=self.genome,
            seed=int(seed) + 31337,
            allocation_mode="exact" if allocation_mode == "exact" else "bernoulli",
            denominator="all",
            contributor_fraction=f_tumor if f_tumor > 0.0 else None,
        )
        chip_res: SomaticInjectionResult = inject_somatic_variants_molecules(
            som_res.watson_mol,
            gpos,
            som_res.eff_lengths,
            cid,
            target_contributor_id=2,
            variants=mixture.chip_variants,
            genome=self.genome,
            seed=int(seed) + 65537,
            allocation_mode="exact" if allocation_mode == "exact" else "bernoulli",
            denominator="all",
            existing_variant_labels=som_res.molecule_variant_ids,
            contributor_fraction=f_chip if f_chip > 0.0 else None,
        )

        # Pre-PCR single-strand & calibrated duplex DNA damage (BEFORE PCR amplification!)
        dmg_rng = np.random.default_rng(int(seed) + 99991)
        w_dmg, c_dmg, dmg_stats = apply_pre_pcr_damage(
            chip_res.watson_mol,
            chip_res.crick_on_ref_mol,
            chip_res.eff_lengths,
            self.damage_config,
            dmg_rng,
        )

        return {
            "watson_mol": w_dmg,
            "crick_on_ref_mol": c_dmg,
            "gpos": gpos,
            "ref_lengths": fl,
            "eff_lengths": chip_res.eff_lengths,
            "contributor_ids": cid,
            "contributor_names": [CONTRIB_NORMAL, CONTRIB_TUMOR, CONTRIB_CHIP],
            "region_indices": reg_idx,
            "active_panel": use_panel,
            "somatic_records": som_res.records,
            "chip_records": chip_res.records,
            "molecule_variant_ids": chip_res.molecule_variant_ids,
            "damage_stats": dmg_stats,
        }

    def generate_fastq(
        self,
        mixture: OncologyMixtureConfig,
        *,
        output_dir: str | Path,
        sample_id: str,
        n_molecules: int = 10_000,
        seed: int = 42,
        active_panel: OncologyPanel | None = None,
        allocation_mode: str = "exact",
        write_chunk_reads: int = 25_000,
    ) -> OncologySampleResult:
        """Generate blinded paired-end duplex UMI FASTQ.GZ plus isolated truth & metadata."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        mol_data = self.generate_molecules(
            mixture,
            n_molecules=int(n_molecules),
            seed=int(seed),
            active_panel=active_panel,
            allocation_mode=allocation_mode,
        )

        umi_rng = np.random.default_rng(int(seed) + 131071)
        exp: DuplexExpansionResult = expand_duplex_pcr_reads(
            mol_data["watson_mol"],
            mol_data["crick_on_ref_mol"],
            mol_data["eff_lengths"],
            self.umi_config,
            read_length=int(self.profile.read_length),
            adapter1=self.profile.adapter1,
            adapter2=self.profile.adapter2,
            rng=umi_rng,
        )

        # Apply Q-coupled NovaSeq PE150 sequencing errors independently per read
        seq_rng = np.random.default_rng(int(seed) + 262147)
        pref_len = self.umi_config.prefix_length
        r1_seq, q1_ascii, r1_seq_errs = _simulate_q_and_sbs_errors(
            exp.r1_codes,
            self.profile.q_mean_r1,
            prefix_len=pref_len,
            err_scale=float(self.profile.err_scale_r1),
            transition_prob=float(self.profile.transition_prob),
            q_noise_std=float(self.profile.q_noise_std),
            q_ar1_rho=float(self.profile.q_ar1_rho),
            rng=seq_rng,
        )
        r2_seq, q2_ascii, r2_seq_errs = _simulate_q_and_sbs_errors(
            exp.r2_codes,
            self.profile.q_mean_r2,
            prefix_len=pref_len,
            err_scale=float(self.profile.err_scale_r2),
            transition_prob=float(self.profile.transition_prob),
            q_noise_std=float(self.profile.q_noise_std),
            q_ar1_rho=float(self.profile.q_ar1_rho),
            rng=seq_rng,
        )

        # Deterministic flowcell shuffle so PCR families & contributors are completely interleaved
        n_reads = exp.n_reads
        shuf_rng = np.random.default_rng(int(seed) + 524287)
        if n_reads > 1:
            order = shuf_rng.permutation(n_reads)
            r1_seq = r1_seq[order]
            q1_ascii = q1_ascii[order]
            r2_seq = r2_seq[order]
            q2_ascii = q2_ascii[order]
            is_ab_shuf = exp.is_ab[order]
        else:
            is_ab_shuf = exp.is_ab

        r1_path = out / f"{sample_id}_R1.fastq.gz"
        r2_path = out / f"{sample_id}_R2.fastq.gz"
        truth_path = out / f"{sample_id}.truth.tsv.gz"
        meta_path = out / f"{sample_id}.metadata.json"

        hdr_prefix = str(self.profile.header_prefix)
        step = max(1, int(write_chunk_reads))

        with (
            DeterministicGzipStreamWriter(r1_path, level=1) as w1,
            DeterministicGzipStreamWriter(r2_path, level=1) as w2,
        ):
            for start in range(0, n_reads, step):
                end = min(n_reads, start + step)
                w1.write(
                    _format_fastq_chunk_bytes(
                        r1_seq[start:end],
                        q1_ascii[start:end],
                        header_prefix=hdr_prefix,
                        start_index=start,
                    )
                )
                w2.write(
                    _format_fastq_chunk_bytes(
                        r2_seq[start:end],
                        q2_ascii[start:end],
                        header_prefix=hdr_prefix,
                        start_index=start,
                    )
                )
            r1_sha = w1.compressed_sha256
            r2_sha = w2.compressed_sha256
            r1_csha = w1.uncompressed_sha256
            r2_csha = w2.uncompressed_sha256

        # Write molecule-level truth sidecar (strictly moved to truth/ by benchmark harness!)
        gpos = mol_data["gpos"]
        ref_fl = mol_data["ref_lengths"]
        eff_fl = mol_data["eff_lengths"]
        cid = mol_data["contributor_ids"]
        cnames = mol_data["contributor_names"]
        mol_vids = mol_data["molecule_variant_ids"]
        cidx_arr, local_pos = self.genome.locate(gpos) if len(gpos) > 0 else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        umi_a_strs = decode_umi_array(exp.umi_a)
        umi_b_strs = decode_umi_array(exp.umi_b)

        with DeterministicGzipStreamWriter(truth_path, level=1) as wt:
            wt.write(
                b"mol_id\tchrom\tpos0\tref_length\teff_length\tcontributor\tumi_a\tumi_b\tn_ab\tn_ba\tvariant_id\n"
            )
            buf: list[str] = []
            for i in range(len(gpos)):
                cname = cnames[int(cid[i])]
                chrom = self.genome.names[int(cidx_arr[i])]
                buf.append(
                    f"{i}\t{chrom}\t{int(local_pos[i])}\t{int(ref_fl[i])}\t{int(eff_fl[i])}\t"
                    f"{cname}\t{umi_a_strs[i]}\t{umi_b_strs[i]}\t{int(exp.n_ab[i])}\t{int(exp.n_ba[i])}\t{mol_vids[i]}\n"
                )
                if len(buf) >= 10_000:
                    wt.write("".join(buf).encode("ascii"))
                    buf.clear()
            if buf:
                wt.write("".join(buf).encode("ascii"))

        # Contributor length & molecule telemetry
        norm_len = ref_fl[cid == 0]
        tum_len = ref_fl[cid == 1]
        chip_len = ref_fl[cid == 2]
        dmg_stats: DamageStats = mol_data["damage_stats"]

        meta: dict[str, Any] = {
            "sample_id": sample_id,
            "engine": ENGINE_NAME,
            "engine_version": ENGINE_VERSION,
            "seed": int(seed),
            "read_length": int(self.profile.read_length),
            "template_read_length": int(exp.template_read_length),
            "paired_end": True,
            "fgbio_read_structure": list(self.umi_config.fgbio_paired_read_structure),
            "umi_length": int(self.umi_config.umi_length),
            "spacer": self.umi_config.spacer,
            "n_molecules": int(len(gpos)),
            "n_read_pairs": int(n_reads),
            "n_ab_reads": int(np.count_nonzero(is_ab_shuf)),
            "n_ba_reads": int(np.count_nonzero(~is_ab_shuf)),
            "contributors": {
                CONTRIB_NORMAL: _length_summary(norm_len),
                CONTRIB_TUMOR: _length_summary(tum_len),
                CONTRIB_CHIP: _length_summary(chip_len),
            },
            "duplex_umi_stats": exp.summary_dict(),
            "damage_stats": dmg_stats.to_dict(),
            "sequencing_error_counts": {
                "r1_sbs_errors": int(r1_seq_errs),
                "r2_sbs_errors": int(r2_seq_errs),
            },
            "somatic_variants": [r.to_summary_dict() for r in mol_data["somatic_records"]],
            "chip_variants": [r.to_summary_dict() for r in mol_data["chip_records"]],
            "r1_sha256": r1_sha,
            "r2_sha256": r2_sha,
            "r1_content_sha256": r1_csha,
            "r2_content_sha256": r2_csha,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        return OncologySampleResult(
            sample_id=sample_id,
            r1_path=r1_path,
            r2_path=r2_path,
            truth_path=truth_path,
            metadata_path=meta_path,
            r1_sha256=r1_sha,
            r2_sha256=r2_sha,
            r1_content_sha256=r1_csha,
            r2_content_sha256=r2_csha,
            n_molecules=int(len(gpos)),
            n_read_pairs=int(n_reads),
            metadata=meta,
        )


def make_oncology_generator(
    *,
    reference: str | Path | None = None,
    synthetic: bool = False,
    panel_bed: str | Path | None = None,
    somatic_tsv: str | Path | None = None,
    chip_yaml: str | Path | None = None,
    umi_config: DuplexUMIConfig | None = None,
    damage_config: DamageConfig | None = None,
    read_length: int = 150,
    germline_haploid_snp_rate: float = 0.000915,
    synthetic_seed: int = 12345,
    backend: str = "cpu",
) -> tuple[OncologyMRDGenerator, list[SomaticVariant], list[SomaticVariant], dict[str, Any]]:
    """Construct an :class:`OncologyMRDGenerator` with commercially clean GRCh38/synthetic panels."""
    panel = load_mrd_panel_bed(panel_bed)
    somatic_vars = load_somatic_variants_tsv(somatic_tsv, default_vaf=0.0)
    chip_vars, chip_meta = load_chip_confounders_yaml(chip_yaml)

    if synthetic:
        genome, active_panel, active_som, active_chip = build_synthetic_panel_genome(
            panel, somatic_vars, chip_vars, seed=int(synthetic_seed)
        )
    else:
        if reference is None:
            from cfdna_gen.core.reference import resolve_reference

            genome = resolve_reference(None)
        else:
            genome = PackedGenome.open(reference, canonical_only=True)
        active_panel, active_som, active_chip, _ = adapt_panel_to_genome(
            panel, somatic_vars, chip_vars, genome
        )

    prof = make_oncology_profile(
        read_length=read_length,
        paired=True,
        germline_haploid_snp_rate=germline_haploid_snp_rate,
    )
    gen = OncologyMRDGenerator(
        genome=genome,
        panel=active_panel,
        profile=prof,
        umi_config=umi_config,
        damage_config=damage_config,
        backend=backend,
    )
    return gen, active_som, active_chip, chip_meta


__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "OncologySampleResult",
    "OncologyMRDGenerator",
    "make_oncology_generator",
]

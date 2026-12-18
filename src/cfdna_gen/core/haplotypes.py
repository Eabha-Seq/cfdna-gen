"""
Procedural Zero-Patient-Data Synthetic Diploid Haplotypes (CPU NumPy + PyTorch CUDA).

Generates mathematically consistent diploid / triploid / UPD human germline variation
purely by hashing `(sample_seed, global_coord)` in O(1) time and ZERO patient-data storage:
  - Mother: (H_m1, H_m2) with ~0.0915% haploid SNP rate (~0.14% diploid SNP density, Ti/Tv ~2.1)
  - Fetus (diploid): inherits maternal H_m1 (or H_m2 per 20 Mb recombination block) + paternal H_p
  - Fetus (triploid, 69,XXX / 69,XXY): inherits 3 haplotypes (H_m1, H_p1, H_p2) -> authentic
    genome-wide 1/3 & 2/3 BAF shifts detectable by SNP-based NIPT callers!
  - UPD intervals: overrides fetal copy pair to (H_p, H_p) [paternal UPD], (H_m1, H_m1)
    [maternal isodisomy], or (H_m1, H_m2) [maternal heterodisomy]!
  - Vanished Twin: independent Mendelian sibling (H_m2, H_p2)!
  - Tumor / Oncology ctDNA: shares maternal germline (H_m1, H_m2) + somatic driver mutations!

Crucially, because alleles are deterministic functions of `(sample_seed, global_coord, haplotype_id)`,
ALL overlapping reads (and overlapping R1 & R2 mates of the same fragment) carry IDENTICAL
germline alleles — matching real plasma WGS BAM pileups!
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .genome import COMPLEMENT_LUT, PackedGenome
from .hooks import ContributorSpec, InversionSpec, PointMutation, RepeatExpansionSpec, UPDInterval

# SplitMix64-inspired fast odd multipliers (vectorized in uint64 on CPU & int64 on CUDA)
_HAP_MULTS = (
    2654435761,  # H_m1 (maternal copy 1)
    2246822519,  # H_m2 (maternal copy 2)
    3266489917,  # H_p1 (paternal copy 1)
    668265263,   # H_p2 (paternal copy 2 / triploid extra haploid / twin)
)
_HAP_ADDS = (1013904223, 374761393, 2891336453, 1442695041)

# Base substitution LUTs: A=0, C=1, G=2, T=3, N=4
_TI_LUT_NP = np.array([2, 3, 0, 1, 4], dtype=np.uint8)   # A<->G, C<->T (transition, ~68-70% -> Ti/Tv ~2.1-2.3)
_TV1_LUT_NP = np.array([1, 0, 3, 2, 4], dtype=np.uint8)  # transversion 1
_TV2_LUT_NP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)  # transversion 2

_BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}


def _encode_seq(seq: str) -> np.ndarray:
    return np.array([_BASE_MAP.get(c.upper(), 4) for c in seq], dtype=np.uint8)


def _select_haplotype_id_np(
    frag_gpos: np.ndarray,
    frag_seed_bits: np.ndarray,
    slot: int,
    upd_mask_paternal: Optional[np.ndarray] = None,
    upd_mask_mat_iso: Optional[np.ndarray] = None,
    upd_mask_mat_het: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Pick which of the 4 haploid genomes (0=H_m1, 1=H_m2, 2=H_p1, 3=H_p2) each fragment comes from.
    - slot 0 (mother) or 4 (ctDNA): 50% H_m1 (0), 50% H_m2 (1)
    - slot 1 (diploid fetus): 50% transmitted maternal (H_m1 or H_m2 per 20Mb recomb block), 50% H_p1 (2)
    - slot 2 (triploid fetus): 1/3 transmitted maternal, 1/3 H_p1 (2), 1/3 H_p2 (3)
    - slot 3 (vanished twin): 50% opposite maternal, 50% H_p2 (3)
    """
    n = len(frag_gpos)
    recomb_bit = ((frag_gpos // 20_000_000) & 1).astype(np.int64)  # 0 or 1 maternal haplotype transmitted
    if slot in (0, 4):
        hid = (frag_seed_bits & 1).astype(np.int64)
    elif slot == 1:
        is_pat = (frag_seed_bits & 1) == 1
        hid = np.where(is_pat, 2, recomb_bit)
    elif slot == 2:
        tri_pick = frag_seed_bits % 3
        hid = np.where(tri_pick == 0, recomb_bit, np.where(tri_pick == 1, 2, 3))
    else:  # slot == 3 (vanished twin)
        is_pat = (frag_seed_bits & 1) == 1
        hid = np.where(is_pat, 3, 1 - recomb_bit)

    if upd_mask_paternal is not None and upd_mask_paternal.any():
        hid = np.where(upd_mask_paternal, 2, hid)
    if upd_mask_mat_iso is not None and upd_mask_mat_iso.any():
        hid = np.where(upd_mask_mat_iso, recomb_bit, hid)
    if upd_mask_mat_het is not None and upd_mask_mat_het.any():
        hid = np.where(upd_mask_mat_het, (frag_seed_bits & 1).astype(np.int64), hid)
    return hid


def apply_procedural_haplotypes_np(
    bases: np.ndarray,
    coords: np.ndarray,
    frag_gpos: np.ndarray,
    frag_seed_bits: np.ndarray,
    slot: int,
    sample_seed: int,
    is_rev: bool,
    haploid_snp_rate: float = 0.000915,
    upd_intervals_global: Optional[List[Tuple[int, int, str]]] = None,
) -> np.ndarray:
    """
    Apply deterministic zero-patient-data diploid/triploid/UPD germline SNPs in-place on CPU NumPy.
    `bases`: [N, R] uint8 (0..4), `coords`: [N, R] int64 global genome offsets.
    """
    if haploid_snp_rate <= 0.0 or bases.size == 0:
        return bases

    upd_pat = upd_miso = upd_mhet = None
    if upd_intervals_global:
        upd_pat = np.zeros(len(frag_gpos), dtype=bool)
        upd_miso = np.zeros(len(frag_gpos), dtype=bool)
        upd_mhet = np.zeros(len(frag_gpos), dtype=bool)
        for gs, ge, orig in upd_intervals_global:
            m = (frag_gpos >= gs) & (frag_gpos < ge)
            if orig == "paternal":
                upd_pat |= m
            elif orig == "maternal_iso":
                upd_miso |= m
            else:
                upd_mhet |= m

    hid = _select_haplotype_id_np(frag_gpos, frag_seed_bits, slot, upd_pat, upd_miso, upd_mhet)
    thresh = int(round(haploid_snp_rate * 65536.0))
    if thresh <= 0:
        return bases

    mults = np.array(_HAP_MULTS, dtype=np.uint64)
    adds = np.array([(_HAP_ADDS[k] ^ ((sample_seed + 1) * (k + 1) * 1664525)) & 0xFFFFFFFF for k in range(4)], dtype=np.uint64)

    c64 = np.maximum(coords, 0).astype(np.uint64)
    m_arr = mults[hid][:, None]
    a_arr = adds[hid][:, None]
    h = ((c64 * m_arr + a_arr) >> np.uint64(12)) & np.uint64(0xFFFF)
    is_snp = (h < np.uint64(thresh)) & (bases < 4)
    if is_snp.any():
        si, sj = np.nonzero(is_snp)
        ref_b = COMPLEMENT_LUT[bases[si, sj]] if is_rev else bases[si, sj]
        alt_sel = ((h[si, sj] * np.uint64(7) + (c64[si, sj] & np.uint64(15))) % np.uint64(10))
        alt_b = np.where(alt_sel < 7, _TI_LUT_NP[ref_b], np.where(alt_sel < 8, _TV1_LUT_NP[ref_b], _TV2_LUT_NP[ref_b]))
        bases[si, sj] = COMPLEMENT_LUT[alt_b] if is_rev else alt_b
    return bases


def apply_condition_alterations_np(
    left: np.ndarray,
    right: np.ndarray,
    frag_gpos: np.ndarray,
    frag_len: np.ndarray,
    frag_seed_bits: np.ndarray,
    contributor: ContributorSpec,
    genome: PackedGenome,
    read_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject exact condition-specific molecular alterations (SNVs, indels, repeat expansions,
    balanced inversions) onto overlapping fragments of `contributor` without artificial spikes.
    """
    n = len(frag_gpos)
    if n == 0:
        return left, right

    # 1. Point mutations (SNVs & indels)
    for mut in contributor.mutations:
        if not genome.has_contig(mut.chrom) or mut.pos0 < 0 or mut.pos0 >= genome.contig_length(mut.chrom):
            continue
        g_site = genome.global_pos(mut.chrom, mut.pos0)
        # Check overlap with fragment [frag_gpos, frag_gpos + frag_len)
        over = (frag_gpos <= g_site) & ((frag_gpos + frag_len) > g_site)
        if not over.any():
            continue
        idx = np.nonzero(over)[0]
        # Deterministic carrier selection by alt_fraction (0.5 het, 1.0 hom/hemi)
        if mut.alt_fraction >= 1.0:
            carry = idx
        else:
            u = (frag_seed_bits[idx] & 0xFFFF) / 65536.0
            carry = idx[u < mut.alt_fraction]
        if len(carry) == 0:
            continue

        ref_codes = _encode_seq(mut.ref)
        alt_codes = _encode_seq(mut.alt)
        ref_len = len(ref_codes)
        alt_len = len(alt_codes)

        if ref_len == 1 and alt_len == 1:
            # Fast vectorized SNV patch on left (forward) and right (revcomp)
            alt_c = alt_codes[0]
            alt_rc = COMPLEMENT_LUT[alt_c]
            off_l = g_site - frag_gpos[carry]
            m_l = (off_l >= 0) & (off_l < read_len)
            if m_l.any():
                left[carry[m_l], off_l[m_l]] = alt_c
            off_r = (frag_gpos[carry] + frag_len[carry] - 1) - g_site
            m_r = (off_r >= 0) & (off_r < read_len)
            if m_r.any():
                right[carry[m_r], off_r[m_r]] = alt_rc
        else:
            # Indel: splice alt_codes in place of ref_codes, preserving target read length
            for i in carry:
                gs = int(frag_gpos[i])
                fl = int(frag_len[i])
                rel = g_site - gs
                # Build mutated fragment from genome + splice
                raw_end = min(genome.total_length, gs + fl + max(ref_len, alt_len) + read_len)
                raw = genome.codes[gs:raw_end]
                mut_frag = np.concatenate([raw[:rel], alt_codes, raw[rel + ref_len :]])
                if len(mut_frag) < read_len:
                    mut_frag = np.pad(mut_frag, (0, read_len - len(mut_frag)), constant_values=0)
                left[i, :read_len] = mut_frag[:read_len]
                eff_fl = max(1, min(len(mut_frag), fl + alt_len - ref_len))
                r_slice = mut_frag[max(0, eff_fl - read_len) : eff_fl][::-1]
                r_rc = COMPLEMENT_LUT[r_slice]
                right[i, : len(r_rc)] = r_rc

    # 2. Repeat expansions (full pathogenic repeat array spliced seamlessly with flanking DNA)
    for rep in contributor.repeats:
        if not genome.has_contig(rep.chrom) or rep.pos0 < 0 or rep.pos0 >= genome.contig_length(rep.chrom):
            continue
        g_site = genome.global_pos(rep.chrom, rep.pos0)
        # Any fragment within +/- 250 bp of repeat locus can span/enter the expanded repeat!
        over = (frag_gpos <= g_site + 250) & ((frag_gpos + frag_len) >= g_site - 250)
        if not over.any():
            continue
        idx = np.nonzero(over)[0]
        u = (frag_seed_bits[idx] & 0xFFFF) / 65536.0
        carry = idx[u < rep.alt_fraction] if rep.alt_fraction < 1.0 else idx
        if len(carry) == 0:
            continue
        unit_codes = _encode_seq(rep.repeat_unit)
        exp_array = np.tile(unit_codes, rep.pathogenic_copies)
        exp_len = len(exp_array)
        for i in carry:
            gs = int(frag_gpos[i])
            fl = int(frag_len[i])
            # Construct local haplotype: left flank + full expanded repeat + right flank
            flank_l = genome.codes[max(0, g_site - 400) : g_site]
            flank_r = genome.codes[g_site : min(genome.total_length, g_site + 400)]
            hap = np.concatenate([flank_l, exp_array, flank_r])
            # Map fragment start uniformly across left-junction, in-repeat, or right-junction
            rel_start = int(rng.integers(max(0, len(flank_l) - fl // 2), max(1, len(flank_l) + exp_len - fl // 2)))
            rel_start = min(rel_start, max(0, len(hap) - read_len))
            seg = hap[rel_start : rel_start + max(fl, read_len)]
            if len(seg) < read_len:
                seg = np.pad(seg, (0, read_len - len(seg)), constant_values=unit_codes[0])
            left[i, :read_len] = seg[:read_len]
            r_seg = COMPLEMENT_LUT[seg[max(0, len(seg) - read_len) : len(seg)][::-1]]
            right[i, : len(r_seg)] = r_seg

    # 3. Structural inversions (e.g., Hemophilia A F8 intron-22 inversion -> discordant/split mate pairs!)
    for inv in contributor.inversions:
        if not genome.has_contig(inv.chrom) or inv.start >= genome.contig_length(inv.chrom):
            continue
        g_start = genome.global_pos(inv.chrom, max(0, inv.start))
        g_end = genome.global_pos(inv.chrom, min(inv.end, genome.contig_length(inv.chrom) - 1))
        # Fragments spanning breakpoint g_start or g_end carry inverted orientation on crossing half!
        span_l = (frag_gpos < g_start) & ((frag_gpos + frag_len) > g_start)
        span_r = (frag_gpos < g_end) & ((frag_gpos + frag_len) > g_end)
        idx = np.nonzero(span_l | span_r)[0]
        if len(idx) == 0:
            continue
        u = (frag_seed_bits[idx] & 0xFFFF) / 65536.0
        carry = idx[u < inv.alt_fraction] if inv.alt_fraction < 1.0 else idx
        for i in carry:
            gs = int(frag_gpos[i])
            fl = int(frag_len[i])
            if span_l[i]:
                # Left read stays before g_start; right mate lands inverted near g_end (same-strand discordant!)
                mate_start = max(0, g_end - (gs + fl - g_start))
                seg_r = genome.codes[mate_start : min(genome.total_length, mate_start + read_len)]
                right[i, : len(seg_r)] = seg_r  # same-strand (NOT revcomp -> classic inversion discordant pair!)
            else:
                # Crossing right breakpoint: left mate lands inverted near g_start
                mate_start = min(genome.total_length - read_len, g_start + (g_end - gs))
                seg_l = COMPLEMENT_LUT[genome.codes[mate_start : mate_start + read_len][::-1]]
                left[i, : len(seg_l)] = seg_l

    return left, right


def apply_procedural_haplotypes_torch(
    bases,
    coords,
    frag_gpos,
    frag_seed_bits,
    slot: int,
    sample_seed: int,
    is_rev: bool,
    haploid_snp_rate: float = 0.000915,
    upd_intervals_global: Optional[List[Tuple[int, int, str]]] = None,
):
    """GPU PyTorch twin of `apply_procedural_haplotypes_np` (bit-compatible diploid/triploid/UPD genetics)."""
    import torch

    if haploid_snp_rate <= 0.0 or bases.numel() == 0:
        return bases
    device = bases.device
    recomb_bit = ((frag_gpos // 20_000_000) & 1)
    if slot in (0, 4):
        hid = frag_seed_bits & 1
    elif slot == 1:
        hid = torch.where((frag_seed_bits & 1) == 1, torch.full_like(recomb_bit, 2), recomb_bit)
    elif slot == 2:
        tri = frag_seed_bits % 3
        hid = torch.where(tri == 0, recomb_bit, torch.where(tri == 1, torch.full_like(recomb_bit, 2), torch.full_like(recomb_bit, 3)))
    else:
        hid = torch.where((frag_seed_bits & 1) == 1, torch.full_like(recomb_bit, 3), 1 - recomb_bit)

    if upd_intervals_global:
        for gs, ge, orig in upd_intervals_global:
            m = (frag_gpos >= gs) & (frag_gpos < ge)
            if orig == "paternal":
                hid = torch.where(m, torch.full_like(hid, 2), hid)
            elif orig == "maternal_iso":
                hid = torch.where(m, recomb_bit, hid)
            else:
                hid = torch.where(m, frag_seed_bits & 1, hid)

    thresh = int(round(haploid_snp_rate * 65536.0))
    if thresh <= 0:
        return bases

    mults = torch.tensor(_HAP_MULTS, device=device, dtype=torch.int64)
    adds = torch.tensor(
        [(_HAP_ADDS[k] ^ ((sample_seed + 1) * (k + 1) * 1664525)) & 0xFFFFFFFF for k in range(4)],
        device=device,
        dtype=torch.int64,
    )
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
    ti_lut = torch.tensor([2, 3, 0, 1, 4], device=device, dtype=torch.uint8)
    tv1_lut = torch.tensor([1, 0, 3, 2, 4], device=device, dtype=torch.uint8)
    tv2_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)

    c64 = coords.clamp(min=0)
    h = ((c64 * mults[hid].unsqueeze(1) + adds[hid].unsqueeze(1)) >> 12) & 0xFFFF
    is_snp = (h < thresh) & (bases < 4)
    alt_sel = (h * 7 + (c64 & 15)) % 10
    ref_b = comp_lut[bases.long()] if is_rev else bases
    alt_b = torch.where(
        alt_sel < 7,
        ti_lut[ref_b.long()],
        torch.where(alt_sel < 8, tv1_lut[ref_b.long()], tv2_lut[ref_b.long()]),
    )
    out_alt = comp_lut[alt_b.long()] if is_rev else alt_b
    return torch.where(is_snp, out_alt, bases)


class SampleHaplotypeTable:
    """Deterministic zero-patient-data per-sample haploid SNP tables for pre-acceptance germline scoring.

    Generates exact sorted ``(snp_pos, snp_alt)`` arrays for the 4 haploid genomes
    ``(H_m1, H_m2, H_p1, H_p2)`` via geometric inter-SNP spacing (~65 ms total on GRCh38,
    bit-identical between CPU and CUDA). Allows O(1) ``searchsorted`` per read during
    pre-acceptance rejection sampling AND identical allele rendering on full R1/R2 reads.
    """

    def __init__(
        self,
        genome: PackedGenome,
        sample_seed: int,
        haploid_snp_rate: float = 0.000915,
        n_haplotypes: int = 4,
    ) -> None:
        self.total_length = int(genome.total_length)
        self.sample_seed = int(sample_seed)
        self.haploid_snp_rate = float(haploid_snp_rate)
        self._hap_pos: List[np.ndarray] = []
        self._hap_alt: List[np.ndarray] = []
        self._gpu_cache: dict = {}

        if self.haploid_snp_rate <= 0.0 or self.total_length <= 0:
            for _ in range(4):
                self._hap_pos.append(np.empty(0, dtype=np.int64))
                self._hap_alt.append(np.empty(0, dtype=np.uint8))
            return

        p = min(max(self.haploid_snp_rate, 1e-12), 0.5)
        log1mp = float(np.log1p(-p))
        codes = genome.codes
        n_build = max(1, min(4, int(n_haplotypes)))

        def _build_one(hid: int) -> Tuple[np.ndarray, np.ndarray]:
            if hid >= n_build:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)
            h_seed = (self.sample_seed * 1664525 + _HAP_ADDS[hid] * (hid + 1)) & 0xFFFFFFFFFFFFFFFF
            rng = np.random.default_rng(h_seed)
            n_est = int(self.total_length * p * 1.015) + 4096
            u = rng.random(n_est, dtype=np.float32)
            np.maximum(u, np.float32(1e-7), out=u)
            gaps = np.floor(np.log(u) / np.float32(log1mp)).astype(np.int64) + 1
            pos = np.cumsum(gaps) - 1
            # Extend if geometric sum fell short of total_length
            while len(pos) == 0 or int(pos[-1]) < self.total_length - 1:
                base_off = int(pos[-1]) + 1 if len(pos) > 0 else 0
                u2 = rng.random(max(4096, int((self.total_length - base_off) * p * 1.1) + 1024), dtype=np.float32)
                np.maximum(u2, np.float32(1e-7), out=u2)
                g2 = np.floor(np.log(u2) / np.float32(log1mp)).astype(np.int64) + 1
                p2 = base_off + np.cumsum(g2) - 1
                pos = np.concatenate([pos, p2]) if len(pos) > 0 else p2
            pos = pos[pos < self.total_length]
            if len(pos) == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)
            ref_b = np.asarray(codes[pos], dtype=np.uint8)
            valid = ref_b < 4
            pos = np.ascontiguousarray(pos[valid], dtype=np.int64)
            ref_b = ref_b[valid]
            if len(pos) == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)
            # Human germline Ti/Tv ~2.1 (70% transition, 15% tv1, 15% tv2)
            u_alt = rng.random(len(pos), dtype=np.float32)
            alt_b = np.where(
                u_alt < np.float32(0.70),
                _TI_LUT_NP[ref_b],
                np.where(u_alt < np.float32(0.85), _TV1_LUT_NP[ref_b], _TV2_LUT_NP[ref_b]),
            ).astype(np.uint8)
            return pos, alt_b

        if n_build > 1 and self.total_length >= 50_000_000:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=n_build) as ex:
                built = list(ex.map(_build_one, range(4)))
        else:
            built = [_build_one(hid) for hid in range(4)]
        for pos, alt_b in built:
            self._hap_pos.append(pos)
            self._hap_alt.append(alt_b)

    @staticmethod
    def _merge_sorted(
        p_a: np.ndarray, a_a: np.ndarray, p_b: np.ndarray, a_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(p_a) == 0:
            return p_b, a_b
        if len(p_b) == 0:
            return p_a, a_a
        p = np.concatenate([p_a, p_b])
        a = np.concatenate([a_a, a_b])
        order = np.argsort(p, kind="mergesort")
        return np.ascontiguousarray(p[order], dtype=np.int64), np.ascontiguousarray(a[order], dtype=np.uint8)

    def _recomb_pair(self, even_hid: int, odd_hid: int) -> Tuple[np.ndarray, np.ndarray]:
        p0, a0 = self._hap_pos[even_hid], self._hap_alt[even_hid]
        p1, a1 = self._hap_pos[odd_hid], self._hap_alt[odd_hid]
        m0 = ((p0 // 20_000_000) & 1) == 0
        m1 = ((p1 // 20_000_000) & 1) == 1
        return self._merge_sorted(p0[m0], a0[m0], p1[m1], a1[m1])

    def _apply_upd_override(
        self,
        base_pos: np.ndarray,
        base_alt: np.ndarray,
        upd_intervals_global: List[Tuple[int, int, str]],
        copy_idx: int,
        recomb_pos: np.ndarray,
        recomb_alt: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not upd_intervals_global:
            return base_pos, base_alt
        keep = np.ones(len(base_pos), dtype=bool)
        add_p: List[np.ndarray] = []
        add_a: List[np.ndarray] = []
        for gs, ge, orig in upd_intervals_global:
            keep &= ~((base_pos >= gs) & (base_pos < ge))
            if orig == "paternal":
                sp, sa = self._hap_pos[2], self._hap_alt[2]
            elif orig == "maternal_iso":
                sp, sa = recomb_pos, recomb_alt
            else:  # maternal_het
                hid = copy_idx & 1
                sp, sa = self._hap_pos[hid], self._hap_alt[hid]
            m_in = (sp >= gs) & (sp < ge)
            if m_in.any():
                add_p.append(sp[m_in])
                add_a.append(sa[m_in])
        p_out = base_pos[keep]
        a_out = base_alt[keep]
        for sp, sa in zip(add_p, add_a):
            p_out, a_out = self._merge_sorted(p_out, a_out, sp, sa)
        return p_out, a_out

    def copy_tables_for_contributor(
        self,
        contributor: ContributorSpec,
        genome: PackedGenome,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return list of `(snp_pos, snp_alt)` sorted arrays — one per Mendelian haplotype copy."""
        slot = int(contributor.haplotype_slot)
        upd_global: List[Tuple[int, int, str]] = []
        for u in contributor.upd_intervals:
            if genome.has_contig(u.chrom):
                gs = genome.global_pos(u.chrom, max(0, u.start))
                ge = genome.global_pos(u.chrom, min(u.end, genome.contig_length(u.chrom)))
                if ge > gs:
                    upd_global.append((gs, ge, u.origin))

        if slot in (0, 4):
            copies = [(self._hap_pos[0], self._hap_alt[0]), (self._hap_pos[1], self._hap_alt[1])]
        elif slot == 1:
            rec_p, rec_a = self._recomb_pair(0, 1)
            copies = [(rec_p, rec_a), (self._hap_pos[2], self._hap_alt[2])]
        elif slot == 2:
            rec_p, rec_a = self._recomb_pair(0, 1)
            copies = [(rec_p, rec_a), (self._hap_pos[2], self._hap_alt[2]), (self._hap_pos[3], self._hap_alt[3])]
        else:
            rec_p, rec_a = self._recomb_pair(1, 0)
            copies = [(rec_p, rec_a), (self._hap_pos[3], self._hap_alt[3])]

        if upd_global:
            rec_p, rec_a = self._recomb_pair(0, 1)
            copies = [
                self._apply_upd_override(cp, ca, upd_global, ci, rec_p, rec_a)
                for ci, (cp, ca) in enumerate(copies)
            ]
        return copies

    def copy_tables_torch(
        self,
        contributor: ContributorSpec,
        genome: PackedGenome,
        device,
    ) -> List[Tuple[object, object]]:
        import torch

        key = (contributor.name, int(contributor.haplotype_slot), len(contributor.upd_intervals), str(device))
        if key not in self._gpu_cache:
            copies_np = self.copy_tables_for_contributor(contributor, genome)
            self._gpu_cache[key] = [
                (torch.from_numpy(cp).to(device=device), torch.from_numpy(ca).to(device=device))
                for cp, ca in copies_np
            ]
        return self._gpu_cache[key]


def apply_copy_snps_window_np(
    seq: np.ndarray,
    p5: np.ndarray,
    st: np.ndarray,
    snp_pos: np.ndarray,
    snp_alt: np.ndarray,
) -> np.ndarray:
    """Apply sorted haploid SNPs `(snp_pos, snp_alt)` in-place onto read-oriented `[N, K]` uint8 `seq`.

    `st == True`: base `j` is at `p5 + j` (`+` strand).
    `st == False`: base `j` is at `p5 - j` (`-` strand, reverse-complemented).
    Uses a single `searchsorted` per read; fast O(log M) with zero hashing overhead.
    """
    m = len(snp_pos)
    if m == 0 or seq.size == 0:
        return seq
    k = int(seq.shape[1])
    lo = np.where(st, p5, p5 - (k - 1))
    hi = np.where(st, p5 + (k - 1), p5)
    idx0 = np.searchsorted(snp_pos, lo, side="left")
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not in_b.any():
            break
        hit = np.zeros(len(p5), dtype=bool)
        ib_i = np.nonzero(in_b)[0]
        hit[ib_i] = snp_pos[idx[ib_i]] <= hi[ib_i]
        if not hit.any():
            break
        ai = np.nonzero(hit)[0]
        g = snp_pos[idx[ai]]
        alt_p = snp_alt[idx[ai]]
        j = np.where(st[ai], g - p5[ai], p5[ai] - g)
        valid_j = (j >= 0) & (j < k)
        if valid_j.any():
            ai = ai[valid_j]
            j = j[valid_j]
            alt_p = alt_p[valid_j]
            not_n = seq[ai, j] < 4
            if not_n.any():
                ai = ai[not_n]
                j = j[not_n]
                alt_p = alt_p[not_n]
                seq[ai, j] = np.where(st[ai], alt_p, COMPLEMENT_LUT[alt_p])
        r += 1
    return seq


def apply_copy_snps_window_torch(
    seq,
    p5,
    st,
    snp_pos_t,
    snp_alt_t,
):
    """GPU PyTorch twin of `apply_copy_snps_window_np` (in-place on `[N, K]` uint8 tensor)."""
    import torch

    m = int(snp_pos_t.numel())
    if m == 0 or seq.numel() == 0:
        return seq
    device = seq.device
    k = int(seq.shape[1])
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)
    lo = torch.where(st, p5, p5 - (k - 1))
    hi = torch.where(st, p5 + (k - 1), p5)
    idx0 = torch.searchsorted(snp_pos_t, lo, right=False)
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not in_b.any():
            break
        safe_idx = idx.clamp(max=m - 1)
        hit = in_b & (snp_pos_t[safe_idx] <= hi)
        if not hit.any():
            break
        ai = torch.nonzero(hit, as_tuple=False).squeeze(1)
        g = snp_pos_t[idx[ai]]
        alt_p = snp_alt_t[idx[ai]]
        j = torch.where(st[ai], g - p5[ai], p5[ai] - g)
        valid_j = (j >= 0) & (j < k)
        if valid_j.any():
            ai = ai[valid_j]
            j = j[valid_j]
            alt_p = alt_p[valid_j]
            not_n = seq[ai, j] < 4
            if not_n.any():
                ai = ai[not_n]
                j = j[not_n]
                alt_p = alt_p[not_n]
                seq[ai, j] = torch.where(st[ai], alt_p, comp_lut[alt_p.long()])
        r += 1
    return seq

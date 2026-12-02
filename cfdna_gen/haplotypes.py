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

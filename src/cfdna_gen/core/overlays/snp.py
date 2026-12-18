"""Deterministic vectorized GPU/CPU ``searchsorted`` diploid SNP overlay.

Injects contributor-specific diploid alleles (e.g. recipient vs. donor genotypes
across a targeted SNP panel) onto overlapping paired-end or single-end read base
arrays without breaking read-pair phasing, adapter read-through, or Phred
quality scores.

Algorithm
---------
Given sorted global SNP coordinates ``snp_gpos`` (length ``M``) and phased
haplotype allele codes ``hap0`` and ``hap1`` (values in ``{0=A, 1=C, 2=G, 3=T}``):

1. For each read end with 5' genomic coordinate ``p5`` and orientation
   ``is_forward`` (``True`` for forward/+ left mate, ``False`` for
   reverse-complement/- right mate), compute the genomic interval ``[lo, hi]``
   covered by the read (clipped to ``min(read_length, fragment_length)`` when
   ``fragment_lengths`` are supplied).
2. Run a single vectorized binary search ``idx0 = searchsorted(snp_gpos, lo)``
   (``torch.searchsorted`` on GPU/CPU or ``np.searchsorted`` on CPU).
3. Step ``r = 0, 1, ...`` while any read hits ``snp_gpos[idx0 + r] <= hi``,
   selecting the phased allele from ``hap0`` or ``hap1`` using the fragment's
   deterministic haplotype bit ``hap_bit = strand_bits & 1``.
4. Reverse-complement the allele on minus-strand / right-mate reads, leaving
   ``N`` bases (code 4) untouched and preserving all Phred quality scores.

Because both left and right mates of a paired-end fragment share the exact same
``strand_bits``, overlapping R1/R2 mates are guaranteed to carry identical
phased alleles at every overlapping SNP locus, and CPU NumPy and PyTorch CUDA
implementations are bit-for-bit identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from cfdna_gen.core.genome import COMPLEMENT_LUT, PackedGenome

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass(frozen=True)
class DiploidSNPTable:
    """Sorted global-coordinate diploid haplotype allele table for one contributor.

    Attributes:
        gpos: Strictly ascending int64 global offsets into a :class:`PackedGenome`.
        hap0: uint8 base codes (``0=A, 1=C, 2=G, 3=T``) on haplotype copy 0.
        hap1: uint8 base codes (``0=A, 1=C, 2=G, 3=T``) on haplotype copy 1.
    """

    gpos: np.ndarray
    hap0: np.ndarray
    hap1: np.ndarray

    def __post_init__(self) -> None:
        gp = np.ascontiguousarray(self.gpos, dtype=np.int64)
        h0 = np.ascontiguousarray(self.hap0, dtype=np.uint8)
        h1 = np.ascontiguousarray(self.hap1, dtype=np.uint8)
        if gp.ndim != 1 or h0.shape != gp.shape or h1.shape != gp.shape:
            raise ValueError(
                f"DiploidSNPTable shape mismatch: gpos={gp.shape}, hap0={h0.shape}, hap1={h1.shape}"
            )
        if gp.size > 1 and not np.all(gp[1:] > gp[:-1]):
            raise ValueError("DiploidSNPTable gpos must be strictly ascending with unique coordinates")
        if gp.size > 0 and (np.any(h0 >= 4) or np.any(h1 >= 4)):
            raise ValueError("DiploidSNPTable haplotype allele codes must lie in {0, 1, 2, 3}")
        object.__setattr__(self, "gpos", gp)
        object.__setattr__(self, "hap0", h0)
        object.__setattr__(self, "hap1", h1)

    def __len__(self) -> int:
        return int(self.gpos.shape[0])

    @classmethod
    def from_unsorted(
        cls,
        gpos: np.ndarray,
        hap0: np.ndarray,
        hap1: np.ndarray,
    ) -> "DiploidSNPTable":
        """Build a sorted :class:`DiploidSNPTable` from arbitrarily ordered coordinates."""
        gp = np.asarray(gpos, dtype=np.int64).ravel()
        h0 = np.asarray(hap0, dtype=np.uint8).ravel()
        h1 = np.asarray(hap1, dtype=np.uint8).ravel()
        if gp.size == 0:
            return cls(gp, h0, h1)
        order = np.argsort(gp, kind="mergesort")
        return cls(gp[order], h0[order], h1[order])

    @classmethod
    def from_genotypes(
        cls,
        gpos: np.ndarray,
        ref_codes: np.ndarray,
        alt_codes: np.ndarray,
        hap0_is_alt: np.ndarray,
        hap1_is_alt: np.ndarray,
    ) -> "DiploidSNPTable":
        """Construct nucleotide allele table from binary ``0/1`` phased haplotypes."""
        ref_c = np.asarray(ref_codes, dtype=np.uint8).ravel()
        alt_c = np.asarray(alt_codes, dtype=np.uint8).ravel()
        b0 = np.asarray(hap0_is_alt, dtype=bool).ravel()
        b1 = np.asarray(hap1_is_alt, dtype=bool).ravel()
        h0 = np.where(b0, alt_c, ref_c).astype(np.uint8)
        h1 = np.where(b1, alt_c, ref_c).astype(np.uint8)
        return cls.from_unsorted(gpos, h0, h1)


def apply_diploid_snps_np(
    seq: np.ndarray,
    p5: np.ndarray,
    is_forward: bool | np.ndarray,
    hap_bits: np.ndarray,
    snp_gpos: np.ndarray,
    hap0: np.ndarray,
    hap1: np.ndarray,
    *,
    fragment_lengths: Optional[np.ndarray] = None,
    inplace: bool = False,
) -> np.ndarray:
    """Vectorized CPU NumPy ``searchsorted`` diploid SNP overlay on ``[N, R]`` uint8 codes.

    Args:
        seq: ``[N, R]`` uint8 base codes (``0=A, 1=C, 2=G, 3=T, 4=N``).
        p5: ``[N]`` int64 5' genomic coordinate of each read end.
        is_forward: ``True`` for forward/+ reads (base ``j`` at ``p5 + j``),
            ``False`` for reverse-complement/- reads (base ``j`` at ``p5 - j``),
            or a ``[N]`` boolean array.
        hap_bits: ``[N]`` integer/bool haplotype selector (``0 -> hap0``, ``1 -> hap1``).
        snp_gpos: Strictly ascending ``[M]`` int64 global SNP coordinates.
        hap0: ``[M]`` uint8 base codes for haplotype 0.
        hap1: ``[M]`` uint8 base codes for haplotype 1.
        fragment_lengths: Optional ``[N]`` int64 insert lengths so reads shorter
            than ``R`` do not patch bases beyond ``fragment_lengths[i]``.
        inplace: When ``True``, modifies ``seq`` in place; otherwise works on a copy.
    """
    out = seq if inplace else np.array(seq, dtype=np.uint8, copy=True)
    m = int(len(snp_gpos))
    if m == 0 or out.size == 0:
        return out

    n, read_len = out.shape
    p5_arr = np.asarray(p5, dtype=np.int64)
    hb_arr = (np.asarray(hap_bits, dtype=np.int64) & 1).astype(bool)

    if fragment_lengths is not None:
        eff_len = np.minimum(np.asarray(fragment_lengths, dtype=np.int64), read_len)
        eff_len = np.maximum(eff_len, 1)
    else:
        eff_len = np.full(n, read_len, dtype=np.int64)

    if isinstance(is_forward, (bool, np.bool_)):
        fwd_scalar = bool(is_forward)
        st_arr = None
        if fwd_scalar:
            lo = p5_arr
            hi = p5_arr + (eff_len - 1)
        else:
            lo = p5_arr - (eff_len - 1)
            hi = p5_arr
    else:
        fwd_scalar = None
        st_arr = np.asarray(is_forward, dtype=bool)
        lo = np.where(st_arr, p5_arr, p5_arr - (eff_len - 1))
        hi = np.where(st_arr, p5_arr + (eff_len - 1), p5_arr)

    idx0 = np.searchsorted(snp_gpos, lo, side="left")
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not in_b.any():
            break
        safe_idx = np.minimum(idx, m - 1)
        hit = in_b & (snp_gpos[safe_idx] <= hi)
        if not hit.any():
            break

        ai = np.nonzero(hit)[0]
        k = idx[ai]
        g = snp_gpos[k]
        if fwd_scalar is True:
            j = g - p5_arr[ai]
        elif fwd_scalar is False:
            j = p5_arr[ai] - g
        else:
            assert st_arr is not None
            j = np.where(st_arr[ai], g - p5_arr[ai], p5_arr[ai] - g)

        valid_j = (j >= 0) & (j < eff_len[ai])
        if valid_j.any():
            ai = ai[valid_j]
            k = k[valid_j]
            j = j[valid_j]
            not_n = out[ai, j] < 4
            if not_n.any():
                ai = ai[not_n]
                k = k[not_n]
                j = j[not_n]
                alleles = np.where(hb_arr[ai], hap1[k], hap0[k])
                if fwd_scalar is True:
                    out[ai, j] = alleles
                elif fwd_scalar is False:
                    out[ai, j] = COMPLEMENT_LUT[alleles]
                else:
                    assert st_arr is not None
                    out[ai, j] = np.where(st_arr[ai], alleles, COMPLEMENT_LUT[alleles])
        r += 1

    return out


def apply_diploid_snps_torch(
    seq,
    p5,
    is_forward,
    hap_bits,
    snp_gpos_t,
    hap0_t,
    hap1_t,
    *,
    fragment_lengths=None,
    inplace: bool = False,
):
    """Vectorized PyTorch GPU/CPU ``torch.searchsorted`` diploid SNP overlay.

    Bit-for-bit identical twin of :func:`apply_diploid_snps_np`. Executes
    entirely on ``seq.device`` (CUDA or CPU) with zero host-device copies.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for apply_diploid_snps_torch")

    out = seq if inplace else seq.clone()
    m = int(snp_gpos_t.numel())
    if m == 0 or out.numel() == 0:
        return out

    device = out.device
    n, read_len = int(out.shape[0]), int(out.shape[1])
    p5_t = p5.to(device=device, dtype=torch.int64)
    hb_t = (hap_bits.to(device=device, dtype=torch.int64) & 1).to(torch.bool)
    comp_lut = torch.tensor([3, 2, 1, 0, 4], device=device, dtype=torch.uint8)

    if fragment_lengths is not None:
        eff_len = fragment_lengths.to(device=device, dtype=torch.int64).clamp(min=1, max=read_len)
    else:
        eff_len = torch.full((n,), read_len, device=device, dtype=torch.int64)

    if isinstance(is_forward, bool):
        fwd_scalar: Optional[bool] = is_forward
        st_t = None
        if is_forward:
            lo = p5_t
            hi = p5_t + (eff_len - 1)
        else:
            lo = p5_t - (eff_len - 1)
            hi = p5_t
    else:
        fwd_scalar = None
        st_t = is_forward.to(device=device, dtype=torch.bool)
        lo = torch.where(st_t, p5_t, p5_t - (eff_len - 1))
        hi = torch.where(st_t, p5_t + (eff_len - 1), p5_t)

    idx0 = torch.searchsorted(snp_gpos_t, lo, right=False)
    r = 0
    while True:
        idx = idx0 + r
        in_b = idx < m
        if not bool(in_b.any()):
            break
        safe_idx = idx.clamp(max=m - 1)
        hit = in_b & (snp_gpos_t[safe_idx] <= hi)
        if not bool(hit.any()):
            break

        ai = torch.nonzero(hit, as_tuple=False).squeeze(1)
        k = idx[ai]
        g = snp_gpos_t[k]
        if fwd_scalar is True:
            j = g - p5_t[ai]
        elif fwd_scalar is False:
            j = p5_t[ai] - g
        else:
            assert st_t is not None
            j = torch.where(st_t[ai], g - p5_t[ai], p5_t[ai] - g)

        valid_j = (j >= 0) & (j < eff_len[ai])
        if bool(valid_j.any()):
            ai = ai[valid_j]
            k = k[valid_j]
            j = j[valid_j]
            not_n = out[ai, j] < 4
            if bool(not_n.any()):
                ai = ai[not_n]
                k = k[not_n]
                j = j[not_n]
                alleles = torch.where(hb_t[ai], hap1_t[k], hap0_t[k])
                if fwd_scalar is True:
                    out[ai, j] = alleles
                elif fwd_scalar is False:
                    out[ai, j] = comp_lut[alleles.long()]
                else:
                    assert st_t is not None
                    out[ai, j] = torch.where(st_t[ai], alleles, comp_lut[alleles.long()])
        r += 1

    return out


def apply_paired_snp_overlay_np(
    left: np.ndarray,
    right: np.ndarray,
    frag_gpos: np.ndarray,
    frag_lengths: np.ndarray,
    strand_bits: np.ndarray,
    table: DiploidSNPTable,
    *,
    total_genome_len: Optional[int] = None,
    inplace: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply phased diploid SNPs consistently across both left (+) and right (-) mates (CPU)."""
    gp = np.asarray(frag_gpos, dtype=np.int64)
    fl = np.asarray(frag_lengths, dtype=np.int64)
    rp = gp + fl - 1
    if total_genome_len is not None:
        rp = np.clip(rp, 0, int(total_genome_len) - 1)
    hap_bits = np.asarray(strand_bits, dtype=np.int64) & 1

    l_out = apply_diploid_snps_np(
        left,
        gp,
        True,
        hap_bits,
        table.gpos,
        table.hap0,
        table.hap1,
        fragment_lengths=fl,
        inplace=inplace,
    )
    r_out = apply_diploid_snps_np(
        right,
        rp,
        False,
        hap_bits,
        table.gpos,
        table.hap0,
        table.hap1,
        fragment_lengths=fl,
        inplace=inplace,
    )
    return l_out, r_out


def apply_paired_snp_overlay_torch(
    left,
    right,
    frag_gpos,
    frag_lengths,
    strand_bits,
    snp_gpos_t,
    hap0_t,
    hap1_t,
    *,
    total_genome_len: Optional[int] = None,
    inplace: bool = False,
):
    """Apply phased diploid SNPs consistently across both left (+) and right (-) mates (GPU/CPU)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for apply_paired_snp_overlay_torch")

    device = left.device
    gp = frag_gpos.to(device=device, dtype=torch.int64)
    fl = frag_lengths.to(device=device, dtype=torch.int64)
    rp = gp + fl - 1
    if total_genome_len is not None:
        rp = rp.clamp(min=0, max=int(total_genome_len) - 1)
    hap_bits = strand_bits.to(device=device, dtype=torch.int64) & 1

    l_out = apply_diploid_snps_torch(
        left,
        gp,
        True,
        hap_bits,
        snp_gpos_t,
        hap0_t,
        hap1_t,
        fragment_lengths=fl,
        inplace=inplace,
    )
    r_out = apply_diploid_snps_torch(
        right,
        rp,
        False,
        hap_bits,
        snp_gpos_t,
        hap0_t,
        hap1_t,
        fragment_lengths=fl,
        inplace=inplace,
    )
    return l_out, r_out


class DiploidSNPOverlay:
    """``ContributorOverlayHook`` injecting phased diploid SNPs via CPU or GPU ``searchsorted``.

    Plugs directly into :attr:`ContributorSpec.haplotype_overlay` in
    :class:`cfdna_gen.core.engine.FastCfDNAEngine`, and also exposes
    :meth:`apply_torch` for direct GPU tensor pipelines.
    """

    def __init__(
        self,
        table: DiploidSNPTable,
        genome: PackedGenome,
        *,
        device: str = "cpu",
    ) -> None:
        self.table = table
        self.offsets = np.ascontiguousarray(genome.offsets, dtype=np.int64)
        self.total_genome_len = int(genome.total_length)
        self.device_spec = str(device)
        self._gpu_cache: dict[str, Tuple[Any, Any, Any]] = {}

    def _resolve_torch_device(self, explicit_device: Optional[str] = None):
        if not _HAS_TORCH:
            return None
        spec = explicit_device if explicit_device is not None else self.device_spec
        if spec == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if spec.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {spec!r} requested but CUDA is unavailable")
        return torch.device(spec)

    def _get_tensors(self, device) -> Tuple[Any, Any, Any]:
        key = str(device)
        if key not in self._gpu_cache:
            self._gpu_cache[key] = (
                torch.from_numpy(self.table.gpos).to(device=device, dtype=torch.int64),
                torch.from_numpy(self.table.hap0).to(device=device, dtype=torch.uint8),
                torch.from_numpy(self.table.hap1).to(device=device, dtype=torch.uint8),
            )
        return self._gpu_cache[key]

    def apply_torch(
        self,
        left,
        right,
        frag_gpos,
        frag_lengths,
        strand_bits,
        *,
        inplace: bool = False,
    ):
        """Run native zero-copy GPU/CPU ``torch.searchsorted`` paired-end SNP overlay."""
        snp_gpos_t, hap0_t, hap1_t = self._get_tensors(left.device)
        return apply_paired_snp_overlay_torch(
            left,
            right,
            frag_gpos,
            frag_lengths,
            strand_bits,
            snp_gpos_t,
            hap0_t,
            hap1_t,
            total_genome_len=self.total_genome_len,
            inplace=inplace,
        )

    def __call__(self, codes: np.ndarray, context: Dict[str, Any]) -> np.ndarray:
        """``ContributorOverlayHook`` entry point invoked by ``FastCfDNAEngine``."""
        if len(self.table) == 0 or codes.size == 0:
            return np.asarray(codes, dtype=np.uint8)

        chrom_indices = np.asarray(context["chrom_indices"], dtype=np.int64)
        starts = np.asarray(context["starts"], dtype=np.int64)
        frag_lengths = np.asarray(context["fragment_lengths"], dtype=np.int64)
        strand_bits = np.asarray(context["strand_bits"], dtype=np.int64)
        end = str(context.get("end", "left")).lower()

        frag_gpos = self.offsets[chrom_indices] + starts
        is_forward = end != "right"
        if is_forward:
            p5 = frag_gpos
        else:
            p5 = np.clip(frag_gpos + frag_lengths - 1, 0, self.total_genome_len - 1)
        hap_bits = strand_bits & 1

        use_gpu = (
            _HAS_TORCH
            and self.device_spec != "cpu"
            and (
                self.device_spec.startswith("cuda")
                or (self.device_spec == "auto" and torch.cuda.is_available() and codes.shape[0] >= 4096)
            )
        )
        if use_gpu:
            dev = self._resolve_torch_device()
            snp_gpos_t, hap0_t, hap1_t = self._get_tensors(dev)
            seq_t = torch.from_numpy(np.ascontiguousarray(codes, dtype=np.uint8)).to(device=dev)
            p5_t = torch.from_numpy(np.ascontiguousarray(p5, dtype=np.int64)).to(device=dev)
            fl_t = torch.from_numpy(np.ascontiguousarray(frag_lengths, dtype=np.int64)).to(device=dev)
            hb_t = torch.from_numpy(np.ascontiguousarray(hap_bits, dtype=np.int64)).to(device=dev)
            out_t = apply_diploid_snps_torch(
                seq_t,
                p5_t,
                is_forward,
                hb_t,
                snp_gpos_t,
                hap0_t,
                hap1_t,
                fragment_lengths=fl_t,
                inplace=True,
            )
            return out_t.cpu().numpy()

        return apply_diploid_snps_np(
            codes,
            p5,
            is_forward,
            hap_bits,
            self.table.gpos,
            self.table.hap0,
            self.table.hap1,
            fragment_lengths=frag_lengths,
            inplace=False,
        )


__all__ = [
    "DiploidSNPOverlay",
    "DiploidSNPTable",
    "apply_diploid_snps_np",
    "apply_diploid_snps_torch",
    "apply_paired_snp_overlay_np",
    "apply_paired_snp_overlay_torch",
]

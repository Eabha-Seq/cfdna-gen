"""Deterministic, vectorized somatic SNV and 1-30 bp indel overlay for cfDNA molecules.

Injects somatic tumor and clonal hematopoiesis (CHIP) variants onto original
double-stranded molecules prior to pre-PCR DNA damage and duplex UMI PCR
amplification, maintaining exact realized VAF and R1/R2 read-pair coordinate
integrity.

Also provides :class:`SomaticOverlayHook`, which implements the Wave 0
:class:`cfdna_gen.core.contributors.ContributorOverlayHook` protocol for direct
integration with :class:`cfdna_gen.core.engine.FastCfDNAEngine`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..genome import COMPLEMENT_LUT, PackedGenome, normalize_contig_name

_BASE_TO_CODE: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
MAX_SOMATIC_INDEL_BP = 30


def encode_acgt(seq: str) -> np.ndarray:
    """Encode a strict ACGT sequence string to a uint8 array (A=0, C=1, G=2, T=3)."""
    upper = seq.strip().upper()
    if not upper:
        raise ValueError("Allele sequence must be non-empty")
    out = np.empty(len(upper), dtype=np.uint8)
    for idx, ch in enumerate(upper):
        code = _BASE_TO_CODE.get(ch)
        if code is None:
            raise ValueError(f"Invalid nucleotide {ch!r} in allele {seq!r}; expected A/C/G/T")
        out[idx] = code
    return out


def _deterministic_variant_seed(base_seed: int, variant: SomaticVariant) -> int:
    payload = f"{base_seed}|{variant.chrom}|{variant.pos0}|{variant.ref}|{variant.alt}|{variant.variant_class}"
    digest = hashlib.blake2b(payload.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


@dataclass(frozen=True)
class SomaticVariant:
    """Exact 0-based somatic or CHIP SNV / small indel (1-30 bp) specification."""

    chrom: str
    pos0: int
    ref: str
    alt: str
    vaf: float
    gene: str = ""
    hgvs_p: str = ""
    variant_id: str = ""
    variant_class: str = "somatic"  # "somatic" | "chip"
    source: str = ""
    source_id: str = ""
    shared_with_solid_tumor: bool = False

    def __post_init__(self) -> None:
        norm_chrom = normalize_contig_name(self.chrom)
        object.__setattr__(self, "chrom", norm_chrom)
        ref_u = self.ref.strip().upper()
        alt_u = self.alt.strip().upper()
        object.__setattr__(self, "ref", ref_u)
        object.__setattr__(self, "alt", alt_u)

        if self.pos0 < 0:
            raise ValueError(f"pos0 must be >= 0, got {self.pos0}")
        if not ref_u or not alt_u:
            raise ValueError("ref and alt must be non-empty")
        if ref_u == alt_u:
            raise ValueError(f"ref and alt must differ (got {ref_u!r})")
        # Validate strict ACGT bases
        encode_acgt(ref_u)
        encode_acgt(alt_u)
        if abs(len(alt_u) - len(ref_u)) > MAX_SOMATIC_INDEL_BP:
            raise ValueError(
                f"Indel length |len(alt)-len(ref)|={abs(len(alt_u) - len(ref_u))} "
                f"exceeds maximum supported {MAX_SOMATIC_INDEL_BP} bp"
            )
        if not (0.0 <= float(self.vaf) <= 1.0):
            raise ValueError(f"vaf must be in [0.0, 1.0], got {self.vaf}")
        if not self.variant_id:
            vid = f"{norm_chrom}:{self.pos0 + 1}:{ref_u}>{alt_u}"
            object.__setattr__(self, "variant_id", vid)

    @property
    def pos1(self) -> int:
        return int(self.pos0) + 1

    @property
    def is_snv(self) -> bool:
        return len(self.ref) == 1 and len(self.alt) == 1

    @property
    def is_indel(self) -> bool:
        return len(self.ref) != len(self.alt)

    @property
    def indel_delta(self) -> int:
        """Signed length delta ``len(alt) - len(ref)`` (negative for DEL, positive for INS)."""
        return len(self.alt) - len(self.ref)

    @property
    def abs_indel_size(self) -> int:
        return abs(len(self.alt) - len(self.ref))

    @property
    def variant_type(self) -> str:
        if len(self.ref) == 1 and len(self.alt) == 1:
            return "SNV"
        if len(self.alt) < len(self.ref):
            return "DEL"
        if len(self.alt) > len(self.ref):
            return "INS"
        return "MNV"

    def with_vaf(self, vaf: float) -> SomaticVariant:
        return SomaticVariant(
            chrom=self.chrom,
            pos0=self.pos0,
            ref=self.ref,
            alt=self.alt,
            vaf=float(vaf),
            gene=self.gene,
            hgvs_p=self.hgvs_p,
            variant_id=self.variant_id,
            variant_class=self.variant_class,
            source=self.source,
            source_id=self.source_id,
            shared_with_solid_tumor=self.shared_with_solid_tumor,
        )


@dataclass
class VariantInjectionRecord:
    """Realized per-variant injection telemetry on original molecules (pre-PCR)."""

    variant_id: str
    chrom: str
    pos0: int
    ref: str
    alt: str
    gene: str
    variant_type: str
    variant_class: str
    target_vaf: float
    n_total_covering: int
    n_contributor_covering: int
    n_mutated: int
    realized_vaf: float
    mutated_molecule_indices: np.ndarray = field(repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "chrom": self.chrom,
            "pos0": int(self.pos0),
            "pos1": int(self.pos0) + 1,
            "ref": self.ref,
            "alt": self.alt,
            "gene": self.gene,
            "variant_type": self.variant_type,
            "variant_class": self.variant_class,
            "target_vaf": float(self.target_vaf),
            "n_total_covering": int(self.n_total_covering),
            "n_contributor_covering": int(self.n_contributor_covering),
            "n_mutated": int(self.n_mutated),
            "realized_vaf": float(self.realized_vaf),
        }


@dataclass
class SomaticInjectionResult:
    """Result of double-stranded somatic SNV/indel injection prior to PCR."""

    watson_mol: np.ndarray
    crick_on_ref_mol: np.ndarray
    eff_lengths: np.ndarray
    records: list[VariantInjectionRecord]
    molecule_variant_ids: list[str]  # length M; "" if wild-type else variant_id(s)

    def summary_rows(self) -> list[dict[str, Any]]:
        return [r.to_summary_dict() for r in self.records]


def _select_carriers(
    eligible_idx: np.ndarray,
    *,
    n_total_covering: int,
    target_vaf: float,
    allocation_mode: Literal["exact", "bernoulli"],
    denominator: Literal["all", "contributor"],
    rng: np.random.Generator,
    contributor_fraction: float | None = None,
) -> np.ndarray:
    """Select deterministic carrier molecule indices from ``eligible_idx``."""
    n_elig = len(eligible_idx)
    if n_elig == 0 or target_vaf <= 0.0:
        return np.empty(0, dtype=np.int64)

    denom = n_total_covering if denominator == "all" else n_elig
    if denom <= 0:
        return np.empty(0, dtype=np.int64)

    if allocation_mode == "bernoulli":
        if denominator == "all" and contributor_fraction is not None and contributor_fraction > 0.0:
            p_carry = min(1.0, float(target_vaf) / float(contributor_fraction))
        else:
            p_carry = min(1.0, (float(target_vaf) * float(denom)) / float(n_elig))
        mask = rng.random(n_elig) < p_carry
        return eligible_idx[mask]

    # Exact stratified count with unbiased handling of the ultra-low VAF / rare-molecule regime.
    expected = float(denom) * float(target_vaf)
    if (
        denominator == "all"
        and contributor_fraction is not None
        and contributor_fraction > 0.0
        and expected < 1.0
        and (float(n_total_covering) * float(contributor_fraction)) < 2.0
    ):
        # Avoid double-thinning when contributor molecule count itself is 0 or 1 at this locus:
        # E[n_mut] = E[n_elig] * (target_vaf / contributor_fraction) = D * target_vaf exactly.
        p_cond = min(1.0, float(target_vaf) / float(contributor_fraction))
        mask = rng.random(n_elig) < p_cond
        return eligible_idx[mask]

    base_k = int(np.floor(expected))
    frac = expected - float(base_k)
    extra = 1 if (frac > 1e-12 and float(rng.random()) < frac) else 0
    k = min(n_elig, base_k + extra)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n_elig:
        return np.asarray(eligible_idx.copy(), dtype=np.int64)
    chosen = rng.choice(n_elig, size=k, replace=False)
    chosen.sort()
    return np.asarray(eligible_idx[chosen], dtype=np.int64)


def _vectorized_splice_indel(
    mol_buf: np.ndarray,
    eff_lengths: np.ndarray,
    carry: np.ndarray,
    rel_offsets: np.ndarray,
    ref_len: int,
    alt_codes: np.ndarray,
) -> None:
    """Vectorized in-place splice of an indel into ``mol_buf[carry]`` (updates ``eff_lengths``)."""
    k = len(carry)
    if k == 0:
        return
    width = int(mol_buf.shape[1])
    alt_len = len(alt_codes)
    delta = alt_len - ref_len

    src = mol_buf[carry]  # (K, width)
    old_lens = eff_lengths[carry].astype(np.int64)
    new_lens = np.clip(old_lens + delta, 1, width)

    col = np.arange(width, dtype=np.int64)[None, :]  # (1, width)
    rel = rel_offsets[:, None]  # (K, 1)

    is_prefix = col < rel
    is_alt = (col >= rel) & (col < rel + alt_len)
    is_suffix = (col >= rel + alt_len) & (col < new_lens[:, None])

    dst = np.full((k, width), 4, dtype=np.uint8)
    # Copy prefix directly
    dst = np.where(is_prefix, src, dst)
    # Write alt allele codes
    alt_pos = np.clip(col - rel, 0, alt_len - 1)
    dst = np.where(is_alt, alt_codes[alt_pos], dst)
    # Shift suffix from src[col - delta]
    src_col = np.clip(col - delta, 0, width - 1)
    row_idx = np.arange(k, dtype=np.int64)[:, None]
    shifted = src[row_idx, src_col]
    dst = np.where(is_suffix, shifted, dst)

    mol_buf[carry] = dst
    eff_lengths[carry] = new_lens


def inject_somatic_variants_molecules(
    watson_mol: np.ndarray,
    frag_gpos: np.ndarray,
    frag_len: np.ndarray,
    contributor_ids: np.ndarray,
    *,
    target_contributor_id: int,
    variants: Sequence[SomaticVariant],
    genome: PackedGenome,
    seed: int = 42,
    allocation_mode: Literal["exact", "bernoulli"] = "exact",
    denominator: Literal["all", "contributor"] = "all",
    min_end_margin_bp: int = 2,
    existing_variant_labels: list[str] | None = None,
    contributor_fraction: float | None = None,
) -> SomaticInjectionResult:
    """Inject somatic/CHIP SNVs and 1-30 bp indels onto double-stranded molecules pre-PCR.

    Args:
        watson_mol: ``(M, W)`` uint8 array of original Watson (`+`) strand molecule bases
            (0..3 for valid bases up to ``frag_len[i]``, 4 for padding).
        frag_gpos: ``(M,)`` int64 0-based global start coordinates on ``genome``.
        frag_len: ``(M,)`` int64 current effective molecule lengths (bp).
        contributor_ids: ``(M,)`` int32 contributor index per molecule.
        target_contributor_id: Contributor index eligible to carry these variants.
        variants: Somatic or CHIP :class:`SomaticVariant` entries to inject.
        genome: Reference :class:`PackedGenome` for coordinate lookup.
        seed: Deterministic seed controlling carrier molecule selection.
        allocation_mode: ``"exact"`` for exact VAF quota (with unbiased stochastic rounding
            when expected count < 1), or ``"bernoulli"`` for independent per-molecule draws.
        denominator: ``"all"`` computes target count against total plasma depth covering the
            locus (realizing exact plasma VAF); ``"contributor"`` computes against contributor
            covering molecules only.
        min_end_margin_bp: Minimum distance from fragment ends required for indel splicing so
            flanking anchors remain intact on both sides of the indel.
        existing_variant_labels: Optional list of length ``M`` to append variant IDs into.

    Returns:
        :class:`SomaticInjectionResult` with mutated Watson & exact complementary Crick
        arrays, updated effective lengths, and per-variant realized VAF telemetry.
    """
    m = int(watson_mol.shape[0])
    w_in = int(watson_mol.shape[1]) if m > 0 else 0

    max_ins = max((max(0, v.indel_delta) for v in variants), default=0)
    w_out = w_in + max_ins
    if max_ins > 0 and m > 0:
        w_buf = np.full((m, w_out), 4, dtype=np.uint8)
        w_buf[:, :w_in] = watson_mol
    else:
        w_buf = watson_mol.copy()

    eff_len = np.asarray(frag_len, dtype=np.int64).copy()
    gpos = np.asarray(frag_gpos, dtype=np.int64)
    cids = np.asarray(contributor_ids, dtype=np.int32)
    is_target = cids == int(target_contributor_id)

    labels = list(existing_variant_labels) if existing_variant_labels is not None else [""] * m
    records: list[VariantInjectionRecord] = []

    # Track per-molecule cumulative coordinate delta from earlier indels on the same molecule
    # (prevents coordinate drift if a single molecule ever overlaps two close variants).
    mol_delta_before: dict[int, list[tuple[int, int]]] = {}

    for var in variants:
        if not genome.has_contig(var.chrom):
            records.append(
                VariantInjectionRecord(
                    variant_id=var.variant_id,
                    chrom=var.chrom,
                    pos0=var.pos0,
                    ref=var.ref,
                    alt=var.alt,
                    gene=var.gene,
                    variant_type=var.variant_type,
                    variant_class=var.variant_class,
                    target_vaf=float(var.vaf),
                    n_total_covering=0,
                    n_contributor_covering=0,
                    n_mutated=0,
                    realized_vaf=0.0,
                    mutated_molecule_indices=np.empty(0, dtype=np.int64),
                )
            )
            continue

        contig_len = genome.contig_length(var.chrom)
        ref_codes = encode_acgt(var.ref)
        alt_codes = encode_acgt(var.alt)
        ref_len = len(ref_codes)
        if var.pos0 + ref_len > contig_len:
            records.append(
                VariantInjectionRecord(
                    variant_id=var.variant_id,
                    chrom=var.chrom,
                    pos0=var.pos0,
                    ref=var.ref,
                    alt=var.alt,
                    gene=var.gene,
                    variant_type=var.variant_type,
                    variant_class=var.variant_class,
                    target_vaf=float(var.vaf),
                    n_total_covering=0,
                    n_contributor_covering=0,
                    n_mutated=0,
                    realized_vaf=0.0,
                    mutated_molecule_indices=np.empty(0, dtype=np.int64),
                )
            )
            continue

        g_site = genome.global_pos(var.chrom, var.pos0)
        margin = int(min_end_margin_bp) if var.is_indel else 0
        # Reference-span coverage: molecule [gpos, gpos + ref_frag_len) covers [g_site, g_site + ref_len)
        covers = (gpos + margin <= g_site) & (g_site + ref_len + margin <= gpos + frag_len)
        n_total_cov = int(np.count_nonzero(covers))
        contrib_cov = covers & is_target
        elig_idx = np.nonzero(contrib_cov)[0].astype(np.int64)
        n_contrib_cov = len(elig_idx)

        vrng = np.random.default_rng(_deterministic_variant_seed(seed, var))
        carry = _select_carriers(
            elig_idx,
            n_total_covering=n_total_cov,
            target_vaf=float(var.vaf),
            allocation_mode=allocation_mode,
            denominator=denominator,
            rng=vrng,
            contributor_fraction=contributor_fraction,
        )

        if len(carry) > 0:
            rel_offs = (g_site - gpos[carry]).astype(np.int64)
            if mol_delta_before:
                for idx_c, mol_i in enumerate(carry):
                    prev_list = mol_delta_before.get(int(mol_i))
                    if prev_list:
                        shift = sum(d for p_prev, d in prev_list if p_prev < g_site)
                        rel_offs[idx_c] += shift

            if var.is_snv:
                valid = (rel_offs >= 0) & (rel_offs < eff_len[carry])
                c_ok = carry[valid]
                r_ok = rel_offs[valid]
                if len(c_ok) > 0:
                    w_buf[c_ok, r_ok] = alt_codes[0]
                carry = c_ok
            elif len(ref_codes) == len(alt_codes):
                # MNV of equal length: vectorized slice overwrite
                alt_len = len(alt_codes)
                valid = (rel_offs >= 0) & (rel_offs + alt_len <= eff_len[carry])
                c_ok = carry[valid]
                r_ok = rel_offs[valid]
                if len(c_ok) > 0:
                    j_grid = np.arange(alt_len, dtype=np.int64)[None, :]
                    w_buf[c_ok[:, None], r_ok[:, None] + j_grid] = alt_codes[None, :]
                carry = c_ok
            else:
                # 1-30 bp indel: vectorized splice maintaining exact R1/R2 coordinate geometry
                valid = (rel_offs >= 0) & (rel_offs + ref_len <= eff_len[carry])
                c_ok = carry[valid]
                r_ok = rel_offs[valid]
                if len(c_ok) > 0:
                    _vectorized_splice_indel(w_buf, eff_len, c_ok, r_ok, ref_len, alt_codes)
                    delta = len(alt_codes) - ref_len
                    for mol_i in c_ok:
                        mol_delta_before.setdefault(int(mol_i), []).append((g_site, delta))
                carry = c_ok

            for mol_i in carry:
                mi = int(mol_i)
                labels[mi] = var.variant_id if not labels[mi] else f"{labels[mi]};{var.variant_id}"

        n_mut = len(carry)
        realized = (n_mut / float(n_total_cov)) if n_total_cov > 0 else 0.0
        records.append(
            VariantInjectionRecord(
                variant_id=var.variant_id,
                chrom=var.chrom,
                pos0=var.pos0,
                ref=var.ref,
                alt=var.alt,
                gene=var.gene,
                variant_type=var.variant_type,
                variant_class=var.variant_class,
                target_vaf=float(var.vaf),
                n_total_covering=n_total_cov,
                n_contributor_covering=n_contrib_cov,
                n_mutated=n_mut,
                realized_vaf=realized,
                mutated_molecule_indices=carry,
            )
        )

    # Exact Watson-Crick complementary bottom strand stored at reference offset positions
    crick_buf = COMPLEMENT_LUT[w_buf]
    if m > 0:
        col_mask = np.arange(w_out, dtype=np.int64)[None, :] >= eff_len[:, None]
        w_buf[col_mask] = 4
        crick_buf[col_mask] = 4

    return SomaticInjectionResult(
        watson_mol=w_buf,
        crick_on_ref_mol=crick_buf,
        eff_lengths=eff_len,
        records=records,
        molecule_variant_ids=labels,
    )


class SomaticOverlayHook:
    """Wave 0 ``ContributorOverlayHook`` adapter for direct ``FastCfDNAEngine`` integration.

    Applies deterministic somatic SNVs and 1-30 bp indels onto ``left`` (`+` strand)
    and ``right`` (`-` strand revcomp) read arrays using consistent per-molecule
    selection across both ends of every paired fragment.
    """

    def __init__(
        self,
        variants: Sequence[SomaticVariant],
        genome: PackedGenome,
        *,
        contributor_fraction: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.variants = list(variants)
        self.genome = genome
        self.contributor_fraction = max(float(contributor_fraction), 1e-12)
        self.seed = int(seed)
        self._by_cidx: dict[int, list[tuple[SomaticVariant, np.ndarray, np.ndarray]]] = {}
        for var in self.variants:
            if not genome.has_contig(var.chrom):
                continue
            cidx = genome.contig_index(var.chrom)
            self._by_cidx.setdefault(cidx, []).append(
                (var, encode_acgt(var.ref), encode_acgt(var.alt))
            )

    def __call__(self, codes: np.ndarray, context: Mapping[str, Any]) -> np.ndarray:
        """Transform ``(N, read_length)`` uint8 base codes for left or right fragment end."""
        if codes.size == 0 or not self._by_cidx:
            return codes
        out = codes.copy()
        n, rl = out.shape
        cidxs = np.asarray(context["chrom_indices"], dtype=np.int64)
        starts = np.asarray(context["starts"], dtype=np.int64)
        fls = np.asarray(context["fragment_lengths"], dtype=np.int64)
        sbits = np.asarray(context["strand_bits"], dtype=np.int64)
        end = str(context.get("end", "left"))
        is_right = end == "right"

        for cidx, var_entries in self._by_cidx.items():
            in_chr = cidxs == cidx
            if not np.any(in_chr):
                continue
            chr_rows = np.nonzero(in_chr)[0]
            st_c = starts[chr_rows]
            fl_c = fls[chr_rows]
            sb_c = sbits[chr_rows]
            g_off = int(self.genome.offsets[cidx])

            for var, ref_codes, alt_codes in var_entries:
                ref_len = len(ref_codes)
                alt_len = len(alt_codes)
                ov = (st_c <= var.pos0) & (var.pos0 + ref_len <= st_c + fl_c)
                if not np.any(ov):
                    continue
                ov_local = np.nonzero(ov)[0]
                # Deterministic molecule hash shared identically between left & right calls
                v_hash_salt = _deterministic_variant_seed(self.seed, var) & 0xFFFFFFFF
                mol_hash = (
                    (sb_c[ov_local].astype(np.uint64) * np.uint64(2654435761))
                    ^ (st_c[ov_local].astype(np.uint64) * np.uint64(2246822519))
                    ^ np.uint64(v_hash_salt)
                )
                u = ((mol_hash >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
                p_carry = min(1.0, float(var.vaf) / self.contributor_fraction)
                keep = u < p_carry
                if not np.any(keep):
                    continue
                hit_local = ov_local[keep]
                hit_rows = chr_rows[hit_local]

                if var.is_snv:
                    alt_b = alt_codes[0]
                    if not is_right:
                        offs = var.pos0 - st_c[hit_local]
                        m = (offs >= 0) & (offs < rl)
                        if np.any(m):
                            out[hit_rows[m], offs[m]] = alt_b
                    else:
                        offs = (st_c[hit_local] + fl_c[hit_local] - 1) - var.pos0
                        m = (offs >= 0) & (offs < rl)
                        if np.any(m):
                            out[hit_rows[m], offs[m]] = COMPLEMENT_LUT[alt_b]
                else:
                    # Indel splice on reference molecule span preserving 5'/3' coordinates
                    for loc_i, row_i in zip(hit_local, hit_rows, strict=True):
                        s0 = int(st_c[loc_i])
                        fl0 = int(fl_c[loc_i])
                        rel = int(var.pos0) - s0
                        gs = g_off + s0
                        ge = min(self.genome.total_length, gs + fl0 + max(ref_len, alt_len) + rl)
                        raw = self.genome.codes[gs:ge]
                        if rel + ref_len > len(raw):
                            continue
                        mut_mol = np.concatenate([raw[:rel], alt_codes, raw[rel + ref_len :]])
                        eff_fl = max(1, min(len(mut_mol), fl0 + alt_len - ref_len))
                        if not is_right:
                            seg = mut_mol[: min(rl, eff_fl)]
                            out[row_i, : len(seg)] = seg
                        else:
                            seg = mut_mol[max(0, eff_fl - rl) : eff_fl][::-1]
                            out[row_i, : len(seg)] = COMPLEMENT_LUT[seg]
        return np.asarray(out, dtype=np.uint8)


__all__ = [
    "MAX_SOMATIC_INDEL_BP",
    "SomaticVariant",
    "VariantInjectionRecord",
    "SomaticInjectionResult",
    "SomaticOverlayHook",
    "encode_acgt",
    "inject_somatic_variants_molecules",
]

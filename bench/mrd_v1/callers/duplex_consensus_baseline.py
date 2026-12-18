"""Transparent, strictly label-blind Duplex Consensus Variant Caller baseline.

Pipeline operating solely on blinded paired-end FASTQs + reference panel:
  1. Strips inline duplex UMI + spacer (``4M2S+T``) from R1 and R2.
  2. Maps template pairs to the 50-gene targeted panel using a fast 19-mer seed
     index, resolving exact ``(region, frag_start, frag_end, F1R2/F2R1)``
     coordinates (invariant to internal 1-30 bp indels and adapter read-through).
  3. Groups reads into ``AB`` (``F1R2``, ``A-B``) and ``BA`` (``F2R1``, ``B-A``)
     families using ``fgbio --strategy=Paired`` semantics.
  4. Forms single-strand consensus (``SSCS``) and double-strand duplex consensus
     (``DCS``), measuring empirical background error rates across Raw vs. SSCS
     vs. DCS (excluding germline polymorphisms with DCS VAF >= 20%) and tracking
     8-oxoG (``G>T``/``C>A``) and end-proximal cytosine deamination (``C>T``/``G>A``).
  5. Evaluates SNVs and 1-30 bp indels at panel loci and applies label-blind
     biophysical CHIP rejection:
       - Canonical CHIP genes (``DNMT3A, TET2, ASXL1, PPM1D, JAK2``) filtered as
         ``CHIP_GENE_FILTERED`` unless strong ctDNA shortening is observed.
       - Shared tumor/CHIP genes (``TP53``) evaluated via duplex fragment-length
         discrimination (rejecting hematopoietic-length ~167 bp clones as
         ``CHIP_LENGTH_FILTERED`` while calling shortened ~145 bp ctDNA variants).
"""

from __future__ import annotations

import gzip
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bench.core.plan import Manifest
from bench.mrd_v1.callers.base import MRDCallerInput, build_blinded_inputs
from bench.mrd_v1.schema import (
    BackgroundErrorMetrics,
    MRDCallerPrediction,
    MRDCallerRunOutput,
    VariantCall,
    save_caller_output,
)
from cfdna_gen.core.genome import CODE_TO_ASCII, PackedGenome
from cfdna_gen.core.overlays.somatic import SomaticVariant
from cfdna_gen.core.umi import canonical_duplex_key, extract_inline_umi
from cfdna_gen.domains.oncology.panels import OncologyPanel, PanelRegion

CALLER_NAME = "duplex_consensus_baseline"
CALLER_VERSION = "1.0.0"
CALL_RULE_ID = "mrd_bench_v1_duplex_chip_aware"

CANONICAL_CHIP_GENES = frozenset({"DNMT3A", "TET2", "ASXL1", "PPM1D", "JAK2"})
SHARED_TUMOR_CHIP_GENES = frozenset({"TP53"})

_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_IDX_TO_BASE = ("A", "C", "G", "T")


def revcomp(seq: str) -> str:
    return seq.translate(_RC_TRANS)[::-1]


def _iter_fastq_pairs(r1_path: Path, r2_path: Path):
    op1 = gzip.open if r1_path.name.endswith(".gz") else open
    op2 = gzip.open if r2_path.name.endswith(".gz") else open
    with op1(r1_path, "rt", encoding="ascii") as h1, op2(r2_path, "rt", encoding="ascii") as h2:
        while True:
            hdr1 = h1.readline()
            hdr2 = h2.readline()
            if not hdr1 or not hdr2:
                break
            s1 = h1.readline().rstrip("\r\n")
            h1.readline()
            q1 = h1.readline().rstrip("\r\n")
            s2 = h2.readline().rstrip("\r\n")
            h2.readline()
            q2 = h2.readline().rstrip("\r\n")
            yield s1, q1, s2, q2


class PanelKmerIndex:
    """Fast 19-mer panel seed index for exact paired-end fragment start/end anchoring."""

    def __init__(
        self,
        genome: PackedGenome,
        panel: OncologyPanel,
        *,
        k: int = 19,
        flank_bp: int = 420,
        stride: int = 1,
    ) -> None:
        self.k = int(k)
        self.flank_bp = int(flank_bp)
        self.regions: list[PanelRegion] = list(panel.regions)
        self.win_starts: list[int] = []
        self.win_seqs: list[str] = []
        self.chroms: list[str] = []
        # kmer -> (region_idx, offset_in_win) or (-1, -1) if ambiguous
        self._index: dict[str, tuple[int, int]] = {}

        for r_idx, reg in enumerate(self.regions):
            clen = genome.contig_length(reg.chrom)
            w_start = max(0, reg.start - self.flank_bp)
            w_end = min(clen, reg.end + self.flank_bp)
            g0 = genome.global_pos(reg.chrom, w_start)
            codes = genome.codes[g0 : g0 + (w_end - w_start)]
            seq = CODE_TO_ASCII[np.minimum(codes, 4)].tobytes().decode("ascii")
            self.win_starts.append(w_start)
            self.win_seqs.append(seq)
            self.chroms.append(reg.chrom)

            limit = len(seq) - self.k + 1
            idx = self._index
            for off in range(0, limit, stride):
                km = seq[off : off + self.k]
                if "N" in km:
                    continue
                if km in idx:
                    idx[km] = (-1, -1)
                else:
                    idx[km] = (r_idx, off)

    def _find_fwd_anchor(self, seq: str) -> tuple[int, int] | None:
        """Return ``(region_idx, frag_start)`` from the leftmost unique k-mer hit on ``seq``."""
        k = self.k
        slen = len(seq)
        idx = self._index
        for off in (0, 6, 12, 24, 42, 66, 92):
            if off + k > slen:
                break
            hit = idx.get(seq[off : off + k])
            if hit is not None and hit[0] >= 0:
                r_idx, w_off = hit
                return r_idx, self.win_starts[r_idx] + w_off - off
        return None

    def _find_rev_anchor(self, seq: str) -> tuple[int, int] | None:
        """Return ``(region_idx, frag_end_half_open)`` from the 5'-most k-mer hit on ``seq``."""
        k = self.k
        slen = len(seq)
        idx = self._index
        for off in (0, 6, 12, 24, 42, 66, 92):
            if off + k > slen:
                break
            km_rc = revcomp(seq[off : off + k])
            hit = idx.get(km_rc)
            if hit is not None and hit[0] >= 0:
                r_idx, w_off = hit
                ref_pos = self.win_starts[r_idx] + w_off
                return r_idx, ref_pos + k + off
        return None

    def map_pair(self, t1: str, t2: str) -> tuple[int, int, int, bool] | None:
        """Map stripped template pair ``(t1, t2)`` -> ``(region_idx, frag_start, frag_end, is_f1r2)``."""
        # Try F1R2 first (t1 forward +, t2 reverse -)
        h1_f = self._find_fwd_anchor(t1)
        if h1_f is not None:
            h2_r = self._find_rev_anchor(t2)
            if h2_r is not None and h1_f[0] == h2_r[0]:
                ins = h2_r[1] - h1_f[1]
                if 40 <= ins <= 600:
                    return h1_f[0], h1_f[1], h2_r[1], True

        # Try F2R1 (t1 reverse -, t2 forward +)
        h2_f = self._find_fwd_anchor(t2)
        if h2_f is not None:
            h1_r = self._find_rev_anchor(t1)
            if h1_r is not None and h2_f[0] == h1_r[0]:
                ins = h1_r[1] - h2_f[1]
                if 40 <= ins <= 600:
                    return h2_f[0], h2_f[1], h1_r[1], False
        return None


def _build_strand_consensus(
    reads: Sequence[tuple[str, str, str, str]],
    frag_len: int,
    *,
    min_consensus_frac: float = 0.70,
) -> str:
    """Build `+`-strand single-strand consensus (SSCS) string of length ``frag_len``.

    Each item in ``reads`` is ``(fwd_seq, fwd_q, rev_seq, rev_q)`` where ``fwd_seq`` reads
    5'->3' from ``frag_start`` and ``rev_seq`` reads 5'->3' on the `-` strand from ``frag_end-1``.
    """
    n_reads = len(reads)
    if n_reads == 0 or frag_len <= 0:
        return ""

    if n_reads == 1:
        fwd_s, fwd_q, rev_s, rev_q = reads[0]
        t_rl = len(fwd_s)
        rc_rev = revcomp(rev_s[: min(frag_len, t_rl)])
        rc_rev_q = rev_q[: min(frag_len, t_rl)][::-1]
        rc_start = max(0, frag_len - len(rc_rev))
        fwd_lim = min(frag_len, t_rl)

        out = ["N"] * frag_len
        for p in range(frag_len):
            b1 = fwd_s[p] if p < fwd_lim else None
            b2 = rc_rev[p - rc_start] if p >= rc_start else None
            if b1 is not None and b2 is not None:
                if b1 == b2:
                    out[p] = b1
                else:
                    q1 = ord(fwd_q[p])
                    q2 = ord(rc_rev_q[p - rc_start])
                    if q1 > q2 + 2:
                        out[p] = b1
                    elif q2 > q1 + 2:
                        out[p] = b2
                    else:
                        out[p] = "N"
            elif b1 is not None:
                out[p] = b1
            elif b2 is not None:
                out[p] = b2
        return "".join(out)

    # Multi-read PCR family: base-count voting across all R1/R2 observations on this strand
    counts = np.zeros((frag_len, 4), dtype=np.int32)
    for fwd_s, _fwd_q, rev_s, _rev_q in reads:
        t_rl = len(fwd_s)
        lim = min(frag_len, t_rl)
        for p in range(lim):
            bi = _BASE_TO_IDX.get(fwd_s[p])
            if bi is not None:
                counts[p, bi] += 1
        rc_rev = revcomp(rev_s[:lim])
        rc_start = frag_len - lim
        for j, ch in enumerate(rc_rev):
            bi = _BASE_TO_IDX.get(ch)
            if bi is not None:
                counts[rc_start + j, bi] += 1

    totals = counts.sum(axis=1)
    best_idx = counts.argmax(axis=1)
    best_cnt = counts[np.arange(frag_len), best_idx]
    ok = (totals > 0) & (best_cnt >= min_consensus_frac * totals)
    return "".join(_IDX_TO_BASE[int(best_idx[p])] if ok[p] else "N" for p in range(frag_len))


def _check_strand_indel_signature(
    reads: Sequence[tuple[str, str, str, str]],
    sig_ref: str,
    sig_alt: str,
    *,
    min_frac: float = 0.65,
) -> str:
    """Return ``'ALT'``, ``'REF'``, or ``'N'`` for an indel locus across one strand family."""
    n_alt = 0
    n_ref = 0
    for fwd_s, _fq, rev_s, _rq in reads:
        rc_r = revcomp(rev_s)
        hit_alt = (sig_alt in fwd_s) or (sig_alt in rc_r)
        hit_ref = (sig_ref in fwd_s) or (sig_ref in rc_r)
        if hit_alt and not hit_ref:
            n_alt += 1
        elif hit_ref and not hit_alt:
            n_ref += 1
    tot = n_alt + n_ref
    if tot == 0:
        return "N"
    if n_alt >= min_frac * tot:
        return "ALT"
    if n_ref >= min_frac * tot:
        return "REF"
    return "N"


def _ctdna_vs_chip_length_llr(lengths: Sequence[int]) -> float:
    """Biophysical log-likelihood ratio: tumor ctDNA N(145, 16) vs hematopoietic CHIP N(170, 21).

    Positive values favor shortened tumor ctDNA; negative values favor normal-length
    hematopoietic CHIP fragments.
    """
    if not lengths:
        return 0.0
    arr = np.asarray(lengths, dtype=np.float64)
    mu_t, sd_t = 145.0, 16.0
    mu_c, sd_c = 170.0, 21.0
    ll_t = -0.5 * ((arr - mu_t) / sd_t) ** 2 - np.log(sd_t)
    ll_c = -0.5 * ((arr - mu_c) / sd_c) ** 2 - np.log(sd_c)
    return float(np.sum(ll_t - ll_c))


def _classify_variant_call(
    var: SomaticVariant,
    *,
    raw_alt: int,
    raw_depth: int,
    sscs_alt: int,
    sscs_depth: int,
    dcs_alt: int,
    dcs_depth: int,
    alt_lengths: Sequence[int],
    ref_lengths: Sequence[int],
    canonical_chip_genes: frozenset[str],
    shared_tumor_chip_genes: frozenset[str],
    min_dcs_alt: int,
    min_dcs_depth: int,
) -> VariantCall:
    """Apply transparent label-blind duplex support & biophysical CHIP-rejection rules."""
    dcs_vaf = (dcs_alt / float(dcs_depth)) if dcs_depth > 0 else 0.0
    alt_mean = round(float(np.mean(alt_lengths)), 2) if alt_lengths else None
    ref_mean = round(float(np.mean(ref_lengths)), 2) if ref_lengths else None
    delta_bp = (
        round(ref_mean - alt_mean, 2)
        if (ref_mean is not None and alt_mean is not None)
        else None
    )

    if dcs_depth < min_dcs_depth:
        called = False
        status = "LOW_DEPTH"
    elif dcs_alt < min_dcs_alt:
        called = False
        status = "LOW_DCS_SUPPORT"
    elif var.gene in canonical_chip_genes:
        # Canonical CHIP genes (DNMT3A, TET2, ASXL1, PPM1D, JAK2):
        # reject as CHIP unless strong ctDNA-like fragment shortening (>= 12 bp) is observed.
        if (
            len(alt_lengths) >= 3
            and delta_bp is not None
            and delta_bp >= 12.0
            and alt_mean is not None
            and alt_mean <= 152.0
        ):
            called = True
            status = "PASS"
        else:
            called = False
            status = "CHIP_GENE_FILTERED"
    elif (
        var.gene in shared_tumor_chip_genes
        and alt_lengths
        and (dcs_alt >= 2 or dcs_vaf >= 0.003)
    ):
        # Shared tumor/CHIP gene (TP53) in the CHIP-plausible VAF regime (>=0.3% or >=2 DCS):
        # evaluate biophysical fragment-length LLR (shortened ~145 bp ctDNA vs ~170 bp CHIP).
        llr = _ctdna_vs_chip_length_llr(alt_lengths)
        if llr < 0.0:
            called = False
            status = "CHIP_LENGTH_FILTERED"
        else:
            called = True
            status = "PASS"
    else:
        called = True
        status = "PASS"

    return VariantCall(
        variant_id=var.variant_id,
        chrom=var.chrom,
        pos0=var.pos0,
        ref=var.ref,
        alt=var.alt,
        gene=var.gene,
        variant_type=var.variant_type,
        called_somatic=called,
        filter_status=status,
        raw_alt_count=int(raw_alt),
        raw_depth=int(raw_depth),
        sscs_alt_count=int(sscs_alt),
        sscs_depth=int(sscs_depth),
        dcs_alt_count=int(dcs_alt),
        dcs_depth=int(dcs_depth),
        dcs_vaf=round(dcs_vaf, 8),
        alt_mean_frag_len=alt_mean,
        ref_mean_frag_len=ref_mean,
        frag_len_delta_bp=delta_bp,
    )


def call_sample_duplex_baseline(
    sample: MRDCallerInput,
    *,
    index: PanelKmerIndex,
    candidate_variants: Sequence[SomaticVariant],
    umi_length: int = 4,
    spacer_length: int = 2,
    min_strand_reads: int = 1,
    min_dcs_alt: int = 1,
    min_dcs_depth: int = 10,
    end_window_bp: int = 5,
    canonical_chip_genes: frozenset[str] = CANONICAL_CHIP_GENES,
    shared_tumor_chip_genes: frozenset[str] = SHARED_TUMOR_CHIP_GENES,
    max_raw_bg_reads: int = 12_000,
) -> MRDCallerPrediction:
    """Run strictly label-blind duplex UMI consensus calling on one blinded FASTQ pair."""
    t0 = time.perf_counter()

    # Pre-index candidate variants by region_idx
    vars_by_region: dict[int, list[tuple[int, SomaticVariant, str, str]]] = defaultdict(list)
    masked_variant_sites: set[tuple[int, int]] = set()
    for v_idx, var in enumerate(candidate_variants):
        for r_idx, reg in enumerate(index.regions):
            if reg.contains(var.chrom, var.pos0, len(var.ref)):
                w_start = index.win_starts[r_idx]
                w_seq = index.win_seqs[r_idx]
                rel = var.pos0 - w_start
                flank = 8
                if var.is_indel and rel >= flank and rel + len(var.ref) + flank <= len(w_seq):
                    sig_ref = w_seq[rel - flank : rel + len(var.ref) + flank]
                    sig_alt = w_seq[rel - flank : rel] + var.alt + w_seq[rel + len(var.ref) : rel + len(var.ref) + flank]
                else:
                    sig_ref = ""
                    sig_alt = ""
                vars_by_region[r_idx].append((v_idx, var, sig_ref, sig_alt))
                for off in range(max(len(var.ref), len(var.alt)) + 2):
                    masked_variant_sites.add((r_idx, var.pos0 + off))
                break

    # Step 1: Stream blinded FASTQ pairs -> extract inline duplex UMI -> map & group families
    # family key: (region_idx, frag_start, frag_end, canonical_umi_pair) -> [ab_reads, ba_reads]
    families: dict[tuple[int, int, int, str], tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]] = {}
    n_raw_pairs = 0
    n_mapped = 0

    # Raw read error counters (sampled up to max_raw_bg_reads mapped pairs for speed)
    raw_bg_obs: dict[tuple[int, int], list[int]] = {}  # (r_idx, pos0) -> [total, nonref]

    # Raw variant support counters
    n_vars = len(candidate_variants)
    raw_alt = [0] * n_vars
    raw_dep = [0] * n_vars
    sscs_alt = [0] * n_vars
    sscs_dep = [0] * n_vars
    dcs_alt = [0] * n_vars
    dcs_dep = [0] * n_vars
    alt_lens: list[list[int]] = [[] for _ in range(n_vars)]
    ref_lens: list[list[int]] = [[] for _ in range(n_vars)]

    for s1, q1, s2, q2 in _iter_fastq_pairs(sample.r1_path, sample.r2_path):
        n_raw_pairs += 1
        u1, _sp1, t1 = extract_inline_umi(s1, umi_length, spacer_length)
        u2, _sp2, t2 = extract_inline_umi(s2, umi_length, spacer_length)
        tq1 = q1[umi_length + spacer_length :]
        tq2 = q2[umi_length + spacer_length :]

        mapped = index.map_pair(t1, t2)
        if mapped is None:
            continue
        n_mapped += 1
        r_idx, frag_start, frag_end, is_f1r2 = mapped
        pair_key, strand_tag = canonical_duplex_key(u1, u2, is_f1r2)
        fkey = (r_idx, frag_start, frag_end, pair_key)
        entry = families.get(fkey)
        if entry is None:
            entry = ([], [])
            families[fkey] = entry

        if strand_tag == "AB":
            fwd_s, fwd_q, rev_s, rev_q = t1, tq1, t2, tq2
            entry[0].append((fwd_s, fwd_q, rev_s, rev_q))
        else:
            fwd_s, fwd_q, rev_s, rev_q = t2, tq2, t1, tq1
            entry[1].append((fwd_s, fwd_q, rev_s, rev_q))

        # Raw background error tally on bounded read subset (germline masked after DCS pass)
        if n_mapped <= max_raw_bg_reads:
            frag_len = frag_end - frag_start
            w_start = index.win_starts[r_idx]
            w_seq = index.win_seqs[r_idx]
            rel_s = frag_start - w_start
            lim = min(frag_len, len(fwd_s))
            if rel_s >= 0 and rel_s + lim <= len(w_seq):
                ref_slice = w_seq[rel_s : rel_s + lim]
                for j in range(lim):
                    rb = ref_slice[j]
                    ob = fwd_s[j]
                    if rb == "N" or ob == "N":
                        continue
                    pos0 = frag_start + j
                    if (r_idx, pos0) in masked_variant_sites:
                        continue
                    cell = raw_bg_obs.get((r_idx, pos0))
                    if cell is None:
                        raw_bg_obs[(r_idx, pos0)] = [1, 1 if ob != rb else 0]
                    else:
                        cell[0] += 1
                        if ob != rb:
                            cell[1] += 1

        # Raw variant tally at candidate loci
        reg_vars = vars_by_region.get(r_idx)
        if reg_vars:
            frag_len = frag_end - frag_start
            for v_idx, var, sig_ref, sig_alt in reg_vars:
                if not (frag_start <= var.pos0 and var.pos0 + len(var.ref) <= frag_end):
                    continue
                if var.is_snv:
                    p = var.pos0 - frag_start
                    ob = "N"
                    if p < len(fwd_s):
                        ob = fwd_s[p]
                    else:
                        rp = (frag_len - 1) - p
                        if 0 <= rp < len(rev_s):
                            ob = rev_s[rp].translate(_RC_TRANS)
                    if ob != "N":
                        raw_dep[v_idx] += 1
                        if ob == var.alt:
                            raw_alt[v_idx] += 1
                elif sig_alt and sig_ref:
                    if sig_alt in fwd_s:
                        raw_dep[v_idx] += 1
                        raw_alt[v_idx] += 1
                    elif sig_ref in fwd_s:
                        raw_dep[v_idx] += 1

    # Step 2: Collapse families into SSCS_AB, SSCS_BA, and true DCS
    n_sscs_families = 0
    n_dcs_families = 0

    # Store per-position SSCS & DCS observation counts so germline polymorphic sites
    # (DCS VAF >= 0.20) are cleanly identified and excluded from background error metrics.
    dcs_site_counts: dict[tuple[int, int], list[int]] = {}  # [total, nonref]
    sscs_site_counts: dict[tuple[int, int], list[int]] = {}  # [total, nonref]

    # Substitution-specific SSCS & DCS counters (tracked per site so germline sites are excluded)
    # Keys: (r_idx, pos0) -> [oxog_mm, oxog_tot, deam_end_mm, deam_end_tot, deam_int_mm, deam_int_tot]
    sscs_spec_counts: dict[tuple[int, int], list[int]] = {}
    dcs_spec_counts: dict[tuple[int, int], list[int]] = {}

    for (r_idx, frag_start, frag_end, _pair_key), (ab_reads, ba_reads) in families.items():
        frag_len = frag_end - frag_start
        w_start = index.win_starts[r_idx]
        w_seq = index.win_seqs[r_idx]
        rel_s = frag_start - w_start
        if rel_s < 0 or rel_s + frag_len > len(w_seq):
            continue
        ref_slice = w_seq[rel_s : rel_s + frag_len]

        has_ab = len(ab_reads) >= min_strand_reads
        has_ba = len(ba_reads) >= min_strand_reads
        if not has_ab and not has_ba:
            continue

        # Check panel indel loci first so indel-carrying molecules don't skew SNV background counts
        mol_has_indel = False
        reg_vars = vars_by_region.get(r_idx, [])
        for v_idx, var, sig_ref, sig_alt in reg_vars:
            if not var.is_indel or not sig_alt or not sig_ref:
                continue
            if not (frag_start + 4 <= var.pos0 and var.pos0 + len(var.ref) + 4 <= frag_end):
                continue
            ab_state = _check_strand_indel_signature(ab_reads, sig_ref, sig_alt) if has_ab else "N"
            ba_state = _check_strand_indel_signature(ba_reads, sig_ref, sig_alt) if has_ba else "N"
            if ab_state in ("ALT", "REF"):
                sscs_dep[v_idx] += 1
                if ab_state == "ALT":
                    sscs_alt[v_idx] += 1
                    mol_has_indel = True
            if ba_state in ("ALT", "REF"):
                sscs_dep[v_idx] += 1
                if ba_state == "ALT":
                    sscs_alt[v_idx] += 1
                    mol_has_indel = True
            if has_ab and has_ba and ab_state == ba_state and ab_state in ("ALT", "REF"):
                dcs_dep[v_idx] += 1
                if ab_state == "ALT":
                    dcs_alt[v_idx] += 1
                    alt_lens[v_idx].append(frag_len)
                    mol_has_indel = True
                else:
                    ref_lens[v_idx].append(frag_len)

        sscs_ab = _build_strand_consensus(ab_reads, frag_len) if has_ab else ""
        sscs_ba = _build_strand_consensus(ba_reads, frag_len) if has_ba else ""
        if has_ab:
            n_sscs_families += 1
        if has_ba:
            n_sscs_families += 1
        is_duplex = has_ab and has_ba
        if is_duplex:
            n_dcs_families += 1

        # Evaluate SNV loci on SSCS and DCS
        for v_idx, var, _sr, _sa in reg_vars:
            if not var.is_snv:
                continue
            p = var.pos0 - frag_start
            if not (0 <= p < frag_len):
                continue
            b_ab = sscs_ab[p] if has_ab else "N"
            b_ba = sscs_ba[p] if has_ba else "N"
            if b_ab != "N":
                sscs_dep[v_idx] += 1
                if b_ab == var.alt:
                    sscs_alt[v_idx] += 1
            if b_ba != "N":
                sscs_dep[v_idx] += 1
                if b_ba == var.alt:
                    sscs_alt[v_idx] += 1
            if is_duplex and b_ab != "N" and b_ab == b_ba:
                dcs_dep[v_idx] += 1
                if b_ab == var.alt:
                    dcs_alt[v_idx] += 1
                    alt_lens[v_idx].append(frag_len)
                elif b_ab == var.ref:
                    ref_lens[v_idx].append(frag_len)

        if mol_has_indel:
            continue

        # Background error tallies across non-variant positions (SSCS_AB, SSCS_BA, and DCS)
        for strand_seq, is_ab_strand in ((sscs_ab, True), (sscs_ba, False)):
            if not strand_seq:
                continue
            for p in range(frag_len):
                ob = strand_seq[p]
                rb = ref_slice[p]
                if ob == "N" or rb == "N":
                    continue
                pos0 = frag_start + p
                key = (r_idx, pos0)
                if key in masked_variant_sites:
                    continue
                sc = sscs_site_counts.get(key)
                is_mm = ob != rb
                if sc is None:
                    sscs_site_counts[key] = [1, 1 if is_mm else 0]
                else:
                    sc[0] += 1
                    if is_mm:
                        sc[1] += 1

                # Track strand-specific 8-oxoG (G>T on AB, C>A on BA) and deamination (C>T on AB, G>A on BA)
                dist = p if p < (frag_len - 1 - p) else (frag_len - 1 - p)
                sp = sscs_spec_counts.get(key)
                if sp is None:
                    sp = [0, 0, 0, 0, 0, 0]
                    sscs_spec_counts[key] = sp
                if is_ab_strand:
                    if rb == "G":
                        sp[1] += 1
                        if ob == "T":
                            sp[0] += 1
                    elif rb == "C":
                        if dist < end_window_bp:
                            sp[3] += 1
                            if ob == "T":
                                sp[2] += 1
                        else:
                            sp[5] += 1
                            if ob == "T":
                                sp[4] += 1
                else:
                    if rb == "C":
                        sp[1] += 1
                        if ob == "A":
                            sp[0] += 1
                    elif rb == "G":
                        if dist < end_window_bp:
                            sp[3] += 1
                            if ob == "A":
                                sp[2] += 1
                        else:
                            sp[5] += 1
                            if ob == "A":
                                sp[4] += 1

        if is_duplex:
            for p in range(frag_len):
                b1 = sscs_ab[p]
                b2 = sscs_ba[p]
                rb = ref_slice[p]
                if b1 == "N" or b1 != b2 or rb == "N":
                    continue
                pos0 = frag_start + p
                key = (r_idx, pos0)
                if key in masked_variant_sites:
                    continue
                dc = dcs_site_counts.get(key)
                is_mm = b1 != rb
                if dc is None:
                    dcs_site_counts[key] = [1, 1 if is_mm else 0]
                else:
                    dc[0] += 1
                    if is_mm:
                        dc[1] += 1

                dist = p if p < (frag_len - 1 - p) else (frag_len - 1 - p)
                sp = dcs_spec_counts.get(key)
                if sp is None:
                    sp = [0, 0, 0, 0, 0, 0]
                    dcs_spec_counts[key] = sp
                if rb in ("G", "C"):
                    sp[1] += 1
                    if (rb == "G" and b1 == "T") or (rb == "C" and b1 == "A"):
                        sp[0] += 1
                    if dist < end_window_bp:
                        sp[3] += 1
                        if (rb == "C" and b1 == "T") or (rb == "G" and b1 == "A"):
                            sp[2] += 1
                    else:
                        sp[5] += 1
                        if (rb == "C" and b1 == "T") or (rb == "G" and b1 == "A"):
                            sp[4] += 1

    # Identify germline polymorphic sites (DCS alt fraction >= 20%) and exclude from error floor
    germline_sites: set[tuple[int, int]] = set()
    for key, (tot, mm) in dcs_site_counts.items():
        if tot >= 5 and (mm / float(tot)) >= 0.20:
            germline_sites.add(key)

    raw_tot = raw_mm = 0
    for key, (tot, mm) in raw_bg_obs.items():
        if key not in germline_sites:
            raw_tot += tot
            raw_mm += mm

    sscs_tot = sscs_mm = 0
    for key, (tot, mm) in sscs_site_counts.items():
        if key not in germline_sites:
            sscs_tot += tot
            sscs_mm += mm

    dcs_tot = dcs_mm = 0
    for key, (tot, mm) in dcs_site_counts.items():
        if key not in germline_sites:
            dcs_tot += tot
            dcs_mm += mm

    s_ox_mm = s_ox_tot = s_de_mm = s_de_tot = s_di_mm = s_di_tot = 0
    for key, sp in sscs_spec_counts.items():
        if key in germline_sites:
            continue
        s_ox_mm += sp[0]
        s_ox_tot += sp[1]
        s_de_mm += sp[2]
        s_de_tot += sp[3]
        s_di_mm += sp[4]
        s_di_tot += sp[5]

    d_ox_mm = d_ox_tot = d_de_mm = d_de_tot = 0
    for key, sp in dcs_spec_counts.items():
        if key in germline_sites:
            continue
        d_ox_mm += sp[0]
        d_ox_tot += sp[1]
        d_de_mm += sp[2]
        d_de_tot += sp[3]

    bg = BackgroundErrorMetrics(
        raw_mismatches=raw_mm,
        raw_bases=raw_tot,
        raw_error_rate=(raw_mm / float(raw_tot)) if raw_tot > 0 else 0.0,
        sscs_mismatches=sscs_mm,
        sscs_bases=sscs_tot,
        sscs_error_rate=(sscs_mm / float(sscs_tot)) if sscs_tot > 0 else 0.0,
        dcs_mismatches=dcs_mm,
        dcs_bases=dcs_tot,
        dcs_error_rate=(dcs_mm / float(dcs_tot)) if dcs_tot > 0 else 0.0,
        sscs_oxog_mismatches=s_ox_mm,
        sscs_oxog_bases=s_ox_tot,
        sscs_oxog_rate=(s_ox_mm / float(s_ox_tot)) if s_ox_tot > 0 else 0.0,
        dcs_oxog_mismatches=d_ox_mm,
        dcs_oxog_bases=d_ox_tot,
        dcs_oxog_rate=(d_ox_mm / float(d_ox_tot)) if d_ox_tot > 0 else 0.0,
        sscs_deam_end_mismatches=s_de_mm,
        sscs_deam_end_bases=s_de_tot,
        sscs_deam_end_rate=(s_de_mm / float(s_de_tot)) if s_de_tot > 0 else 0.0,
        sscs_deam_interior_mismatches=s_di_mm,
        sscs_deam_interior_bases=s_di_tot,
        sscs_deam_interior_rate=(s_di_mm / float(s_di_tot)) if s_di_tot > 0 else 0.0,
        dcs_deam_end_mismatches=d_de_mm,
        dcs_deam_end_bases=d_de_tot,
        dcs_deam_end_rate=(d_de_mm / float(d_de_tot)) if d_de_tot > 0 else 0.0,
    )

    # Step 3: Variant calling & CHIP filtering
    calls: list[VariantCall] = []
    for v_idx, var in enumerate(candidate_variants):
        calls.append(
            _classify_variant_call(
                var,
                raw_alt=raw_alt[v_idx],
                raw_depth=raw_dep[v_idx],
                sscs_alt=sscs_alt[v_idx],
                sscs_depth=sscs_dep[v_idx],
                dcs_alt=dcs_alt[v_idx],
                dcs_depth=dcs_dep[v_idx],
                alt_lengths=alt_lens[v_idx],
                ref_lengths=ref_lens[v_idx],
                canonical_chip_genes=canonical_chip_genes,
                shared_tumor_chip_genes=shared_tumor_chip_genes,
                min_dcs_alt=min_dcs_alt,
                min_dcs_depth=min_dcs_depth,
            )
        )

    somatic_pass = [c for c in calls if c.called_somatic]
    chip_filtered = [c for c in calls if c.filter_status in ("CHIP_GENE_FILTERED", "CHIP_LENGTH_FILTERED")]
    mrd_call = "MRD_POSITIVE" if len(somatic_pass) >= 1 else "MRD_NEGATIVE"
    max_vaf = max((c.dcs_vaf for c in somatic_pass), default=0.0)
    mean_vaf = float(np.mean([c.dcs_vaf for c in somatic_pass])) if somatic_pass else 0.0
    n_total_mols = len(families)
    duplex_rate = (n_dcs_families / float(n_total_mols)) if n_total_mols > 0 else 0.0

    return MRDCallerPrediction(
        sample_id=sample.sample_id,
        caller=CALLER_NAME,
        mrd_call=mrd_call,
        n_somatic_calls=len(somatic_pass),
        n_chip_filtered=len(chip_filtered),
        max_somatic_vaf=round(max_vaf, 8),
        mean_somatic_vaf=round(mean_vaf, 8),
        n_raw_read_pairs=n_raw_pairs,
        n_mapped_pairs=n_mapped,
        n_sscs_families=n_sscs_families,
        n_dcs_families=n_dcs_families,
        duplex_recovery_rate=round(duplex_rate, 6),
        background_error=bg,
        variant_calls=calls,
        input_source="blinded_fastq_duplex_umi",
        runtime_seconds=round(time.perf_counter() - t0, 3),
        details={
            "n_germline_sites_masked": len(germline_sites),
            "n_unique_molecules_grouped": n_total_mols,
        },
    )


def run_duplex_consensus_baseline(
    manifest: Manifest,
    *,
    work_root: str | Path,
    genome: PackedGenome,
    panel: OncologyPanel,
    candidate_variants: Sequence[SomaticVariant],
    output_path: str | Path | None = None,
    umi_length: int = 4,
    spacer_length: int = 2,
    min_strand_reads: int = 1,
    min_dcs_alt: int = 1,
    min_dcs_depth: int = 10,
) -> MRDCallerRunOutput:
    """Run the label-blind duplex consensus baseline across every blinded sample."""
    blinded_inputs = build_blinded_inputs(manifest, work_root)
    index = PanelKmerIndex(genome, panel, k=19)

    preds: list[MRDCallerPrediction] = []
    for idx, inp in enumerate(blinded_inputs, start=1):
        pred = call_sample_duplex_baseline(
            inp,
            index=index,
            candidate_variants=candidate_variants,
            umi_length=umi_length,
            spacer_length=spacer_length,
            min_strand_reads=min_strand_reads,
            min_dcs_alt=min_dcs_alt,
            min_dcs_depth=min_dcs_depth,
        )
        preds.append(pred)
        print(
            f"[mrd-call:{CALLER_NAME}] ({idx}/{len(blinded_inputs)}) {inp.sample_id} -> "
            f"{pred.mrd_call} (somatic={pred.n_somatic_calls}, chip_filt={pred.n_chip_filtered}, "
            f"dcs_err={pred.background_error.dcs_error_rate:.2e}) in {pred.runtime_seconds}s",
            flush=True,
        )

    out = MRDCallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        status="completed",
        call_rule=CALL_RULE_ID,
        input_source="blinded_fastq_duplex_umi",
        parameters={
            "umi_length": int(umi_length),
            "spacer_length": int(spacer_length),
            "min_strand_reads": int(min_strand_reads),
            "min_dcs_alt": int(min_dcs_alt),
            "min_dcs_depth": int(min_dcs_depth),
            "n_candidate_loci": len(candidate_variants),
            "canonical_chip_genes": sorted(CANONICAL_CHIP_GENES),
            "shared_tumor_chip_genes": sorted(SHARED_TUMOR_CHIP_GENES),
        },
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        predictions=preds,
        notes=[
            "Strictly label-blind duplex consensus caller: consumes ONLY blinded R1/R2 FASTQs and panel reference.",
            "Groups paired inline UMIs (fgbio --strategy=Paired semantics) into SSCS (AB/BA) and DCS families.",
            "Rejects CHIP confounders using canonical CHIP gene classification + duplex fragment-length discrimination.",
        ],
    )
    if output_path is not None:
        save_caller_output(out, output_path)
    return out


__all__ = [
    "CALLER_NAME",
    "CALLER_VERSION",
    "CALL_RULE_ID",
    "CANONICAL_CHIP_GENES",
    "SHARED_TUMOR_CHIP_GENES",
    "PanelKmerIndex",
    "call_sample_duplex_baseline",
    "run_duplex_consensus_baseline",
]

"""GRCh38 primary-assembly gaps that must not be sampled as cfDNA loci.

Ensembl primary FASTA (no ``chr`` prefix) has long N-runs on acrocentric
p-arms and centromeres. ``aligned_ar`` previously sampled those 1 Mb bins,
wrote the intended chrom/pos into the FASTQ header, then asked the
reference-conditioned AR model to generate from ``REF_PAD`` (N → no logit
bias). The emitted AT-rich DNA remaps off-locus — often onto other
acrocentrics — so tagged T21 dosage (~``1 + 0.5×FF``) collapses after BWA.

Gap-bin weight is dropped, not moved onto the same chromosome. Real cfDNA
does not place missing p-arm mass onto q-arm; dumping 15–25% extra coverage
onto 13q/14q/15q/22q outranks the mixed T21 lift of ``0.5×FF``. Fetal T21
is still 1.5× on remaining chr21 bins, so among *mappable* sequence mixed
coverage stays ``1 + 0.5×FF``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# GRCh38 / hg38, Ensembl names. Short-arm clone gaps + UCSC centromere track.
# Coordinates are 0-based, half-open. Merge overlaps before use.
_ASSEMBLY_GAP_RAW: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "1": ((122_026_460, 124_932_724),),
    "2": ((92_126_146, 94_090_557),),
    "3": ((90_587_544, 93_655_574),),
    "4": ((49_712_062, 51_743_951),),
    "5": ((46_485_901, 50_059_807),),
    "6": ((58_553_888, 59_829_934),),
    "7": ((58_169_654, 60_828_234),),
    "8": ((44_033_745, 45_877_265),),
    "9": ((43_216_315, 45_518_958),),
    "10": ((39_686_683, 41_593_521),),
    "11": ((51_057_135, 54_444_214),),
    "12": ((34_769_407, 37_185_252),),
    "13": ((0, 18_051_248),),
    "14": ((0, 18_173_523),),
    "15": ((0, 19_725_254),),
    "16": ((36_311_159, 38_280_682),),
    "17": ((22_813_680, 26_885_980),),
    "18": ((15_460_898, 18_558_084),),
    "19": ((24_498_981, 27_190_874),),
    "20": ((26_436_233, 30_038_348),),
    "21": ((0, 5_010_000), (10_864_561, 12_915_808)),
    "22": ((0, 10_510_000), (12_954_788, 15_054_318)),
    "X": ((58_605_580, 62_412_542),),
    "Y": ((10_316_945, 10_544_039), (26_614_152, 57_227_415)),
}

# A 1 Mb bin is treated as unusable when this much of it overlaps a gap.
GAP_BIN_OVERLAP = 0.50

# Fetch-time snap if the window itself is still mostly N (gap edges).
MAX_WINDOW_N_FRACTION = 0.10

# AR sequences below this identity to an ACGT reference are snapped back.
MIN_REF_IDENTITY = 0.97
MAX_KEPT_ERROR_RATE = 0.005


def _merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ordered = sorted((int(a), int(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def assembly_gaps(chrom: str) -> List[Tuple[int, int]]:
    """Merged gap intervals for one chromosome (Ensembl name)."""
    raw = _ASSEMBLY_GAP_RAW.get(str(chrom).replace("chr", ""), ())
    return _merge_intervals(raw)


def usable_intervals(chrom: str, chrom_size: int) -> List[Tuple[int, int]]:
    """Complement of ``assembly_gaps`` clipped to ``[0, chrom_size)``."""
    size = int(chrom_size)
    if size <= 0:
        return []
    usable: List[Tuple[int, int]] = []
    cursor = 0
    for start, end in assembly_gaps(chrom):
        lo = max(0, start)
        hi = min(size, end)
        if lo > cursor:
            usable.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < size:
        usable.append((cursor, size))
    return usable


def mappable_length(chrom: str, chrom_size: int) -> int:
    """``chrom_size`` minus merged assembly-gap overlap."""
    size = int(chrom_size)
    if size <= 0:
        return 0
    gap_bp = 0
    for start, end in assembly_gaps(chrom):
        lo = max(0, start)
        hi = min(size, end)
        if hi > lo:
            gap_bp += hi - lo
    return max(0, size - gap_bp)


def mappable_chrom_sizes(sizes: Dict[str, int]) -> Dict[str, int]:
    """Per-chromosome mappable lengths for dosage ratios."""
    return {str(chrom): mappable_length(str(chrom), int(size)) for chrom, size in sizes.items()}


def interval_contains(pos: int, intervals: Sequence[Tuple[int, int]]) -> bool:
    for start, end in intervals:
        if start <= pos < end:
            return True
    return False


def overlap_length(start: int, end: int, intervals: Sequence[Tuple[int, int]]) -> int:
    total = 0
    for gap_s, gap_e in intervals:
        lo = max(start, gap_s)
        hi = min(end, gap_e)
        if hi > lo:
            total += hi - lo
    return total


def n_fraction(seq: str) -> float:
    if not seq:
        return 1.0
    return seq.count("N") / len(seq) + seq.count("n") / len(seq)


def pick_usable_position(
    chrom: str,
    chrom_size: int,
    length: int,
    rng: np.random.RandomState,
) -> Optional[int]:
    """Uniform start so ``[pos, pos+length)`` lies inside a usable interval."""
    need = max(int(length), 1)
    candidates = [
        (start, end) for start, end in usable_intervals(chrom, chrom_size) if end - start >= need
    ]
    if not candidates:
        return None
    spans = np.fromiter((end - start - need + 1 for start, end in candidates), dtype=np.int64)
    total = int(spans.sum())
    if total <= 0:
        return None
    if hasattr(rng, "integers"):
        draw = int(rng.integers(0, total))
    else:
        draw = int(rng.randint(0, total))
    for (start, _end), span in zip(candidates, spans):
        if draw < span:
            return start + draw
        draw -= int(span)
    return candidates[-1][0]


def snap_position_out_of_gap(
    chrom: str,
    pos: int,
    length: int,
    chrom_size: int,
    rng: np.random.RandomState,
) -> int:
    """If ``pos`` is inside an assembly gap, move it onto usable sequence."""
    gaps = assembly_gaps(chrom)
    if not interval_contains(int(pos), gaps):
        return int(pos)
    snapped = pick_usable_position(chrom, chrom_size, length, rng)
    return int(pos) if snapped is None else int(snapped)


def fetch_acgt_window(
    fasta,
    chrom: str,
    pos: int,
    length: int,
    rng: Optional[np.random.RandomState] = None,
    max_n_fraction: float = MAX_WINDOW_N_FRACTION,
    search_offsets: Sequence[int] = (0, 2_000, 8_000, 32_000, 128_000, 512_000),
) -> Tuple[str, int]:
    """Fetch ``length`` bases, relocating if the window is too N-rich.

    Returns ``(sequence, position)``. Sequence is upper-case and padded with N
    only if the chromosome is shorter than ``length`` (should not happen after
    a successful snap).
    """
    rng = rng or np.random.RandomState(0)
    length = int(length)
    pos = int(pos)
    chrom = str(chrom)
    try:
        chrom_size = int(fasta.get_reference_length(chrom))
    except (AttributeError, KeyError, ValueError):
        chrom_size = pos + max(length, 1)

    def _read(at: int) -> str:
        at = max(0, min(int(at), max(chrom_size - 1, 0)))
        seq = fasta.fetch(chrom, at, at + length)
        if seq is None:
            seq = ""
        seq = str(seq).upper()
        if len(seq) < length:
            seq = seq + "N" * (length - len(seq))
        return seq

    seq = _read(pos)
    if n_fraction(seq) <= max_n_fraction:
        return seq, pos

    for delta in search_offsets[1:]:
        for at in (pos + delta, pos - delta):
            if at < 0 or at + length > chrom_size:
                continue
            cand = _read(at)
            if n_fraction(cand) <= max_n_fraction:
                return cand, int(at)

    snapped = pick_usable_position(chrom, chrom_size, length, rng)
    if snapped is None:
        return seq, pos
    return _read(snapped), int(snapped)


def enforce_min_ref_identity(
    seq: str,
    ref: str,
    rng: np.random.RandomState,
    min_identity: float = MIN_REF_IDENTITY,
    max_error_rate: float = MAX_KEPT_ERROR_RATE,
) -> str:
    """If ``seq`` drifted too far from an ACGT reference, snap it back.

    Keeps at most ``max_error_rate`` substitutions (AR realism budget) so BWA
    still sees the tagged locus. N bases in ``ref`` are left unchanged.
    """
    if not seq or not ref:
        return seq
    n = min(len(seq), len(ref))
    usable = [i for i in range(n) if ref[i] in "ACGT" and seq[i] in "ACGT"]
    if not usable:
        return seq
    matches = sum(1 for i in usable if seq[i] == ref[i])
    if matches / len(usable) >= min_identity:
        return seq

    out = list(seq)
    for i in usable:
        out[i] = ref[i]
    n_keep = int(np.floor(len(usable) * max_error_rate))
    mismatches = [i for i in usable if seq[i] != ref[i]]
    if n_keep > 0 and mismatches:
        keep = rng.choice(mismatches, size=min(n_keep, len(mismatches)), replace=False)
        for i in keep:
            out[i] = seq[i]
    return "".join(out)


def length_normalized_ratio(
    counts: Dict[str, int],
    sizes: Dict[str, int],
    chrom: str,
    autosomes: Sequence[str],
) -> float:
    """``(n_c / size_c) / mean_i(n_i / size_i)`` over ``autosomes``.

    For aligned_ar dosage, pass ``mappable_chrom_sizes`` so N-runs do not
    inflate the denominator of acrocentrics.
    """
    norms = []
    target = None
    for c in autosomes:
        size = float(sizes[c])
        if size <= 0:
            continue
        val = float(counts.get(c, 0)) / size
        norms.append(val)
        if c == chrom:
            target = val
    if not norms or target is None:
        return 0.0
    mean = float(np.mean(norms))
    if mean <= 0:
        return 0.0
    return target / mean

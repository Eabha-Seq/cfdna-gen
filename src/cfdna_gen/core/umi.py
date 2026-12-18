"""Duplex UMI tagging, PCR family size modeling, and strand-specific PCR errors.

Models double-stranded original cfDNA molecules ligated with paired inline
duplex UMIs (3-6 bp fixed tag + optional spacer on R1 and R2), compatible with
``fgbio GroupReadsByUmi --strategy=Paired``:

- Top-strand (Watson, ``AB`` / ``F1R2``) PCR copies receive ``umi_a + spacer``
  on R1 (forward `+` read) and ``umi_b + spacer`` on R2 (reverse `-` read).
- Bottom-strand (Crick, ``BA`` / ``F2R1``) PCR copies receive ``umi_b + spacer``
  on R1 (reverse `-` read) and ``umi_a + spacer`` on R2 (forward `+` read).

PCR family sizes follow realistic overdispersed negative-binomial or log-normal
distributions with natural strand asymmetry, yielding a realistic mix of true
duplex (``AB + BA``) families, single-strand consensus (``SSCS``) families, and
singletons. Strand-specific PCR polymerase errors are introduced *after*
molecule tagging so consensus collapsing realistically suppresses PCR noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .genome import CODE_TO_ASCII, COMPLEMENT_LUT
from .haplotypes import _TI_LUT_NP, _TV1_LUT_NP, _TV2_LUT_NP

_BASE_TO_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def _encode_spacer(spacer: str) -> np.ndarray:
    s = spacer.strip().upper()
    if not s:
        return np.empty(0, dtype=np.uint8)
    out = np.empty(len(s), dtype=np.uint8)
    for idx, ch in enumerate(s):
        code = _BASE_TO_CODE.get(ch)
        if code is None:
            raise ValueError(f"Invalid spacer nucleotide {ch!r}; expected A/C/G/T")
        out[idx] = code
    return out


@dataclass(frozen=True)
class DuplexUMIConfig:
    """Configuration for paired inline duplex UMI tagging and PCR family expansion."""

    umi_length: int = 4  # 3..6 bp fixed inline duplex tag
    spacer: str = "AT"  # 0..4 bp fixed duplex ligation spacer (e.g. 4M2S+T)
    family_size_dist: Literal["negbin", "lognormal"] = "negbin"
    mean_strand_family_size: float = 2.5  # mean PCR reads per strand (~5 reads/molecule)
    strand_dispersion: float = 1.5  # NB dispersion r (or lognormal sigma)
    strand_asymmetry_alpha: float = 1.8  # Beta(a, a) strand skew producing AB+BA and SSCS families
    max_strand_family_size: int = 32
    pcr_error_rate: float = 2.5e-4  # per-base per-copy late-cycle PCR polymerase error
    early_pcr_error_rate: float = 5.0e-5  # per-base cycle-1/early strand-branch PCR error
    pcr_transition_prob: float = 0.65  # polymerase errors are transition-enriched
    umi_seq_error_rate: float = 0.0  # optional sequencing error inside the UMI tag itself
    disallow_equal_pair: bool = True  # enforce umi_a != umi_b for unambiguous fgbio Paired grouping

    def __post_init__(self) -> None:
        if not (3 <= int(self.umi_length) <= 6):
            raise ValueError(f"umi_length must be in [3, 6], got {self.umi_length}")
        if len(self.spacer) > 4:
            raise ValueError(f"spacer length must be <= 4, got {len(self.spacer)}")
        _encode_spacer(self.spacer)
        if self.family_size_dist not in ("negbin", "lognormal"):
            raise ValueError(f"Unsupported family_size_dist: {self.family_size_dist!r}")
        if self.mean_strand_family_size <= 0.0:
            raise ValueError("mean_strand_family_size must be > 0")
        if self.strand_dispersion <= 0.0:
            raise ValueError("strand_dispersion must be > 0")
        if self.strand_asymmetry_alpha <= 0.0:
            raise ValueError("strand_asymmetry_alpha must be > 0")
        if self.pcr_error_rate < 0.0 or self.early_pcr_error_rate < 0.0:
            raise ValueError("PCR error rates must be >= 0")

    @property
    def spacer_length(self) -> int:
        return len(self.spacer)

    @property
    def prefix_length(self) -> int:
        return int(self.umi_length) + len(self.spacer)

    @property
    def fgbio_read_structure(self) -> str:
        """Return single-end ``fgbio`` read structure string (e.g. ``4M2S+T``)."""
        if self.spacer:
            return f"{self.umi_length}M{len(self.spacer)}S+T"
        return f"{self.umi_length}M+T"

    @property
    def fgbio_paired_read_structure(self) -> tuple[str, str]:
        rs = self.fgbio_read_structure
        return (rs, rs)


@dataclass
class DuplexExpansionResult:
    """Expanded paired-end reads and family-tree provenance from original molecules."""

    r1_codes: np.ndarray  # (N_reads, read_length) uint8
    r2_codes: np.ndarray  # (N_reads, read_length) uint8
    mol_indices: np.ndarray  # (N_reads,) int64 index into original molecules 0..M-1
    is_ab: np.ndarray  # (N_reads,) bool True=AB (Watson F1R2), False=BA (Crick F2R1)
    umi_a: np.ndarray  # (M, umi_length) uint8
    umi_b: np.ndarray  # (M, umi_length) uint8
    n_ab: np.ndarray  # (M,) int32 PCR copies on AB strand
    n_ba: np.ndarray  # (M,) int32 PCR copies on BA strand
    template_read_length: int
    pcr_late_error_count: int
    pcr_early_error_count: int

    @property
    def n_molecules(self) -> int:
        return int(len(self.n_ab))

    @property
    def n_reads(self) -> int:
        return int(len(self.mol_indices))

    @property
    def n_duplex_molecules(self) -> int:
        return int(np.count_nonzero((self.n_ab >= 1) & (self.n_ba >= 1)))

    @property
    def n_sscs_only_molecules(self) -> int:
        return int(np.count_nonzero((self.n_ab >= 1) ^ (self.n_ba >= 1)))

    @property
    def duplex_recovery_rate(self) -> float:
        return (self.n_duplex_molecules / float(self.n_molecules)) if self.n_molecules > 0 else 0.0

    @property
    def mean_family_size(self) -> float:
        return (self.n_reads / float(self.n_molecules)) if self.n_molecules > 0 else 0.0

    def summary_dict(self) -> dict[str, float | int]:
        return {
            "n_molecules": self.n_molecules,
            "n_reads": self.n_reads,
            "n_duplex_molecules": self.n_duplex_molecules,
            "n_sscs_only_molecules": self.n_sscs_only_molecules,
            "duplex_recovery_rate": round(self.duplex_recovery_rate, 6),
            "mean_family_size": round(self.mean_family_size, 4),
            "mean_ab_family_size": round(float(self.n_ab.mean()), 4) if self.n_molecules > 0 else 0.0,
            "mean_ba_family_size": round(float(self.n_ba.mean()), 4) if self.n_molecules > 0 else 0.0,
            "pcr_late_error_count": self.pcr_late_error_count,
            "pcr_early_error_count": self.pcr_early_error_count,
        }


def sample_duplex_umis(
    n_molecules: int,
    config: DuplexUMIConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``(umi_a, umi_b)`` fixed-length uint8 UMI tag arrays of shape ``(M, umi_length)``."""
    u = int(config.umi_length)
    if n_molecules <= 0:
        empty = np.empty((0, u), dtype=np.uint8)
        return empty, empty.copy()

    umi_a = rng.integers(0, 4, size=(n_molecules, u), dtype=np.uint8)
    umi_b = rng.integers(0, 4, size=(n_molecules, u), dtype=np.uint8)
    if config.disallow_equal_pair:
        same = np.all(umi_a == umi_b, axis=1)
        while np.any(same):
            idx = np.nonzero(same)[0]
            umi_b[idx] = rng.integers(0, 4, size=(len(idx), u), dtype=np.uint8)
            same = np.all(umi_a == umi_b, axis=1)
    return umi_a, umi_b


def sample_pcr_family_sizes(
    n_molecules: int,
    config: DuplexUMIConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-molecule ``(n_ab, n_ba)`` PCR family sizes with strand asymmetry.

    Produces a realistic mixture of:
      - true duplex molecules (``n_ab >= 1`` and ``n_ba >= 1``),
      - single-strand consensus (``SSCS``) molecules (only one strand recovered), and
      - singletons, while guaranteeing ``n_ab + n_ba >= 1`` for every sequenced molecule.
    """
    if n_molecules <= 0:
        z = np.empty(0, dtype=np.int32)
        return z, z.copy()

    mu_total = 2.0 * float(config.mean_strand_family_size)
    alpha = float(config.strand_asymmetry_alpha)
    # Strand capture/amplification asymmetry fraction p_ab ~ Beta(alpha, alpha)
    p_ab = rng.beta(alpha, alpha, size=n_molecules)
    mu_ab = np.maximum(1e-4, mu_total * p_ab)
    mu_ba = np.maximum(1e-4, mu_total * (1.0 - p_ab))

    if config.family_size_dist == "negbin":
        r = float(config.strand_dispersion)
        # Gamma-Poisson mixture: Gamma(shape=r, scale=mu/r) -> exact NegativeBinomial(r, r/(r+mu))
        lam_ab = rng.gamma(shape=r, scale=mu_ab / r)
        lam_ba = rng.gamma(shape=r, scale=mu_ba / r)
        n_ab = rng.poisson(lam_ab).astype(np.int32)
        n_ba = rng.poisson(lam_ba).astype(np.int32)
    else:
        sigma = float(config.strand_dispersion)
        # Mean-calibrated log-normal rate -> Poisson count
        lam_ab = rng.lognormal(mean=np.log(mu_ab) - 0.5 * sigma * sigma, sigma=sigma)
        lam_ba = rng.lognormal(mean=np.log(mu_ba) - 0.5 * sigma * sigma, sigma=sigma)
        n_ab = rng.poisson(np.clip(lam_ab, 0.0, 200.0)).astype(np.int32)
        n_ba = rng.poisson(np.clip(lam_ba, 0.0, 200.0)).astype(np.int32)

    cap = int(config.max_strand_family_size)
    n_ab = np.clip(n_ab, 0, cap)
    n_ba = np.clip(n_ba, 0, cap)

    # Zero-truncate total family size so every sampled molecule yields >= 1 sequenced read pair
    both_zero = (n_ab + n_ba) == 0
    if np.any(both_zero):
        zi = np.nonzero(both_zero)[0]
        pick_ab = rng.random(len(zi)) < 0.5
        n_ab[zi[pick_ab]] = 1
        n_ba[zi[~pick_ab]] = 1

    return n_ab, n_ba


def _mutate_bases_polymerase(
    bases: np.ndarray,
    transition_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply polymerase substitution spectrum (transition-biased) to 1D uint8 base array."""
    u = rng.random(len(bases), dtype=np.float32)
    tp = np.float32(transition_prob)
    tv1_end = np.float32(transition_prob + 0.5 * (1.0 - transition_prob))
    res: np.ndarray = np.where(
        u < tp,
        _TI_LUT_NP[bases],
        np.where(u < tv1_end, _TV1_LUT_NP[bases], _TV2_LUT_NP[bases]),
    ).astype(np.uint8)
    return res


def _extract_strand_templates(
    mol: np.ndarray,
    eff_lengths: np.ndarray,
    template_rl: int,
    adapter1: np.ndarray,
    adapter2: np.ndarray,
    *,
    is_crick: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract paired-end R1/R2 template arrays ``(M, template_rl)`` from Watson or Crick strand.

    - Watson (``AB``, ``is_crick=False``):
        R1 = ``watson[0 : min(t_rl, L)]`` (+ adapter1 read-through)
        R2 = ``COMPLEMENT_LUT[watson[max(0, L - t_rl) : L][::-1]]`` (+ adapter2 read-through)
    - Crick (``BA``, ``is_crick=True``):
        R1 = ``crick_on_ref[max(0, L - t_rl) : L][::-1]`` (+ adapter1 read-through)
        R2 = ``COMPLEMENT_LUT[crick_on_ref[0 : min(t_rl, L)]]`` (+ adapter2 read-through)
    """
    m = int(mol.shape[0])
    width = int(mol.shape[1])
    t_rl = int(template_rl)
    lens = np.asarray(eff_lengths, dtype=np.int64)
    col = np.arange(t_rl, dtype=np.int64)[None, :]
    row = np.arange(m, dtype=np.int64)[:, None]

    # Forward (+ end) slice: positions 0, 1, ..., t_rl - 1
    fwd_idx = np.clip(col, 0, max(0, width - 1))
    fwd_raw = mol[row, fwd_idx]

    # Reverse (- end) slice: positions L-1, L-2, ..., L-t_rl
    rev_idx = np.clip((lens[:, None] - 1) - col, 0, max(0, width - 1))
    rev_raw = mol[row, rev_idx]

    if not is_crick:
        t1 = fwd_raw.copy()
        t2 = COMPLEMENT_LUT[rev_raw]
    else:
        t1 = rev_raw.copy()
        t2 = COMPLEMENT_LUT[fwd_raw]

    # Adapter read-through whenever molecule length < template_rl
    beyond = col >= lens[:, None]
    if np.any(beyond):
        bi, bj = np.nonzero(beyond)
        ad_off = np.minimum(bj - lens[bi], len(adapter1) - 1)
        t1[bi, bj] = adapter1[ad_off]
        ad_off2 = np.minimum(bj - lens[bi], len(adapter2) - 1)
        t2[bi, bj] = adapter2[ad_off2]

    return t1, t2


def expand_duplex_pcr_reads(
    watson_mol: np.ndarray,
    crick_on_ref_mol: np.ndarray,
    eff_lengths: np.ndarray,
    config: DuplexUMIConfig,
    *,
    read_length: int = 150,
    adapter1: np.ndarray | None = None,
    adapter2: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> DuplexExpansionResult:
    """Tag original double-stranded molecules with paired duplex UMIs and simulate PCR families.

    Steps:
      1. Assign paired inline duplex UMIs ``(umi_a, umi_b)`` to each original molecule.
      2. Draw realistic strand-asymmetric PCR family sizes ``(n_ab, n_ba)``.
      3. Expand ``AB`` (Watson, ``F1R2``) and ``BA`` (Crick, ``F2R1``) reads with paired
         inline ``UMI + spacer`` prefixes (``A-B`` on AB, ``B-A`` on BA).
      4. Inject strand-specific early-cycle PCR branch errors and per-copy late-cycle
         polymerase errors *after* molecule tagging so duplex consensus suppresses them.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    m = int(watson_mol.shape[0])
    rl = int(read_length)
    pref_len = config.prefix_length
    t_rl = rl - pref_len
    if t_rl <= 10:
        raise ValueError(
            f"read_length ({rl}) too short for inline UMI+spacer prefix ({pref_len} bp)"
        )

    if adapter1 is None:
        adapter1 = np.zeros(t_rl, dtype=np.uint8)
    if adapter2 is None:
        adapter2 = np.zeros(t_rl, dtype=np.uint8)

    umi_a, umi_b = sample_duplex_umis(m, config, rng)
    n_ab, n_ba = sample_pcr_family_sizes(m, config, rng)
    spacer_codes = _encode_spacer(config.spacer)
    u_len = int(config.umi_length)
    s_len = len(spacer_codes)

    n_ab_tot = int(n_ab.sum())
    n_ba_tot = int(n_ba.sum())
    n_reads = n_ab_tot + n_ba_tot

    if m == 0 or n_reads == 0:
        empty_reads = np.empty((0, rl), dtype=np.uint8)
        return DuplexExpansionResult(
            r1_codes=empty_reads,
            r2_codes=empty_reads.copy(),
            mol_indices=np.empty(0, dtype=np.int64),
            is_ab=np.empty(0, dtype=bool),
            umi_a=umi_a,
            umi_b=umi_b,
            n_ab=n_ab,
            n_ba=n_ba,
            template_read_length=t_rl,
            pcr_late_error_count=0,
            pcr_early_error_count=0,
        )

    ab_t1, ab_t2 = _extract_strand_templates(
        watson_mol, eff_lengths, t_rl, adapter1, adapter2, is_crick=False
    )
    ba_t1, ba_t2 = _extract_strand_templates(
        crick_on_ref_mol, eff_lengths, t_rl, adapter1, adapter2, is_crick=True
    )

    # Expand AB reads then BA reads (caller/generator shuffles flowcell read order later)
    ab_mol_idx = np.repeat(np.arange(m, dtype=np.int64), n_ab)
    ba_mol_idx = np.repeat(np.arange(m, dtype=np.int64), n_ba)
    mol_indices = np.concatenate([ab_mol_idx, ba_mol_idx])
    is_ab = np.concatenate([
        np.ones(n_ab_tot, dtype=bool),
        np.zeros(n_ba_tot, dtype=bool),
    ])

    r1 = np.empty((n_reads, rl), dtype=np.uint8)
    r2 = np.empty((n_reads, rl), dtype=np.uint8)

    if n_ab_tot > 0:
        r1[:n_ab_tot, :u_len] = umi_a[ab_mol_idx]
        r2[:n_ab_tot, :u_len] = umi_b[ab_mol_idx]
        if s_len > 0:
            r1[:n_ab_tot, u_len:pref_len] = spacer_codes[None, :]
            r2[:n_ab_tot, u_len:pref_len] = spacer_codes[None, :]
        r1[:n_ab_tot, pref_len:] = ab_t1[ab_mol_idx]
        r2[:n_ab_tot, pref_len:] = ab_t2[ab_mol_idx]

    if n_ba_tot > 0:
        r1[n_ab_tot:, :u_len] = umi_b[ba_mol_idx]
        r2[n_ab_tot:, :u_len] = umi_a[ba_mol_idx]
        if s_len > 0:
            r1[n_ab_tot:, u_len:pref_len] = spacer_codes[None, :]
            r2[n_ab_tot:, u_len:pref_len] = spacer_codes[None, :]
        r1[n_ab_tot:, pref_len:] = ba_t1[ba_mol_idx]
        r2[n_ab_tot:, pref_len:] = ba_t2[ba_mol_idx]

    # Strand-specific early-cycle PCR branch errors (propagated across a sub-branch of one strand,
    # synchronized across overlapping R1 & R2 of those amplicon copies, NEVER on the opposite strand).
    early_err_cnt = 0
    if config.early_pcr_error_rate > 0.0:
        early_err_cnt = _inject_early_pcr_branch_errors(
            r1,
            r2,
            n_ab,
            n_ba,
            eff_lengths,
            pref_len=pref_len,
            template_rl=t_rl,
            rate=config.early_pcr_error_rate,
            transition_prob=config.pcr_transition_prob,
            rng=rng,
        )

    # Late-cycle per-copy PCR polymerase errors on template bases [pref_len:]
    late_err_cnt = 0
    if config.pcr_error_rate > 0.0:
        late_err_cnt = _inject_late_pcr_errors(
            r1,
            r2,
            eff_lengths[mol_indices],
            pref_len=pref_len,
            template_rl=t_rl,
            rate=config.pcr_error_rate,
            transition_prob=config.pcr_transition_prob,
            rng=rng,
        )

    # Optional sequencing errors inside the inline UMI tag itself
    if config.umi_seq_error_rate > 0.0:
        for arr in (r1, r2):
            total_u = n_reads * u_len
            k_u = int(rng.binomial(total_u, config.umi_seq_error_rate))
            if k_u > 0:
                flat_idx = rng.choice(total_u, size=k_u, replace=False)
                ui = flat_idx // u_len
                uj = flat_idx % u_len
                arr[ui, uj] = _mutate_bases_polymerase(arr[ui, uj], 0.33, rng)

    return DuplexExpansionResult(
        r1_codes=r1,
        r2_codes=r2,
        mol_indices=mol_indices,
        is_ab=is_ab,
        umi_a=umi_a,
        umi_b=umi_b,
        n_ab=n_ab,
        n_ba=n_ba,
        template_read_length=t_rl,
        pcr_late_error_count=late_err_cnt,
        pcr_early_error_count=early_err_cnt,
    )


def _inject_early_pcr_branch_errors(
    r1: np.ndarray,
    r2: np.ndarray,
    n_ab: np.ndarray,
    n_ba: np.ndarray,
    eff_lengths: np.ndarray,
    *,
    pref_len: int,
    template_rl: int,
    rate: float,
    transition_prob: float,
    rng: np.random.Generator,
) -> int:
    """Inject cycle-1/2 PCR polymerase errors on a sub-branch of a single strand family."""
    n_ab_tot = int(n_ab.sum())
    total_events = 0

    for strand_counts, row_offset in ((n_ab, 0), (n_ba, n_ab_tot)):
        active_mols = np.nonzero(strand_counts >= 2)[0]
        if len(active_mols) == 0:
            continue
        offsets = np.cumsum(strand_counts) - strand_counts + row_offset
        lens_a = np.minimum(eff_lengths[active_mols], template_rl)
        n_bases_tot = int(lens_a.sum())
        k_events = int(rng.binomial(n_bases_tot, rate))
        if k_events <= 0:
            continue

        # Sample which active molecules receive an early-cycle error proportional to length
        probs = lens_a.astype(np.float64) / float(n_bases_tot)
        mol_picks = rng.choice(active_mols, size=k_events, replace=True, p=probs)
        for mol_i in mol_picks:
            fam_n = int(strand_counts[mol_i])
            fam_start = int(offsets[mol_i])
            mol_len = int(eff_lengths[mol_i])
            pos_in_t1 = int(rng.integers(0, min(mol_len, template_rl)))
            # Cycle-1 branch propagates to ~half (or ceil(n/2)) of the strand family copies
            branch_n = max(1, (fam_n + 1) // 2)
            rows = fam_start + rng.choice(fam_n, size=branch_n, replace=False)
            ref_b = int(r1[rows[0], pref_len + pos_in_t1])
            if ref_b >= 4:
                continue
            alt_b = int(_mutate_bases_polymerase(np.array([ref_b], dtype=np.uint8), transition_prob, rng)[0])
            r1[rows, pref_len + pos_in_t1] = alt_b
            # Synchronize onto R2 if this position lies in the R1/R2 overlap of the amplicon
            pos_in_t2 = (mol_len - 1) - pos_in_t1
            if 0 <= pos_in_t2 < template_rl:
                r2[rows, pref_len + pos_in_t2] = COMPLEMENT_LUT[alt_b]
            total_events += 1
    return total_events


def _inject_late_pcr_errors(
    r1: np.ndarray,
    r2: np.ndarray,
    read_mol_lengths: np.ndarray,
    *,
    pref_len: int,
    template_rl: int,
    rate: float,
    transition_prob: float,
    rng: np.random.Generator,
) -> int:
    """Inject independent per-amplicon PCR polymerase errors synchronized across R1/R2 overlap."""
    n_reads = int(r1.shape[0])
    if n_reads == 0 or rate <= 0.0:
        return 0
    total_sites = n_reads * template_rl
    k_r1 = int(rng.binomial(total_sites, rate))
    events = 0

    if k_r1 > 0:
        flat = rng.choice(total_sites, size=k_r1, replace=False)
        ri = flat // template_rl
        pj = flat % template_rl
        in_mol = pj < read_mol_lengths[ri]
        ri, pj = ri[in_mol], pj[in_mol]
        if len(ri) > 0:
            ref_b = r1[ri, pref_len + pj]
            valid = ref_b < 4
            ri, pj, ref_b = ri[valid], pj[valid], ref_b[valid]
            if len(ri) > 0:
                alt_b = _mutate_bases_polymerase(ref_b, transition_prob, rng)
                r1[ri, pref_len + pj] = alt_b
                # Synchronize onto R2 when inside the amplicon overlap
                p2 = (read_mol_lengths[ri] - 1) - pj
                ov = (p2 >= 0) & (p2 < template_rl)
                if np.any(ov):
                    r2[ri[ov], pref_len + p2[ov]] = COMPLEMENT_LUT[alt_b[ov]]
                events += len(ri)

    # Non-overlapping R2-only tail (only when molecule length > template_rl)
    non_ov_len = np.maximum(0, np.minimum(read_mol_lengths - template_rl, template_rl))
    n_tail = int(non_ov_len.sum())
    if n_tail > 0:
        k_r2 = int(rng.binomial(n_tail, rate))
        if k_r2 > 0:
            probs = non_ov_len.astype(np.float64) / float(n_tail)
            ri2 = rng.choice(n_reads, size=k_r2, replace=True, p=probs)
            pj2 = np.array([int(rng.integers(0, int(non_ov_len[i]))) for i in ri2], dtype=np.int64)
            ref_b2 = r2[ri2, pref_len + pj2]
            valid2 = ref_b2 < 4
            if np.any(valid2):
                ri2, pj2, ref_b2 = ri2[valid2], pj2[valid2], ref_b2[valid2]
                r2[ri2, pref_len + pj2] = _mutate_bases_polymerase(ref_b2, transition_prob, rng)
                events += len(ri2)
    return events


def decode_umi_array(umi_codes: np.ndarray) -> list[str]:
    """Convert ``(M, u)`` uint8 UMI codes to ASCII strings."""
    if umi_codes.size == 0:
        return []
    ascii_arr = CODE_TO_ASCII[umi_codes]
    return [row.tobytes().decode("ascii") for row in ascii_arr]


def extract_inline_umi(
    seq: str,
    umi_length: int = 4,
    spacer_length: int = 2,
) -> tuple[str, str, str]:
    """Split an inline duplex-tagged read sequence into ``(umi, spacer, template_seq)``."""
    u = int(umi_length)
    s = int(spacer_length)
    if len(seq) < u + s:
        raise ValueError(f"Read sequence length {len(seq)} shorter than UMI+spacer ({u + s})")
    return seq[:u], seq[u : u + s], seq[u + s :]


def canonical_duplex_key(
    umi_r1: str,
    umi_r2: str,
    is_f1r2: bool,
) -> tuple[str, str]:
    """Canonical ``fgbio --strategy=Paired`` duplex UMI key and strand tag.

    - ``F1R2`` (R1 on `+` strand, R2 on `-` strand) with tags ``(A, B)`` -> ``("A-B", "AB")``
    - ``F2R1`` (R1 on `-` strand, R2 on `+` strand) with tags ``(B, A)`` -> ``("A-B", "BA")``

    Both strands of the same original double-stranded molecule map to the identical
    canonical key ``"A-B"`` while separating ``AB`` and ``BA`` single-strand families.
    """
    if is_f1r2:
        return f"{umi_r1}-{umi_r2}", "AB"
    return f"{umi_r2}-{umi_r1}", "BA"


__all__ = [
    "DuplexUMIConfig",
    "DuplexExpansionResult",
    "sample_duplex_umis",
    "sample_pcr_family_sizes",
    "expand_duplex_pcr_reads",
    "decode_umi_array",
    "extract_inline_umi",
    "canonical_duplex_key",
]

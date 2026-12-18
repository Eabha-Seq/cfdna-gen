"""Transparent, strictly label-blind donor-free EM / Maximum-Likelihood dd-cfDNA caller.

Caller baseline for Transplant Bench v1 (``CALLER_NAME = "em_ddcfdna_baseline"``).
Operates strictly in the standard clinical **donor-free** workflow: consumes ONLY
blinded BAM or paired-end FASTQ files plus the public 1,000-SNP panel coordinates
and population allele frequencies (``af``), with zero access to donor genotypes,
recipient genotypes, relatedness labels, or truth sidecars.

Statistical Model
-----------------
At each biallelic autosomal SNP locus ``i = 1..M`` with population ALT allele
frequency ``p_i = af[i]`` (``q_i = 1 - p_i``) and observed pileup counts
``(n_ref[i], n_alt[i], n_other[i])`` (``n_i = n_ref[i] + n_alt[i]``,
``k_i = n_alt[i]``):

1. Latent joint recipient/donor genotype ``(g_R, g_D) in {0, 1, 2}^2`` follows
   the standard unrelated Hardy-Weinberg prior:
   ``pi_i(g_R, g_D) = P_HWE(g_R | p_i) * P_HWE(g_D | p_i)``.
2. Given dd-cfDNA fraction ``f in [0, 0.5]`` and symmetric per-allele
   substitution error rate ``eps in [1e-6, 0.02]``:
   ``mu(g_R, g_D; f) = (1 - f) * (g_R / 2) + f * (g_D / 2)``
   ``theta(g_R, g_D; f, eps) = mu * (1 - eps) + (1 - mu) * eps``.
3. Marginal log-likelihood:
   ``L(f, eps) = sum_i log( sum_{s=0..8} pi_{i,s} * Binom(k_i | n_i, theta_s) )``
   optionally augmented with the blind non-panel-base error calibration term
   ``log Binom(sum(n_other) | sum(n_ref + n_alt + n_other), 2 * eps)``.
4. Multi-start EM (closed-form 9-state collapsed sufficient statistics in the
   M-step) followed by L-BFGS-B marginal likelihood polish yields exact MLE
   ``(f_hat, eps_hat)``, profile likelihood-ratio statistic ``LRT`` vs ``f = 0``,
   observed Fisher information SE/95% CI, and threshold calls at ``0.50%`` and
   ``1.00%``.

Pileup Backends
---------------
- ``"bam"``: ``bcftools mpileup`` (or ``samtools mpileup`` / ``pysam``) at the
  1,000 SNP coordinates with overlap mate collapsing and base-quality filtering.
- ``"fastq_kmer"``: pure-Python/NumPy zero-reference-bias flanking 21-mer locus
  mapper (indexing strictly flanking k-mers excluding the SNP position itself)
  with paired-end R1/R2 consensus collapsing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp

from bench.core.plan import Manifest
from bench.transplant_v1 import THRESHOLD_BORDERLINE, THRESHOLD_REJECTION
from bench.transplant_v1.callers.base import CallerInput, build_blinded_inputs
from bench.transplant_v1.schema import (
    TransplantCallerPrediction,
    TransplantCallerRunOutput,
    save_caller_output,
)
from cfdna_gen.core.genome import COMPLEMENT_LUT, PackedGenome, normalize_contig_name
from cfdna_gen.domains.transplant.panel import (
    SNPPanel,
    load_default_snp_panel,
    project_panel_to_genome,
)

CALLER_NAME = "em_ddcfdna_baseline"
CALLER_VERSION = "1.0.0"

VALID_INPUT_MODES = frozenset({"auto", "bam", "fastq_kmer"})

# 9 ordered joint diploid states (g_R, g_D)
_G_R = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.float64)
_G_D = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.float64)
_HOM_STATE_IDX = np.array([0, 1, 2, 6, 7, 8], dtype=np.int64)

_ASCII_TO_CODE = np.full(256, 4, dtype=np.uint8)
for _ch, _code in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
    _ASCII_TO_CODE[ord(_ch)] = _code

_KMER_SIZE = 21
_KMER_STEP = 5
_FLANK_LEFT = 165
_FLANK_RIGHT = 165
_SEED_ANCHORS: tuple[int, ...] = (5, 30, 55, 80, 105, 124)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 1. Exact 9-State Diploid Mixture EM / Maximum-Likelihood Estimator
# ---------------------------------------------------------------------------


def _hwe_log_priors(af: np.ndarray) -> np.ndarray:
    """Compute ``[M, 9]`` log HWE priors for unrelated ``(g_R, g_D)``."""
    p = np.clip(np.asarray(af, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    q = 1.0 - p
    g_probs = np.column_stack([q * q, 2.0 * p * q, p * p])  # [M, 3]
    pi = np.empty((len(p), 9), dtype=np.float64)
    for s in range(9):
        gr = int(_G_R[s])
        gd = int(_G_D[s])
        pi[:, s] = g_probs[:, gr] * g_probs[:, gd]
    return np.log(np.maximum(pi, 1e-300))


def _state_thetas(f: float, eps: float) -> np.ndarray:
    mu = (1.0 - f) * (_G_R * 0.5) + f * (_G_D * 0.5)
    theta = mu * (1.0 - eps) + (1.0 - mu) * eps
    return np.clip(theta, 1e-12, 1.0 - 1e-12)


def _log_binom_other(n_other_tot: float, n_all_tot: float, eps: float) -> float:
    if n_all_tot <= 0.0:
        return 0.0
    p_oth = min(max(2.0 * eps, 1e-12), 0.5)
    return float(
        n_other_tot * math.log(p_oth) + (n_all_tot - n_other_tot) * math.log(1.0 - p_oth)
    )


def _marginal_loglik(
    f: float,
    eps: float,
    k: np.ndarray,
    n: np.ndarray,
    log_comb: np.ndarray,
    log_pi: np.ndarray,
    n_other_tot: float = 0.0,
    n_all_tot: float = 0.0,
) -> float:
    theta = _state_thetas(f, eps)
    log_t = np.log(theta)
    log_1mt = np.log1p(-theta)
    log_joint = log_pi + log_comb[:, None] + k[:, None] * log_t[None, :] + (n - k)[:, None] * log_1mt[None, :]
    ll = float(np.sum(logsumexp(log_joint, axis=1)))
    if n_all_tot > 0.0:
        ll += _log_binom_other(n_other_tot, n_all_tot, eps)
    return ll


def _posterior_weights(
    f: float,
    eps: float,
    k: np.ndarray,
    n: np.ndarray,
    log_comb: np.ndarray,
    log_pi: np.ndarray,
) -> tuple[np.ndarray, float]:
    theta = _state_thetas(f, eps)
    log_t = np.log(theta)
    log_1mt = np.log1p(-theta)
    log_joint = log_pi + log_comb[:, None] + k[:, None] * log_t[None, :] + (n - k)[:, None] * log_1mt[None, :]
    lse = logsumexp(log_joint, axis=1, keepdims=True)
    w = np.exp(log_joint - lse)
    return w, float(np.sum(lse))


def estimate_ddcfdna_em(
    n_ref: np.ndarray,
    n_alt: np.ndarray,
    allele_freqs: np.ndarray,
    *,
    n_other: np.ndarray | None = None,
    min_depth: int = 10,
    max_f: float = 0.50,
    min_eps: float = 1e-6,
    max_eps: float = 0.02,
    max_em_iters: int = 60,
    tol: float = 1e-7,
    threshold_050: float = THRESHOLD_BORDERLINE,
    threshold_100: float = THRESHOLD_REJECTION,
) -> dict[str, Any]:
    """Donor-free 9-state diploid mixture EM / Maximum-Likelihood dd-cfDNA estimator."""
    ref_a = np.asarray(n_ref, dtype=np.float64).ravel()
    alt_a = np.asarray(n_alt, dtype=np.float64).ravel()
    af_a = np.asarray(allele_freqs, dtype=np.float64).ravel()
    if not (ref_a.shape == alt_a.shape == af_a.shape):
        raise ValueError("n_ref, n_alt, and allele_freqs must have identical shapes")

    tot_bi = ref_a + alt_a
    mask = tot_bi >= float(min_depth)
    if int(np.count_nonzero(mask)) < 20:
        mask = tot_bi >= 1.0

    n_used = int(np.count_nonzero(mask))
    if n_used == 0:
        return {
            "estimated_dd_cfdna": 0.0,
            "se_dd_cfdna": None,
            "ci95_low": None,
            "ci95_high": None,
            "estimated_error_rate": None,
            "lrt_statistic": 0.0,
            "call_050": "no_call",
            "call_100": "no_call",
            "n_loci_used": 0,
            "n_hom_loci": 0,
            "mean_site_depth": 0.0,
            "n_em_iters": 0,
        }

    k = alt_a[mask]
    n = tot_bi[mask]
    af = af_a[mask]
    mean_depth = float(n.mean())
    log_pi = _hwe_log_priors(af)
    log_comb = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)

    if n_other is not None:
        oth_a = np.asarray(n_other, dtype=np.float64).ravel()[mask]
        n_other_tot = float(np.sum(oth_a))
        n_all_tot = float(np.sum(n) + n_other_tot)
    else:
        n_other_tot = 0.0
        n_all_tot = 0.0

    # 1. Exact null MLE (f = 0)
    res_null = minimize_scalar(
        lambda e: -_marginal_loglik(0.0, float(e), k, n, log_comb, log_pi, n_other_tot, n_all_tot),
        bounds=(min_eps, max_eps),
        method="bounded",
        options={"xatol": 1e-8},
    )
    eps_null = float(np.clip(res_null.x, min_eps, max_eps))
    ll_null = _marginal_loglik(0.0, eps_null, k, n, log_comb, log_pi, n_other_tot, n_all_tot)

    # 2. Multi-start EM using collapsed 9-state sufficient statistics (K_s, N_s)
    best_f = 0.0
    best_eps = eps_null
    best_ll = ll_null
    best_iters = 0

    for f_init in (0.0005, 0.004, 0.015, 0.05):
        f_cur = min(f_init, max_f * 0.9)
        eps_cur = max(min_eps, min(eps_null, max_eps * 0.5))
        prev_ll = -math.inf
        it_used = 0
        for it in range(1, max_em_iters + 1):
            it_used = it
            w, ll_bi = _posterior_weights(f_cur, eps_cur, k, n, log_comb, log_pi)
            ll_cur = ll_bi + _log_binom_other(n_other_tot, n_all_tot, eps_cur)
            if abs(ll_cur - prev_ll) < tol and it > 2:
                break
            prev_ll = ll_cur

            k_s = w.T @ k  # (9,)
            n_s = w.T @ n  # (9,)
            nm_k_s = n_s - k_s

            def _neg_q(params: np.ndarray) -> float:
                ff = float(params[0])
                ee = float(params[1])
                th = _state_thetas(ff, ee)
                val = float(np.dot(k_s, np.log(th)) + np.dot(nm_k_s, np.log1p(-th)))
                if n_all_tot > 0.0:
                    val += _log_binom_other(n_other_tot, n_all_tot, ee)
                return -val

            m_res = minimize(
                _neg_q,
                x0=np.array([f_cur, eps_cur], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.0, max_f), (min_eps, max_eps)],
            )
            f_next = float(np.clip(m_res.x[0], 0.0, max_f))
            eps_next = float(np.clip(m_res.x[1], min_eps, max_eps))
            if abs(f_next - f_cur) < tol and abs(eps_next - eps_cur) < tol:
                f_cur, eps_cur = f_next, eps_next
                break
            f_cur, eps_cur = f_next, eps_next

        ll_end = _marginal_loglik(f_cur, eps_cur, k, n, log_comb, log_pi, n_other_tot, n_all_tot)
        if ll_end > best_ll:
            best_f, best_eps, best_ll, best_iters = f_cur, eps_cur, ll_end, it_used

    # 3. Direct marginal likelihood polish from best EM point
    def _neg_marginal(params: np.ndarray) -> float:
        return -_marginal_loglik(
            float(params[0]),
            float(params[1]),
            k,
            n,
            log_comb,
            log_pi,
            n_other_tot,
            n_all_tot,
        )

    pol = minimize(
        _neg_marginal,
        x0=np.array([best_f, best_eps], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, max_f), (min_eps, max_eps)],
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    f_pol = float(np.clip(pol.x[0], 0.0, max_f))
    eps_pol = float(np.clip(pol.x[1], min_eps, max_eps))
    ll_pol = _marginal_loglik(f_pol, eps_pol, k, n, log_comb, log_pi, n_other_tot, n_all_tot)
    if ll_pol > best_ll:
        best_f, best_eps, best_ll = f_pol, eps_pol, ll_pol

    if best_ll <= ll_null + 1e-9:
        best_f = 0.0
        best_eps = eps_null
        best_ll = ll_null
        lrt = 0.0
    else:
        lrt = max(0.0, 2.0 * (best_ll - ll_null))

    # 4. Profile-likelihood curvature SE & 95% CI
    def _profile_ll(f_val: float) -> float:
        r_e = minimize_scalar(
            lambda e: -_marginal_loglik(f_val, float(e), k, n, log_comb, log_pi, n_other_tot, n_all_tot),
            bounds=(min_eps, max_eps),
            method="bounded",
            options={"xatol": 1e-7},
        )
        return _marginal_loglik(
            f_val, float(np.clip(r_e.x, min_eps, max_eps)), k, n, log_comb, log_pi, n_other_tot, n_all_tot
        )

    h = max(2e-4, min(0.01, 0.05 * max(best_f, 1e-3)))
    if best_f >= h and best_f + h <= max_f:
        ll_p = _profile_ll(best_f + h)
        ll_m = _profile_ll(best_f - h)
        curv = -(ll_p - 2.0 * best_ll + ll_m) / (h * h)
    else:
        ll_1 = _profile_ll(min(max_f, best_f + h))
        ll_2 = _profile_ll(min(max_f, best_f + 2.0 * h))
        curv = -(ll_2 - 2.0 * ll_1 + best_ll) / (h * h)

    if curv > 1e-6 and math.isfinite(curv):
        se = float(1.0 / math.sqrt(curv))
        ci_lo = max(0.0, best_f - 1.96 * se)
        ci_hi = min(max_f, best_f + 1.96 * se)
    else:
        se = None
        ci_lo = None
        ci_hi = None

    w_final, _ = _posterior_weights(best_f, best_eps, k, n, log_comb, log_pi)
    p_hom = np.sum(w_final[:, _HOM_STATE_IDX], axis=1)
    hom_mask = p_hom > 0.99
    n_hom = int(np.count_nonzero(hom_mask))
    hom_minor_rate = (
        float(np.sum(np.minimum(k[hom_mask], n[hom_mask] - k[hom_mask])) / np.sum(n[hom_mask]))
        if n_hom > 0 and float(np.sum(n[hom_mask])) > 0.0
        else None
    )

    return {
        "estimated_dd_cfdna": round(best_f, 6),
        "se_dd_cfdna": round(se, 6) if se is not None else None,
        "ci95_low": round(ci_lo, 6) if ci_lo is not None else None,
        "ci95_high": round(ci_hi, 6) if ci_hi is not None else None,
        "estimated_error_rate": round(best_eps, 7),
        "lrt_statistic": round(lrt, 4),
        "call_050": "positive" if best_f >= float(threshold_050) else "negative",
        "call_100": "positive" if best_f >= float(threshold_100) else "negative",
        "n_loci_used": n_used,
        "n_hom_loci": n_hom,
        "mean_site_depth": round(mean_depth, 2),
        "hom_minor_allele_rate": round(hom_minor_rate, 6) if hom_minor_rate is not None else None,
        "other_base_error_rate": (
            round(n_other_tot / n_all_tot, 7) if n_all_tot > 0.0 else None
        ),
        "log_likelihood": round(best_ll, 4),
        "null_log_likelihood": round(ll_null, 4),
        "n_em_iters": best_iters,
    }


# ---------------------------------------------------------------------------
# 2. Backend A: Aligned BAM pileup via bcftools / samtools mpileup
# ---------------------------------------------------------------------------


def _parse_samtools_pileup_bases(pileup_str: str, ref_char: str) -> tuple[int, int, int, int]:
    """Parse a samtools mpileup base string into counts of A, C, G, T."""
    counts = [0, 0, 0, 0]
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    ref_idx = bmap.get(ref_char.upper(), -1)
    i = 0
    n = len(pileup_str)
    while i < n:
        ch = pileup_str[i]
        if ch == "^":
            i += 2
            continue
        if ch == "$":
            i += 1
            continue
        if ch in ("+", "-"):
            i += 1
            num_s = []
            while i < n and pileup_str[i].isdigit():
                num_s.append(pileup_str[i])
                i += 1
            indel_len = int("".join(num_s)) if num_s else 0
            i += indel_len
            continue
        if ch in (".", ","):
            if ref_idx >= 0:
                counts[ref_idx] += 1
        else:
            idx = bmap.get(ch.upper(), -1)
            if idx >= 0:
                counts[idx] += 1
        i += 1
    return counts[0], counts[1], counts[2], counts[3]


def pileup_bam_sites(
    bam_path: Path,
    panel: SNPPanel,
    *,
    reference_fasta: Path | None = None,
    min_base_q: int = 20,
    min_mapq: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract per-locus ``(n_ref, n_alt, n_other)`` from an aligned BAM at panel sites."""
    m = len(panel)
    n_ref = np.zeros(m, dtype=np.int64)
    n_alt = np.zeros(m, dtype=np.int64)
    n_other = np.zeros(m, dtype=np.int64)

    site_lookup: dict[tuple[str, int], int] = {
        (normalize_contig_name(loc.chrom), loc.pos1): i for i, loc in enumerate(panel.loci)
    }

    bcftools_bin = shutil.which("bcftools")
    samtools_bin = shutil.which("samtools")

    with tempfile.TemporaryDirectory(prefix="tb1_pileup_") as tmp:
        bed_path = Path(tmp) / "sites.bed"
        bed_lines = [f"{loc.chrom}\t{loc.pos0}\t{loc.pos1}\n" for loc in panel.loci]
        bed_path.write_text("".join(bed_lines), encoding="ascii")

        if bcftools_bin and reference_fasta is not None and reference_fasta.is_file():
            mp_cmd = [
                bcftools_bin,
                "mpileup",
                "-f",
                str(reference_fasta),
                "-R",
                str(bed_path),
                "-Q",
                str(min_base_q),
                "-q",
                str(min_mapq),
                "-a",
                "FORMAT/AD",
                "-Ou",
                str(bam_path),
            ]
            q_cmd = [bcftools_bin, "query", "-f", "%CHROM\t%POS\t%REF\t%ALT\t[%AD]\n"]
            p1 = subprocess.Popen(mp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert p1.stdout is not None
            p2 = subprocess.Popen(
                q_cmd, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            p1.stdout.close()
            out_txt, err2 = p2.communicate()
            _, err1 = p1.communicate()
            if p1.returncode != 0 or p2.returncode != 0:
                raise RuntimeError(
                    f"bcftools mpileup failed on {bam_path}: {err1.decode(errors='replace')} {err2}"
                )
            for line in out_txt.splitlines():
                parts = line.strip().split("\t")
                if len(parts) < 5:
                    continue
                chrom = normalize_contig_name(parts[0])
                pos1 = int(parts[1])
                idx = site_lookup.get((chrom, pos1))
                if idx is None:
                    continue
                loc = panel.loci[idx]
                alts = [a.upper() for a in parts[3].split(",") if a and a != "<*>"]
                ads = [int(x) for x in parts[4].split(",") if x.isdigit()]
                if not ads:
                    continue
                n_ref[idx] = ads[0]
                for a_base, a_cnt in zip(alts, ads[1:]):
                    if a_base == loc.alt:
                        n_alt[idx] += a_cnt
                    elif len(a_base) == 1 and a_base in "ACGT":
                        n_other[idx] += a_cnt
            return n_ref, n_alt, n_other, "bam_bcftools_mpileup"

        if samtools_bin:
            cmd = [
                samtools_bin,
                "mpileup",
                "-l",
                str(bed_path),
                "-Q",
                str(min_base_q),
                "-q",
                str(min_mapq),
                str(bam_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"samtools mpileup failed on {bam_path}: {proc.stderr.strip()}")
            for line in proc.stdout.splitlines():
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 5:
                    continue
                chrom = normalize_contig_name(parts[0])
                pos1 = int(parts[1])
                idx = site_lookup.get((chrom, pos1))
                if idx is None:
                    continue
                loc = panel.loci[idx]
                c_acgt = _parse_samtools_pileup_bases(parts[4], loc.ref)
                n_ref[idx] = c_acgt[loc.ref_code]
                n_alt[idx] = c_acgt[loc.alt_code]
                n_other[idx] = sum(c_acgt) - n_ref[idx] - n_alt[idx]
            return n_ref, n_alt, n_other, "bam_samtools_mpileup"

    raise RuntimeError("Neither bcftools nor samtools is available to pileup BAM inputs")


# ---------------------------------------------------------------------------
# 3. Backend B: Zero-Reference-Bias Flanking 21-mer Blind FASTQ Pileup
# ---------------------------------------------------------------------------


@dataclass
class _TargetSNPKmerIndex:
    """Sorted unique flanking 21-mer index around the 1,000 public SNP loci.

    Strictly excludes the SNP base ``pos0`` itself from every indexed 21-mer so
    REF and ALT alleles map with identical sensitivity (zero reference bias).
    """

    keys: np.ndarray        # [K] uint64 sorted unique 21-mer codes
    locus_idx: np.ndarray   # [K] int32 panel locus index
    rel_to_snp: np.ndarray  # [K] int32 signed offset (kmer_start - snp_gpos)
    snp_gpos: np.ndarray    # [M] int64 global SNP coordinates
    ref_codes: np.ndarray   # [M] uint8 REF base code
    alt_codes: np.ndarray   # [M] uint8 ALT base code
    flank_left: np.ndarray  # [M, 3] uint8 reference bases at [snp-3, snp-2, snp-1]
    flank_right: np.ndarray # [M, 3] uint8 reference bases at [snp+1, snp+2, snp+3]
    ref_win: np.ndarray     # [M, win_left + win_right + 1] uint8 reference window around SNP
    win_left: int = _FLANK_LEFT
    kmer_size: int = _KMER_SIZE
    step: int = _KMER_STEP


def _build_snp_kmer_index(
    genome: PackedGenome,
    panel: SNPPanel,
    *,
    kmer_size: int = _KMER_SIZE,
    step: int = _KMER_STEP,
) -> _TargetSNPKmerIndex:
    codes = genome.codes
    snp_gpos = panel.global_positions(genome)
    m = len(panel)
    key_chunks: list[np.ndarray] = []
    loc_chunks: list[np.ndarray] = []
    rel_chunks: list[np.ndarray] = []

    flank_l = np.full((m, 3), 4, dtype=np.uint8)
    flank_r = np.full((m, 3), 4, dtype=np.uint8)
    win_l = _FLANK_LEFT
    win_r = _FLANK_RIGHT
    ref_win = np.full((m, win_l + win_r + 1), 4, dtype=np.uint8)

    left_offs = np.arange(-_FLANK_LEFT, -kmer_size, step, dtype=np.int64)
    right_offs = np.arange(1, 145 - kmer_size + 1, step, dtype=np.int64)
    rel_template = np.concatenate([left_offs, right_offs])

    for i in range(m):
        g = int(snp_gpos[i])
        cidx = genome.contig_index(panel.chroms[i])
        c_off = int(genome.offsets[cidx])
        c_end = int(genome.ends[cidx])

        if g - 3 >= c_off:
            flank_l[i] = codes[g - 3 : g]
        if g + 4 <= c_end:
            flank_r[i] = codes[g + 1 : g + 4]

        w_lo = max(c_off, g - win_l)
        w_hi = min(c_end, g + win_r + 1)
        if w_hi > w_lo:
            ref_win[i, (w_lo - (g - win_l)) : (w_hi - (g - win_l))] = codes[w_lo:w_hi]

        starts = g + rel_template
        in_c = (starts >= c_off) & ((starts + kmer_size) <= c_end)
        if not np.any(in_c):
            continue
        starts = starts[in_c]
        rels = rel_template[in_c]

        valid = np.ones(starts.size, dtype=bool)
        kmers = np.zeros(starts.size, dtype=np.uint64)
        for k_i in range(kmer_size):
            b = codes[starts + k_i]
            valid &= b < 4
            kmers = (kmers << 2) | b.astype(np.uint64)
        if np.any(valid):
            key_chunks.append(kmers[valid])
            loc_chunks.append(np.full(int(np.count_nonzero(valid)), i, dtype=np.int32))
            rel_chunks.append(rels[valid].astype(np.int32))

    if not key_chunks:
        return _TargetSNPKmerIndex(
            keys=np.empty(0, dtype=np.uint64),
            locus_idx=np.empty(0, dtype=np.int32),
            rel_to_snp=np.empty(0, dtype=np.int32),
            snp_gpos=snp_gpos,
            ref_codes=panel.ref_codes.copy(),
            alt_codes=panel.alt_codes.copy(),
            flank_left=flank_l,
            flank_right=flank_r,
            ref_win=ref_win,
            win_left=win_l,
            kmer_size=kmer_size,
            step=step,
        )

    all_keys = np.concatenate(key_chunks)
    all_loc = np.concatenate(loc_chunks)
    all_rel = np.concatenate(rel_chunks)
    order = np.argsort(all_keys, kind="mergesort")
    all_keys = all_keys[order]
    all_loc = all_loc[order]
    all_rel = all_rel[order]

    # Retain strictly unique 21-mers across all indexed target flanks
    n = all_keys.size
    if n > 1:
        unique = np.ones(n, dtype=bool)
        dup = all_keys[1:] == all_keys[:-1]
        unique[1:] &= ~dup
        unique[:-1] &= ~dup
        all_keys = all_keys[unique]
        all_loc = all_loc[unique]
        all_rel = all_rel[unique]

    return _TargetSNPKmerIndex(
        keys=all_keys,
        locus_idx=all_loc,
        rel_to_snp=all_rel,
        snp_gpos=snp_gpos,
        ref_codes=panel.ref_codes.copy(),
        alt_codes=panel.alt_codes.copy(),
        flank_left=flank_l,
        flank_right=flank_r,
        ref_win=ref_win,
        win_left=win_l,
        kmer_size=kmer_size,
        step=step,
    )


def _encode_fastq_batch(seqs: list[bytes], quals: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    n = len(seqs)
    if n == 0:
        return np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8)
    rl = len(seqs[0])
    if all(len(s) == rl and len(q) == rl for s, q in zip(seqs, quals)):
        s_mat = _ASCII_TO_CODE[np.frombuffer(b"".join(seqs), dtype=np.uint8).reshape(n, rl)]
        q_mat = (np.frombuffer(b"".join(quals), dtype=np.uint8).reshape(n, rl).astype(np.int16) - 33)
        q_mat = np.clip(q_mat, 0, 93).astype(np.uint8)
        return s_mat, q_mat

    max_rl = max(len(s) for s in seqs)
    s_mat = np.full((n, max_rl), 4, dtype=np.uint8)
    q_mat = np.zeros((n, max_rl), dtype=np.uint8)
    for i, (s, q) in enumerate(zip(seqs, quals)):
        sa = np.frombuffer(s, dtype=np.uint8)
        qa = np.clip(np.frombuffer(q, dtype=np.uint8).astype(np.int16) - 33, 0, 93).astype(np.uint8)
        s_mat[i, : sa.size] = _ASCII_TO_CODE[sa]
        q_mat[i, : qa.size] = qa
    return s_mat, q_mat


def _map_reads_to_snp_calls(
    seq_mat: np.ndarray,
    qual_mat: np.ndarray,
    index: _TargetSNPKmerIndex,
    *,
    min_base_q: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map reads to panel SNPs and extract forward-strand base & Phred Q at ``pos0``.

    Returns:
        ``(locus_idx, base_code, base_q)`` arrays of length ``N``, where unmapped
        or non-SNP-covering reads have ``locus_idx == -1`` and ``base_code == 4``.
    """
    n, rl = seq_mat.shape
    out_loc = np.full(n, -1, dtype=np.int32)
    out_base = np.full(n, 4, dtype=np.uint8)
    out_q = np.zeros(n, dtype=np.uint8)
    if n == 0 or rl < index.kmer_size or index.keys.size == 0:
        return out_loc, out_base, out_q

    keys = index.keys
    n_keys = int(keys.size)
    ksize = index.kmer_size
    step = index.step
    max_off = rl - ksize

    offsets: list[int] = []
    seen_o: set[int] = set()
    for anchor in _SEED_ANCHORS:
        if anchor > max_off:
            continue
        for o in range(anchor, min(anchor + step, max_off + 1)):
            if o not in seen_o:
                seen_o.add(o)
                offsets.append(o)

    rc_mat = COMPLEMENT_LUT[seq_mat[:, ::-1]]
    rc_qual = qual_mat[:, ::-1]

    pos_grid = np.arange(rl, dtype=np.int64)
    ref_win = index.ref_win
    win_l = int(index.win_left)
    win_w = int(ref_win.shape[1])
    min_genomic_bp = min(65, max(20, rl - 10))
    max_genomic_mm = 2

    def _verify_read_alignment(
        oriented_seq: np.ndarray,
        rows: np.ndarray,
        locs: np.ndarray,
        js: np.ndarray,
        *,
        is_rc: bool,
    ) -> np.ndarray:
        """Verify full-read identity (excluding SNP base) with 3'-adapter awareness.

        Rejects off-target repetitive-element reads (e.g. Alu/LINE-1 paralogs on
        GRCh38) that share a single 21-mer seed without penalizing short donor
        fragments whose 3' read tail enters Illumina adapter sequence.
        """
        wcols = win_l + pos_grid[None, :] - js[:, None]
        in_w = (wcols >= 0) & (wcols < win_w)
        wcols_s = np.clip(wcols, 0, win_w - 1)
        exp = ref_win[locs[:, None], wcols_s]
        obs = oriented_seq[rows]
        is_snp = pos_grid[None, :] == js[:, None]
        cmp_m = in_w & (~is_snp) & (exp < 4) & (obs < 4)
        is_mm = cmp_m & (obs != exp)

        # Orient 5' -> 3' in original read coordinates so 3' adapter is always on the right
        if is_rc:
            cmp_53 = cmp_m[:, ::-1]
            mm_53 = is_mm[:, ::-1]
            snp_pos_53 = (rl - 1) - js
        else:
            cmp_53 = cmp_m
            mm_53 = is_mm
            snp_pos_53 = js

        csum = np.cumsum(mm_53.astype(np.int32), axis=1)
        cmp_csum = np.cumsum(cmp_53.astype(np.int32), axis=1)

        if rl > 8:
            win8 = csum[:, 8:] - csum[:, :-8]
            has_adapt = np.any(win8 >= 4, axis=1)
            first_bad = np.where(has_adapt, np.argmax(win8 >= 4, axis=1) + 1, rl)
        else:
            has_adapt = np.zeros(rows.size, dtype=bool)
            first_bad = np.full(rows.size, rl, dtype=np.int64)

        end_col = np.clip(first_bad - 1, 0, rl - 1)
        row_idx = np.arange(rows.size, dtype=np.int64)
        mm_before = csum[row_idx, end_col]
        chk_before = cmp_csum[row_idx, end_col]

        tail_len = rl - first_bad
        tail_mm = csum[:, -1] - mm_before
        # True 3' adapter read-through diverges >=45% in the tail and starts >= min_genomic_bp;
        # off-target repeat paralogs diverge ~15-25% across the read and fail this check.
        adapt_ok = (~has_adapt) | (
            (first_bad >= min_genomic_bp) & (tail_mm >= 0.45 * np.maximum(tail_len, 1))
        )
        return (
            adapt_ok
            & (snp_pos_53 < first_bad)
            & (chk_before >= min_genomic_bp)
            & (mm_before <= max_genomic_mm)
        )

    rem = np.arange(n, dtype=np.int64)
    for o in offsets:
        if rem.size == 0:
            break
        for is_rc, (oriented_seq, oriented_q) in enumerate(((seq_mat, qual_mat), (rc_mat, rc_qual))):
            if rem.size == 0:
                break
            sub = oriented_seq[rem, o : o + ksize]
            valid = np.all(sub < 4, axis=1)
            if not np.any(valid):
                continue
            cand_rows = rem[valid]
            sub_v = sub[valid]
            km = np.zeros(sub_v.shape[0], dtype=np.uint64)
            for k_i in range(ksize):
                km = (km << 2) | sub_v[:, k_i].astype(np.uint64)
            idx = np.searchsorted(keys, km)
            in_b = idx < n_keys
            if not np.any(in_b):
                continue
            safe = np.minimum(idx, n_keys - 1)
            hit = in_b & (keys[safe] == km)
            if not np.any(hit):
                continue
            h_rows = cand_rows[hit]
            h_idx = idx[hit]
            locs = index.locus_idx[h_idx]
            rels = index.rel_to_snp[h_idx]
            js = o - rels
            covers = (js >= 0) & (js < rl)
            if not np.any(covers):
                continue
            h_rows = h_rows[covers]
            locs = locs[covers]
            js = js[covers]

            flank_ok = _verify_read_alignment(
                oriented_seq, h_rows, locs, js, is_rc=bool(is_rc)
            )
            if not np.any(flank_ok):
                continue
            h_rows = h_rows[flank_ok]
            locs = locs[flank_ok]
            js = js[flank_ok]

            obs_b = oriented_seq[h_rows, js]
            obs_q = oriented_q[h_rows, js]
            good_q = (obs_b < 4) & (obs_q >= min_base_q)
            if np.any(good_q):
                g_rows = h_rows[good_q]
                out_loc[g_rows] = locs[good_q]
                out_base[g_rows] = obs_b[good_q]
                out_q[g_rows] = obs_q[good_q]
            # Mark all verified covering reads as resolved so we don't re-probe them
            resolved_mask = np.ones(rem.size, dtype=bool)
            # Fast exclusion using boolean array of length n
            if h_rows.size > 0:
                is_res = np.zeros(n, dtype=bool)
                is_res[h_rows] = True
                resolved_mask = ~is_res[rem]
                rem = rem[resolved_mask]

    return out_loc, out_base, out_q


def pileup_fastq_pair(
    r1_path: Path,
    r2_path: Path | None,
    *,
    index: _TargetSNPKmerIndex,
    min_base_q: int = 20,
    batch_size: int = 25_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Blindly pile up allele counts at panel SNPs from paired FASTQs with mate-pair consensus."""
    m = len(index.snp_gpos)
    n_ref = np.zeros(m, dtype=np.int64)
    n_alt = np.zeros(m, dtype=np.int64)
    n_other = np.zeros(m, dtype=np.int64)

    total_pairs = 0
    consensus_agree = 0
    consensus_discordant = 0
    single_mate_hits = 0

    def _accumulate(l1: np.ndarray, b1: np.ndarray, l2: np.ndarray | None, b2: np.ndarray | None) -> None:
        nonlocal consensus_agree, consensus_discordant, single_mate_hits
        if l2 is None or b2 is None:
            hit = (l1 >= 0) & (b1 < 4)
            if not np.any(hit):
                return
            locs = l1[hit]
            bases = b1[hit]
            single_mate_hits += int(locs.size)
        else:
            m1 = (l1 >= 0) & (b1 < 4)
            m2 = (l2 >= 0) & (b2 < 4)
            both_same_loc = m1 & m2 & (l1 == l2)
            agree = both_same_loc & (b1 == b2)
            discord = both_same_loc & (b1 != b2)
            only1 = m1 & (~m2)
            only2 = m2 & (~m1)
            # Distinct loci on same pair (should not happen at >=50kb spacing) -> ignore
            consensus_agree += int(np.count_nonzero(agree))
            consensus_discordant += int(np.count_nonzero(discord))
            single_mate_hits += int(np.count_nonzero(only1) + np.count_nonzero(only2))

            loc_parts = []
            base_parts = []
            if np.any(agree):
                loc_parts.append(l1[agree])
                base_parts.append(b1[agree])
            if np.any(only1):
                loc_parts.append(l1[only1])
                base_parts.append(b1[only1])
            if np.any(only2):
                loc_parts.append(l2[only2])
                base_parts.append(b2[only2])
            if not loc_parts:
                return
            locs = np.concatenate(loc_parts)
            bases = np.concatenate(base_parts)

        is_ref = bases == index.ref_codes[locs]
        is_alt = bases == index.alt_codes[locs]
        is_oth = (~is_ref) & (~is_alt)
        if np.any(is_ref):
            np.add.at(n_ref, locs[is_ref], 1)
        if np.any(is_alt):
            np.add.at(n_alt, locs[is_alt], 1)
        if np.any(is_oth):
            np.add.at(n_other, locs[is_oth], 1)

    opener1 = gzip.open if r1_path.name.endswith(".gz") else open
    opener2 = (gzip.open if r2_path.name.endswith(".gz") else open) if r2_path is not None else None

    with opener1(r1_path, "rb") as fh1:
        fh2 = opener2(r2_path, "rb") if (opener2 is not None and r2_path is not None) else None
        try:
            s1_buf: list[bytes] = []
            q1_buf: list[bytes] = []
            s2_buf: list[bytes] = []
            q2_buf: list[bytes] = []

            def _flush() -> None:
                if not s1_buf:
                    return
                sm1, qm1 = _encode_fastq_batch(s1_buf, q1_buf)
                l1, b1, _ = _map_reads_to_snp_calls(sm1, qm1, index, min_base_q=min_base_q)
                if fh2 is not None:
                    sm2, qm2 = _encode_fastq_batch(s2_buf, q2_buf)
                    l2, b2, _ = _map_reads_to_snp_calls(sm2, qm2, index, min_base_q=min_base_q)
                else:
                    l2, b2 = None, None
                _accumulate(l1, b1, l2, b2)
                s1_buf.clear()
                q1_buf.clear()
                s2_buf.clear()
                q2_buf.clear()

            while True:
                h1 = fh1.readline()
                if not h1:
                    break
                seq1 = fh1.readline().rstrip(b"\r\n")
                fh1.readline()
                qual1 = fh1.readline().rstrip(b"\r\n")
                s1_buf.append(seq1)
                q1_buf.append(qual1)
                if fh2 is not None:
                    fh2.readline()
                    seq2 = fh2.readline().rstrip(b"\r\n")
                    fh2.readline()
                    qual2 = fh2.readline().rstrip(b"\r\n")
                    s2_buf.append(seq2)
                    q2_buf.append(qual2)
                total_pairs += 1
                if len(s1_buf) >= batch_size:
                    _flush()
            _flush()
        finally:
            if fh2 is not None:
                fh2.close()

    return n_ref, n_alt, n_other, {
        "total_read_pairs": total_pairs,
        "consensus_agree": consensus_agree,
        "consensus_discordant": consensus_discordant,
        "single_mate_hits": single_mate_hits,
    }


# ---------------------------------------------------------------------------
# 4. Top-Level Runner for Transplant Bench v1
# ---------------------------------------------------------------------------


def _resolve_genome_for_caller(
    manifest: Manifest,
    *,
    reference_path: str | Path | None = None,
    genome: PackedGenome | None = None,
) -> PackedGenome:
    if genome is not None:
        return genome
    use_synth = bool(manifest.generator.get("synthetic_genome", False))
    if use_synth:
        from cfdna_gen.domains.transplant.generator import _synthetic_transplant_genome

        return _synthetic_transplant_genome(seed=12345)
    from cfdna_gen.core.reference import resolve_reference

    return resolve_reference(reference_path)


def run_em_ddcfdna_baseline(
    manifest: Manifest,
    *,
    work_root: str | Path,
    output_path: str | Path | None = None,
    input_mode: str = "auto",
    reference_path: str | Path | None = None,
    genome: PackedGenome | None = None,
    panel: SNPPanel | None = None,
    min_base_q: int = 20,
    min_mapq: int = 20,
    min_depth: int = 10,
) -> TransplantCallerRunOutput:
    """Run strictly label-blind donor-free EM dd-cfDNA estimation across blinded samples."""
    mode = str(input_mode).strip().lower()
    if mode not in VALID_INPUT_MODES:
        raise ValueError(f"Invalid input_mode {input_mode!r}; expected one of {sorted(VALID_INPUT_MODES)}")

    blinded_inputs: list[CallerInput] = build_blinded_inputs(manifest, work_root)
    base_panel = panel if panel is not None else load_default_snp_panel()

    has_bam_tools = bool(shutil.which("bcftools") or shutil.which("samtools"))
    all_have_bam = bool(blinded_inputs) and all(
        ci.bam_path is not None and ci.bam_path.is_file() for ci in blinded_inputs
    )

    if mode == "bam" or (mode == "auto" and all_have_bam and has_bam_tools):
        resolved_mode = "bam"
        active_panel = base_panel
        kmer_index: _TargetSNPKmerIndex | None = None
    else:
        resolved_mode = "fastq_kmer"
        g = _resolve_genome_for_caller(manifest, reference_path=reference_path, genome=genome)
        active_panel = project_panel_to_genome(base_panel, g)
        kmer_index = _build_snp_kmer_index(g, active_panel)

    ref_fasta_p = Path(reference_path) if reference_path is not None else None
    predictions: list[TransplantCallerPrediction] = []
    sources_used: set[str] = set()

    for idx, ci in enumerate(blinded_inputs, start=1):
        t0 = time.perf_counter()
        extra_pileup: dict[str, Any] = {}
        if resolved_mode == "bam":
            if ci.bam_path is None or not ci.bam_path.is_file():
                raise FileNotFoundError(f"Missing BAM input for {ci.sample_id}: {ci.bam_path}")
            n_ref, n_alt, n_other, src_label = pileup_bam_sites(
                ci.bam_path,
                active_panel,
                reference_fasta=ref_fasta_p,
                min_base_q=min_base_q,
                min_mapq=min_mapq,
            )
        else:
            assert kmer_index is not None
            if ci.r1_path is None or not ci.r1_path.is_file():
                raise FileNotFoundError(f"Missing blinded R1 FASTQ for {ci.sample_id}: {ci.r1_path}")
            n_ref, n_alt, n_other, extra_pileup = pileup_fastq_pair(
                ci.r1_path,
                ci.r2_path,
                index=kmer_index,
                min_base_q=min_base_q,
            )
            src_label = "fastq_flanking_21mer_consensus"

        sources_used.add(src_label)
        est = estimate_ddcfdna_em(
            n_ref,
            n_alt,
            active_panel.af,
            n_other=n_other,
            min_depth=min_depth,
            threshold_050=THRESHOLD_BORDERLINE,
            threshold_100=THRESHOLD_REJECTION,
        )
        dt = round(time.perf_counter() - t0, 3)

        pred = TransplantCallerPrediction(
            sample_id=ci.sample_id,
            caller=CALLER_NAME,
            estimated_dd_cfdna=float(est["estimated_dd_cfdna"]),
            se_dd_cfdna=est["se_dd_cfdna"],
            ci95_low=est["ci95_low"],
            ci95_high=est["ci95_high"],
            estimated_error_rate=est["estimated_error_rate"],
            lrt_statistic=est["lrt_statistic"],
            call_050=str(est["call_050"]),
            call_100=str(est["call_100"]),
            n_loci_used=int(est["n_loci_used"]),
            n_hom_loci=int(est["n_hom_loci"]),
            mean_site_depth=float(est["mean_site_depth"]),
            input_source=src_label,
            runtime_seconds=dt,
            details={
                "hom_minor_allele_rate": est.get("hom_minor_allele_rate"),
                "other_base_error_rate": est.get("other_base_error_rate"),
                "log_likelihood": est.get("log_likelihood"),
                "null_log_likelihood": est.get("null_log_likelihood"),
                "n_em_iters": est.get("n_em_iters"),
                "pileup_stats": extra_pileup,
            },
        )
        predictions.append(pred)
        print(
            f"[call:{CALLER_NAME}] ({idx}/{len(blinded_inputs)}) {ci.sample_id}: "
            f"est={pred.estimated_dd_cfdna * 100:.3f}% "
            f"(depth={pred.mean_site_depth:.1f}x, loci={pred.n_loci_used}, LRT={pred.lrt_statistic:.1f}) "
            f"in {dt}s",
            flush=True,
        )

    input_source = sorted(sources_used)[0] if len(sources_used) == 1 else ",".join(sorted(sources_used))
    run_out = TransplantCallerRunOutput(
        caller=CALLER_NAME,
        caller_version=CALLER_VERSION,
        input_source=input_source or resolved_mode,
        parameters={
            "input_mode": resolved_mode,
            "panel_n_snps": len(active_panel),
            "min_base_q": int(min_base_q),
            "min_mapq": int(min_mapq),
            "min_depth": int(min_depth),
            "threshold_050": THRESHOLD_BORDERLINE,
            "threshold_100": THRESHOLD_REJECTION,
            "model": "9_state_unrelated_hwe_binomial_mixture_em_ml",
            "donor_genotypes_used": False,
            "ibd_aware": False,
        },
        generated_at_utc=_utc_now(),
        predictions=predictions,
        status="completed",
        notes=[
            "Strictly label-blind donor-free 9-state diploid mixture EM / Maximum-Likelihood estimator.",
            "Assumes unrelated Hardy-Weinberg donor/recipient genotype priors (standard clinical donor-free baseline).",
        ],
    )
    if output_path is not None:
        save_caller_output(run_out, output_path)
    return run_out


__all__ = [
    "CALLER_NAME",
    "CALLER_VERSION",
    "estimate_ddcfdna_em",
    "pileup_bam_sites",
    "pileup_fastq_pair",
    "run_em_ddcfdna_baseline",
]

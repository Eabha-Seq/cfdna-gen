"""Targeted hybrid-capture / bait-enrichment sampler for liquid-biopsy panels.

Provides a reusable, domain-agnostic bait-capture model shared across targeted
cfDNA verticals (transplant dd-cfDNA SNP panels, oncology MRD panels, etc.):

- Exact on-target vs. off-target enrichment calibration (``on_target_rate``)
- Per-target capture efficiency dispersion (deterministic Gamma/GC-modulated
  relative bait efficiencies capturing realistic hybrid-capture uniformity)
- Exact :class:`RegionalDosage` generation so :class:`FastCfDNAEngine` natively
  enriches bait windows through its 2-stage cascaded rejection sampler on both
  CPU and CUDA GPU — without rounding-to-zero distortion at ultra-low contributor
  fractions (e.g. 0.15% dd-cfDNA)
- Direct vectorized CPU (NumPy) and GPU (PyTorch) targeted coordinate samplers
- Fast empirical capture QC metrics (on-target rate, SNP-covering depth,
  per-target depth CV, and fold-80 base penalty)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from cfdna_gen.core.genome import PackedGenome, normalize_contig_name
from cfdna_gen.core.hooks import RegionalDosage

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass(frozen=True)
class TargetLocus:
    """One targeted capture window (e.g. hybrid-capture bait centered on a SNP)."""

    chrom: str
    start: int
    end: int
    name: str = ""
    center_pos0: Optional[int] = None
    base_weight: float = 1.0
    gc: Optional[float] = None

    @property
    def width(self) -> int:
        return max(0, int(self.end) - int(self.start))


@dataclass(frozen=True)
class CaptureConfig:
    """Parameters governing hybrid-capture on-target enrichment & dispersion."""

    on_target_rate: float = 0.80
    bait_flank_left: int = 100
    bait_flank_right: int = 1
    eval_pad_bp: int = 100
    dispersion_cv: float = 0.25
    min_efficiency: float = 0.15
    max_efficiency: float = 4.0
    gc_dropout_strength: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < float(self.on_target_rate) < 1.0):
            raise ValueError(
                f"on_target_rate must lie strictly in (0, 1), got {self.on_target_rate!r}"
            )
        if int(self.bait_flank_left) < 0 or int(self.bait_flank_right) < 1:
            raise ValueError(
                f"Invalid bait flanks: left={self.bait_flank_left}, right={self.bait_flank_right}"
            )
        if int(self.eval_pad_bp) < 0:
            raise ValueError(f"eval_pad_bp must be >= 0, got {self.eval_pad_bp!r}")
        if float(self.dispersion_cv) < 0.0 or not math.isfinite(float(self.dispersion_cv)):
            raise ValueError(f"dispersion_cv must be finite and >= 0, got {self.dispersion_cv!r}")
        if float(self.min_efficiency) <= 0.0 or float(self.min_efficiency) > float(self.max_efficiency):
            raise ValueError(
                f"Invalid efficiency bounds: [{self.min_efficiency}, {self.max_efficiency}]"
            )


def _draw_target_efficiencies(
    targets: Sequence[TargetLocus],
    config: CaptureConfig,
    seed: int,
) -> np.ndarray:
    """Draw deterministic per-target relative capture efficiencies (mean == 1.0)."""
    n = len(targets)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    base_w = np.array([max(float(t.base_weight), 1e-6) for t in targets], dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    cv = float(config.dispersion_cv)
    if cv > 0.0:
        shape = 1.0 / (cv * cv)
        scale = cv * cv
        disp = rng.gamma(shape=shape, scale=scale, size=n).astype(np.float64)
    else:
        disp = np.ones(n, dtype=np.float64)

    eff = base_w * disp
    if config.gc_dropout_strength > 0.0:
        for i, t in enumerate(targets):
            if t.gc is not None and math.isfinite(t.gc):
                eff[i] *= math.exp(-float(config.gc_dropout_strength) * (float(t.gc) - 0.45) ** 2)

    eff = np.clip(eff, float(config.min_efficiency), float(config.max_efficiency))
    mean_eff = float(eff.mean())
    if mean_eff > 0.0:
        eff /= mean_eff
    return eff


class TargetedCaptureSampler:
    """Hybrid-capture bait enrichment & per-target dispersion sampler."""

    def __init__(
        self,
        targets: Sequence[TargetLocus],
        *,
        config: Optional[CaptureConfig] = None,
        seed: int = 0,
        efficiencies: Optional[np.ndarray] = None,
    ) -> None:
        if not targets:
            raise ValueError("TargetedCaptureSampler requires at least one TargetLocus")
        self.targets: tuple[TargetLocus, ...] = tuple(targets)
        self.config: CaptureConfig = config if config is not None else CaptureConfig()
        self.seed: int = int(seed)

        if efficiencies is not None:
            eff = np.asarray(efficiencies, dtype=np.float64).ravel()
            if eff.shape != (len(self.targets),):
                raise ValueError(
                    f"efficiencies shape {eff.shape} != ({len(self.targets)},)"
                )
            if np.any(eff <= 0.0) or not np.all(np.isfinite(eff)):
                raise ValueError("efficiencies must be finite and strictly positive")
            self.efficiencies = eff / float(eff.mean())
        else:
            self.efficiencies = _draw_target_efficiencies(self.targets, self.config, self.seed)

    @classmethod
    def from_snp_sites(
        cls,
        chroms: Sequence[str],
        pos0s: Sequence[int] | np.ndarray,
        *,
        names: Optional[Sequence[str]] = None,
        gcs: Optional[Sequence[Optional[float]]] = None,
        config: Optional[CaptureConfig] = None,
        seed: int = 0,
    ) -> "TargetedCaptureSampler":
        """Construct a bait-capture sampler centered around SNP sites."""
        cfg = config if config is not None else CaptureConfig()
        n = len(chroms)
        if len(pos0s) != n:
            raise ValueError(f"chroms ({n}) and pos0s ({len(pos0s)}) must have equal length")

        targets: list[TargetLocus] = []
        for i in range(n):
            chrom = normalize_contig_name(str(chroms[i]))
            p0 = int(pos0s[i])
            s0 = max(0, p0 - int(cfg.bait_flank_left))
            e0 = p0 + int(cfg.bait_flank_right)
            name = str(names[i]) if names is not None else f"{chrom}:{p0}"
            gc_val = gcs[i] if gcs is not None else None
            targets.append(
                TargetLocus(
                    chrom=chrom,
                    start=s0,
                    end=e0,
                    name=name,
                    center_pos0=p0,
                    base_weight=1.0,
                    gc=gc_val,
                )
            )
        return cls(targets, config=cfg, seed=seed)

    def _resolved_intervals(
        self,
        genome: PackedGenome,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Tuple[str, int, int, float]]]:
        """Resolve targets to clamped, non-overlapping genomic intervals on ``genome``."""
        per_chrom: dict[str, list[Tuple[int, int, float, int]]] = {}
        for idx, (t, eff) in enumerate(zip(self.targets, self.efficiencies)):
            if not genome.has_contig(t.chrom):
                continue
            clen = genome.contig_length(t.chrom)
            max_pos = clen - 550
            if max_pos <= 0:
                continue
            s0 = max(0, min(int(t.start), max_pos - 1))
            e0 = max(s0 + 1, min(int(t.end), max_pos))
            if e0 <= s0:
                continue
            per_chrom.setdefault(normalize_contig_name(t.chrom), []).append((s0, e0, float(eff), idx))

        g_starts: list[int] = []
        g_ends: list[int] = []
        eff_list: list[float] = []
        tidx_list: list[int] = []
        resolved: list[Tuple[str, int, int, float]] = []

        for cname in genome.names:
            recs = per_chrom.get(cname)
            if not recs:
                continue
            recs.sort(key=lambda r: (r[0], r[1]))
            coff = genome.contig_offset(cname)
            prev_end = -1
            for s0, e0, eff, tidx in recs:
                if s0 < prev_end:
                    s0 = prev_end
                if e0 <= s0:
                    continue
                g_starts.append(coff + s0)
                g_ends.append(coff + e0)
                eff_list.append(eff)
                tidx_list.append(tidx)
                resolved.append((cname, s0, e0, eff))
                prev_end = e0

        return (
            np.asarray(g_starts, dtype=np.int64),
            np.asarray(g_ends, dtype=np.int64),
            np.asarray(eff_list, dtype=np.float64),
            np.asarray(tidx_list, dtype=np.int64),
            resolved,
        )

    def build_regional_dosages(
        self,
        genome: PackedGenome,
        *,
        chrom_factors: Optional[Mapping[str, float]] = None,
        ploidy: int = 2,
    ) -> Tuple[list[RegionalDosage], dict[str, Any]]:
        """Build exact :class:`RegionalDosage` overlays matching ``config.on_target_rate``.

        Accounts for ``chrom_factors`` and ``ploidy`` identically to
        :class:`cfdna_gen.core.engine._ExactDosageSampler` so the analytical
        on-target sampling probability equals ``config.on_target_rate`` across
        every contributor regardless of contributor fraction.
        """
        g_starts, g_ends, eff_arr, _, resolved = self._resolved_intervals(genome)
        if len(resolved) == 0:
            raise ValueError("No capture targets overlap valid contigs in the provided genome")

        cf_norm = (
            {normalize_contig_name(k): float(v) for k, v in chrom_factors.items()}
            if chrom_factors is not None
            else {}
        )
        default_auto = float(ploidy) / 2.0

        # Total background bp-weight across genome outside target windows
        target_bp_by_chrom: dict[str, int] = {}
        for cname, s0, e0, _ in resolved:
            target_bp_by_chrom[cname] = target_bp_by_chrom.get(cname, 0) + (e0 - s0)

        bg_weight = 0.0
        for ci, cname in enumerate(genome.names):
            clen = int(genome.lengths[ci])
            if clen < 600:
                continue
            max_pos = clen - 550
            base_f = cf_norm.get(cname, default_auto)
            if base_f <= 0.0:
                continue
            bg_bp = max(0, max_pos - target_bp_by_chrom.get(cname, 0))
            bg_weight += float(bg_bp) * base_f

        widths = (g_ends - g_starts).astype(np.float64)
        raw_target_mass = float(np.sum(widths * eff_arr))
        if raw_target_mass <= 0.0 or bg_weight <= 0.0:
            raise ValueError(
                f"Degenerate capture geometry: raw_target_mass={raw_target_mass}, bg_weight={bg_weight}"
            )

        p_on = float(self.config.on_target_rate)
        enrichment = (p_on / (1.0 - p_on)) * (bg_weight / raw_target_mass)

        dosages: list[RegionalDosage] = [
            RegionalDosage(
                chrom=cname,
                start=s0,
                end=e0,
                copy_factor=float(enrichment * eff),
            )
            for cname, s0, e0, eff in resolved
        ]

        target_mass = float(np.sum(widths * eff_arr * enrichment))
        analytical_on_target = target_mass / (bg_weight + target_mass)
        summary = {
            "n_targets_resolved": len(dosages),
            "target_total_bp": int(widths.sum()),
            "background_weight_bp": float(bg_weight),
            "enrichment_fold": float(enrichment),
            "configured_on_target_rate": p_on,
            "analytical_on_target_rate": float(analytical_on_target),
            "efficiency_mean": float(eff_arr.mean()),
            "efficiency_sd": float(eff_arr.std(ddof=1)) if eff_arr.size > 1 else 0.0,
            "efficiency_cv": (
                float(eff_arr.std(ddof=1) / eff_arr.mean()) if eff_arr.size > 1 else 0.0
            ),
            "efficiency_min": float(eff_arr.min()),
            "efficiency_max": float(eff_arr.max()),
        }
        return dosages, summary

    def sample_positions_np(
        self,
        genome: PackedGenome,
        n_fragments: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Directly sample ``n_fragments`` global start coordinates on CPU.

        Returns:
            ``(gpos, is_on_target, target_indices)`` where ``target_indices`` is
            ``-1`` for off-target background fragments.
        """
        n = int(n_fragments)
        if n <= 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.int64),
            )

        g_starts, g_ends, eff_arr, tidx_arr, _ = self._resolved_intervals(genome)
        widths = (g_ends - g_starts).astype(np.float64)
        t_weights = widths * eff_arr
        t_cdf = np.cumsum(t_weights / t_weights.sum())
        t_cdf[-1] = 1.0

        # Valid contig spans for off-target background
        c_starts: list[int] = []
        c_lens: list[int] = []
        for ci in range(genome.n_contigs):
            clen = int(genome.lengths[ci])
            if clen >= 600:
                c_starts.append(int(genome.offsets[ci]))
                c_lens.append(clen - 550)
        c_starts_a = np.asarray(c_starts, dtype=np.int64)
        c_lens_a = np.asarray(c_lens, dtype=np.int64)
        c_cdf = np.cumsum(c_lens_a.astype(np.float64) / float(c_lens_a.sum()))
        c_cdf[-1] = 1.0

        is_on = rng.random(n) < float(self.config.on_target_rate)
        gpos = np.empty(n, dtype=np.int64)
        out_tidx = np.full(n, -1, dtype=np.int64)

        n_on = int(np.count_nonzero(is_on))
        if n_on > 0:
            sel = np.minimum(np.searchsorted(t_cdf, rng.random(n_on)), len(g_starts) - 1)
            span = (g_ends[sel] - g_starts[sel]).astype(np.float64)
            gpos[is_on] = g_starts[sel] + (rng.random(n_on) * span).astype(np.int64)
            out_tidx[is_on] = tidx_arr[sel]

        n_off = n - n_on
        if n_off > 0:
            off_mask = ~is_on
            csel = np.minimum(np.searchsorted(c_cdf, rng.random(n_off)), len(c_starts_a) - 1)
            gpos[off_mask] = c_starts_a[csel] + (rng.random(n_off) * c_lens_a[csel]).astype(np.int64)

        return gpos, is_on, out_tidx

    def sample_positions_torch(
        self,
        genome: PackedGenome,
        n_fragments: int,
        device,
        generator=None,
    ):
        """Vectorized PyTorch GPU/CPU twin of :meth:`sample_positions_np`."""
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for sample_positions_torch")

        n = int(n_fragments)
        if n <= 0:
            return (
                torch.empty(0, device=device, dtype=torch.int64),
                torch.empty(0, device=device, dtype=torch.bool),
                torch.empty(0, device=device, dtype=torch.int64),
            )

        g_starts, g_ends, eff_arr, tidx_arr, _ = self._resolved_intervals(genome)
        widths = (g_ends - g_starts).astype(np.float64)
        t_weights = widths * eff_arr
        t_cdf_np = np.cumsum(t_weights / t_weights.sum())
        t_cdf_np[-1] = 1.0

        c_starts: list[int] = []
        c_lens: list[int] = []
        for ci in range(genome.n_contigs):
            clen = int(genome.lengths[ci])
            if clen >= 600:
                c_starts.append(int(genome.offsets[ci]))
                c_lens.append(clen - 550)
        c_starts_np = np.asarray(c_starts, dtype=np.int64)
        c_lens_np = np.asarray(c_lens, dtype=np.int64)
        c_cdf_np = np.cumsum(c_lens_np.astype(np.float64) / float(c_lens_np.sum()))
        c_cdf_np[-1] = 1.0

        g_starts_t = torch.from_numpy(g_starts).to(device=device)
        g_spans_t = torch.from_numpy((g_ends - g_starts).astype(np.float64)).to(device=device)
        t_cdf_t = torch.from_numpy(t_cdf_np).to(device=device)
        tidx_t = torch.from_numpy(tidx_arr).to(device=device)

        c_starts_t = torch.from_numpy(c_starts_np).to(device=device)
        c_lens_t = torch.from_numpy(c_lens_np.astype(np.float64)).to(device=device)
        c_cdf_t = torch.from_numpy(c_cdf_np).to(device=device)

        is_on = torch.rand(n, device=device, generator=generator, dtype=torch.float64) < float(
            self.config.on_target_rate
        )
        gpos = torch.empty(n, device=device, dtype=torch.int64)
        out_tidx = torch.full((n,), -1, device=device, dtype=torch.int64)

        on_idx = torch.nonzero(is_on, as_tuple=False).squeeze(1)
        if int(on_idx.numel()) > 0:
            n_on = int(on_idx.numel())
            u_t = torch.rand(n_on, device=device, generator=generator, dtype=torch.float64)
            sel = torch.searchsorted(t_cdf_t, u_t).clamp(max=len(g_starts) - 1)
            off = (
                torch.rand(n_on, device=device, generator=generator, dtype=torch.float64)
                * g_spans_t[sel]
            ).to(torch.int64)
            gpos[on_idx] = g_starts_t[sel] + off
            out_tidx[on_idx] = tidx_t[sel]

        off_idx = torch.nonzero(~is_on, as_tuple=False).squeeze(1)
        if int(off_idx.numel()) > 0:
            n_off = int(off_idx.numel())
            u_c = torch.rand(n_off, device=device, generator=generator, dtype=torch.float64)
            csel = torch.searchsorted(c_cdf_t, u_c).clamp(max=len(c_starts_np) - 1)
            off = (
                torch.rand(n_off, device=device, generator=generator, dtype=torch.float64)
                * c_lens_t[csel]
            ).to(torch.int64)
            gpos[off_idx] = c_starts_t[csel] + off

        return gpos, is_on, out_tidx

    def compute_capture_metrics(
        self,
        genome: PackedGenome,
        gpos: np.ndarray,
        lengths: np.ndarray,
        *,
        eval_pad_bp: Optional[int] = None,
    ) -> dict[str, Any]:
        """Measure empirical on-target rate, SNP-covering depth, and capture uniformity."""
        gp = np.asarray(gpos, dtype=np.int64)
        fl = np.asarray(lengths, dtype=np.int64)
        n = int(gp.size)
        pad = int(self.config.eval_pad_bp if eval_pad_bp is None else eval_pad_bp)

        centers: list[int] = []
        for t in self.targets:
            if not genome.has_contig(t.chrom):
                continue
            c0 = t.center_pos0 if t.center_pos0 is not None else (t.start + t.end) // 2
            clen = genome.contig_length(t.chrom)
            if 0 <= c0 < clen:
                centers.append(genome.global_pos(t.chrom, int(c0)))
        centers_arr = np.sort(np.asarray(centers, dtype=np.int64))
        m = int(centers_arr.size)

        if n == 0 or m == 0:
            return {
                "n_fragments": n,
                "n_targets": m,
                "on_target_rate": 0.0,
                "off_target_rate": 1.0 if n > 0 else 0.0,
                "snp_covering_rate": 0.0,
                "mean_target_depth": 0.0,
                "median_target_depth": 0.0,
                "sd_target_depth": 0.0,
                "cv_target_depth": None,
                "fold80_base_penalty": None,
                "n_targets_covered": 0,
            }

        frag_end = gp + fl  # half-open [gp, frag_end)

        # Fragment [gp, frag_end) overlaps bait pad [c - pad, c + pad + 1)
        # iff exists c with gp - pad <= c <= frag_end + pad - 1
        idx_pad = np.searchsorted(centers_arr, gp - pad, side="left")
        safe_pad = np.minimum(idx_pad, m - 1)
        on_target_mask = (idx_pad < m) & (centers_arr[safe_pad] <= (frag_end + pad - 1))

        # Exact SNP-center coverage: exists c with gp <= c < frag_end
        idx_snp = np.searchsorted(centers_arr, gp, side="left")
        safe_snp = np.minimum(idx_snp, m - 1)
        snp_hit = (idx_snp < m) & (centers_arr[safe_snp] < frag_end)

        depths = np.zeros(m, dtype=np.int64)
        if snp_hit.any():
            np.add.at(depths, idx_snp[snp_hit], 1)

        d_f = depths.astype(np.float64)
        d_mean = float(d_f.mean())
        d_med = float(np.median(d_f))
        d_sd = float(d_f.std(ddof=1)) if m > 1 else 0.0
        p20 = float(np.percentile(d_f, 20))
        fold80 = (d_mean / p20) if p20 > 0.0 else None

        on_rate = float(np.count_nonzero(on_target_mask)) / float(n)
        snp_rate = float(np.count_nonzero(snp_hit)) / float(n)
        return {
            "n_fragments": n,
            "n_targets": m,
            "on_target_rate": round(on_rate, 6),
            "off_target_rate": round(1.0 - on_rate, 6),
            "snp_covering_rate": round(snp_rate, 6),
            "mean_target_depth": round(d_mean, 3),
            "median_target_depth": round(d_med, 3),
            "sd_target_depth": round(d_sd, 3),
            "cv_target_depth": round(d_sd / d_mean, 4) if d_mean > 0.0 else None,
            "fold80_base_penalty": round(fold80, 4) if fold80 is not None else None,
            "n_targets_covered": int(np.count_nonzero(depths > 0)),
        }


__all__ = [
    "CaptureConfig",
    "TargetLocus",
    "TargetedCaptureSampler",
]

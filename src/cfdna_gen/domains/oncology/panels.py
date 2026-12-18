"""Commercially clean GRCh38 oncology MRD panel, somatic catalog, and CHIP loaders.

Loads the 50-gene GRCh38 targeted MRD BED, ClinVar / TCGA MC3 / SEQC2 somatic
variant catalog, and recurrent CHIP confounder YAML from ``config/oncology/``.

Enforces a strict zero-COSMIC commercial license guardrail and supports seamless
identity mapping on GRCh38 plus deterministic compact projection onto synthetic
smoke genomes.
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cfdna_gen.core.genome import GRCH38_CONTIG_LENGTHS, PackedGenome, normalize_contig_name
from cfdna_gen.core.overlays.somatic import SomaticVariant, encode_acgt

_COSMIC_GUARD_RE = re.compile(r"\b(cosmic|cosm[0-9]+|cosv[0-9]+)\b", re.IGNORECASE)


def _repo_config_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "config" / "oncology"


DEFAULT_PANEL_BED = _repo_config_dir() / "mrd_panel_50g_grch38.bed"
DEFAULT_SOMATIC_TSV = _repo_config_dir() / "mrd_somatic_variants_grch38.tsv.gz"
DEFAULT_CHIP_YAML = _repo_config_dir() / "chip_confounders_grch38.yaml"


def assert_no_cosmic_text(text: str, *, label: str = "panel") -> None:
    """Raise ``ValueError`` if any COSMIC identifier or provenance token is detected."""
    # Allow explicit negative statements such as "ZERO COSMIC" in provenance headers,
    # while forbidding any COSMIC ID (COSM*, COSV*) or COSMIC data attribution.
    cleaned = re.sub(r"\b(zero|no)\s+cosmic\b", "", text, flags=re.IGNORECASE)
    match = _COSMIC_GUARD_RE.search(cleaned)
    if match is not None:
        raise ValueError(
            f"Commercial license guardrail violation in {label}: "
            f"forbidden COSMIC token {match.group(0)!r} detected"
        )


@dataclass(frozen=True)
class PanelRegion:
    """One 0-based half-open target capture interval in an oncology MRD BED panel."""

    chrom: str
    start: int
    end: int
    gene: str
    region_id: str
    tier: str = "somatic_panel"

    def __post_init__(self) -> None:
        object.__setattr__(self, "chrom", normalize_contig_name(self.chrom))
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid BED interval {self.chrom}:{self.start}-{self.end}")

    @property
    def length(self) -> int:
        return int(self.end) - int(self.start)

    def contains(self, chrom: str, pos0: int, ref_len: int = 1) -> bool:
        return (
            normalize_contig_name(chrom) == self.chrom
            and self.start <= pos0
            and (pos0 + ref_len) <= self.end
        )


@dataclass(frozen=True)
class OncologyPanel:
    """Targeted hybrid-capture MRD panel definition."""

    name: str
    assembly: str
    regions: tuple[PanelRegion, ...]
    source_path: str = ""

    @property
    def genes(self) -> tuple[str, ...]:
        return tuple(sorted({r.gene for r in self.regions}))

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def total_target_bp(self) -> int:
        return sum(r.length for r in self.regions)

    def subset_regions(self, region_ids: Sequence[str]) -> OncologyPanel:
        wanted = set(region_ids)
        sub = tuple(r for r in self.regions if r.region_id in wanted)
        if not sub:
            raise ValueError(f"No matching panel regions for {sorted(wanted)[:5]}")
        return OncologyPanel(
            name=f"{self.name}_subset",
            assembly=self.assembly,
            regions=sub,
            source_path=self.source_path,
        )

    def regions_covering_variants(
        self,
        variants: Sequence[SomaticVariant],
        *,
        include_background_regions: int = 0,
    ) -> OncologyPanel:
        """Return sub-panel containing all regions covering ``variants`` plus optional background."""
        selected: list[PanelRegion] = []
        selected_ids: set[str] = set()
        for r in self.regions:
            if any(r.contains(v.chrom, v.pos0, len(v.ref)) for v in variants):
                selected.append(r)
                selected_ids.add(r.region_id)
        if include_background_regions > 0:
            extras = [r for r in self.regions if r.region_id not in selected_ids]
            selected.extend(extras[: int(include_background_regions)])
        return OncologyPanel(
            name=f"{self.name}_active",
            assembly=self.assembly,
            regions=tuple(selected),
            source_path=self.source_path,
        )


def load_mrd_panel_bed(path: str | Path | None = None) -> OncologyPanel:
    """Load the commercially clean 50-gene GRCh38 MRD BED panel."""
    p = Path(path) if path is not None else DEFAULT_PANEL_BED
    text = p.read_text(encoding="utf-8")
    assert_no_cosmic_text(text, label=str(p))

    regions: list[PanelRegion] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            raise ValueError(f"Malformed BED row in {p}: {raw_line!r}")
        chrom = normalize_contig_name(parts[0])
        start = int(parts[1])
        end = int(parts[2])
        gene = parts[3].strip()
        region_id = parts[4].strip() if len(parts) >= 5 else f"{gene}_{chrom}_{start}"
        tier = parts[5].strip() if len(parts) >= 6 else "somatic_panel"
        regions.append(
            PanelRegion(
                chrom=chrom,
                start=start,
                end=end,
                gene=gene,
                region_id=region_id,
                tier=tier,
            )
        )
    if not regions:
        raise ValueError(f"Empty BED panel: {p}")
    return OncologyPanel(
        name=p.stem,
        assembly="GRCh38",
        regions=tuple(regions),
        source_path=str(p),
    )


def load_somatic_variants_tsv(
    path: str | Path | None = None,
    *,
    default_vaf: float = 0.0,
) -> list[SomaticVariant]:
    """Load commercially clean somatic SNVs/indels from ``mrd_somatic_variants_grch38.tsv.gz``."""
    p = Path(path) if path is not None else DEFAULT_SOMATIC_TSV
    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        text = fh.read()
    assert_no_cosmic_text(text, label=str(p))

    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 2:
        raise ValueError(f"Somatic variant TSV has no data rows: {p}")
    headers = lines[0].split("\t")
    col = {h: idx for idx, h in enumerate(headers)}
    required = {"chrom", "pos0", "ref", "alt", "gene"}
    missing = required - set(col.keys())
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)} in {p}")

    out: list[SomaticVariant] = []
    for row_str in lines[1:]:
        parts = row_str.split("\t")
        if len(parts) < len(headers):
            continue
        out.append(
            SomaticVariant(
                chrom=parts[col["chrom"]],
                pos0=int(parts[col["pos0"]]),
                ref=parts[col["ref"]],
                alt=parts[col["alt"]],
                vaf=float(default_vaf),
                gene=parts[col["gene"]],
                hgvs_p=parts[col["hgvs_p"]] if "hgvs_p" in col else "",
                variant_id=parts[col["variant_id"]] if "variant_id" in col else "",
                variant_class="somatic",
                source=parts[col["source"]] if "source" in col else "",
                source_id=parts[col["source_id"]] if "source_id" in col else "",
            )
        )
    return out


def load_chip_confounders_yaml(
    path: str | Path | None = None,
    *,
    vaf_override: float | None = None,
) -> tuple[list[SomaticVariant], dict[str, Any]]:
    """Load commercially clean CHIP confounder variants and metadata YAML."""
    p = Path(path) if path is not None else DEFAULT_CHIP_YAML
    text = p.read_text(encoding="utf-8")
    assert_no_cosmic_text(text, label=str(p))
    data = yaml.safe_load(text) or {}
    raw_vars = data.get("variants") or []
    variants: list[SomaticVariant] = []
    for entry in raw_vars:
        vaf = float(vaf_override) if vaf_override is not None else float(entry.get("typical_vaf", 0.01))
        variants.append(
            SomaticVariant(
                chrom=str(entry["chrom"]),
                pos0=int(entry["pos0"]),
                ref=str(entry["ref"]),
                alt=str(entry["alt"]),
                vaf=vaf,
                gene=str(entry["gene"]),
                hgvs_p=str(entry.get("hgvs_p", "")),
                variant_id=str(entry.get("id", "")),
                variant_class="chip",
                source=str(entry.get("source", "")),
                source_id=str(entry.get("source_id", "")),
                shared_with_solid_tumor=bool(entry.get("shared_with_solid_tumor", False)),
            )
        )
    meta: dict[str, Any] = {
        "schema_version": data.get("schema_version", "cfdna.oncology.chip.v1"),
        "assembly": data.get("assembly", "GRCh38"),
        "provenance": data.get("provenance", ""),
        "fragment_length_profile": dict(data.get("fragment_length_profile") or {}),
        "canonical_chip_genes": list(data.get("canonical_chip_genes") or []),
        "shared_tumor_chip_genes": list(data.get("shared_tumor_chip_genes") or []),
        "default_vaf_range": dict(data.get("default_vaf_range") or {"min": 0.002, "max": 0.050}),
    }
    return variants, meta


def _panel_fits_genome(panel: OncologyPanel, genome: PackedGenome) -> bool:
    for r in panel.regions:
        if not genome.has_contig(r.chrom):
            return False
        clen = genome.contig_length(r.chrom)
        if r.end + 600 >= clen:
            return False
    return True


def adapt_panel_to_genome(
    panel: OncologyPanel,
    somatic_variants: Sequence[SomaticVariant],
    chip_variants: Sequence[SomaticVariant],
    genome: PackedGenome,
    *,
    region_spacing_bp: int = 4096,
    edge_buffer_bp: int = 2048,
) -> tuple[OncologyPanel, list[SomaticVariant], list[SomaticVariant], bool]:
    """Map GRCh38 panel & variants onto ``genome`` (exact identity on GRCh38).

    On GRCh38, all coordinates already lie strictly within primary assembly contig
    lengths, so the panel and variants are returned unchanged (``is_projected=False``).
    On a compact synthetic smoke genome, intervals are deterministically laid out at
    non-overlapping ``region_spacing_bp`` slots per chromosome with exact relative
    variant offsets preserved (``is_projected=True``).
    """
    if _panel_fits_genome(panel, genome):
        return panel, list(somatic_variants), list(chip_variants), False

    # Deterministic per-chromosome projection preserving order & relative offsets
    per_chrom_cursor: dict[str, int] = {}
    region_shifts: list[tuple[PanelRegion, PanelRegion, int]] = []
    projected_regions: list[PanelRegion] = []

    for r in panel.regions:
        if not genome.has_contig(r.chrom):
            raise KeyError(f"Genome missing required panel chromosome {r.chrom!r}")
        clen = genome.contig_length(r.chrom)
        cur = per_chrom_cursor.get(r.chrom, edge_buffer_bp)
        new_start = cur
        new_end = new_start + r.length
        if new_end + edge_buffer_bp > clen:
            raise ValueError(
                f"Synthetic contig {r.chrom} (len={clen}) too small to hold projected "
                f"region {r.region_id} at {new_start}-{new_end}"
            )
        per_chrom_cursor[r.chrom] = new_start + max(region_spacing_bp, r.length + 1024)
        proj_r = PanelRegion(
            chrom=r.chrom,
            start=new_start,
            end=new_end,
            gene=r.gene,
            region_id=r.region_id,
            tier=r.tier,
        )
        projected_regions.append(proj_r)
        region_shifts.append((r, proj_r, new_start - r.start))

    def _project_variant(v: SomaticVariant) -> SomaticVariant:
        for orig_r, _proj_r, delta in region_shifts:
            if orig_r.contains(v.chrom, v.pos0, len(v.ref)):
                return SomaticVariant(
                    chrom=v.chrom,
                    pos0=v.pos0 + delta,
                    ref=v.ref,
                    alt=v.alt,
                    vaf=v.vaf,
                    gene=v.gene,
                    hgvs_p=v.hgvs_p,
                    variant_id=v.variant_id,
                    variant_class=v.variant_class,
                    source=v.source,
                    source_id=v.source_id,
                    shared_with_solid_tumor=v.shared_with_solid_tumor,
                )
        raise ValueError(f"Variant {v.variant_id} ({v.chrom}:{v.pos0}) not covered by any panel BED region")

    proj_panel = OncologyPanel(
        name=f"{panel.name}_projected",
        assembly="synthetic_projected",
        regions=tuple(projected_regions),
        source_path=panel.source_path,
    )
    proj_som = [_project_variant(v) for v in somatic_variants]
    proj_chip = [_project_variant(v) for v in chip_variants]
    return proj_panel, proj_som, proj_chip, True


def build_synthetic_panel_genome(
    panel: OncologyPanel,
    somatic_variants: Sequence[SomaticVariant],
    chip_variants: Sequence[SomaticVariant],
    *,
    seed: int = 12345,
    region_spacing_bp: int = 4096,
    edge_buffer_bp: int = 2048,
) -> tuple[PackedGenome, OncologyPanel, list[SomaticVariant], list[SomaticVariant]]:
    """Build a compact synthetic human-composition genome with exact variant ``ref`` bases.

    Every canonical GRCh38 chromosome is represented; chromosomes hosting panel regions
    are sized cleanly to fit all projected regions with flanking margin. Each projected
    somatic and CHIP variant's exact ``ref`` allele is stamped into the reference genome
    so label-blind callers comparing reads against the reference observe exact ``REF->ALT``
    changes without random-base collisions.
    """
    counts_by_chr: dict[str, int] = {}
    for r in panel.regions:
        counts_by_chr[r.chrom] = counts_by_chr.get(r.chrom, 0) + 1

    contig_lengths: dict[str, int] = {}
    for chrom in GRCH38_CONTIG_LENGTHS:
        n_reg = counts_by_chr.get(chrom, 0)
        need = max(65_536, edge_buffer_bp * 2 + n_reg * region_spacing_bp + 8192)
        contig_lengths[chrom] = need

    genome = PackedGenome.synthetic_human(contig_lengths=contig_lengths, seed=int(seed))
    proj_panel, proj_som, proj_chip, _ = adapt_panel_to_genome(
        panel,
        somatic_variants,
        chip_variants,
        genome,
        region_spacing_bp=region_spacing_bp,
        edge_buffer_bp=edge_buffer_bp,
    )

    # Stamp exact REF alleles at all projected somatic & CHIP variant sites (copy writable buffer)
    codes = np.array(genome.codes, dtype=np.uint8, copy=True)
    # Sort longest ref first so overlapping sites stay consistent (all distinct here)
    for var in list(proj_som) + list(proj_chip):
        g_start = genome.global_pos(var.chrom, var.pos0)
        ref_codes = encode_acgt(var.ref)
        codes[g_start : g_start + len(ref_codes)] = ref_codes
    genome.codes = codes
    return genome, proj_panel, proj_som, proj_chip


__all__ = [
    "DEFAULT_PANEL_BED",
    "DEFAULT_SOMATIC_TSV",
    "DEFAULT_CHIP_YAML",
    "PanelRegion",
    "OncologyPanel",
    "assert_no_cosmic_text",
    "load_mrd_panel_bed",
    "load_somatic_variants_tsv",
    "load_chip_confounders_yaml",
    "adapt_panel_to_genome",
    "build_synthetic_panel_genome",
]

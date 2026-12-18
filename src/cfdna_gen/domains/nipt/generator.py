"""Default NIPT cfDNA generator: cfdna-gen ``FastCfDNAEngine`` plus catalogue hooks.

Sequences come from GRCh38 at the sampled locus. Condition injection is the
catalogue plan in ``cfdna_gen.domains.nipt.hooks``: 1 Mb bins, fetal-only
modifiers, fetal-only heterozygous variants. A missing FASTA is an error.
Tests pass ``synthetic=True``.

Per-sample coverage latents, chromosome survival weights, and the female chrY
floor are off. Those knobs would move dosage off the catalogue modifier.
Length, end, and sequencer tables stay on the NovaSeq PE150 biophysical preset.
``FragmentomicsProfile.v26_default()`` is NextSeq 75 single-end, so it is not
the paired FASTQ layout this factory writes.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from cfdna_gen._version import __version__
from cfdna_gen.core.engine import FastCfDNAEngine
from cfdna_gen.core.genome import GRCH38_CONTIG_LENGTHS, PackedGenome
from cfdna_gen.core.profile import FragmentomicsProfile
from cfdna_gen.domains.nipt.conditions.registry import (
    ConditionRegistry,
    load_condition_registry,
)
from cfdna_gen.domains.nipt.hooks import (
    BIN_SIZE_DEFAULT,
    CataloguePlan,
    _densities_for_sampler,
    _gap_zero,
    build_catalogue_plan,
)
from cfdna_gen.domains.nipt.position_sampler import PositionSampler

ENGINE_NAME = "FastCfDNAEngine"
ENGINE_VERSION = __version__
FACTORY = "cfdna_gen.domains.nipt.generator.make_v26_generator"
PIPELINE = "v26"
GRCH38_FILENAME = "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
WORKER_REFERENCE = f"data/genomics_downloads/GRCh38/{GRCH38_FILENAME}"


def apply_catalogue_bins(profile, densities: dict[str, np.ndarray], bin_size: int) -> None:
    """Point the engine at 1 Mb catalogue densities and flat survival."""
    profile.bin_size = int(bin_size)
    profile.bin_weights = {
        chrom: np.asarray(weights, dtype=np.float64) for chrom, weights in densities.items()
    }
    profile.bin_cov_basis = {}
    profile.bin_cov_std = np.zeros(0, dtype=np.float64)
    profile.bin_mean_p = {}
    profile.chrom_survival_weights = {}
    profile.female_chry_floor = 0.0


def mean_gc_fastq(path: Union[str, Path], limit: int = 2000) -> Optional[float]:
    """Mean GC of up to ``limit`` reads. Whole file when the library is smaller."""
    path = Path(path)
    if not path.is_file():
        return None
    opener = gzip.open if str(path).endswith(".gz") else open
    gc = 0
    bases = 0
    seen = 0
    with opener(path, "rt") as handle:
        while seen < limit:
            header = handle.readline()
            if not header:
                break
            seq = handle.readline().strip()
            handle.readline()
            handle.readline()
            if not seq:
                break
            upper = seq.upper()
            gc += upper.count("G") + upper.count("C")
            bases += len(upper)
            seen += 1
    if bases == 0:
        return None
    return gc / bases


class V26SampleGenerator:
    """Catalogue conditions rendered by ``FastCfDNAEngine``."""

    def __init__(
        self,
        engine: FastCfDNAEngine,
        registry: ConditionRegistry,
        sampler: PositionSampler,
        *,
        read_length: int = 150,
        paired: bool = True,
    ):
        self.engine = engine
        self.registry = registry
        self.sampler = sampler
        self.read_length = int(read_length)
        self.paired = bool(paired)

    def close(self) -> None:
        return None

    def plan(self, condition_name: str, fetal_fraction: float) -> CataloguePlan:
        return build_catalogue_plan(
            condition_name,
            fetal_fraction,
            registry=self.registry,
            sampler=self.sampler,
        )

    def generate_fragments(
        self,
        condition_name: str,
        fetal_fraction: float = 0.10,
        n_fragments: int = 500,
        seed: int = 42,
    ) -> dict[str, Any]:
        plan = self.plan(condition_name, fetal_fraction)
        apply_catalogue_bins(self.engine.profile, plan.bin_densities, self.sampler.bin_size)
        rendered = self.engine.generate_fragments(
            n_fragments=int(n_fragments),
            hooks=plan.hooks,
            seed=int(seed),
            enable_latents=False,
        )
        rendered["plan"] = plan
        rendered["pipeline"] = PIPELINE
        rendered["engine"] = ENGINE_NAME
        rendered["engine_version"] = ENGINE_VERSION
        return rendered

    def generate_fastq(
        self,
        condition_name: str,
        output_dir: Union[str, Path],
        sample_id: str,
        fetal_fraction: float = 0.10,
        n_fragments: int = 10_000,
        seed: int = 42,
        chunk_size: int = 100_000,
    ) -> dict[str, Any]:
        plan = self.plan(condition_name, fetal_fraction)
        apply_catalogue_bins(self.engine.profile, plan.bin_densities, self.sampler.bin_size)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result = self.engine.generate_fastq(
            n_fragments=int(n_fragments),
            output_dir=out,
            sample_id=sample_id,
            hooks=plan.hooks,
            seed=int(seed),
            enable_latents=False,
            workers=1,
            chunk_size=int(chunk_size),
            compress=True,
        )
        engine_meta = json.loads(result.metadata_path.read_text(encoding="utf-8"))
        contributors = {
            row["role"]: int(row["count"]) for row in engine_meta.get("contributors", [])
        }
        n_fetal = contributors.get("fetal", 0)
        n_total = int(result.n_fragments)
        mean_gc = mean_gc_fastq(result.r1_path)
        stats = {
            "sample_id": sample_id,
            "condition": plan.condition_name,
            "pipeline": PIPELINE,
            "generator_mode": "v26_engine",
            "factory": FACTORY,
            "engine": ENGINE_NAME,
            "engine_version": ENGINE_VERSION,
            "fetal_fraction": float(fetal_fraction),
            "observed_fetal_fraction": (n_fetal / n_total) if n_total else 0.0,
            "num_fragments": n_total,
            "observed_fragments": n_total,
            "n_fragments": n_total,
            "n_fetal": n_fetal,
            "n_maternal": n_total - n_fetal,
            "num_fetal_fragments": n_fetal,
            "mean_fragment_length": result.stats.get("mean_fragment_length"),
            "mean_length": result.stats.get("mean_fragment_length"),
            "mean_gc": mean_gc,
            "mean_gc_content": mean_gc,
            "r1_path": str(result.r1_path),
            "r2_path": str(result.r2_path) if result.r2_path else None,
            "engine_metadata_path": str(result.metadata_path),
            "expected_vaf": plan.expected_vaf,
            "injection_notes": list(plan.notes),
            "seed": int(seed),
            "paired_end": self.paired,
            "read_length": self.read_length,
            "fastq_valid": True,
            "enable_latents": False,
            "bin_size": int(self.sampler.bin_size),
        }
        return stats


def _load_gc(reference: Optional[str], explicit: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Same GC table the legacy sampler uses, when the file is on disk."""
    if explicit is not None:
        return explicit
    candidates = [Path("data/reference/gc_by_bin.npy")]
    if reference:
        candidates.append(Path(reference).parent.parent / "reference" / "gc_by_bin.npy")
    for path in candidates:
        if path.is_file():
            return np.load(str(path))
    return None


def grch38_candidates(explicit: Optional[str] = None) -> list[Path]:
    """Paths the default generator searches for the GRCh38 primary assembly."""
    if explicit:
        return [Path(explicit)]
    paths: list[Path] = []
    env = os.environ.get("EABHASEQ_REFERENCE_PATH")
    if env:
        paths.append(Path(env))
    paths.extend(
        [
            Path(WORKER_REFERENCE),
            Path("/workspace/data/genomics_downloads/GRCh38") / GRCH38_FILENAME,
            Path.home() / "data" / "GRCh38" / GRCH38_FILENAME,
        ]
    )
    return paths


def resolve_grch38(explicit: Optional[str] = None) -> str:
    """Return a GRCh38 FASTA that exists. Never substitutes a synthetic genome."""
    tried = [str(path) for path in grch38_candidates(explicit)]
    for path in grch38_candidates(explicit):
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        "GRCh38 primary assembly FASTA was not found for the NIPT generator. "
        f"Looked for: {', '.join(tried)}. "
        "Pass the FASTA path, or set EABHASEQ_REFERENCE_PATH. "
        "Tests that do not have GRCh38 pass synthetic=True."
    )


def _synthetic_lengths(sampler: PositionSampler) -> dict[str, int]:
    """Short contigs that still include each chromosome's first non-gap bin.

    A 2 Mb scaled genome lands chr21 entirely inside an assembly gap, so the
    fetal modifier has nothing to multiply. These lengths stop at the first
    bin the catalogue does not zero.
    """
    lengths: dict[str, int] = {}
    for chrom, full in GRCH38_CONTIG_LENGTHS.items():
        need = 131_072
        if chrom in sampler.chrom_to_bins:
            start, end = sampler.get_chromosome_bins(chrom)
            for index in range(start, end):
                if not sampler._bin_is_gap[index]:
                    need = max(need, int(sampler.bins[index].end))
                    break
        lengths[chrom] = min(int(full), need)
    return lengths


def _open_genome(reference: Optional[str], sampler: PositionSampler, *, synthetic: bool):
    if synthetic:
        genome = PackedGenome.synthetic_human(
            contig_lengths=_synthetic_lengths(sampler),
            seed=12345,
        )
        return genome, genome.source
    path = resolve_grch38(reference)
    # Canonical contigs only: the primary assembly FASTA also carries alt scaffolds.
    genome = PackedGenome.open(path, canonical_only=True)
    return genome, f"GRCh38:{path}"


def make_v26_generator(
    reference: Optional[str] = None,
    registry: Optional[ConditionRegistry] = None,
    *,
    backend: str = "cpu",
    device: Optional[str] = None,
    read_length: int = 150,
    paired: bool = True,
    gc_by_bin: Optional[np.ndarray] = None,
    seed: int = 0,
    synthetic: bool = False,
) -> V26SampleGenerator:
    """Build the default NIPT generator.

    The genome is GRCh38. ``synthetic=True`` is the explicit test genome and
    is not a fallback. ``backend`` defaults to CPU so a machine without a GPU
    still runs the same engine. Pass ``backend="auto"`` or ``"cuda"`` when a
    GPU is available.
    """
    if synthetic and reference:
        raise ValueError("synthetic=True does not take a reference FASTA")
    registry = registry or load_condition_registry()
    sampler = PositionSampler(
        bin_size=BIN_SIZE_DEFAULT,
        gc_by_bin=_load_gc(reference, gc_by_bin),
        seed=seed,
    )
    genome, source = _open_genome(reference, sampler, synthetic=synthetic)
    profile = FragmentomicsProfile.default_biophysical(
        platform="novaseq_pe150",
        read_length=read_length,
        paired=paired,
        warn=False,
    )
    # Placeholder densities so the profile is catalogue-shaped before the first plan.
    baseline = _gap_zero(sampler, sampler.get_baseline_weights())
    apply_catalogue_bins(profile, _densities_for_sampler(sampler, baseline), sampler.bin_size)
    engine = FastCfDNAEngine(genome=genome, profile=profile, backend=backend, device=device)
    engine.genome_source = source  # type: ignore[attr-defined]
    return V26SampleGenerator(
        engine,
        registry,
        sampler,
        read_length=read_length,
        paired=paired,
    )


make_nipt_generator = make_v26_generator

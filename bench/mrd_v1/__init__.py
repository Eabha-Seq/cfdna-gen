"""MRD Bench v1 — Deterministic Oncology ctDNA / MRD Duplex UMI Benchmark Suite.

Built on ``bench.core`` and ``cfdna_gen.domains.oncology`` using commercially clean
GRCh38 50-gene panels (ClinVar / TCGA MC3 / SEQC2 — zero COSMIC data).
"""

from __future__ import annotations

from cfdna_gen._version import __version__ as CFDNA_GEN_VERSION

BENCH_VERSION = "1.0.0"
SCHEMA_VERSION = "cfdna.bench.mrd.v1"
RESULTS_SCHEMA_VERSION = "cfdna.bench.mrd.results.v1"
CALLER_OUTPUT_SCHEMA_VERSION = "cfdna.bench.mrd.caller_output.v1"

PLAN_RNG_SEED = 20261218
ID_PREFIX = "MB1"

ENGINE_NAME = "FastCfDNAEngine+OncologyDuplexMRD"
FACTORY_NAME = "cfdna_gen.domains.oncology.make_oncology_generator"
PRESET_NAME = "novaseq_pe150_duplex_umi"
PROFILE_NAME = "oncology_mrd_novaseq_pe150"
READ_LENGTH = 150
PAIRED_END = True
UMI_LENGTH = 4
UMI_SPACER = "AT"
FGBIO_READ_STRUCTURE = "4M2S+T"

# Full clinical targeted MRD duplex depth across the 50-gene panel (59 regions):
# 250,000 unique molecules (~4,200 unique molecules/region, ~2,500x DCS depth, ~1.25M PE150 pairs)
FULL_MOLECULES = 250_000
# Smoke mode: scaled down across active somatic + CHIP regions for fast local verification
SMOKE_MOLECULES = 18_000

PANEL_BED_REL = "config/oncology/mrd_panel_50g_grch38.bed"
SOMATIC_TSV_REL = "config/oncology/mrd_somatic_variants_grch38.tsv.gz"
CHIP_YAML_REL = "config/oncology/chip_confounders_grch38.yaml"

__all__ = [
    "BENCH_VERSION",
    "CFDNA_GEN_VERSION",
    "SCHEMA_VERSION",
    "RESULTS_SCHEMA_VERSION",
    "CALLER_OUTPUT_SCHEMA_VERSION",
    "PLAN_RNG_SEED",
    "ID_PREFIX",
    "ENGINE_NAME",
    "FACTORY_NAME",
    "PRESET_NAME",
    "PROFILE_NAME",
    "READ_LENGTH",
    "PAIRED_END",
    "UMI_LENGTH",
    "UMI_SPACER",
    "FGBIO_READ_STRUCTURE",
    "FULL_MOLECULES",
    "SMOKE_MOLECULES",
    "PANEL_BED_REL",
    "SOMATIC_TSV_REL",
    "CHIP_YAML_REL",
]

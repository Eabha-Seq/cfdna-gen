"""Transplant Bench v1: open, deterministic synthetic dd-cfDNA benchmark."""

from __future__ import annotations

BENCH_VERSION = "1.0.0"
SCHEMA_VERSION = "eabhaseq.transplant_bench.v1"
CALLER_OUTPUT_SCHEMA_VERSION = "eabhaseq.transplant_bench.caller_output.v1"
RESULTS_SCHEMA_VERSION = "eabhaseq.transplant_bench.results.v1"

PLAN_RNG_SEED = 20261218
ID_PREFIX = "TB1"

CFDNA_GEN_PIN_VERSION = "2.7.0"
ENGINE_NAME = "FastCfDNAEngine"
FACTORY_NAME = "cfdna_gen.domains.transplant.make_transplant_generator"

PRESET_NAME = "novaseq_pe150"
PROFILE_NAME = "biophysical_novaseq_pe150"
READ_LENGTH = 150
PAIRED_END = True
ENABLE_LATENTS = False

PANEL_N_SNPS = 1_000
DEFAULT_ORGAN = "kidney"
DEFAULT_ON_TARGET_RATE = 0.80
DEFAULT_CAPTURE_DISPERSION_CV = 0.25

# Full mode targets ~800x mean on-target depth across 1,000 SNPs at 80% on-target rate.
FULL_DEPTH = 1_000_000
# Smoke mode targets ~80x mean on-target depth across 1,000 SNPs for fast local verification.
SMOKE_DEPTH = 100_000

THRESHOLD_BORDERLINE = 0.005  # 0.50% clinical boundary
THRESHOLD_REJECTION = 0.010   # 1.00% standard rejection cutoff
THRESHOLD_LOD_LRT = 6.6349    # chi^2_1 (0.99) -> p < 0.01 for ultra-low LoD detection

TRANSPLANT_EXTRA_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "donor",
    "recipient",
    "graft",
    "transplant",
    "rejection",
    "healthy",
    "subclinical",
    "borderline",
    "kidney",
    "heart",
    "liver",
    "sibling",
    "parent",
    "related",
    "ibd",
    "ddcfdna",
    "dd_cfdna",
)

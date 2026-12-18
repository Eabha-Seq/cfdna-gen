"""NIPT Bench v1: open, deterministic synthetic cfDNA aneuploidy benchmark."""

from __future__ import annotations

BENCH_VERSION = "1.0.0"
SCHEMA_VERSION = "eabhaseq.nipt_bench.v1"
CALLER_OUTPUT_SCHEMA_VERSION = "eabhaseq.nipt_bench.caller_output.v1"
RESULTS_SCHEMA_VERSION = "eabhaseq.nipt_bench.results.v1"

PLAN_RNG_SEED = 20261217
ID_PREFIX = "NB1"

CFDNA_GEN_PIN_VERSION = "2.7.0"
CFDNA_GEN_PIN_COMMIT = "788f35b68bd12492ff13c256a3c7356a6fbc5035"
ENGINE_NAME = "FastCfDNAEngine"
FACTORY_NAME = "cfdna_gen.domains.nipt.make_v26_generator"

PRESET_NAME = "novaseq_pe150"
PROFILE_NAME = "biophysical_novaseq_pe150"
READ_LENGTH = 150
PAIRED_END = True
ENABLE_LATENTS = False
DEFAULT_BIN_SIZE = 1_000_000
WX_BINSIZE = 100_000

FULL_DEPTH = 4_000_000
SMOKE_DEPTH = 100_000

GRCH38_FILENAME = "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
GRCH38_RELATIVE_PATH = f"data/genomics_downloads/GRCh38/{GRCH38_FILENAME}"
GRCH38_PUBLISHED_SHA256 = "1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b"
GRCH38_PUBLISHED_URL = (
    "https://eabhaseq.lon1.digitaloceanspaces.com/assets/"
    "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
)

WISECONDORX_GIT_TAG = "v1.2.9"
WISECONDORX_GIT_COMMIT = "8d4ce38254519dadbe059c235d4cd31698ccdf0c"
# cfdna-gen euploid samples carry ~0.57-0.59% chrY reads; yfrac=0.01
# sits cleanly above that baseline so WisecondorX --nipt stays active on the panel.
WISECONDORX_YFRAC = 0.01
WISECONDORX_ZSCORE = 3.0

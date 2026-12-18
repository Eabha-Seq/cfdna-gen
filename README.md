# cfDNA-Gen (`v2.7.0`)

Deterministic cell-free DNA (cfDNA) fragmentomics generator, NIPT condition injection domain, and reproducible liquid-biopsy benchmark suite (`NIPT Bench v1`).

## Architecture (Wave 0 Monorepo)

```text
cfdna-gen/
├── LICENSE                     # BUSL-1.1 (v2.7.0+, converts to Apache-2.0 on 2030-12-18)
├── COMMERCIAL_LICENSE.md       # Commercial licensing & 5-Lab Validation Trial info
├── pyproject.toml              # Package metadata (v2.7.0)
├── src/cfdna_gen/
│   ├── core/                   # FastCfDNAEngine, ContributorSpec, streaming gzip, CUDA hygiene
│   ├── domains/nipt/           # 107-condition NIPT catalogue (T21/T18/T13/euploid/CNV/monogenic) & dosage modifiers
│   └── cli/                    # Unified CLI entrypoints (`cfdna-gen`)
├── bench/
│   ├── core/                   # Reusable vertical-agnostic benchmark harness (plan, audit, checksums, stats, report)
│   └── nipt_v1/                # NIPT Bench v1 (100-sample N=60 GRCh38 truth set, callers, results, NIPT_BENCH_V1.md)
├── config/                     # Sequencer presets (novaseq_pe150) & future panel config dirs
└── tests/                      # Engine, NIPT domain, leak-audit, and benchmark tests
```

## Install

```bash
pip install -e ".[dev]"
```

## Quick Start

### Core Engine (`FastCfDNAEngine`)
```bash
cfdna-gen --version  # cfdna-gen 2.7.0
cfdna-gen generate -n 1000 -o ./quickstart_out --sample-id demo --reference synthetic
```

### NIPT Domain Generator (`107` Configured Conditions)
```python
from cfdna_gen.domains.nipt import make_v26_generator

gen = make_v26_generator(
    reference="data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa",
    backend="cuda",
)
stats = gen.generate_fastq(
    "Trisomy 21",
    output_dir="./out",
    sample_id="NB1-0013",
    fetal_fraction=0.08,
    n_fragments=4_000_000,
    seed=868561071,
)
```

### Reproducing `NIPT Bench v1`
```bash
# Fast local smoke verification (determinism + zero label leaks + SHA-256 verification)
python -m bench.nipt_v1.run_bench all --mode smoke --out-dir bench/nipt_v1/smoke_out --check-determinism
```

Published 100-sample GRCh38 (`N=60` euploid reference panel + `40` blinded test samples, 4M PE150 pairs each) benchmark report: [bench/nipt_v1/NIPT_BENCH_V1.md](bench/nipt_v1/NIPT_BENCH_V1.md).

## Research Use & Model Card
- Synthetic cfDNA outputs are **Research Use Only — In-Silico Synthetic Data** and do not replace wet-lab controls, EQA, or clinical validation studies.
- Historical v2.3–v2.6 internal research records remain in [docs/](docs/) (see [docs/RESEARCH_RESULTS_NOTICE.md](docs/RESEARCH_RESULTS_NOTICE.md) and [MODEL_CARD.md](MODEL_CARD.md)).

## Licensing (`v2.7.0+` BUSL-1.1)
- **Prior releases (`<= v2.6.0`):** Remain under the original license distributed with those releases.
- **`v2.7.0+`:** Source-available under **BUSL-1.1** ([LICENSE](LICENSE)) for auditability, personal use, academic research, and non-commercial evaluation/benchmarking. Converts to **Apache-2.0** on **2030-12-18**.
- **Commercial / Production Use:** Internal commercial R&D, clinical assay validation, diagnostic pipeline CI/CD, and hosted services require a paid commercial license from EabhaSeq. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) or contact `kyle@eabhaseq.com`.

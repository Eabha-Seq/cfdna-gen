# MRD Bench v1 — Deterministic Oncology ctDNA / MRD Duplex UMI Benchmark

> **Research Use Only — In-Silico Synthetic Benchmark:** All datasets are generated synthetically using `cfdna-gen` (`cfdna_gen.domains.oncology`) on commercially clean ClinVar / TCGA MC3 / SEQC2 GRCh38 panels (**zero COSMIC data**).

## Benchmark Arms

| Arm ID | Target ctDNA VAF | CHIP Confounders | Purpose |
|---|---:|---|---|
| `neg_clean` | `0.00%` | None | Pure background error floor (Raw vs. SSCS vs. DCS) |
| `neg_chip_confounder` | `0.00%` | `0.5%–2.0%` VAF (`DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2`, ~167 bp) | Tests false-positive rejection of hematopoietic CHIP confounders |
| `mrd_vaf_100` | `1.00%` | None | High-signal positive MRD baseline (~145 bp ctDNA) |
| `mrd_vaf_010` | `0.10%` | None | Standard clinical MRD positive arm |
| `mrd_vaf_005` | `0.05%` | None | Clinical MRD boundary |
| `mrd_vaf_001` | `0.01%` | None | Ultra-low duplex limit of detection (`1e-4` VAF) |

## Quickstart

```bash
# Run deterministic end-to-end smoke benchmark with byte-identity & checksum verification
python -m bench.mrd_v1.run_bench all --mode smoke --out-dir bench/mrd_v1/smoke_out --check-determinism

# Generate canonical full-spec GRCh38 manifest
python -m bench.mrd_v1.run_bench plan --mode full_spec --out bench/mrd_v1/manifest.json
```

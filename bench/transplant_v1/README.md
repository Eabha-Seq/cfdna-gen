# Transplant Bench v1

Open, deterministic, strictly label-blind synthetic donor-derived cell-free DNA (dd-cfDNA) benchmark built on **cfdna-gen (`FastCfDNAEngine`)** via `cfdna_gen.domains.transplant.make_transplant_generator` across a curated **1,000-SNP GRCh38 gnomAD v4.1 autosomal panel** (`PLAN_RNG_SEED = 20261218`), powered by the shared `bench.core` harness.

## Benchmark Design

All samples use targeted hybrid capture (~80% on-target enrichment, realistic off-target background, per-target capture dispersion CV = 0.25) across 1,000 high-MAF (`0.40–0.50`, `>= 50 kb` spacing, HLA & segdup excluded) biallelic autosomal SNPs, with organ-specific recipient (~167 bp) vs. donor (~138–145 bp) fragmentomics:

| Arm ID | Target dd-cfDNA | Relatedness | Clinical Role |
|---|---:|---|---|
| `healthy_000` | `0.00%` | `unrelated` | Negative controls (specificity & error floor) |
| `subclinical_015` | `0.15%` | `unrelated` | Ultra-low limit-of-detection (LoD) |
| `borderline_050` | `0.50%` | `unrelated` | Clinical boundary (`0.5%` threshold) |
| `rejection_100` | `1.00%` | `unrelated` | Standard rejection threshold (`1.0%` threshold) |
| `rejection_300` | `3.00%` | `unrelated` | Clear acute rejection |
| `related_ibd_100` | `1.00%` | `full_sibling` | Mendelian IBD stress test (25% IBD=0, 50% IBD=1, 25% IBD=2) |

- **Full clinical mode (`--mode full`):** 60 samples (10 replicates × 6 arms) × `1,000,000` PE150 read pairs (~800× mean on-target depth across 1,000 SNPs) on GRCh38.
- **Smoke mode (`--mode smoke`):** 12 samples (2 replicates × 6 arms) × `100,000` PE150 read pairs (~80× mean on-target depth across 1,000 SNPs) on the compact synthetic genome.

## Quick Local Smoke Run

```bash
python -m bench.transplant_v1.run_bench all \
  --mode smoke \
  --out-dir bench/transplant_v1/smoke_out \
  --check-determinism
```

This generates strictly isolated `blinded/<TB1-NNNN>/` (FASTQs only) and `truth/<TB1-NNNN>/` directories, audits zero label leakage across read headers and paths, verifies 100% dual SHA-256 checksums and byte-exact sample determinism, executes the donor-free `em_ddcfdna_baseline` caller, and renders `results.json` and `TRANSPLANT_BENCH_V1.md`.

## Directory Layout

```text
bench/transplant_v1/
├── __init__.py                         # Pinned constants, thresholds, forbidden tokens
├── schema.py                           # Re-exports bench.core schemas + TransplantCallerRunOutput
├── plan.py                             # 6-arm deterministic TB1-0001.. manifest builder
├── qc.py                               # Donor shortening, realized dd-cfDNA, capture on-target QC
├── generate.py                         # Blinded generation, audit, dual SHA-256 & determinism
├── callers/
│   ├── base.py                         # Strictly label-blind CallerInput contract
│   └── em_ddcfdna_baseline.py          # Donor-free 9-state diploid mixture EM / ML estimator
├── evaluate.py                         # MAE, RMSE, R^2, bias, 0.5%/1.0% LoD, IBD-relatedness bias
├── report.py                           # Publication Markdown report renderer
├── run_bench.py                        # CLI harness (plan, generate, call, evaluate, report, all, verify-*)
└── README.md
```

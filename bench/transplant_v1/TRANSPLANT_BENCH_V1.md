# Transplant Bench v1 — Deterministic Synthetic dd-cfDNA Benchmark

**Benchmark Version:** `1.0.0` | **Schema:** `eabhaseq.transplant_bench.results.v1` | **Run Mode:** `smoke` | **Evaluated (UTC):** `2026-12-18T13:10:37Z`

> **Research Use Only — In-Silico Synthetic Benchmark:** All samples in Transplant Bench v1 are synthetically generated in silico using `cfdna-gen` (`FastCfDNAEngine`) across a curated 1,000-SNP autosomal panel. This benchmark evaluates donor-free dd-cfDNA estimators and is NOT a clinical diagnostic study or a substitute for clinical validation.

> **NOTE — `smoke` Verification Run:** Metrics below are from a reduced-depth smoke run on cfdna-gen's synthetic genome for fast local verification. Run `--mode full` on GRCh38 at ~800x targeted on-target depth for full clinical-depth benchmark figures.

## 1. Executive Summary

- **Cohort:** **12 samples** across 6 clinical dd-cfDNA arms (**10** unrelated-donor sweep `0.00%–3.00%` + **2** `full_sibling` IBD stress-test at `1.00%`).
- **Zero Label-Leakage Audit:** PASS (12/12 passed; blinded directory clean: `True`).
- **Dual SHA-256 Verification:** PASS (60/60 SHA-256 digests matched).
- **Byte-Exact Determinism:** `byte_identical=True` (sample `TB1-0002`, seed `1940974491`).

| Caller | MAE (Unrel) | RMSE (Unrel) | R² (Unrel) | Bias (Unrel) | Sens @0.5% | Spec @0.5% | Sens @1.0% | Spec @1.0% | IBD Rel Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `em_ddcfdna_baseline` | 0.053% | 0.078% | 0.9948 | -0.010% | 100.0% | 100.0% | 50.0% | 100.0% | -49.0% |

## 2. Biological & Capture QC

### 2.1 Recipient vs. Donor Fragmentomics

| Stratum | Samples | Mean (bp) | Median (bp) | Mode Peak (bp) | <150 bp Fraction |
|---|---:|---:|---:|---:|---:|
| Overall | 12 | 170.97 | 169.0 | 168.0 | 16.0% |
| Recipient | 12 | 171.22 | 169.0 | 168.0 | 15.5% |
| Donor (dd-cfDNA) | 10 | 143.94 | 142.5 | 143.0 | 66.5% |

- **Donor Fragment Shortening (Recipient − Donor):** mean = `27.28 bp`, median mode shift = `23.5 bp` (`recipient_peak_in_expected_range=True`, `donor_shorter_than_recipient=True`).
- **Realized vs. Target dd-cfDNA Error:** mean |Δdd| = `0.0000%`, max |Δdd| = `0.0000%`.

### 2.2 Targeted Bait Capture, IBD Genotypes & Technical FASTQ Checks

- **On-Target Capture Rate:** 80.41% (SD 0.09%, range 80.28%–80.54%); SNP-covering rate = 80.15%.
- **Per-Target Depth Uniformity (1,000 SNPs):** mean = `80.2x`, median = `77.9x`, CV = `0.292`, Fold-80 base penalty = `1.336`.
- **Full-Sibling Mendelian IBD Check (`n=2`):** IBD=0 `25.1%` (theory 25.0%), IBD=1 `49.9%` (theory 50.0%), IBD=2 `25.0%` (theory 25.0%).
- **FASTQ Technical Integrity:** read lengths R1 `[150]` / R2 `[150]` (`all_match=True`), mean GC = `42.79%`, mean Phred Q (R1/R2) = `34.23` / `32.37`.

## 3. Caller Performance

### 3.1 `em_ddcfdna_baseline` (`v1.0.0`)

- **Input Source:** `fastq_flanking_21mer_consensus` | **Donor-Free:** `True` | **Evaluated Samples:** `12`
- **Unrelated Calibration (`n=10`):** MAE = `0.053%`, RMSE = `0.078%`, R² = `0.9948`, Bias = `-0.010%`.
- **All-Arm Calibration (`n=12`, incl. IBD):** MAE = `0.126%`, RMSE = `0.214%`, R² = `0.9537`, Bias = `-0.091%`.
- **0.50% Clinical Boundary (`>= 0.50%`):** Sensitivity = 100.0% [54.1%, 100.0%], Specificity = 100.0% [39.8%, 100.0%], 0.0% Ctrl Specificity = 100.0% [15.8%, 100.0%].
- **1.00% Rejection Threshold (`>= 1.00%`):** Sensitivity = 50.0% [6.8%, 93.2%], Specificity = 100.0% [54.1%, 100.0%], 0.0% Ctrl Specificity = 100.0% [15.8%, 100.0%].
- **Ultra-Low 0.15% LoD (Profile LRT >= 6.63):** 0.15% Detection = 100.0% [15.8%, 100.0%], 0.00% Control Specificity = 100.0% [15.8%, 100.0%].
- **IBD-Relatedness Bias (`related_ibd_100` full-sibling vs. `rejection_100` unrelated at 1.00%):** Full-Sibling Est = `0.510%` vs. Unrelated Est = `0.960%` (ratio = `0.531`, abs bias = `-0.490%`, rel bias = `-49.0%`, @1.0% sens = `0.0%`).

| Arm ID | Relatedness | Target dd-cfDNA | N | Realized | Estimated (Mean ± SD) | Bias | Mean LRT | Pos @0.5% | Pos @1.0% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `healthy_000` | `unrelated` | 0.00% | 2 | 0.000% | 0.000 ± 0.000% | 0.000% | 0.0 | 0/2 | 0/2 |
| `subclinical_015` | `unrelated` | 0.15% | 2 | 0.150% | 0.160 ± 0.070% | 0.007% | 62.9 | 0/2 | 0/2 |
| `borderline_050` | `unrelated` | 0.50% | 2 | 0.500% | 0.520 ± 0.000% | 0.022% | 239.9 | 2/2 | 0/2 |
| `rejection_100` | `unrelated` | 1.00% | 2 | 1.000% | 0.960 ± 0.010% | -0.038% | 547.6 | 2/2 | 0/2 |
| `rejection_300` | `unrelated` | 3.00% | 2 | 3.000% | 2.960 ± 0.220% | -0.044% | 1803.7 | 2/2 | 2/2 |
| `related_ibd_100` | `full_sibling` | 1.00% | 2 | 1.000% | 0.510 ± 0.080% | -0.491% | 265.6 | 1/2 | 0/2 |

## 4. Reproducibility & Dual SHA-256 Manifest

```bash
python -m bench.transplant_v1.run_bench all --mode smoke --out-dir bench/transplant_v1/smoke_out --check-determinism
```

<details>
<summary>All 12 deterministic sample slots (PLAN_RNG_SEED=20261218)</summary>

| Sample ID | Arm ID | Relatedness | dd-cfDNA | Seed | R1 File SHA-256 | R2 File SHA-256 | R1 Content SHA-256 | R2 Content SHA-256 |
|---|---|---|---:|---:|---|---|---|---|
| `TB1-0001` | `healthy_000` | `unrelated` | 0.00% | `547867403` | `ff9dd46702cb...` | `fa9e2397e77c...` | `76265f29e807...` | `4d21adf144b3...` |
| `TB1-0002` | `related_ibd_100` | `full_sibling` | 1.00% | `1940974491` | `1d71bb5e3bbb...` | `4c0f9cccb3f8...` | `50e2a760337e...` | `1b4bdabdd33b...` |
| `TB1-0003` | `borderline_050` | `unrelated` | 0.50% | `833846139` | `2c20f0015c7c...` | `42168d7a26ed...` | `62f24abbf864...` | `d953f87d53c2...` |
| `TB1-0004` | `rejection_100` | `unrelated` | 1.00% | `1040552926` | `ff1c9b0c2ac7...` | `0f9d6aa56902...` | `6c5b6d450e23...` | `4251667536de...` |
| `TB1-0005` | `subclinical_015` | `unrelated` | 0.15% | `1910274083` | `8b0aeda7087d...` | `9bae3c7ed405...` | `9939b9c06bbe...` | `cc66c282843f...` |
| `TB1-0006` | `subclinical_015` | `unrelated` | 0.15% | `887800086` | `8bba1469de53...` | `16727fb46229...` | `fb3e488f444a...` | `2c516481a023...` |
| `TB1-0007` | `related_ibd_100` | `full_sibling` | 1.00% | `1639717216` | `fa2e2f09f483...` | `d6ee3d058df2...` | `cf531de29766...` | `bc063e122bf9...` |
| `TB1-0008` | `rejection_300` | `unrelated` | 3.00% | `429666894` | `81e3bbb27ba4...` | `aece37d1fd8c...` | `80e720a76b6d...` | `706fd92e64b0...` |
| `TB1-0009` | `borderline_050` | `unrelated` | 0.50% | `1753613311` | `f50380ad1270...` | `99c192783dc3...` | `cf568ec7c060...` | `7694dc799954...` |
| `TB1-0010` | `rejection_300` | `unrelated` | 3.00% | `1147770414` | `660e065b5580...` | `3f8c5c4aad5e...` | `04ba311cc34f...` | `4408d8fc60f1...` |
| `TB1-0011` | `healthy_000` | `unrelated` | 0.00% | `36362157` | `5650801026ba...` | `dff50a02869e...` | `67b30a5d3b5a...` | `5562a03a08fb...` |
| `TB1-0012` | `rejection_100` | `unrelated` | 1.00% | `273025713` | `7e690b548ee2...` | `95ab4d0700ba...` | `7d5c2757bacd...` | `bfbdb4df2756...` |

</details>

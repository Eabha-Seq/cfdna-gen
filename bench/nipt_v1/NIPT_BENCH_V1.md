# NIPT Bench v1 — Deterministic Synthetic cfDNA Aneuploidy Benchmark

**Benchmark Version:** `1.0.0` | **Schema:** `eabhaseq.nipt_bench.results.v1` | **Run Mode:** `full` | **Evaluated (UTC):** `2026-12-18T09:57:42Z`

> **Research Use Only — In-Silico Synthetic Benchmark:** All samples in NIPT Bench v1 are synthetically generated in silico using `cfdna-gen` (`FastCfDNAEngine`). This benchmark evaluates computational aneuploidy callers on deterministic synthetic cfDNA mixtures and is NOT a clinical diagnostic study or a substitute for clinical validation.

## 1. Executive Summary

- **Canonical Design & Current Cohort:** Canonical NIPT Bench v1 specifies **100 samples** (60 euploid reference panel + 40 blinded test samples at 4M PE150 pairs on GRCh38). This run evaluates **100 samples** (**60** euploid reference panel + **40** blinded test samples).
- **Conditions & Fetal-Fraction Sweep:** Euploid negative controls (8% FF), Trisomy 21 across **10%, 8% (Free-T21 aligned), 4%, and 2% FF**, Trisomy 18 at **8% FF**, and Trisomy 13 at **8% FF**.
- **Zero Label-Leakage Audit:** PASS (100/100 samples passed; blinded directory clean: `True`).

| Caller | Version | Status | Target Spec chr13/18/21 (95% CI) | Pan-22 Strict Spec (95% CI) | Overall Sensitivity (95% CI) | False Trisomy | No-Call |
|---|---|---|---:|---:|---:|---:|---:|
| `zscore_baseline` | `1.0.0` | `completed` | 100.0% [69.2%, 100.0%] | 90.0% [55.5%, 99.7%] | 80.0% [61.4%, 92.3%] | 0 | 1 |
| `wisecondorx` | `v1.2.9` | `completed` | 90.0% [55.5%, 99.7%] | 50.0% [18.7%, 81.3%] | 86.7% [69.3%, 96.2%] | 1 | 5 |

## 2. Methodology

### 2.1 Engine & Generator Provenance

| Parameter | Locked Value |
|---|---|
| Generator Factory | `src.nipt.v26_generator.make_v26_generator` |
| Core Engine | `FastCfDNAEngine` (`cfdna-gen` `2.6.0`, commit `788f35b68bd12492ff13c256a3c7356a6fbc5035`) |
| Repository Commit (`eabhaseq-synthetic`) | `b0fb71863a26645aaa5b8264f9417ec0608f0894` |
| Published GRCh38 Reference | `Homo_sapiens.GRCh38.dna.primary_assembly.fa` (SHA-256 `1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b`) |
| Active Reference in This Run | `data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa` (`synthetic_genome=False`, SHA-256 `1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b`) |
| Sequencer Preset / Profile | `novaseq_pe150` / `biophysical_novaseq_pe150` (150 bp Paired-End, opaque headers `@LH001:1:1101:...`) |
| Coverage Model | `enable_latents=False` (coverage PCA off); 1,000,000 bp catalogue dosage modifiers (`mixed_coverage = (1 - FF) * 1.0 + FF * modifier`) |
| Fragments per Sample (This Run) | 4,000,000 read pairs |
| Execution Backend | `cuda` |

### 2.2 Benchmark Dataset Matrix

Replicate 1 of `T21_ff08` (8% FF, 4M PE150 pairs on GRCh38) aligns directly with the EabhaSeq Free T21 sample specification. Both Trisomy 18 (`trisomy_18.yaml`) and Trisomy 13 (`trisomy_13.yaml`) are fully supported in the condition catalogue alongside Trisomy 21 and euploid controls.

| Arm ID | Condition | Role | Fetal Fraction | Depth (Read Pairs) | Replicates | Notes |
|---|---|---|---:|---:|---:|---|
| `euploid_ref_panel` | `euploid` | `reference_panel` | 8% | 4,000,000 | 60 | Euploid reference panel used to build baseline & WisecondorX normal references. |
| `euploid_ctrl` | `euploid` | `test` | 8% | 4,000,000 | 10 | Blinded negative controls for specificity and false-positive rate evaluation. |
| `T21_ff10` | `T21` | `test` | 10% | 4,000,000 | 5 | Standard-FF Trisomy 21 arm matching scripts/smoke_v26_grch38.py default FF. |
| `T21_ff08` | `T21` | `test` | 8% | 4,000,000 | 5 | Trisomy 21 at 8% FF, 4M PE150 pairs - replicate 1 aligns with the EabhaSeq 4M-pair GRCh38 Free T21 sample specification. **[Free T21 4M GRCh38 aligned: rep 1]** |
| `T21_ff04` | `T21` | `test` | 4% | 4,000,000 | 5 | Low fetal-fraction clinical boundary (4% FF) sensitivity test. |
| `T21_ff02` | `T21` | `test` | 2% | 4,000,000 | 5 | Ultra-low fetal-fraction limit-of-detection sweep (2% FF). |
| `T18_ff08` | `T18` | `test` | 8% | 4,000,000 | 5 | Trisomy 18 (Edwards syndrome) at 8% FF. |
| `T13_ff08` | `T13` | `test` | 8% | 4,000,000 | 5 | Trisomy 13 (Patau syndrome) at 8% FF. |

### 2.3 Blinding, Determinism & Label-Leak Prevention

- **Deterministic Plan & Seeds:** Every arm slot is expanded, shuffled with `random.Random(20261217)`, and assigned a unique 31-bit RNG seed and opaque sample ID (`NB1-0001`..`NB1-0100`) so sample IDs carry zero correlation with condition, role, or fetal fraction.
- **Strict Directory Isolation:** Generated artifacts are split into `blinded/<sample_id>/` (containing ONLY `{sample_id}_R1.fastq.gz` and `{sample_id}_R2.fastq.gz`) and `truth/<sample_id>/` (isolated truth TSVs and engine metadata). Callers only read `blinded/`.
- **Opaque Header & Directory Audit:** Every FASTQ header is checked against the strict Illumina-like grammar `^@(?P<instrument>[A-Za-z]{1,4}[0-9]{1,6})(?P<fields>(?::[0-9]+)+)(?P<mate>/[12])?$` and scanned against forbidden condition/origin tokens (`fetal`, `maternal`, `trisomy`, `t21`, `chr`, etc.). Both compressed byte SHA-256 and uncompressed FASTQ content SHA-256 are recorded.

### 2.4 Pre-Registered Label-Blind Call Rule

- **Call Rule ID:** `nipt_bench_v1_z3_rank1` (`EUPLOID_Z_MAX = 3.0`)
- **Specification:** Require finite Z-scores for all 22 autosomes (1..22); otherwise emit no_call. Rank autosomes 1..22 by descending Z-score with ties broken by lower chromosome number. Using EUPLOID_Z_MAX = 3.0: if every autosome Z < 3.0, call euploid; if any autosome Z >= 3.0 and rank-1 is chr13, chr18, or chr21, call T13, T18, or T21 respectively; otherwise call no_call. The caller never inspects labels.

## 3. QC & Biological Realism Sanity Checks

### 3.1 Fragment Length Distribution & Fetal Shortening

| Stratum | Samples | Mean (bp) | Median (bp) | Mode / Peak (bp) | P10–P90 (bp) | <150 bp Fraction |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 100 | 169.43 | 167.0 | 167.0 | 141.2–197.0 | 18.7% |
| Maternal | 100 | 171.23 | 169.0 | 168.0 | 144.0–198.0 | 15.5% |
| Fetal | 100 | 147.52 | 146.0 | 143.0 | 124.0–170.0 | 58.1% |

- **Fetal Shortening Delta (Maternal − Fetal):** mean = `23.71 bp`, median mode shift = `25.0 bp` (target ~18–22 bp shortening; maternal mono-nucleosomal peak target ~166–167 bp: `maternal_peak_in_expected_range=True`, `fetal_shorter_than_maternal=True`).
- **Realised vs Target Fetal Fraction Error:** mean |ΔFF| = `0.000%`, max |ΔFF| = `0.000%`.

### 3.2 GC Bias Profile, Coverage Uniformity & Technical FASTQ Checks

- **Read-Level GC%:** mean = `41.35%` (SD = `0.07%`, range `41.17%`–`41.53%`).
- **Autosomal Bin Coverage Uniformity (1,000,000 bp bins):** mean active bins = `2725.0`, mean reads/bin = `1376.6`, mean CV = `0.1097` (SD `0.0006`), mean IQR/median = `0.0784`.
- **FASTQ Technical Integrity:** expected read length = `150` bp (observed R1 `[150]`, R2 `[150]`, `all_match=True`), mean Phred Q (R1/R2) = `34.24` / `32.37`, fragment counts match manifest = `True`.

| GC% Bin | Samples | Mean Active Bins | Mean GC% | Relative Coverage (Mean ± SD) |
|---|---:|---:|---:|---:|
| `30-36%` | 100 | 323.0 | 35.13% | 0.9377 ± 0.0017 |
| `36-40%` | 100 | 970.0 | 38.06% | 0.9885 ± 0.0009 |
| `40-44%` | 100 | 807.0 | 41.83% | 1.0085 ± 0.0011 |
| `44-48%` | 100 | 404.0 | 45.79% | 1.0113 ± 0.0015 |
| `48-55%` | 100 | 203.0 | 50.47% | 0.9360 ± 0.0017 |
| `55-70%` | 100 | 18.0 | 56.92% | 0.7563 ± 0.0057 |

### 3.3 Empirical vs Theoretical Target Dosage Ratio (`1 + 0.5 × FF`)

| Arm ID | Condition | FF | Expected Target Ratio | Empirical Target Ratio (Mean ± SD) | Chr21 Ratio | Chr18 Ratio | Chr13 Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `euploid_ref_panel` | `euploid` | 8% | 1.0000 | N/A | 1.0000 ± 0.0037 | 1.0000 ± 0.0039 | 1.0000 ± 0.0030 |
| `euploid_ctrl` | `euploid` | 8% | 1.0000 | N/A | 1.0018 ± 0.0050 | 0.9997 ± 0.0031 | 0.9985 ± 0.0029 |
| `T21_ff10` | `T21` | 10% | 1.0500 | 1.0499 ± 0.0034 | 1.0499 ± 0.0034 | 1.0003 ± 0.0020 | 0.9975 ± 0.0043 |
| `T21_ff08` | `T21` | 8% | 1.0400 | 1.0400 ± 0.0045 | 1.0400 ± 0.0045 | 0.9988 ± 0.0024 | 0.9989 ± 0.0020 |
| `T21_ff04` | `T21` | 4% | 1.0200 | 1.0198 ± 0.0029 | 1.0198 ± 0.0029 | 0.9992 ± 0.0032 | 1.0013 ± 0.0022 |
| `T21_ff02` | `T21` | 2% | 1.0100 | 1.0057 ± 0.0031 | 1.0057 ± 0.0031 | 1.0001 ± 0.0023 | 0.9998 ± 0.0035 |
| `T18_ff08` | `T18` | 8% | 1.0400 | 1.0367 ± 0.0019 | 0.9979 ± 0.0015 | 1.0367 ± 0.0019 | 1.0007 ± 0.0028 |
| `T13_ff08` | `T13` | 8% | 1.0400 | 1.0387 ± 0.0026 | 0.9934 ± 0.0014 | 0.9965 ± 0.0036 | 1.0387 ± 0.0026 |

### 3.4 Label-Leak Regression Audit

| Check | Outcome |
|---|---|
| Samples Checked / Passed | 100 / 100 (of 100 total) |
| Blinded Directory Hygiene | `True` |
| Overall Audit Status | `PASS` |

## 4. Caller Performance

### 4.1 Caller: `zscore_baseline` (`1.0.0`)

- **Version:** `1.0.0` | **Input Source:** `wx_npz` | **Reference Panel Size:** 60 euploid samples | **Call Rule:** `nipt_bench_v1_z3_rank1`
- **Method Formula:** Within-sample autosomal read fraction $f_{i,c} = N_{i,c} / \sum_{k=1}^{22} N_{i,k}$ across chromosomes $1..22$, standardized against the blinded euploid reference panel mean $\mu_{\text{ref},c}$ and sample standard deviation $\sigma_{\text{ref},c}$ as $Z_{i,c} = (f_{i,c} - \mu_{\text{ref},c}) / \sigma_{\text{ref},c}$.

- **Target-Chromosome Specificity (`chr13/18/21` all Z < 3.0, n=10):** 100.0% [69.2%, 100.0%] (False Trisomy Calls: 0/40)
- **Strict Pan-Autosomal Specificity (`nipt_bench_v1_z3_rank1`, all 22 autosomes Z < 3.0, n=10):** 90.0% [55.5%, 99.7%]
- **Overall Sensitivity (Aneuploid, n=30):** 80.0% [61.4%, 92.3%]
- **Overall Accuracy (All Test Samples, n=40):** 82.5% [67.2%, 92.7%] (No-Call: 1)

#### Performance by Arm & Fetal Fraction

| Arm | Expected | FF | N | Called (T21/T18/T13/Eup/NC) | Target Z (Mean ± SD) | Z Range | Sensitivity / Specificity (95% CI) |
|---|---|---:|---:|:---:|---:|---:|---:|
| `euploid_ctrl` | `euploid` | 8% | 10 | 0/0/0/9/1 | 2.47 ± 0.47 | [1.86, 3.35] | 90.0% [55.5%, 99.7%] |
| `T21_ff10` | `T21` | 10% | 5 | 5/0/0/0/0 | 9.70 ± 0.97 | [8.59, 11.08] | 100.0% [47.8%, 100.0%] |
| `T21_ff08` | `T21` | 8% | 5 | 5/0/0/0/0 | 8.37 ± 0.96 | [7.42, 9.65] | 100.0% [47.8%, 100.0%] |
| `T21_ff04` | `T21` | 4% | 5 | 4/0/0/1/0 | 3.94 ± 0.74 | [2.92, 4.99] | 80.0% [28.4%, 99.5%] |
| `T21_ff02` | `T21` | 2% | 5 | 0/0/0/5/0 | 1.35 ± 0.67 | [0.73, 2.32] | 0.0% [0.0%, 52.2%] |
| `T18_ff08` | `T18` | 8% | 5 | 0/5/0/0/0 | 7.78 ± 0.62 | [6.92, 8.36] | 100.0% [47.8%, 100.0%] |
| `T13_ff08` | `T13` | 8% | 5 | 0/0/5/0/0 | 10.69 ± 0.67 | [9.86, 11.46] | 100.0% [47.8%, 100.0%] |

#### Confusion Matrix

| Expected \ Called | `euploid` | `T21` | `T18` | `T13` | `no_call` |
|---|---:|---:|---:|---:|---:|
| `euploid` | 9 | 0 | 0 | 0 | 1 |
| `T21` | 6 | 14 | 0 | 0 | 0 |
| `T18` | 0 | 0 | 5 | 0 | 0 |
| `T13` | 0 | 0 | 0 | 5 | 0 |

### 4.2 Caller: `wisecondorx` (`v1.2.9`)

- **Version:** `v1.2.9` | **Input Source:** `bwa_mem_stream_wisecondorx_v129` | **Reference Panel Size:** 60 euploid samples | **Call Rule:** `nipt_bench_v1_z3_rank1`
- **Pinned Tool & Parameters:** `WisecondorX v1.2.9` (commit `8d4ce38254519dadbe059c235d4cd31698ccdf0c`) executed with `--binsize 100000 --nipt --yfrac 0.01 --zscore 3.0` on paired-end FASTQs aligned to GRCh38 with `bwa mem -M` streamed directly into WisecondorX 100 kb `.npz` bin counts (matching WisecondorX `convert` deduplication and MAPQ >= 1 filtering). Reference archive verified `is_nipt=True`. Chromosome-level Z-scores (`_statistics.txt`) and bin scores (`_bins.bed`) are computed directly by WisecondorX v1.2.9 Python normalization; sub-chromosomal CBS segmentation (`Rscript`) was omitted because it is unused by chromosome Z-score calling.

- **Target-Chromosome Specificity (`chr13/18/21` all Z < 3.0, n=10):** 90.0% [55.5%, 99.7%] (False Trisomy Calls: 1/40)
- **Strict Pan-Autosomal Specificity (`nipt_bench_v1_z3_rank1`, all 22 autosomes Z < 3.0, n=10):** 50.0% [18.7%, 81.3%]
- **Overall Sensitivity (Aneuploid, n=30):** 86.7% [69.3%, 96.2%]
- **Overall Accuracy (All Test Samples, n=40):** 77.5% [61.5%, 89.2%] (No-Call: 5)

#### Performance by Arm & Fetal Fraction

| Arm | Expected | FF | N | Called (T21/T18/T13/Eup/NC) | Target Z (Mean ± SD) | Z Range | Sensitivity / Specificity (95% CI) |
|---|---|---:|---:|:---:|---:|---:|---:|
| `euploid_ctrl` | `euploid` | 8% | 10 | 1/0/0/5/4 | 3.10 ± 0.74 | [2.38, 4.81] | 50.0% [18.7%, 81.3%] |
| `T21_ff10` | `T21` | 10% | 5 | 5/0/0/0/0 | 12.83 ± 1.11 | [11.70, 14.40] | 100.0% [47.8%, 100.0%] |
| `T21_ff08` | `T21` | 8% | 5 | 5/0/0/0/0 | 11.49 ± 1.25 | [10.21, 12.97] | 100.0% [47.8%, 100.0%] |
| `T21_ff04` | `T21` | 4% | 5 | 5/0/0/0/0 | 5.50 ± 1.16 | [4.04, 7.07] | 100.0% [47.8%, 100.0%] |
| `T21_ff02` | `T21` | 2% | 5 | 1/0/0/3/1 | 1.78 ± 0.95 | [0.92, 3.07] | 20.0% [0.5%, 71.6%] |
| `T18_ff08` | `T18` | 8% | 5 | 0/5/0/0/0 | 14.43 ± 1.08 | [12.91, 15.74] | 100.0% [47.8%, 100.0%] |
| `T13_ff08` | `T13` | 8% | 5 | 0/0/5/0/0 | 13.73 ± 0.97 | [12.80, 15.10] | 100.0% [47.8%, 100.0%] |

#### Confusion Matrix

| Expected \ Called | `euploid` | `T21` | `T18` | `T13` | `no_call` |
|---|---:|---:|---:|---:|---:|
| `euploid` | 5 | 1 | 0 | 0 | 4 |
| `T21` | 3 | 16 | 0 | 0 | 1 |
| `T18` | 0 | 0 | 5 | 0 | 0 |
| `T13` | 0 | 0 | 0 | 5 | 0 |

### 4.3 Reference-Panel Calibration & Specificity Analysis (`euploid_ctrl`)

Euploid false-trisomy calls across completed callers: `zscore_baseline`: 0/10, `wisecondorx`: 1/10. The table below contrasts **target-chromosome specificity** (standard clinical NIPT check that `chr13`, `chr18`, and `chr21` all remain `< 3.0`) against **pan-autosomal Z-score dispersion** across all 22 autosomes (`22 x n_euploid_ctrl` Z-scores; ideal calibration: mean `0.00`, SD `~1.00`):

| Caller | Panel N | Euploid Pan-22 Z (Mean ± SD) | Chr21 Z (Mean ± SD, Range) | Chr18 Z (Mean ± SD, Range) | Chr13 Z (Mean ± SD, Range) | Target Spec (`chr13/18/21 < 3`) | Strict Pan-22 `no_call` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zscore_baseline` | 60 | 0.04 ± 1.09 | 0.39 ± 1.37 [-2.07, 2.08] | -0.08 ± 0.88 [-1.86, 1.42] | -0.27 ± 0.91 [-2.01, 0.56] | 10/10 (100.0%) | 1/10 |
| `wisecondorx` | 60 | -0.21 ± 1.48 | 0.66 ± 1.93 [-3.03, 3.01] | -0.10 ± 1.60 [-3.27, 2.05] | -0.58 ± 1.35 [-3.33, 1.10] | 9/10 (90.0%) | 4/10 |

**Reference-Panel Calibration Notes (N=60):**

1. **Multiplicity Under Pan-22 Calling (`zscore_baseline`):** The pre-registered call rule (`nipt_bench_v1_z3_rank1`) checks all 22 autosomes at an unadjusted threshold (`Z >= 3.0`), emitting `no_call` whenever any non-target autosome crosses 3.0. Reporting both **Target Specificity (`chr13/18/21 < 3.0`)** and **Pan-22 Strict Specificity** separates clinical trisomy false positives from pan-autosomal multiplicity.
2. **PCA Reference Calibration on Zero-Latent Synthetic Panels (`wisecondorx` v1.2.9):** `WisecondorX newref` fits a 5-component PCA (`pcacomp=5`) and selects 300 minimum-distance within-sample reference bins across the `N=60` training panel. Because `enable_latents=False` yields pure paired-end Poisson counting noise without inter-sample coverage batch waves, expanding the reference panel to `N=60` tightens both PCA and within-sample bin-matching variance estimates compared to smaller `N=20` panels, while retaining transparent auditability of any residual overdispersion.
3. **NIPT Gonosome Threshold (`--yfrac 0.01`):** `cfdna-gen` v2.6.0 euploid samples carry a `chrY` read fraction of ~0.57–0.59%. Setting `--yfrac 0.01` sits cleanly above that baseline so `WisecondorX newref --nipt` retains female-plasma NIPT mode across the entire euploid reference panel (verified `is_nipt=True`).

## 5. Reproduction & SHA-256 Verification Instructions

### 5.1 Local Smoke Verification (Synthetic 96 Mb Genome)

```bash
make bench-v1-smoke
# or directly:
python -m bench.v1.run_bench all --mode smoke --out-dir bench/v1/smoke_out --publish-dir bench/v1 --check-determinism
```

### 5.2 Full 4M-Pair GRCh38 + WisecondorX v1.2.9 Run

#### Local Workstation (GRCh38 + `bwa` + WisecondorX v1.2.9)

```bash
python -m bench.v1.run_bench generate --mode full \
  --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
  --out-dir bench/v1/full_run --backend cuda --gen-workers 6 --verify-reference-sha256 --resume

python -m bench.v1.run_bench call \
  --manifest bench/v1/full_run/manifest.json --work-root bench/v1/full_run \
  --callers wisecondorx,zscore_baseline \
  --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
  --bwa-bin data/tools/bwa.exe \
  --bwa-index data/tools/bwa_index/GCA_000001405.15_GRCh38_no_alt_analysis_set.fna \
  --threads 64 --align-workers 4 --resume

python -m bench.v1.run_bench evaluate --manifest bench/v1/full_run/manifest.json \
  --caller-outputs bench/v1/full_run/callers/zscore_baseline_output.json bench/v1/full_run/callers/wisecondorx_output.json \
  --out bench/v1/results.json
python -m bench.v1.run_bench report --manifest bench/v1/manifest.json --results bench/v1/results.json --out bench/v1/NIPT_BENCH_V1.md
```

#### Containerized Linux / RunPod

```bash
docker build -f bench/v1/docker/Dockerfile -t nipt-bench:v1 .
bash bench/v1/docker/run_full_runpod.sh
```

### 5.3 SHA-256 Integrity Verification

```bash
python -m bench.v1.run_bench verify-checksums --manifest bench/v1/manifest.json --work-root bench/v1/full_run
# or for a local smoke run:
python -m bench.v1.run_bench verify-checksums --manifest bench/v1/smoke_out/manifest.json --work-root bench/v1/smoke_out
```

### 5.4 Deterministic Seed & Checksum Table

<details>
<summary>All 100 deterministic sample slots (derived from PLAN_RNG_SEED=20261217)</summary>

| Sample ID | Arm ID | Role | Condition | FF | Seed | Status | R1 SHA-256 (prefix) | R2 SHA-256 (prefix) |
|---|---|---|---|---:|---:|---|---|---|
| `NB1-0001` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1055072053` | `generated` | `07e18d424145...` | `b6349c0abe97...` |
| `NB1-0002` | `T21_ff04` | `test` | `T21` | 4% | `917379154` | `generated` | `ea1ad27b2af2...` | `cab7a5db597e...` |
| `NB1-0003` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1668539157` | `generated` | `cbd4ecaa6259...` | `0c9388399c6d...` |
| `NB1-0004` | `T21_ff04` | `test` | `T21` | 4% | `1995194289` | `generated` | `91dc14416f86...` | `eb3cee4320a2...` |
| `NB1-0005` | `euploid_ctrl` | `test` | `euploid` | 8% | `1943485116` | `generated` | `56a02a90d2bc...` | `0eb220ae8ff8...` |
| `NB1-0006` | `T21_ff10` | `test` | `T21` | 10% | `1687715172` | `generated` | `8adea845c392...` | `709b6cb93a7f...` |
| `NB1-0007` | `T18_ff08` | `test` | `T18` | 8% | `1705464894` | `generated` | `23e0a12b06e7...` | `1fb81169d78e...` |
| `NB1-0008` | `T13_ff08` | `test` | `T13` | 8% | `1334356510` | `generated` | `02fa0971dbcc...` | `383334c3bf7d...` |
| `NB1-0009` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1270790573` | `generated` | `03ed8d060f6c...` | `8f0f9475ae92...` |
| `NB1-0010` | `T21_ff10` | `test` | `T21` | 10% | `76118587` | `generated` | `2d1337ea55e5...` | `49d11b561620...` |
| `NB1-0011` | `T21_ff02` | `test` | `T21` | 2% | `1008037027` | `generated` | `33666cfcca47...` | `c71e74566b77...` |
| `NB1-0012` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `433733187` | `generated` | `fa5568291708...` | `401b9c690434...` |
| `NB1-0013` | `T21_ff08` | `test` | `T21` | 8% | `868561071` | `generated` | `b22a29c9af62...` | `f5945d8864b1...` |
| `NB1-0014` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1540789857` | `generated` | `489c18cc6e31...` | `71f5aa5d24bb...` |
| `NB1-0015` | `T13_ff08` | `test` | `T13` | 8% | `800055150` | `generated` | `02ebb6a80d91...` | `c3ba64b2b71f...` |
| `NB1-0016` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1129393344` | `generated` | `a0e3081862dd...` | `a93286f7c0e0...` |
| `NB1-0017` | `T21_ff02` | `test` | `T21` | 2% | `554321554` | `generated` | `6188822dffb3...` | `cbc98a2cca54...` |
| `NB1-0018` | `euploid_ctrl` | `test` | `euploid` | 8% | `1993699160` | `generated` | `cfaddeaf7bc7...` | `4651f48630e5...` |
| `NB1-0019` | `T21_ff08` | `test` | `T21` | 8% | `1499910322` | `generated` | `20fe333c594e...` | `9bae8fafb9a0...` |
| `NB1-0020` | `T21_ff04` | `test` | `T21` | 4% | `1192590537` | `generated` | `91633aa7eda5...` | `aead6fe368be...` |
| `NB1-0021` | `euploid_ctrl` | `test` | `euploid` | 8% | `555826352` | `generated` | `386652f7367d...` | `68bc006fd1b4...` |
| `NB1-0022` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1568825011` | `generated` | `ea473d28d457...` | `e31acba76889...` |
| `NB1-0023` | `euploid_ctrl` | `test` | `euploid` | 8% | `1033753515` | `generated` | `4e9e596480e2...` | `66cad7e424dd...` |
| `NB1-0024` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `781612813` | `generated` | `9a4f100baa5c...` | `76201af1b5a8...` |
| `NB1-0025` | `T21_ff08` | `test` | `T21` | 8% | `1069268627` | `generated` | `0ff25d70d36b...` | `753c7e2b4291...` |
| `NB1-0026` | `T21_ff04` | `test` | `T21` | 4% | `466655210` | `generated` | `bd794e3c3f36...` | `558c0126232f...` |
| `NB1-0027` | `T13_ff08` | `test` | `T13` | 8% | `1186184920` | `generated` | `35ecb015ae63...` | `307988466664...` |
| `NB1-0028` | `T21_ff02` | `test` | `T21` | 2% | `110265489` | `generated` | `0cdbfbe1cb36...` | `f5407ff5168a...` |
| `NB1-0029` | `T13_ff08` | `test` | `T13` | 8% | `396023194` | `generated` | `fc9e16a401f3...` | `19d9a8db8ef2...` |
| `NB1-0030` | `T18_ff08` | `test` | `T18` | 8% | `1022584508` | `generated` | `24c3ad80ab40...` | `0b7b8ddc2d8b...` |
| `NB1-0031` | `T21_ff02` | `test` | `T21` | 2% | `595688767` | `generated` | `02b42a5001ba...` | `32335a1b674f...` |
| `NB1-0032` | `T18_ff08` | `test` | `T18` | 8% | `1430330324` | `generated` | `ab031566a5be...` | `2f3d3c79e3df...` |
| `NB1-0033` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1352825416` | `generated` | `5f9844d15977...` | `67db4e9dc897...` |
| `NB1-0034` | `T21_ff08` | `test` | `T21` | 8% | `149885040` | `generated` | `a831f4270a65...` | `0de15ce62875...` |
| `NB1-0035` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `208391833` | `generated` | `7c019f356500...` | `bd64bca6df47...` |
| `NB1-0036` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1830746538` | `generated` | `460a459b2109...` | `b4b17a058512...` |
| `NB1-0037` | `euploid_ctrl` | `test` | `euploid` | 8% | `1901366222` | `generated` | `c4fec51ab2bf...` | `59d34449e642...` |
| `NB1-0038` | `T13_ff08` | `test` | `T13` | 8% | `1657141596` | `generated` | `6ecde52af2fb...` | `abe578e36854...` |
| `NB1-0039` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1832484951` | `generated` | `fa74405abf9f...` | `3879d7e8b5d6...` |
| `NB1-0040` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1185092288` | `generated` | `6f0e2304c02d...` | `c17aa3f1ed0b...` |
| `NB1-0041` | `T21_ff04` | `test` | `T21` | 4% | `1619214044` | `generated` | `737f0b9e438d...` | `1f42575a2004...` |
| `NB1-0042` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `952690600` | `generated` | `911c22f69edb...` | `1034218244a4...` |
| `NB1-0043` | `T21_ff10` | `test` | `T21` | 10% | `422670125` | `generated` | `30dea76eee8c...` | `2f3dfe792efd...` |
| `NB1-0044` | `T21_ff10` | `test` | `T21` | 10% | `138696582` | `generated` | `159cbf46f382...` | `9e4bc2dd9ec5...` |
| `NB1-0045` | `T18_ff08` | `test` | `T18` | 8% | `1339900126` | `generated` | `c81af30a93ca...` | `cc19f90f06d6...` |
| `NB1-0046` | `T21_ff10` | `test` | `T21` | 10% | `65166108` | `generated` | `da0f3909c885...` | `adf173e27d9b...` |
| `NB1-0047` | `euploid_ctrl` | `test` | `euploid` | 8% | `30766217` | `generated` | `685f71a4885a...` | `78b74f813262...` |
| `NB1-0048` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1265302553` | `generated` | `ebf1865b5a50...` | `2fac62e32d89...` |
| `NB1-0049` | `T18_ff08` | `test` | `T18` | 8% | `385153245` | `generated` | `7fe49a873ebc...` | `25db42d5ed14...` |
| `NB1-0050` | `euploid_ctrl` | `test` | `euploid` | 8% | `56462099` | `generated` | `9f6ff959cc74...` | `064e9fc12bea...` |
| `NB1-0051` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1942137949` | `generated` | `f114bb6ab4c6...` | `c0120988db34...` |
| `NB1-0052` | `T21_ff02` | `test` | `T21` | 2% | `98077498` | `generated` | `a62a5fd7125c...` | `e4cd7dc96ad0...` |
| `NB1-0053` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1814276576` | `generated` | `6d3d61a06696...` | `62f6877b4ff6...` |
| `NB1-0054` | `euploid_ctrl` | `test` | `euploid` | 8% | `1267545017` | `generated` | `603273469613...` | `c815a57a34be...` |
| `NB1-0055` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `2029348216` | `generated` | `8789c3a2b6e5...` | `2f22d971a8a1...` |
| `NB1-0056` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1322508467` | `generated` | `29842bacfdab...` | `6809a154438b...` |
| `NB1-0057` | `euploid_ctrl` | `test` | `euploid` | 8% | `1525834614` | `generated` | `26672baf0e91...` | `dcf50484d4e1...` |
| `NB1-0058` | `euploid_ctrl` | `test` | `euploid` | 8% | `1193258003` | `generated` | `e9027b8dc347...` | `6d85e5b95b07...` |
| `NB1-0059` | `T21_ff08` | `test` | `T21` | 8% | `862815906` | `generated` | `9b2de754ce5e...` | `5b23a3e9f2d8...` |
| `NB1-0060` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1775429507` | `generated` | `f2aef4286362...` | `9d4065e2aa9a...` |
| `NB1-0061` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `820823742` | `generated` | `43d68482eb47...` | `d54cec358b71...` |
| `NB1-0062` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `600012351` | `generated` | `f14178dab513...` | `d688f7a2b9be...` |
| `NB1-0063` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1407056487` | `generated` | `2c3eb0534c89...` | `8c4ca02ac304...` |
| `NB1-0064` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `849856379` | `generated` | `5220c5bbf516...` | `bfcddddaa9d5...` |
| `NB1-0065` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `386579633` | `generated` | `edbc0ee54cce...` | `ce0be6638257...` |
| `NB1-0066` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1141927255` | `generated` | `9b31c757a5f4...` | `1b85cee9896c...` |
| `NB1-0067` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1894582384` | `generated` | `3fd28ea1184a...` | `246a19feec50...` |
| `NB1-0068` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `372936443` | `generated` | `28db70ac547b...` | `2a0e65535c8b...` |
| `NB1-0069` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1228602302` | `generated` | `579b3aedcc39...` | `a34a3b167001...` |
| `NB1-0070` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `686381422` | `generated` | `c5ee56d4f855...` | `6479ad6ad48a...` |
| `NB1-0071` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `584870750` | `generated` | `db20a496a429...` | `1d87458b9aa4...` |
| `NB1-0072` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1547498905` | `generated` | `6dec053fc1ac...` | `b240a9ef3ce3...` |
| `NB1-0073` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `649127642` | `generated` | `7ed75c8126b6...` | `163531e38a43...` |
| `NB1-0074` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `266727387` | `generated` | `4d5cf91847c0...` | `9130f0299a65...` |
| `NB1-0075` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1051113787` | `generated` | `7b8482eabbb2...` | `b32d6feb226b...` |
| `NB1-0076` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `926153270` | `generated` | `c21e5c148b70...` | `ab5f2d680a1b...` |
| `NB1-0077` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1023856532` | `generated` | `37c9a94707c0...` | `33a29a2c7158...` |
| `NB1-0078` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1737203178` | `generated` | `2786179797cc...` | `87b49217c7ca...` |
| `NB1-0079` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1903790239` | `generated` | `8ee9136fab80...` | `baab74d7ed11...` |
| `NB1-0080` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `858015794` | `generated` | `8fe5b6d0e3e5...` | `17235ba9fa49...` |
| `NB1-0081` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `628321468` | `generated` | `379d56482c48...` | `6fc1a4c2ab3d...` |
| `NB1-0082` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `665078837` | `generated` | `bf69ff40b287...` | `9a1b8ee41aad...` |
| `NB1-0083` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1222113132` | `generated` | `f6bc0e7b5821...` | `9699a4030fa8...` |
| `NB1-0084` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `620239341` | `generated` | `ef42e9a89df2...` | `28aa8841555d...` |
| `NB1-0085` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1896250955` | `generated` | `07f655a92b34...` | `6897528e6574...` |
| `NB1-0086` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1448614779` | `generated` | `4c336c227e19...` | `e0b7b9e227f9...` |
| `NB1-0087` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1539255323` | `generated` | `62d68673e93f...` | `f17d268ab7b0...` |
| `NB1-0088` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1338412360` | `generated` | `2038480c3ee9...` | `9a525ef768e9...` |
| `NB1-0089` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `377554011` | `generated` | `cd950b098d07...` | `3eed636d27f3...` |
| `NB1-0090` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `985738821` | `generated` | `adce44419367...` | `49e3b333447a...` |
| `NB1-0091` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `525633907` | `generated` | `6bb060e7d681...` | `9808e3f06b11...` |
| `NB1-0092` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1998743688` | `generated` | `f00e9bb02e88...` | `9130b2a9a1cd...` |
| `NB1-0093` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `649059043` | `generated` | `50252c1f8e26...` | `1543cae7d6be...` |
| `NB1-0094` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `218103783` | `generated` | `ada61d939670...` | `22e1985551ab...` |
| `NB1-0095` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1297461066` | `generated` | `6be5f4ca7c09...` | `2e29bc3b944a...` |
| `NB1-0096` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `166755009` | `generated` | `6afadc958a7f...` | `365f4beab0da...` |
| `NB1-0097` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `1104856345` | `generated` | `e0723d23ebf5...` | `c1d083e5f8b9...` |
| `NB1-0098` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `634793596` | `generated` | `2bc0048138ee...` | `9af4c2323954...` |
| `NB1-0099` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `402239493` | `generated` | `7792aaf0e497...` | `37560c9252c7...` |
| `NB1-0100` | `euploid_ref_panel` | `reference_panel` | `euploid` | 8% | `263165827` | `generated` | `a05a82763d58...` | `694858aa08d3...` |

</details>

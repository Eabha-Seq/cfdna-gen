# `cfdna-gen` v2.4 (Phase 1) Checkpoint — Ready for Monday Resume

**Paused UTC**: `2026-12-04T17:30:00Z`  
**Branch**: `cfdna-gen` `v2` @ `624d31a` (`85/85` `cfdna-gen` unit tests + `10/10` `eabhaseq-synthetic` 107-condition tests passing; `main` untouched)  
**Pre-Registration**: `/mnt/cc/v2_real_validation/v24_indist/PREREGISTRATION_V24.md` & `preregistration_v24.json` (locked `2026-12-04T15:36:20Z`)

## Completed Before Pause
1. **Step 1 (DONE)**: Locked `v2.4` pre-registration with dual zero-leakage controls:
   - Split A (`CAL_SE50 n=8` → `EVAL_SE50_EU n=9`): exact real-vs-real cross-run baseline (`QC LR = 0.9028`, `auto22 LR = 0.5417`).
   - Split B (`RAND_CAL8 n=8` → `RAND_EVAL9 n=9`, `seed=2401`, zero overlap): exact real-vs-real in-distribution baseline (**`QC LR = 0.5000`**, **`auto22 LR = 0.1250`**).
2. **Step 2 (DONE & PUSHED)**: Implemented & pushed `cfdna-gen` `v2.4.0` (`c6a55fe`) + `v2.4.1` (`624d31a`):
   - Coupled log-normal sample-level QC/artifact/depth latent model (`fit_qc_latents`, `sample_qc_latents`, truncated `z ∈ [-2.2, 2.2]`).
   - Power-law PCR cluster-size duplicate generator (`pcr_cluster_zipf_alpha`, `pcr_cluster_max_size`).
   - Chromosome-balanced pericentromeric repeat pool (`balance_canonical_chroms=True`).
   - Multi-step Jensen-debiased full-pipeline closed-loop `theta` solver (`fit_closed_loop_pipeline_theta`), widened `theta` clip `[-30, 30]`, `l2_reg=1e-5`.
   - Fixed `S_cal < 4` `df_scale` biophysical-prior shrinkage bug in `fit_clinical_bin_coverage`.
3. **Step 3A (DONE)**: First closed-loop calibration pass verified on `CAL`-only mini-cohorts:
   - Pass-2 CRN closed-loop `theta` dropped `rand8` `kmer4 max|d|` from `5.14 → 1.26` (`sim = 99.66%`, `10.4 bp r = 0.973`).
   - Pass-3 frozen-`theta` `bin_weights` closed `chr21`/`chr14` to `-0.105%` (`locked`) / `+0.299%` (`rand8`).
   - Median QC `sd_ratio` jumped from `0.02–0.10` (`v2.3`) → **`0.898`** (`locked`) / **`1.068`** (`rand8`).
   - Caught & fixed 3 surgical bugs (`v2.4.1` `624d31a`): `±12` `theta` clip (`GATG`/`GATT`), `l2_reg`, and unbounded log-normal `unmapped` tail.

## Resume Checklist for Monday (Clean Start from Step 3B)
All background jobs stopped and temp probe dirs deleted; `/mnt/cc/v2_real_validation/v24_indist/profiles/` is clean.
1. **Step 3B (~15 min)**: Re-run `calibrate_se50_v24.py` under `v2.4.1` (`624d31a`) with `dup_mean ~ 0.015`, `max_theta_norm = 1.2`, and `MAPQ==0` pericentromeric `zipf_alpha` tuned (`~1.7–2.3`) strictly against `CAL` to hit both `dup32_200k` (genome-wide strided) & `dup32_500k` and keep `BAM auto22_m1` tight with `WX auto22`.
2. **Step 4 (~75 min)**:
   - Build full `v2.4` Split A (`locked`) `N_ref = 100` SE50 WisecondorX panel (`30` depth-sampled kept BAMs + `70 × 20M` `.npz`) and evaluate **V24-1A/1B** (WisecondorX FPR & T21) + **V24-2A/2B/2C** (`auto22`, `qc`, `kmer4`, `dup32` vs `EVAL_SE50_EU`).
   - Build `30` depth-sampled Split B (`rand8`) SE50 BAMs and evaluate **V24-3A** (true in-distribution indistinguishability vs `RAND_EVAL9` where real-vs-real = `0.5000`).
3. **Step 5 (~35 min)**: Re-test `Snyder2016-DS` & `Snyder2016-SS` `k = 1, 2, 3` with the `df_scale` fix + depth-matched PE refs (**V24-4A**) and verify PE101 QC `sd_ratio`.
4. **Step 6**: Run full `calibration_audit.jsonl` zero-leakage verification, write detailed `v2.4` report, and commit/push results to `origin/v2`.

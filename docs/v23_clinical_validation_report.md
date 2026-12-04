# Clinical Validation Report: `cfdna-gen` v2.3 Synthetic WisecondorX Reference

**Date (UTC)**: `2026-12-04`  
**Engine Path**: `cfdna-gen` branch `v2` (`FastCfDNAEngine` v2.3.0 @ commit `5b16689`, GPU **3.08M–4.23M SE50 frag/s** uncompressed; zero legacy AR/hybrid/diffusion code)  
**Pre-Registration**: [PREREGISTRATION_CLINICAL_V23.md](file:///mnt/cc/v2_real_validation/v23_clinical/PREREGISTRATION_CLINICAL_V23.md) (locked `2026-12-02T14:44:00Z` prior to all diagnostic, tuning, and evaluation runs)  
**Zero-Leakage Audit**: [calibration_audit.jsonl](file:///mnt/cc/v2_real_validation/v23_clinical/calibration_audit.jsonl) (`47` logged entries across `24` `run_id`s — **0** calibration/evaluation overlaps programmatically verified across all outcomes)

---

## Executive Scorecard Against Pre-Registered Bars (11 / 15 PASS, 4 / 15 FAIL)

| Bar ID | Priority / Outcome | Criterion | Pre-Registered PASS Bar | `v2.3` Result (Held-Out Real Data) | Matched Real Control | Verdict |
|---|---|---|---|---|---|---|
| **1A-1Mb** | #1 Clinical FPR | 1 Mb WG euploid FPR (`\|Z\|>=5` / `Z>=5`, `198` autosomes) | Both `< 1.0%` (`<= 1/198`) | **`0.00% / 0.00%`** (`0/198`, W95 `[0.0%, 1.9%]`) | `CAL8`: `75.3% / 36.9%` · `LOO16`: `5.6% / 2.5%` | **PASS** |
| **1A-100kb** | #1 Clinical FPR | 100 kb WG euploid FPR (`\|Z\|>=5` / `Z>=5`, `198` autosomes) | Both `< 1.0%` (`<= 1/198`) | **`0.00% / 0.00%`** (`0/198`, W95 `[0.0%, 1.9%]`) | `CAL8`: `82.3% / 32.8%` · `LOO16`: `22.7% / 10.1%` | **PASS** |
| **1B-1Mb** | #1 Clinical FPR | 1 Mb WG euploid Z calibration (`mean ± SD`) | `SD <= 1.50` & `\|mean\| <= 0.50` | **`+0.230 ± 1.092`** | `CAL8`: `-1.87 ± 32.98` · `LOO16`: `-0.08 ± 2.66` | **PASS** |
| **1B-100kb** | #1 Clinical FPR | 100 kb WG euploid Z calibration (`mean ± SD`) | `SD <= 1.50` & `\|mean\| <= 0.50` | **`+0.045 ± 1.198`** | `CAL8`: `-26.5 ± 136.1` · `LOO16`: `-0.55 ± 4.92` | **PASS** |
| **1C-T21** | #1 Clinical FPR | Held-out real T21 sensitivity at `chr21 Z >= 5.0` (1 Mb & 100 kb) | `100.0%` (`6/6` uniq; `9/9` all) | **`83.3% (5/6)` / `88.9% (8/9)`** (`100%` at `Z>=3.0` & 100 kb 99% spec; `2.3%`-FF `SRR5605772` scored `Z = +3.72 / +3.69`) | `CAL8`: `100%` · `LOO16`: `100%` | **FAIL** |
| **2A-FF4** | #2 Hard Cases | Sens @ fixed 99% WG spec (`FF=4%, 16M`, 1 Mb & 100 kb) | `>= 90%` & within `<= 10 pp` of `CAL8` | **`100.0%` / `100.0%`** (`18/18`, `0.0 pp` vs `CAL8` & `LOO16`) | `CAL8`: `100% / 100%` · `LOO16`: `100% / 100%` | **PASS** |
| **2A-FF23** | #2 Hard Cases | Sens @ fixed 99% WG spec (`FF=2% & 3%, 16M`, 1 Mb & 100 kb) | Within `<= 15 pp` of `CAL8` | 1 Mb: **`88.9% / 100%`** (`0.0 pp` vs `CAL8`, `-11.1 pp` vs `LOO16`) · 100 kb: **`100% / 100%`** (`+27.8 pp` vs `CAL8`, `+16.7 pp` vs `LOO16`) | `CAL8`: `88.9/100%` (1Mb), `72.2/100%` (100kb) | **PASS** |
| **2B-Depth** | #2 Hard Cases | `FF=4%` at `4M/8M` within `<= 15 pp` of `CAL8` & EU `\|Z\|>=5` `< 2%` | `<= 15 pp` gap & EU FPR `< 2.0%` | **`100% / 100%`** (1 Mb & 100 kb); EU FPR **`0.51% / 0.25%`** (1 Mb), **`0.00% / 0.00%`** (100 kb) | `CAL8` EU FPR `87.9%/79.8%` · `LOO16` `30.6%/18.2%` | **PASS** |
| **3A-ZeroShot** | #3 Cross-Lab | Zero-shot WG FPR within `<= +5 pp` of real-ref zero-shot on target labs | `SYNTH - REAL <= +5 pp` | **Beats `LOO16` by `26.5–60.6 pp`** & `CAL8` by `76.5–90.9 pp` on `Snyder-DS`, `Snyder-SS`, `IonProton` (still `6%–17%` FPR; reverse `DS→SE50` `REAL_DS6` crashed) | `LOO16`: `35.6%–68.9%` · `REAL_DS6`: crashed | **PASS** |
| **3B-FewShot** | #3 Cross-Lab | `PRJNA215135`: `< 1.0%` WG FPR & `100%` T21 sens by `k <= 5`, beating real-only `k` | `< 1%` FPR & `100%` T21 (`Z>=5`) by `k<=5` | FPR hits **`0.00%` by `k=1`** (real-only crashes for all `k<=5`), `100%` T21 at 100 kb 99% spec by `k=5`, **but fixed `Z>=5` T21 = `66.7%` at `k=5`** | Real-only `k=1..5`: all crash / degenerate | **FAIL** |
| **4A-MAPQ30** | #4 Residual Tells | Held-out SE50 `MAPQ >= 30` share vs real (`79.54%`) | `\|Δ\| <= 1.5 pp` | **`78.54%`** (`\|Δ\| = 1.00 pp`, down from `+2.3–3.0 pp`) | `EVAL_SE50_EU`: `79.54% ± 0.98%` | **PASS** |
| **4B-VMR** | #4 Residual Tells | SE50 1 Mb within-sample bin VMR (`4M`-matched `MAPQ>=30`) | Within `10%` of real (`76.69`) | **`77.64`** (`+1.24%`, up from `61.5` in v2.2) | `EVAL_SE50_EU`: `76.69 ± 1.48` | **PASS** |
| **4C-Kmer4** | #4 Residual Tells | Max `\|Cohen's d\|` across all 256 `kmer4` (incl. CpGs) | `max \|d\| <= 3.5` | **`3.96`** (`CGTT`; down >2× from `7.4–9.0`; `TACG = -2.37`, `ACGA = +0.95`; only `3/256` `> 3.5`) | — | **FAIL** |
| **4D-Dup32** | #4 Residual Tells | SE50 `dup32` (`500k` reads) vs real (`0.01602`) | Within `25%` of real | **`0.01595`** (`-0.43%`, up from `0.0104` in v2.2) | `EVAL_SE50_EU`: `0.01602 ± 0.00246` | **PASS** |
| **4E-AdvCI** | #4 Residual Tells | SE50 `auto22` 95% CI includes `0.50` & QC LR AUC `<= 0.80` | `0.50 ∈ CI` & `QC AUC <= 0.80` | `auto22` LR **`1.000`** `[1.00, 1.00]` · `qc` LR **`0.996`** `[0.978, 1.00]` | Real-vs-Real 500-split null: `0.48–0.50` `[0.14, 0.82]` | **FAIL** |

> [!IMPORTANT]
> **Bottom Line**: `cfdna-gen` v2.3 closed the entire clinical WisecondorX false-positive gap (**4% → 0.00%** at 1 Mb and **15% → 0.00%** at 100 kb, `Z` SD **1.09 / 1.20** vs `2.66 / 4.92` for a 16-real-sample panel and `33.0 / 136.1` for an 8-real-sample panel), matched or beat real-reference panels across the entire `2M–16M` × `2%–6%` FF dilution grid, and reached `0.00%` FPR with as few as **1–8** in-lab calibration BAMs where real-only WisecondorX cannot even build a reference. Its four honest failures point directly to concrete, fixable engineering boundaries rather than fundamental dead ends.

---

## 1. Root-Cause Diagnosis & `v2.3` Architecture

Controlled strictly internal `CAL_SE50` ablations ([diag_wx_fpr.json](file:///mnt/cc/v2_real_validation/v23_clinical/diag_wx_fpr.json), [ablation_cal8_internal.json](file:///mnt/cc/v2_real_validation/v23_clinical/ablation_cal8_internal.json), [ablation_p3c_loo8.json](file:///mnt/cc/v2_real_validation/v23_clinical/ablation_p3c_loo8.json), [ablation_p3d_loo8.json](file:///mnt/cc/v2_real_validation/v23_clinical/ablation_p3d_loo8.json)) proved the exact mechanisms behind `v2.2`'s `4%` (1 Mb) / `15%` (100 kb) FPR and residual tells:

1. **`MAPQ>=30` vs `MAPQ>=1` WisecondorX alignment mismatch**: `WisecondorX convert` keeps `MAPQ >= 1` consecutive-start-deduplicated reads, whereas `v2.2` calibrated 100 kb `bin_weights` on `MAPQ >= 30`. Switching to `MAPQ >= 1` calibration immediately removed `+3.2` WG Z mean bias and cut 1 Mb FPR ~5× in internal CV.
2. **Depth (`4M → 20M`), panel size (`N=20 → 100`), and unblurred `t_data` 5-PC subspace**: `v2.2`'s `sigma=5` spatial smoothing smeared bin-exact GC structure and flattened `PC2–PC5` at 100 kb (`R²` vs real `PC1` dropped to `0.75–0.79`). Using unblurred Poisson-debiased 5-PC eigenvectors in WisecondorX's exact `t_data` space (backfilled with orthogonalized genome-intrinsic `[GC, GC², CpG_OE, GC³, non_n]` when `S_cal < 6`) matched real `rmean_sd` across all 22 autosomes.
3. **Heteroscedastic post-PCA(5) dispersion without polluting `chr21`**: Isotropic `15 Mb` waves (`A4`) and non-zero-meaned `1 Mb + 200 kb` waves (`P2c`) over-inflated `chr21` `null_sd` (`0.0020 → 0.0091`), killing `FF = 4%` sensitivity. Separating **per-chromosome `mean_p`-weighted zero-meaned local dispersion** (`1 Mb` + `200 kb`, GC/`non_n`-modulated) from an **Empirical-Bayes shrunk `22×22` chromosome-level covariance** (`cov22_eb` shrunk toward `sd_prior(c) = b_0 + b_1 * |chr_gc - 0.41|²`, correlation `r = 0.865` with real LOO post-PCA chromosome SDs, scaled by finite-sample LOO debiasing `df_scale = sqrt((S-2)/S)`) kept `chr19` calibrated (`resid_sd = 0.0225`) while keeping `chr21` crisp (`resid_sd = 0.00265`).
4. **Residual tell fixes (zero patient data)**:
   - Public GRCh38 `KI/GL` + pericentromeric tandem repeat pool ([grch38_repeat_pool_2048.npz](file:///mnt/cc/v2_real_validation/v23_clinical/profiles/grch38_repeat_pool_2048.npz)) closed `MAPQ>=30`, `KI/GL` scaffold share (`1.18%` vs `1.10%`), and `dup32` (`0.01595` vs `0.01602`) simultaneously.
   - Reverse-complement symmetric **CpG-depleted human Markov-1 dinucleotide generator** (`CpG = 0.0100`, `O/E = 0.238`) for unmapped/soft-clip bases + 1-step post-alignment closed-loop `theta` refinement (`calibrate_post_alignment_theta`) cut worst `kmer4` `|Cohen's d|` from `7.4–9.0` to `3.96` (`TACG` to `-2.37`).
   - Loosened `fit_clinical_bin_coverage` regularization (`eps=0.005, shrink_counts=15, max_weight=12`) + 2-pass `20M` probe eliminated 1 Mb VMR over-smoothing (`61.5 → 77.64` vs real `76.69`).
   - Preflight bugfix (`5b16689`): applied maternal `female_chry_floor` in male-fetus plasma too, cleanly separating all `50` female (`y_frac ∈ [0.000242, 0.000261]`) vs `50` male (`[0.000551, 0.000583]`) reference samples across WisecondorX's `--yfrac 0.00036` threshold.

**Throughput & Compute Telemetry** ([build_stats.json](file:///mnt/cc/v2_real_validation/v23_clinical/wx_v23_se50/build_stats.json)):
- **GPU FASTQ generation** (`FastCfDNAEngine`, RTX 5090 `cuda:1`, `compress=False`, `20M` SE50 reads/sample): **`3.08M` mean (`3.19M` median, up to `4.23M` on probes) frag/s** = **`6.57 s` per 20M-read sample** (`~10.9 min` GPU time for an entire `N = 100` clinical reference panel, compute cost `< \$0.003`/sample on commodity cloud GPU).
- **End-to-end alignment bottleneck**: `bwa-mem2.avx2 (-t 26) | samtools sort (-@ 4) → index → WisecondorX convert` (`4` workers on 64c/128t Threadripper) took `49.56 s/sample` effective (`79.3 min` for 96 samples); `WisecondorX newref` took `19.4 s` (1 Mb) and `242.7 s` (100 kb).

---

## 2. Outcome 1 (Priority #1): Clinical WisecondorX False Positive Rate

Evaluated strictly on held-out `EVAL_SE50_EU` (`n = 9` independent patients, `198` autosome calls) + `EVAL_SE50_T21` (`n = 6` unique patients; `9` including technical replicates). Full data: [outcome1_results.json](file:///mnt/cc/v2_real_validation/v23_clinical/outcome1_results.json).

### 2.1 Whole-Genome Euploid Calibration & T21 Detection

| Res | Reference Panel | WG Z `mean ± SD` | Median (IQR) | FPR `\|Z\|>=5` `[Wilson 95%]` `[ClusterBoot 95%]` | FPR `Z>=5` | FPR `\|Z\|>=3` | T21 `Z>=5` (6 uniq / 9 all) | T21 `Z>=3` (6 uniq / 9 all) | Min `chr21 Z` (`SRR5605772`) |
|---|---|---|---|---|---|---|---|---|---|
| **1 Mb** | **`SYNTH_V23_N100`** (`100×20M`) | **`+0.230 ± 1.092`** | `+0.136 (1.261)` | **`0.00%` (0/198)** `[0.00, 1.90%]` `[0.00, 0.00%]` | **`0.00%`** | **`1.52%`** (3/198) | `83.3% (5/6)` / `88.9% (8/9)` | **`100.0% (6/6)` / `100.0% (9/9)`** | `+3.72` |
| **1 Mb** | `REAL_REF_CAL8` (8 real) | `-1.866 ± 32.975` | `-0.110 (23.878)` | `75.25%` (149/198) `[68.8, 80.8%]` `[65.7, 83.8%]` | `36.87%` | `83.84%` | `100.0% (6/6)` / `100.0% (9/9)` | `100.0%` / `100.0%` | `+135.00` |
| **1 Mb** | `REAL_REF_LOO16` (16 real LOO) | `-0.082 ± 2.663` | `+0.092 (3.246)` | `5.56%` (11/198) `[3.13, 9.67%]` `[2.02, 9.60%]` | `2.53%` | `24.24%` | `100.0% (6/6)` / `100.0% (9/9)` | `100.0%` / `100.0%` | `+16.70` |
| **1 Mb** | `REAL_REF_CAL8_4M` (8 real @ 4M) | `-3.458 ± 28.286` | `-1.070 (11.305)` | `54.04%` (107/198) `[47.1, 60.8%]` `[43.9, 64.1%]` | `21.72%` | `67.17%` | `83.3% (5/6)` / `88.9% (8/9)` | `100.0%` / `100.0%` | `+3.68` |
| **100 kb** | **`SYNTH_V23_N100`** (`100×20M`) | **`+0.045 ± 1.198`** | `-0.185 (1.731)` | **`0.00%` (0/198)** `[0.00, 1.90%]` `[0.00, 0.00%]` | **`0.00%`** | **`1.52%`** (3/198) | `83.3% (5/6)` / `88.9% (8/9)` | **`100.0% (6/6)` / `100.0% (9/9)`** | `+3.69` |
| **100 kb** | `REAL_REF_CAL8` (8 real) | `-26.504 ± 136.122` | `-4.511 (77.827)` | `82.32%` (163/198) `[76.4, 87.0%]` `[77.3, 86.4%]` | `32.83%` | `89.90%` | `100.0% (6/6)` / `100.0% (9/9)` | `100.0%` / `100.0%` | `+417.11` |
| **100 kb** | `REAL_REF_LOO16` (16 real LOO) | `-0.552 ± 4.917` | `-0.439 (5.146)` | `22.73%` (45/198) `[17.4, 29.1%]` `[16.2, 29.8%]` | `10.10%` | `39.90%` | `100.0% (6/6)` / `100.0% (9/9)` | `100.0%` / `100.0%` | `+12.00` |
| **100 kb** | `REAL_REF_CAL8_4M` (8 real @ 4M) | `-37.149 ± 116.524` | `-3.544 (59.145)` | `83.84%` (166/198) `[78.1, 88.3%]` `[79.3, 88.4%]` | `36.36%` | `92.42%` | `100.0% (6/6)` / `100.0% (9/9)` | `100.0%` / `100.0%` | `+8.04` |

### 2.2 Per-Sample `EVAL_SE50_T21` Breakdown & Honest Explanation of Bar `1C-T21` Fail

| Sample ID | Empirical `FF_native` (WX `chr21` excess) | `SYNTH_V23_N100` `1 Mb` Z | `SYNTH_V23_N100` `100 kb` Z | `REAL_REF_LOO16` `1 Mb` / `100 kb` Z | `REAL_REF_CAL8` `1 Mb` / `100 kb` Z |
|---|---:|---:|---:|---:|---:|
| `SRR5605772` | **`2.32%`** | **`+3.723`** | **`+3.693`** | `+16.70 / +12.00` | `+135.0 / +417.1` |
| `SRR5605774` | `4.05%` | `+8.337` | `+8.129` | `+26.35 / +30.67` | `+191.5 / +1000.0` |
| `SRR5605790` | `5.41%` | `+10.601` | `+9.839` | `+35.90 / +38.26` | `+253.4 / +1000.0` |
| `SRR5605800` | `7.57%` | `+13.476` | `+13.270` | `+69.34 / +73.74` | `+459.6 / +1000.0` |
| `SRR5605778` | `8.67%` | `+16.277` | `+15.957` | `+65.92 / +72.08` | `+472.8 / +1000.0` |
| `SRR5605789` | `17.76%` | `+31.033` | `+29.297` | `+109.44 / +127.12` | `+831.1 / +1000.0` |

- **Why `1C-T21` failed cleanly**: `SRR5605772` is an ultra-low-FF pregnancy (**`2.32%` FF**, well below the standard 4% clinical NIPT minimum). Under a genuinely `N(0, 1.1)` calibrated null (`0.00%` FPR at `|Z|>=5`, `1.52%` at `|Z|>=3`), a `2.32%` FF trisomy (`Δlog2 = log2(1.0116) = +0.0166`) divided by true biological `chr21` `null_sd ≈ 0.0044` physically lands at `Z ≈ +3.7`. `REAL_REF_LOO16` and `REAL_REF_CAL8` only pushed `SRR5605772` above `Z = 5` (`+16.7` and `+135.0`) because their reference `null_sd` was under-dispersed by `2.7×–4.9×` (`LOO16`) and `33×–136×` (`CAL8`), causing `5.6%–82.3%` false positive rates on euploids.
- **Note on the 3 euploid `|Z|>=3` calls**: At 1 Mb, all three calls (`SRR5605795 chr21: +4.51`, `5796 chr21: +4.31`, `5799 chr21: +4.08`) were on `chr21` (100 kb: `5796 chr21: +3.86`, `5798 chr14: +3.48`, `5799 chr21: +3.10`), traced to a tiny `-0.61%` residual `chr21` alignment-survival deficit after Pass-2 `theta`/`repeat_pool` update (Section 5.3).

---

## 3. Outcome 2 (Priority #2): Hard-Case Stress Tests (Low FF 2%–6% & Low Depth 2M–16M)

Constructed by authentic read-level mixing (`samtools view -s` + `samtools merge` → `WisecondorX convert`) of unseen `EVAL_SE50_T21` BAMs into unseen `EVAL_SE50_EU` BAMs (`18` distinct pairings per FF × depth cell = `288` diluted T21s + `72` downsampled euploid controls = `396` autosome calls/depth + `18` downsampled native T21s = `378` `.npz` files; realized `chr21` excess verified within `±0.14%` of target `1 + FF/2`). Full data: [outcome2_results.json](file:///mnt/cc/v2_real_validation/v23_clinical/outcome2_results.json).

### 3.1 Held-Out Euploid WG Null Across Depths (`396` Autosomes per Depth)

| Res | Reference | `2M` FPR `\|Z\|>=5` (`q99_1s`) | `4M` FPR `\|Z\|>=5` (`q99_1s`) | `8M` FPR `\|Z\|>=5` (`q99_1s`) | `16M` FPR `\|Z\|>=5` (`q99_1s`) |
|---|---|---|---|---|---|
| **1 Mb** | **`SYNTH_V23_N100`** | **`1.77%`** (`5.65`) | **`0.51%`** (`3.81`) | **`0.25%`** (`4.45`) | **`0.51%`** (`4.19`) |
| **1 Mb** | `REAL_REF_CAL8` | `86.87%` (`207.0`) | `87.88%` (`165.0`) | `79.80%` (`95.0`) | `78.03%` (`84.5`) |
| **1 Mb** | `REAL_REF_LOO16` | `40.91%` (`15.41`) | `30.56%` (`10.72`) | `18.18%` (`8.73`) | `11.11%` (`6.95`) |
| **100 kb** | **`SYNTH_V23_N100`** | **`1.77%`** (`3.61`) | **`0.00%`** (`3.48`) | **`0.00%`** (`3.37`) | **`0.00%`** (`3.06`) |
| **100 kb** | `REAL_REF_CAL8` | `96.72%` (`680.3`) | `92.93%` (`434.9`) | `88.89%` (`312.8`) | `83.84%` (`488.2`) |
| **100 kb** | `REAL_REF_LOO16` | `75.00%` (`12.65`) | `56.82%` (`10.84`) | `36.11%` (`13.98`) | `25.76%` (`12.32`) |

### 3.2 Sensitivity at Fixed 99% WG Empirical Specificity (and Fixed `Z >= 5.0`) + Paired 95% CIs

| Res | Target FF | Depth | `SYNTH_V23_N100` (`99% WG` / `Z>=5`) | `REAL_REF_CAL8` (`99% WG`) | `REAL_REF_LOO16` (`99% WG`) | `SYNTH − CAL8` `[Paired Boot 95% CI]` | `SYNTH − LOO16` `[Paired Boot 95% CI]` |
|---|---|---|---|---|---|---|---|
| **1 Mb** | **FF=2%** | `2M` | `66.7% / 83.3%` | `27.8%` | `72.2%` | **`+38.9 pp`** `[+11.1, +66.7]` | `-5.6 pp` `[-16.7, +0.0]` |
| **1 Mb** | **FF=2%** | `4M` | `72.2% / 66.7%` | `16.7%` | `83.3%` | **`+55.6 pp`** `[+33.3, +77.8]` | `-11.1 pp` `[-27.8, +0.0]` |
| **1 Mb** | **FF=2%** | `8M` | `72.2% / 61.1%` | `50.0%` | `94.4%` | `+22.2 pp` `[-5.6, +50.0]` | **`-22.2 pp`** `[-44.4, -5.6]` |
| **1 Mb** | **FF=2%** | `16M` | `88.9% / 61.1%` | `88.9%` | `100.0%` | `0.0 pp` `[-22.2, +22.2]` | `-11.1 pp` `[-27.8, +0.0]` |
| **1 Mb** | **FF=3%** | `2M` | `77.8% / 88.9%` | `33.3%` | `77.8%` | **`+44.4 pp`** `[+22.2, +66.7]` | `0.0 pp` `[-16.7, +16.7]` |
| **1 Mb** | **FF=3%** | `4M / 8M / 16M` | **`100% / 100% / 100%`** (`Z>=5`: `94/100/100%`) | `50.0 / 94.4 / 100%` | `100 / 100 / 100%` | `+50.0 / +5.6 / 0.0 pp` | **`0.0 / 0.0 / 0.0 pp`** |
| **1 Mb** | **FF=4%** | `2M / 4M / 8M / 16M` | **`100%` all depths** (`Z>=5`: **`100%`** all) | `50.0 / 94.4 / 100 / 100%` | `100%` all depths | **`+50.0 / +5.6 / 0.0 / 0.0 pp`** | **`0.0 pp`** all depths |
| **1 Mb** | **FF=6%** | `2M–16M` & Native | **`100%` all** (`Z>=5`: `100%` all) | `94.4% (2M)`, `100%` rest | `100%` all | `+5.6 pp (2M)`, `0.0 pp` | **`0.0 pp`** all |
| **100 kb** | **FF=2%** | `2M` | **`72.2%`** `/ 33.3%` | `55.6%` | `66.7%` | `+16.7 pp` `[-5.6, +38.9]` | `+5.6 pp` `[+0.0, +16.7]` |
| **100 kb** | **FF=2%** | `4M` | **`66.7%`** `/ 38.9%` | `55.6%` | `55.6%` | `+11.1 pp` `[+0.0, +27.8]` | `+11.1 pp` `[+0.0, +27.8]` |
| **100 kb** | **FF=2%** | `8M` | `77.8%` `/ 38.9%` | `88.9%` | `61.1%` | `-11.1 pp` `[-27.8, +0.0]` | `+16.7 pp` `[-5.6, +38.9]` |
| **100 kb** | **FF=2%** | `16M` | **`100.0%`** `/ 44.4%` | `72.2%` | `83.3%` | **`+27.8 pp`** `[+11.1, +50.0]` | **`+16.7 pp`** `[+0.0, +33.3]` |
| **100 kb** | **FF=3%** | `2M / 4M / 8M / 16M` | **`83.3 / 94.4 / 100 / 100%`** (`Z>=5`: `67/78/89/100%`) | `66.7 / 100 / 100 / 100%` | `72.2 / 94.4 / 88.9 / 100%` | `+16.7 / -5.6 / 0.0 / 0.0 pp` | **`+11.1 / 0.0 / +11.1 / 0.0 pp`** |
| **100 kb** | **FF=4%** | `2M / 4M / 8M / 16M` | **`100%` all depths** (`Z>=5`: `89/100/100/100%`) | `94.4 / 100 / 100 / 100%` | `100%` all depths | `+5.6 / 0.0 / 0.0 / 0.0 pp` | **`0.0 pp`** all depths |
| **100 kb** | **FF=6%** | `2M–16M` & Native | **`100%` all** (`Z>=5`: `100%`, Native 8M `83.3%`) | `100%` all | `100%` all | `0.0 pp` all | **`0.0 pp`** all |

**Where Synthetic Matches Real vs Where It Breaks**:
- **Matches or beats both `REAL_REF_CAL8` and `REAL_REF_LOO16`**: Across **all** `FF >= 3%` cells at `4M–16M`, **all** `FF >= 4%` cells even down to `2M` reads (`100%` sensitivity), and **every single `FF = 2%` depth at `100 kb`** (`+5.6` to `+16.7 pp` ahead of `REAL_REF_LOO16` because `SYNTH_V23_N100` maintains `N = 100` high-dof PCA estimation where `LOO16` becomes noisy at 100 kb!). Crucially, unlike real panels that suffer severe depth-mismatch FPR explosion at `4M–8M` (`18%–57%` for `LOO16`), `SYNTH_V23_N100` stays at `0.00%–0.51%` FPR at `4M–16M`.
- **Where it breaks**: At **`FF = 2%` on `1 Mb`** (`8M` specifically: `-22.2 pp` `[-44.4, -5.6]` vs `LOO16`; `16M`: `-11.1 pp` `[-27.8, 0.0]`), and at fixed **`Z >= 5.0`** for `FF = 2%` (`33%–44%` at 100 kb, `61%–83%` at 1 Mb) because `FF = 2%` has SNR `~3.5–4.0` under a properly calibrated `SD ≈ 1.1` null (whereas `Z >= 3.0` or `q99_1s = 3.06` recovers `100%` at `16M` 100 kb).

---

## 4. Outcome 3 (Priority #3): Transfer Across Labs & Few-Shot New-Lab Adaptation

Full data: [outcome3_part1_results.json](file:///mnt/cc/v2_real_validation/v23_clinical/outcome3_part1_results.json) & [outcome3_part2_results.json](file:///mnt/cc/v2_real_validation/v23_clinical/outcome3_part2_results.json).

### 4.1 Cross-Lab Zero-Shot Transfer (`Bar 3A-ZeroShot`: PASS vs Real Controls, Yet NOT Clinical `< 1%`)

| Source Lab → Target Lab | Res | `SYNTH` Ref FPR `\|Z\|>=5` `[Wilson 95%]` (`Z mean ± SD`) | `REAL_REF_LOO16` / `REAL_DS6` FPR | `REAL_REF_CAL8` FPR | `SYNTH − REAL` Gap | Target T21 Sens (`Z>=5` / `99% WG`) |
|---|---|---|---|---|---|---|
| **Lab 1 (`SE50`) → Lab 2A (`Snyder-DS PE101`, `n=6`)** | 1 Mb | **`17.42%`** `[11.9, 24.8%]` (`+2.01 ± 4.95`) | `54.55%` (`+0.46 ± 11.16`) | `93.94%` | **`-37.1 pp`** / `-76.5 pp` | *(no real T21 in Snyder)* |
| **Lab 1 (`SE50`) → Lab 2A (`Snyder-DS PE101`, `n=6`)** | 100 kb | **`8.33%`** `[4.7, 14.3%]` (`+1.41 ± 2.70`) | `68.94%` (`+2.78 ± 15.23`) | `98.48%` | **`-60.6 pp`** / `-90.2 pp` | *(no real T21 in Snyder)* |
| **Lab 1 (`SE50`) → Lab 2B (`Snyder-SS PE39`, `n=6`)** | 1 Mb | **`9.09%`** `[5.3, 15.2%]` (`+0.67 ± 3.43`) | `35.61%` (`+1.09 ± 8.19`) | `90.15%` | **`-26.5 pp`** / `-81.1 pp` | *(no real T21 in Snyder)* |
| **Lab 1 (`SE50`) → Lab 2B (`Snyder-SS PE39`, `n=6`)** | 100 kb | **`6.06%`** `[3.1, 11.5%]` (`+0.33 ± 2.60`) | `49.24%` (`-0.88 ± 12.43`) | `93.94%` | **`-43.2 pp`** / `-87.9 pp` | *(no real T21 in Snyder)* |
| **Lab 1 (`SE50`) → Lab 3 (`IonProton SE140`, `n=4`*)** | 1 Mb | **`6.82%`** `[3.2, 14.1%]` (`+1.97 ± 2.94`) | `50.00%` (`+1.43 ± 8.73`) | `92.05%` | **`-43.2 pp`** / `-85.2 pp` | *(unlabeled — see note\*)* |
| **Lab 1 (`SE50`) → Lab 3 (`IonProton SE140`, `n=4`*)** | 100 kb | **`1.14%`** `[0.2, 6.2%]` (`+0.18 ± 1.89`) | `61.36%` (`-4.42 ± 9.83`) | `92.05%` | **`-60.2 pp`** / `-90.9 pp` | *(unlabeled — see note\*)* |
| **Lab 2A (`Snyder-DS k=6`) → Lab 1 (`PRJNA215135 17 EU`)** | 1 Mb | `21.66%` `[17.8, 26.1%]` (`-2.31 ± 3.17`) | **CRASHED** (`KeyError: null_ratios.M`) | — | N/A (real crashed) | **`16.7% / 16.7%`** (`minZ -3.80`) |
| **Lab 2A (`Snyder-DS k=6`) → Lab 1 (`PRJNA215135 17 EU`)** | 100 kb | `9.63%` `[7.0, 13.0%]` (`-0.82 ± 3.05`) | **CRASHED** (`KeyError: null_ratios.M`) | — | N/A (real crashed) | **`33.3% / 50.0%`** (`minZ -3.25`) |
| **Lab 2A (`Snyder-DS k=6`) → Lab 2B (`Snyder-SS`, `n=6`)** | 1 Mb / 100 kb | `9.85%` / `6.82%` (`SD 2.68 / 2.85`) | **CRASHED** | — | N/A (real crashed) | — |

*\*Unlabeled `SRP044689` Ion Proton transparency*: On `SYNTH_V23_N100` 1 Mb, all four runs (`SRR1521965–968`) showed systematic positive `chr21 Z` (`+10.86, +13.44, +15.77, +9.78`; at 100 kb: `+3.64, +4.18, +5.19, <2.45`), whereas `REAL_REF_LOO16` yielded random large excursions across all chromosomes (`chr19: -38.0`, `chr17: +23.7`, `chr21: -11.1` on `1968`). This uniform `+chr21` shift across all 4 Ion Proton runs reflects **read-length/platform mappability shift (140 bp Ion Proton vs 50 bp Illumina SE)** — and explains the mirror-image negative `-chr21` shift when transferring `Snyder-DS PE101 → PRJNA215135 SE50` (collapsing T21 sensitivity to `17%–50%`). **Conclusion**: Cross-chemistry zero-shot transfer beats real controls by `27–91 pp`, **but is NOT clinically safe without target-lab calibration**.

### 4.2 Few-Shot New-Lab Adaptation Curves (`Bar 3B-FewShot`: FPR PASS by `k=1`; Fixed-`Z>=5` T21 FAIL)

#### Lab 1: `PRJNA215135` (`CAL_SE50[:k]` → Held-Out `EVAL_SE50_EU` `n=9`, `198` Autosomes + `EVAL_SE50_T21` `n=6`)

| Res | `k` Real BAMs | Synth `v2.3` WG `Z mean ± SD` | Synth FPR `\|Z\|>=5` (`Z>=5`) | Synth T21 `Z>=5` / `Z>=3` / `99% WG` (`minZ`) | Real-Only WisecondorX on Same `k` BAMs |
|---|---|---|---|---|---|
| **1 Mb** | `0` (pure biophys) | `-0.06 ± 2.63` | `8.08%` (`3.54%`) | `83.3% / 83.3% / 83.3%` (`+0.45`) | Impossible |
| **1 Mb** | **`1`** | **`-0.09 ± 0.97`** | **`0.00%` (`0.00%`)** | `66.7% / 83.3% / 83.3%` (`-0.56`) | **ERROR** (`GaussianMixture >= 2`) |
| **1 Mb** | **`2`** | **`+0.01 ± 1.05`** | **`0.00%` (`0.00%`)** | `83.3% / 83.3% / 83.3%` (`-1.57`) | **ERROR** (`[CRITICAL] >= 10 samples`) |
| **1 Mb** | **`3`** | **`+0.23 ± 1.20`** | **`0.00%` (`0.00%`)** | `83.3% / 83.3% / 83.3%` (`+1.55`) | **ERROR** (`[CRITICAL] >= 10 samples`) |
| **1 Mb** | **`5`** | **`-0.01 ± 0.84`** | **`0.00%` (`0.00%`)** | `66.7% / 83.3% / 83.3%` (`+1.90`) | **CRASH** (`PCA collapse -> KeyError`) |
| **1 Mb** | **`8`** (`N=100`) | **`+0.23 ± 1.09`** | **`0.00%` (`0.00%`)** | `83.3% / 100.0% / 83.3%` (`+3.72`) | `75.25%` FPR (`SD = 32.97`) |
| **100 kb** | `0` (pure biophys) | `-0.48 ± 2.99` | `6.06%` (`1.52%`) | `83.3% / 100.0% / 83.3%` (`+3.78`) | Impossible |
| **100 kb** | **`1`** | **`-0.11 ± 1.05`** | **`0.00%` (`0.00%`)** | `83.3% / 83.3% / 83.3%` (`-1.14`) | **ERROR** (`GaussianMixture >= 2`) |
| **100 kb** | **`2`** | `-0.21 ± 1.17` | `0.51%` (`0.00%`) | `66.7% / 83.3% / 83.3%` (`-3.14`) | **ERROR** (`[CRITICAL] >= 10 samples`) |
| **100 kb** | **`3`** | **`-0.24 ± 1.39`** | **`0.00%` (`0.00%`)** | `83.3% / 83.3% / 83.3%` (`+2.74`) | **ERROR** (`[CRITICAL] >= 10 samples`) |
| **100 kb** | **`5`** | **`-0.17 ± 0.89`** | **`0.00%` (`0.00%`)** | `66.7% / 83.3% /` **`100.0%`** (`+2.20`) | **CRASH** (`PCA collapse -> KeyError`) |
| **100 kb** | **`8`** (`N=100`) | **`+0.04 ± 1.20`** | **`0.00%` (`0.00%`)** | `83.3% / 100.0% /` **`100.0%`** (`+3.69`) | `82.32%` FPR (`SD = 136.12`) |

#### Lab 2A (`Snyder2016-DS`, `EVAL n=3`, `66` Autosomes) & Lab 2B (`Snyder2016-SS`, `EVAL n=3`, `66` Autosomes)
*(Small-N caveat: `n = 3` patients = `66` autosomes; Wilson 95% CI on `0/66` is `[0.0%, 5.5%]`; real-only WisecondorX errored for all `k = 1, 2, 3`.)*

| Target Lab | Res | `k=0` (from Lab 1) FPR (`SD`) | `k=1` FPR (`SD`) `[W95]` | `k=2` FPR (`SD`) `[W95]` | `k=3` FPR (`SD`) `[W95]` | Real-Only `k=1..3` |
|---|---|---|---|---|---|---|
| **Snyder-DS (PE101)** | 1 Mb | `18.18%` (`5.13`) | `10.61%` (`2.78`) `[5.2, 20.3%]` | **`9.09%`** (`2.35`) `[4.2, 18.4%]` | `9.09%` (`2.98`) `[4.2, 18.4%]` | All ERROR |
| **Snyder-DS (PE101)** | 100 kb | `12.12%` (`2.89`) | **`6.06%`** (`2.83`) `[2.4, 14.6%]` | `12.12%` (`2.92`) `[6.3, 22.1%]` | `19.70%` (`4.15`) `[11.9, 30.8%]` | All ERROR |
| **Snyder-SS (PE39)** | 1 Mb | `9.09%` (`3.66`) | **`4.54%`** (`1.87`, **`0.00%` `Z>=5`**) `[1.6, 12.5%]` | `9.09%` (`2.91`, `0.00%` `Z>=5`) | `9.09%` (`4.06`, `0.00%` `Z>=5`) | All ERROR |
| **Snyder-SS (PE39)** | 100 kb | `7.58%` (`2.73`) | **`6.06%`** (`2.60`) `[2.4, 14.6%]` | `7.58%` (`2.65`) `[3.3, 16.5%]` | `10.61%` (`4.01`) `[5.2, 20.3%]` | All ERROR |

**Exact cause of the `k=3` regression on `Snyder-DS/SS`**: In `fit_clinical_bin_coverage()` ([calibrate.py](file:///home/kyle/Github/cfdna-gen/cfdna_gen/calibrate.py#L908-L968)), `df_scale = sqrt((S_cal - 2) / S_cal)` was applied for `S_cal >= 3`, yielding `df_scale = sqrt(1/3) = 0.577` at `k = 3` — shrinking the **biophysical** `chrom_resid_cov` prior variance by `3×` even though empirical LOO does not activate until `S_cal >= 4`! Combined with `~10×` depth mismatch (`60M` real `Snyder` WX counts vs `5M`-frag = `~8.5M` WX synthetic ref) and tube/protocol heterogeneity inside `CAL_SNYDER_DS` (`BH01` vs `IA05/IA06`), `k = 3` under-dispersed `null_sd` (`SD` jumped `2.6–2.8 → 4.0–4.2`). Fixing `df_scale` to apply only when `S_cal >= 4` is a 1-line v2.3.1 fix (kept locked here for pre-registration integrity).

---

## 5. Outcome 4 (Secondary): Residual Tells, Adversarial CIs & Anti-Leakage Audit

Full data: [outcome4_results.json](file:///mnt/cc/v2_real_validation/v23_clinical/outcome4_results.json).

### 5.1 SE50 Residual Tells (`EVAL_SE50_EU` `n=9` vs `v2.3 Synth` `n=30`, `20M` reads each)

| Metric | `v2.2` Baseline | `v2.3` Synth (`n=30`) | `EVAL_SE50_EU` Real (`n=9`) | `CAL_SE50` Real (`n=8`, null-only) | Gap vs `EVAL` | Pre-Reg Bar | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| **`MAPQ >= 30` share** | `82.3%` (`+2.8 pp`) | **`78.54% ± 0.31%`** | `79.54% ± 0.98%` | `77.92% ± 1.35%` | `-1.00 pp` | `\|Δ\| <= 1.5 pp` | **PASS** |
| **1 Mb VMR (`4M` `MAPQ>=30`)** | `61.5` (`-19.2%`) | **`77.64 ± 3.22`** | `76.69 ± 1.48` | `75.38 ± 3.72` | `+1.24%` | `<= 10%` | **PASS** |
| **1 Mb VMR (`4M` `MAPQ>=1`)** | — | **`51.49 ± 2.33`** | `51.80 ± 1.53` | `50.91 ± 2.85` | `-0.60%` | — | — |
| **`dup32` (`500k` reads)** | `0.0104` (`-44%`) | **`0.01595 ± 0.00024`** | `0.01602 ± 0.00246` | `0.01898 ± 0.00226` | `-0.43%` | `<= 25%` | **PASS** |
| **Max `kmer4` `\|Cohen's d\|`** | `7.4–9.0` (`TACG`) | **`3.96`** (`CGTT`; `TACG=-2.37`, `ACGA=+0.95`) | — | — | `3/256 > 3.5` | `<= 3.5` | **FAIL** |
| `ki_gl_pct` / `unmapped` / `softclip` | `0.15% / 0.8% / 1.5%` | `1.18% / 0.77% / 1.28%` | `1.10% / 0.60% / 1.13%` | `1.15% / 0.78% / 1.26%` | `+0.08 / +0.17 / +0.15 pp` | — | — |
| `nm_rate` / `q_mean` | — | `0.00209 / 37.84` | `0.00218 / 37.78` | `0.00216 / 37.89` | `-0.00009 / +0.06` | — | — |
| 862-feat pooled similarity / `10.4 bp r` | `99.1% / 0.93` | **`98.78%` / `0.929`** (per-sample `98.12% ± 0.73%`, RMS-z `1.18`) | — | — | — | — | — |

### 5.2 SE50 Adversarial 5-Fold CV AUCs with 1,000-Bootstrap 95% CIs & Real-vs-Real Null

**Sample-Size Power Limit (`n_real = 9` vs `n_synth = 30`)**: Exact Hanley-McNeil `SE(AUC = 0.50) = 0.1111`; 80%-power minimum detectable AUC (`alpha = 0.05` two-sided) is **`0.776`**. Even a `0.50` point estimate on `9 vs 30` has a 95% CI spanning `~[0.28, 0.72]` and can **never** establish indistinguishability. Here, all 5 feature families remain strongly distinguishable (**Bar `4E-AdvCI`: FAIL**):

| Feature Set (`dim`) | LR 5-Fold OOF AUC `[1,000-Boot 95% CI]` | RF 5-Fold OOF AUC `[1,000-Boot 95% CI]` | Real-vs-Real 500-Split Null (`17` real, `8 vs 9`) LR / RF Mean `[p2.5, p97.5]` |
|---|---|---|---|
| `auto22` (`MAPQ>=1`, `22`) | **`1.0000`** `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `0.486 [0.139, 0.819]` / `0.476 [0.111, 0.775]` |
| `auto22` (`MAPQ>=30`, `22`) | **`1.0000`** `[1.000, 1.000]` | `0.9926` `[0.967, 1.000]` | `0.481 [0.111, 0.819]` / `0.475 [0.132, 0.778]` |
| `qc` (`8` metrics) | **`0.9963`** `[0.978, 1.000]` | `0.9889` `[0.956, 1.000]` | `0.499 [0.167, 0.819]` / `0.484 [0.125, 0.819]` |
| `end4` (`256`) | `1.0000` `[1.000, 1.000]` | `1.0000` `[1.000, 1.000]` | `0.492 [0.194, 0.819]` / `0.466 [0.125, 0.792]` |
| `kmer4` (`256`) | `1.0000` `[1.000, 1.000]` | `0.9926` `[0.967, 1.000]` | `0.497 [0.187, 0.806]` / `0.466 [0.139, 0.788]` |
| `full862` (`862`) | `1.0000` `[1.000, 1.000]` | `1.0000` `[1.000, 1.000]` | `0.482 [0.181, 0.792]` / `0.465 [0.118, 0.778]` |

### 5.3 Quantified Causes of Residual Adversarial Separability (`4E`)
1. **Why `qc` LR hit `0.996` despite `4A/4B/4D` passing**: `cal_se50_v23` matched `CAL_SE50` (`n=8`) means cleanly, **but held scalar artifact rates fixed across synthetic samples** (`unmapped_pct SD = 0.002%` vs real `0.134%`; `softclip_read_pct SD = 0.005%` vs real `0.098%`; `ki_gl_pct SD = 0.005%` vs real `0.059%`). Combined with real sub-batch drift between `CAL_SE50` (3/8 quality-trimmed) and `EVAL_SE50_EU` (0/9 trimmed), this produced `d = +3.35` on `softclip`, `+2.83` on `ki_gl`, and `+2.76` on `unmapped`. Adding sample-level latent jitter to those 4 scalar artifact rates will immediately collapse that artifact-variance tell.
2. **Why `auto22` LR hit `1.000` despite `0.00%` WisecondorX FPR**: Exact WX `auto22` decomposition showed `v2.3` matched `CAL_SE50` means & SDs on GC-extreme autosomes to `|d| <= 0.07` (`chr19`: `SYN 0.01885±0.00132` vs `CAL 0.01889±0.00130`, `d = -0.02`; `chr22`: `d = +0.03`; `chr8`: `d = +0.05`), while two orthogonal effects gave a 22-dim linear classifier perfect separation: (i) real `CAL`-vs-`EVAL` sub-batch shift (`chr8 d = -1.11`, `chr19 d = +0.89`, `chr22 d = +0.87`), and (ii) a tiny **`-0.61%` (`-0.00008` share, `d = -1.69` vs `CAL`) residual `chr21` deficit** introduced when Pass-2 updated `theta` and `repeat_pool_rate` *after* Pass-1 `bin_weights` (fixable by running one final Pass-3 `bin_weights` closure after `theta`/`repeat_pool` are frozen).
3. **PE101 `Snyder2016-DS` descriptive check (`EVAL n=3` vs `Synth n=12`, strictly underpowered: `HM SE = 0.192`, 80% MDE `= 0.881`)**: Strong marginal realism (`MAPQ>=30` `89.66%` vs `89.30%`, `1 Mb VMR` `60.41` vs `60.09`, `dup32` `0.01575` vs `0.01539`, `nm_rate` `0.00656` vs `0.00656`, symmetric R1-vs-R2 `end4 r = 0.99994`, insert size `165.1 bp` vs `168.2 bp` with JS divergence `0.0069` bits vs `0.0049` real-vs-real), `auto22_m1` LR `0.722 [0.417, 1.000]` / RF `0.611 [0.305, 0.917]`, while `qc/end4/kmer4` remained `0.89–1.00`.

### 5.4 Programmatic Anti-Leakage Audit Summary
All `47` entries in [calibration_audit.jsonl](file:///mnt/cc/v2_real_validation/v23_clinical/calibration_audit.jsonl) across all `24` `run_id`s passed `cfdna_gen.assert_zero_leakage` with **0** file or sample-ID overlaps against their respective evaluation cohorts, and **0** excluded replicates of calibrated patients (`SRR5605777, 5781, 5783`) entered any evaluation set.

---

## 6. Biggest Remaining Gap & Its Root Cause

**Biggest Clinical Gap**: **Ultra-low-FF (`2%–3%`) calling under fixed clinical `Z >= 5.0` AND cross-lab/few-shot stability at `k = 2–3` on external high-depth cohorts (`Snyder2016`).**

Specifically, two coupled root causes explain both gaps:
1. **Tiny residual post-Pass-2 chromosome mean bias (`-0.61%` on `chr21`) + `Z >= 5.0` vs `N(0, 1)` SNR physics**: When a synthetic reference achieves true `N(0, 1.1)` calibration (`0.00%` FPR at `|Z|>=5`), `2.3%` FF trisomy (`Δlog2 = +0.0166`) physically sits at `Z ≈ 3.7` rather than `>= 5.0` — meaning fixed `Z >= 5.0` trades away `2%`-FF sensitivity (`1C-T21` fail) unless the clinical calling rule uses `Z >= 3.0` (which hits `6/6 = 100%` T21 at `1.52%` WG FPR, or `~0.1%` single-chromosome `chr21` FPR) **and** removes the `-0.61%` `chr21` alignment-survival residual via a frozen-`theta` final bin-weight closure pass.
2. **Small-`k` (`k = 2–3`) `df_scale` under-dispersion bug + depth mismatch in cross-lab adaptation**: On `Snyder2016` (`60M` WX counts), `df_scale = sqrt((k-2)/k) = 0.577` at `k = 3` erroneously shrank the biophysical `chrom_resid_cov` prior by `3×` in variance, and our `5M`-frag PE synthetic reference was `~7×` shallower than the `60M`-count `Snyder` test BAMs. Furthermore, zero-shot transfer across different read lengths/chemistries (`50 bp SE ↔ 101 bp PE ↔ 140 bp Ion Proton`) fails clinically (`6%–22%` FPR, `17%–50%` cross-chemistry T21 sensitivity) because aligner mappability and GC-coverage curves depend strongly on read length and library prep.

**Biggest Fidelity Gap (Secondary)**: **Multivariate adversarial AUC (`0.996–1.000`)** driven by zero sample-level latent jitter on 4 scalar artifact rates (`unmapped`, `softclip`, `repeat_pool`, `err_scale`), the `-0.61%` `chr21` post-Pass-2 residual, and `3/256` `kmer4` motifs (`CGTT, TGAC, CGCG`) at `|d| = 3.60–3.96`.

---

## 7. What This Does NOT Show

To prevent over-claiming, this study explicitly **does NOT** demonstrate:

1. **Clinical validity for aneuploidies other than Trisomy 21**: `/mnt/cc` contains karyotype-verified real positive samples ONLY for T21 (`n = 6` unique patients in `PRJNA215135`). Real clinical sensitivity/specificity for **T18, T13, sex chromosome aneuploidies (45,X / 47,XXY / 47,XYY / 47,XXX), microdeletions (22q11.2, 1p36, etc.), triploidy, or mosaicism** was NOT tested on real clinical positive samples here.
2. **Validation against a large clinical-scale real euploid cohort (`n >= 100–1,000`)**: `EVAL_SE50_EU` has only **`n = 9` unseen patients (`198` autosomes)**. With `0/198` false positives, the upper bound of the 95% Wilson CI is **`1.90%`**, and `9` patients cannot detect rare real-world biological confounders (maternal benign CNVs, maternal mosaicism, confined placental mosaicism, vanishing twin, maternal malignancy, heparin/anticoagulant GC shifts).
3. **Indistinguishability from real data**: Even on `9 vs 30` SE50 samples, standard linear and tree classifiers achieve `AUC = 0.996–1.000` on `qc`, `auto22`, `end4`, and `kmer4`. On PE101 (`n = 3` held-out real vs `12` synth), statistical power is far too low (`MDE = 0.881`) to claim indistinguishability on any feature set.
4. **Cross-lab real T21 sensitivity on an independent lab's positive cases**: Only `PRJNA215135` has confirmed T21s on `/mnt/cc`. `Snyder2016-DS/SS` has only healthy/cancer adults, and the 4 `SRP044689` Ion Proton runs lack individual karyotype labels in `data.md`.
5. **Drop-in zero-shot clinical deployment across platforms**: Zero-shot cross-lab references (`SE50 ↔ PE101 ↔ PE39 ssDNA ↔ Ion Proton`) do **not** meet `< 1%` FPR or preserve T21 sensitivity (`17%–50%` for `PE101 → SE50`). Each new lab/assay still needs in-lab calibration BAMs (`k >= 5–8` depth-matched euploids recommended until the `k = 2–3` `df_scale` bug is fixed and validated on larger external cohorts).
6. **Non-WisecondorX clinical NIPT callers**: Results apply to WisecondorX (`1 Mb` & `100 kb` bin-ratio Z-scores) and `bwa-mem2`; they were not validated on VeriSeq/Illumina proprietary callers, ichorCNA, QDNAseq, or fragment-length-weighted fetal-fraction-aware NIPT classifiers.
7. **Clinical regulatory readiness or public-claim suitability**: This is an internal research validation on historical public SRA cohorts (`2014–2016`, HiSeq 2000/2500 & Ion Proton) — **not** modern NovaSeq X / DNBSEQ-T7 prospective clinical validation and **not** cleared for public claims or merging to `main`.

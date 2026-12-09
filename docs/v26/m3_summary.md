# v2.6 Milestone M3 Summary — Pre-Acceptance SNPs, Context Errors, Centred Latents, Dispersion & Covariance

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (continued from M2.3 commit `ef4819b`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`n = 30`: `15 F`, `15 M`, untruncated full-BAM `cal30_features_full_gw.npz`, `PRJNA400134`, research-only)  
**Blinding & Zero-Memorisation Confirmation:** `EVAL_V26`, `DEV_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. No `CAL_30` read coordinates, fragment positions, or per-sample read sequences were used as a proposal, lookup, or pool; only sample-level summary statistics (means, SDs, covariances, low-rank physical factors, and trinucleotide/cycle mismatch spectra) were fitted from `CAL_30`. Only `cfdna_gen/`, `tests/`, and `docs/v26/` were touched. **STOP after M3 — M4 not started, DEV untouched.**  
**Structured Data & Figure:** [m3_results.json](m3_results.json) · [m3_cross_block_corr_heatmap.png](m3_cross_block_corr_heatmap.png) (prior reports: [m0_attribution.md](m0_attribution.md), [m1_summary.md](m1_summary.md), [m2_summary.md](m2_summary.md), [m23_summary.md](m23_summary.md))

---

## 1. Executive Exit Verdict

*Primary effect size: **Glass's $|\Delta| = |\mu_{\text{syn}} - \mu_{\text{real}}| / \text{SD}_{\text{real}}$** (`CAL_30` SD only, `ddof=1`), with pooled `|d|` and median SD ratio (`SD_syn / SD_real`) alongside. Every reported evaluation uses `>= 100` synthetic samples × `2M` reads (`50 F + 50 M`; final shipping config evaluated at both `N = 100` and `N = 200` iid). The 5-fold out-of-fold check ran **once** with zero tuning on OOF.*

| Check / Sub-Milestone | Exit Bar | Achieved | Verdict |
|---|---|---|:---:|
| **M3.0 (a)** Post-error `CG` excess | `< 0.5%` relative to `CAL_30` (`latOFF`) | **`-0.3233%`** (err-induced `CG` shift `+1.0756%` vs real `Q<30` `+1.2171%`) | **PASS** |
| **M3.0 (b)** `kmer4` (`latOFF`) | Glass median `<= 0.20` (max 2 attempts) | **`0.3603`** (down from M2.3 `0.3942`; `0` CpG 4-mers in top-10) | **MISS** *(stopped after 2 attempts)* |
| **M3.1 (a)** Mean preservation | `\|G_ON - G_OFF\| <= 0.05` every block | **N=200 iid:** max **`0.0420`** (`gc_hist`; all others `<= 0.0222`). *N=100 single shard: `0.0540` on `gc_hist` (`+0.48σ` MC draw, `SE_100 = 0.10 SD_real`)* | **PASS** *(N=200 iid)* |
| **M3.1 (b)** Non-`kmer4` blocks (`latON`) | Glass median `<= 0.20` every non-`kmer4` block | `end4` `0.1029`, `end_dinuc` `0.0551` (pos `0..5`: `0.037–0.109`), `posbase` `0.0572` (`0..6`: `0.0478`, `7..49`: `0.0600`), `gc_hist` `0.1408` | **PASS** |
| **M3.1 (c)** QC centering | `repeat_pool_rate` & QC centred on M3.0 rates | MC mean `0.022402` vs base `0.022406` (`0.0%` rel err on all 11 QC scalars) | **PASS** |
| **M3.2 (a)** Dispersion (`SD_syn / SD_real`) | Median SD ratio in `[0.80, 1.25]` every block | **In-sample (N=200):** `0.856–0.978` · **OOF (500 pooled):** `0.866–0.982` (all 6 blocks inside `[0.85, 0.99]`) | **PASS** |
| **M3.2 (b)** `full862` 5-fold OOF AUC | LR AUC `<= 0.75` and RF AUC `<= 0.75` | **LR OOF `1.0000` `[1.0000, 1.0000]`**, **RF OOF `1.0000` `[1.0000, 1.0000]`** | **MISS** |
| **M3.2 (c)** Overfitting guard (`OOF - in_sample`) | No block OOF AUC exceeds in-sample by `> 0.10` | Flagged: **`posbase`** (`+0.3167` LR / `+0.1453` RF) and **`end_dinuc`** (`+0.3007` LR / `+0.1234` RF) | **MISS** |
| **M3.2 (d)** Energy-distance test (top 10 real PCs) | Informational (`92.8%` real var, `2000` perms) | **`E = 1.0805, p = 0.5127`** (N=200) · `E = 1.1578, p = 0.6157` (N=100) | *Info* |
| **Exactness & Speed** | `0` unscored; exact acc `>= 2%`; RTX 5090 `>= 1M r/s` @ `2M` | `0` unscored; base acc **`13.10%`**, tilted med **`8.13%`** (min `3.62%`); RTX 5090 FASTQ **`1.556M r/s`** OFF / **`1.138M r/s`** ON (5-seed min `1.038M`), `fast_features` **`1.421M r/s`** ON | **PASS** |
| **Test Suite** | Full `pytest` passes on CPU & CUDA + 4 new M3 tests | **`154 passed, 0 failed`** (`7` new CPU+CUDA M3 tests in `tests/test_m3_latents_and_errors.py`) | **PASS** |

**Overall M3 Verdict: Partial PASS.** M3 delivers exact pre-acceptance germline SNPs, a `CAL_30`-calibrated trinucleotide × cycle context error model that clears the post-error `CG` excess bar (`-0.3233%`), mean-preserving exact physical latents (`K = 4, alpha = 0.0` selected strictly by in-fold CV) that lift every block's SD ratio from `0.18–0.28` into **`[0.856, 0.978]`** (`[0.866, 0.982]` OOF) while keeping `0` unscored reads, `>= 3.6%` worst-case acceptance, `>= 1.14M reads/s` on RTX 5090, and `p = 0.513` on the top-10-PC energy-distance test. **Three bars miss honestly and are documented without tuning on OOF:** (1) `kmer4` non-CpG mean residuals remain at `0.3603` OFF / `0.3381` ON; (2) `full862` 5-fold OOF LR/RF AUC remains `1.0000` (driven by non-CpG `kmer4`, extreme `gc_hist` tails `gc_0/42..50`, `dup32`, and `end4`); (3) `posbase` and `end_dinuc` show `OOF - in_sample > 0.10` (`+0.31` LR / `+0.13` RF), explained below.

---

## 2. M3.0 — Pre-Acceptance Germline SNPs & Context Error Model

### 2.1 `CAL_30` Mismatch Spectrum Diagnosis
Scanning high-quality (`MAPQ >= 20`) primary alignments across `CAL_30` separated biological germline SNPs (`Q >= 30` mismatches) from NextSeq 500 sequencing errors (`Q < 30` mismatches):
- **Sequencing errors (`Q < 30`):** strongly transversion-dominated (`Ti/Tv = 0.0822`), strongly trinucleotide-dependent (`err_ctx_rate` spans `0.294× – 4.121×`, peaking on `GGC/GGT` NextSeq two-channel phasing motifs), cycle-dependent (`err_pos_rate` spans `0.249× – 1.665×` across cycles `0..74`), with mean per-base error rate `0.1452%` (`0.1153%` over cycles `0..49`, `err_scale_r1 = 2.5145`).
- **Error-induced `CG` creation in real `CAL_30`:** `Q < 30` errors create `+1.637%` and destroy `-0.308%` of `CG` dinucleotides, yielding an empirical net `CG` shift of **`+1.2171%`** (`+1.3292%` predicted by the fitted 64-trinuc × 75-cycle model) — matching the exact `+1.6%` post-error `CG` excess diagnosed at the end of M2.3c.

### 2.2 Implementation
- **Pre-acceptance germline SNPs (`cfdna_gen/haplotypes.py`, `cfdna_gen/engine.py`):** Replaced post-acceptance SNP injection with deterministic 4-haplotype (`H_m1, H_m2, H_p1, H_p2`) sorted `(snp_pos, snp_alt)` tables (`SampleHaplotypeTable`, bit-identical CPU & CUDA). During planning (`_plan_contributor_np` / `_plan_contributor_torch`), every proposed fragment window has its haplotype SNPs applied **before** computing `W(x)` under an exact 2-stratum bound (`no_snp` uses cached genome block max `M_b`; `has_snp` uses exact DP supremum `W_max_true`) with `0` unscored reads.
- **Context error model (`cfdna_gen/profile.py`, `cfdna_gen/calibrate.py`, `cfdna_gen/engine.py`):** Added `err_ctx_rate[64]`, `err_pos_rate[L]`, and `err_ctx_sub_cdf[64, 4]` fitted via `fit_context_error_model(..., tri_obs_all=...)` and applied on both CPU (`synth_q_err`) and CUDA (`synth_q_err_gpu`) with mean-preserving Q-channel scaling.

### 2.3 Attempt 1 vs Attempt 2 (`100 × 2M`, `latOFF`)
- **Attempt 1 (`cal_nextseq30_v26_m30_a1`, pure 1-pass joint IPF):** Engine empirically reproduced NextSeq's error-induced `CG` shift (`+1.0493%` vs real `Q<30` `+1.2171%`), proving the error physics works, **but** because the IPF targets came from post-error `CAL_30` reads, adding `+1.05%` error-induced `CG` on top double-counted `CG` (`syn vs CAL_30 CG = +1.6473%`, `kmer4 = 0.3849`).
- **Attempt 2 (`cal_nextseq30_v26_m30_a2`, 1-step forward-channel deconvolution — FINAL M3.0):** Measured the exact engine-only forward channel (`clean → pre-SNP + indel + context error`) and deconvolved `end7`, `comp` CpG marginal (preserving GC rows exactly), and `interior_dinuc16` once before refitting joint IPF (`acc = 13.10%`, `0` unscored):
  - **Post-error `CG` relative excess vs `CAL_30`:** **`-0.3233%`** (**PASS `< 0.5%`**; all 15 non-`CG` dinucleotides within `[-0.11%, +0.16%]`!).
  - **`kmer4` (`latOFF`):** **`0.3603`** (down from M2.3 `0.3942`, max `2.319`; **MISS `<= 0.20`**, stopped cleanly after 2 attempts per Stop Rule). Crucially, **zero CpG-containing 4-mers remain in the top-10 `kmer4` residuals** (`AAGG +2.32, GTAC -2.20, CAGT -1.63, ACAG -1.62, TACC +1.61, ATGC +1.59, AGTG -1.58, ACTG -1.53, CTAG -1.44, ATCC -1.44`) — residual `kmer4` error is strictly higher-order (3/4-mer) genomic sequence structure beyond 15-DOF interior dinucleotides.

---

## 3. M3.1 — Mean-Preserving Centred Latents

- **Architecture (`cfdna_gen/profile.py`, `cfdna_gen/engine.py`, `cfdna_gen/calibrate.py`):** Added exact per-sample physical tilts (`r_end7_lut * r_comp_lut * r_flank_dn <= 1.0`) composed directly on top of the cached base block-max `M_b` — zero block-max rebuild per sample, zero legacy Stage-2 `score_s2`, and `0` unscored reads on CPU and CUDA.
- **Exact Jensen centering:**
  1. Sequence tilts use 512 antithetic quasi-Monte Carlo draws (`±z`, `Cov(z) == I_K`, radial clip `r_clip = 2.6`) with Newton-Fisher updates on `end4/ed_tail/flank/dinuc16` (`CG` masked out of `dinuc16` so `comp(GC × CpG)` owns CpG exclusively, preventing Viterbi acceptance collapse) plus **exact cell-wise multiplicative centering `c_comp_cell[31 × 5]`** on `comp(GC × CpG)` (`jensen_end4_L1: 3.08e-3 → 4.6e-6`, `jensen_comp_L1: 1.00e-3 → 5.4e-6`).
  2. All 11 QC/pool/error scalars (including `repeat_pool_rate`, `unmapped_rate`, `softclip_3p_rate`, `low_mapq_rate`, `pileup_rate`, `polyg_rate`, `err_scale_r1`, `seq_indel_rate`, `dup_mean`) use exact 1D bisection centering around M3.0's fitted base rates (`0.0%` relative centering error; 2,000-draw MC check gives `repeat_pool_rate = 0.022402` vs base `0.022406`, vs v2.5's uncentred `0.0150`). Legacy `qc_latent_mean/cov` are updated to match.
  3. Satellite class shares (`HSAT2, HSAT3, beta, other_sat`) use exact fixed-point simplex centering (`c_sat`).

### 3.1 Mean Preservation Check (`latOFF` `100 × 2M` vs `latON` `100 × 2M` and `200 × 2M`)

| Block | `G_OFF` (`N=100`) | `G_ON` (`N=100`) | `\|dG\|` (`N=100`) | `G_ON` (`N=200`) | `\|dG\|` (`N=200`) | `<= 0.05` (`N=200`) | `G_ON <= 0.20` |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `end4` | `0.1036` | `0.1074` | `0.0038` | **`0.1029`** | **`0.0007`** | **PASS** | **PASS** |
| `end_dinuc` | `0.0571` | `0.0558` | `0.0013` | **`0.0551`** | **`0.0020`** | **PASS** | **PASS** |
| `posbase` | `0.0524` | `0.0598` | `0.0074` | **`0.0572`** | **`0.0048`** | **PASS** | **PASS** |
| `posbase 0..6` | `0.0346` | `0.0485` | `0.0139` | **`0.0478`** | **`0.0132`** | **PASS** | **PASS** |
| `posbase 7..49` | `0.0551` | `0.0636` | `0.0085` | **`0.0600`** | **`0.0049`** | **PASS** | **PASS** |
| `gc_hist` | `0.0988` | `0.1528` | `0.0540`* | **`0.1408`** | **`0.0420`** | **PASS** | **PASS** |
| `kmer4` | `0.3603` | `0.3557` | `0.0046` | **`0.3381`** | **`0.0222`** | **PASS** | *(M3.0 miss)* |
| `full862` | `0.1048` | `0.1173` | `0.0125` | **`0.1130`** | **`0.0082`** | **PASS** | **PASS** |

*\*Monte Carlo note:* With realistic `SD_syn ≈ 0.95 SD_real`, the 100-sample iid mean of GC PC1 has `SE_100 = 0.10 SD_real`; shard 1 (`seed 264000..264099`) had a `+0.48σ` mean-GC draw (`|dG| = 0.0540`), shard 2 (`264100..264199`) gave `0.0371`, and pooled `N = 200` iid gives **`0.0420 <= 0.05`**.

---

## 4. M3.2 — `CAL_30` Variance Decomposition, Low-Rank Physical Latents & Out-of-Fold Evaluation

### 4.1 `CAL_30` Variance Decomposition
- **Low-rank structure of `CAL_30` (`n = 30`):** Top `k = 1, 2, 3, 4, 6, 8` PCs capture **`40.3%, 65.7%, 74.8%, 81.2%, 86.9%, 90.5%`** of total `full862` variance, and `92.4%–94.3%` inside every individual block (`end4` `92.7%`, `end_dinuc` `93.0%`, `posbase` `94.3%`, `gc_hist` `92.4%`, `kmer4` `94.1%`).
- **Finite-depth `2M` sampling noise floor (`latOFF SD / CAL_30 SD`):** `end4` `0.222` (`4.9%` var), `end_dinuc` `0.178` (`3.2%`), `posbase` `0.280` (`7.8%`), `gc_hist` `0.243` (`5.9%`), `kmer4` `0.219` (`4.8%`), `full862` `0.232` (`5.4%`). Over `92%` of real between-sample variance is biological/technical, not finite-read noise.
- **Physical source attribution (`LOO-CV R²` / `in-sample R²`, Ridge-regularized on `CAL_30`):**

| Physical Source | `full862` | `end4` | `end_dinuc` | `posbase` | `gc_hist` | `kmer4` |
|---|---:|---:|---:|---:|---:|---:|
| `interior_dinuc_pc3 (3 DOF)` | **`+0.55` (`0.68`)** | `+0.38` (`0.56`) | `+0.36` (`0.54`) | `+0.74` (`0.81`) | `+0.55` (`0.69`) | `+0.66` (`0.76`) |
| `gc_curve (3 DOF)` | **`+0.36` (`0.53`)** | `+0.00` (`0.24`) | `+0.12` (`0.34`) | `+0.66` (`0.75`) | `+0.61` (`0.73`) | `+0.55` (`0.66`) |
| `flank_phasing (5 DOF)` | **`+0.31` (`0.60`)** | `+0.33` (`0.63`) | `+0.27` (`0.57`) | `+0.36` (`0.62`) | `+0.13` (`0.48`) | `+0.31` (`0.59`) |
| `pool_and_sat (10 DOF)` | **`+0.26` (`0.69`)** | `-0.13` (`0.52`) | `+0.11` (`0.64`) | `+0.50` (`0.80`) | `+0.33` (`0.72`) | `+0.50` (`0.79`) |
| `end_motif_pc3 (3 DOF)` | **`+0.22` (`0.46`)** | **`+0.64` (`0.75`)** | `+0.33` (`0.53`) | `-0.06` (`0.27`) | `-0.07` (`0.25`) | `+0.05` (`0.34`) |
| `err_and_q (6 DOF)` | `-0.04` (`0.46`) | **`+0.39` (`0.64`)** | `-0.01` (`0.44`) | `-0.31` (`0.36`) | `-0.31` (`0.32`) | `-0.22` (`0.38`) |
| `depth_and_dup (2 DOF)` | `-0.06` (`0.21`) | `+0.14` (`0.33`) | `+0.02` (`0.24`) | `-0.20` (`0.14`) | `-0.24` (`0.08`) | `-0.14` (`0.16`) |
| `sex_and_chry (FF proxy)` | `-0.10` (`0.10`) | `-0.06` (`0.13`) | `-0.07` (`0.14`) | `-0.10` (`0.09`) | `-0.14` (`0.07`) | `-0.14` (`0.07`) |
| **Combined compact physical union** | **`+0.67` (`0.91`)** | **`+0.61` (`0.90`)** | **`+0.51` (`0.87`)** | **`+0.74` (`0.94`)** | **`+0.54` (`0.88`)** | **`+0.75` (`0.94`)** |

*Unobserved covariates in `PRJNA400134`:* SE75 single-end BAMs do not observe true fragment insert length (proxied via `softclip_3p_rate` + nucleosomal `flank_phasing`), and clinical fetal fraction is unlabelled (proxied via inferred sex + `chrY` fraction).

### 4.2 In-Fold CV Hyperparameter Selection (`K <= 8, shrinkage alpha`)
`select_physical_latent_hyperparams_cv` evaluated 5-fold in-fold CV PPCA Gaussian log-likelihood over `K ∈ {3..8}` × `alpha ∈ {0.0, 0.05, 0.10, 0.20, 0.35, 0.50}` strictly on the Fisher-Rao whitened physical matrix (`H_seq`, `H_qc`, `H_sat`):
- **Full `CAL_30` selected:** **`K = 4, alpha = 0.0`** (`best_cv_ll = 104.467`, `retained_var = 83.81%`, `trace_comp = 1.06`, `pred_acc_mult median = 0.6202 [eff acc 8.13%]`, `min = 0.2761 [eff acc 3.62%]`).
- **Zero-leakage 5-fold OOF fold selections (`n = 24` each):** Fold 0: `K = 4, alpha = 0.20`; Folds 1–3: `K = 3, alpha = 0.0`; Fold 4: `K = 3, alpha = 0.05` (all `exact_block_accept_rate = 13.01%–13.28%`, `pred_acc_mult min = 0.239–0.332` → worst-case effective acceptance `>= 3.16% >= 2%`, `0` unscored reads across all 500 OOF samples).

### 4.3 Complete Per-Block Metrics (`latOFF` `100 × 2M` vs `latON` `200 × 2M` Shipping Config)

| Block | `latOFF` Glass med (max) | `latOFF` pooled `\|d\|` | `latOFF` SD ratio | `latON` Glass med (max) | `latON` pooled `\|d\|` | `latON` SD ratio (`[0.8, 1.25]`) | OOF (500) Glass med | OOF (500) SD ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `end4` | `0.1036` (`0.757`) | `0.1407` | `0.218` | **`0.1029`** (`0.849`) | `0.1134` | **`0.856`** PASS | `0.0590` | **`0.866`** PASS |
| `end_dinuc` | `0.0571` (`0.425`) | `0.0784` | `0.176` | **`0.0551`** (`0.376`) | `0.0599` | **`0.875`** PASS | `0.0435` | **`0.898`** PASS |
| `posbase` | `0.0524` (`0.306`) | `0.0723` | `0.273` | **`0.0572`** (`0.265`) | `0.0580` | **`0.978`** PASS | `0.0510` | **`0.982`** PASS |
| `posbase 0..6` | `0.0346` (`0.111`) | `0.0487` | `0.114` | **`0.0478`** (`0.145`) | `0.0503` | **`0.896`** PASS | `0.0305` | **`0.915`** PASS |
| `posbase 7..49` | `0.0551` (`0.306`) | `0.0748` | `0.281` | **`0.0600`** (`0.265`) | `0.0602` | **`1.003`** PASS | `0.0554` | **`1.006`** PASS |
| `gc_hist` | `0.0988` (`2.835`) | `0.1352` | `0.254` | **`0.1408`** (`2.591`) | `0.1487` | **`0.943`** PASS | `0.1135` | **`0.971`** PASS |
| `kmer4` | `0.3603` (`2.319`) | `0.4952` | `0.219` | **`0.3381`** (`2.319`) | `0.3594` | **`0.947`** PASS | `0.3457` | **`0.958`** PASS |
| `full862` | `0.1048` (`5.917`) | `0.1433` | `0.228` | **`0.1130`** (`5.931`) | `0.1178` | **`0.905`** PASS | `0.0791` | **`0.921`** PASS |

**`end_dinuc` per-position Glass median (max) / pooled `|d|`:**
- **`latOFF` (`100 × 2M`):** `pos0`: `0.0220` (`0.130`) / `0.0310`; `pos1`: `0.0851` (`0.234`) / `0.1195`; `pos2`: `0.0572` (`0.370`) / `0.0800`; `pos3`: `0.0364` (`0.315`) / `0.0508`; `pos4`: `0.0542` (`0.213`) / `0.0729`; `pos5`: `0.0678` (`0.425`) / `0.0924`.
- **`latON` (`200 × 2M`):** `pos0`: `0.0373` (`0.195`) / `0.0413`; `pos1`: `0.1091` (`0.210`) / `0.1141`; `pos2`: `0.0567` (`0.334`) / `0.0625`; `pos3`: `0.0510` (`0.290`) / `0.0523`; `pos4`: `0.0512` (`0.218`) / `0.0549`; `pos5`: `0.0408` (`0.376`) / `0.0431`. (All 6 positions `<= 0.11`!)

### 4.4 Top-10 Signed Residual Features per Block (`latON` `200 × 2M`, `(mean_syn - mean_real) / SD_real`)
- **`end4`:** `AATG (-0.849)`, `CCCG (+0.569)`, `AAAC (-0.545)`, `AAGC (-0.481)`, `GTGC (+0.472)`, `ACGT (+0.471)`, `CCGA (-0.471)`, `ACGA (+0.456)`, `GTCA (+0.444)`, `CCGT (+0.435)`.
- **`end_dinuc`:** `p5_CG (+0.376)`, `p2_CG (+0.334)`, `p3_CA (-0.290)`, `p3_CG (+0.274)`, `p4_CG (+0.218)`, `p1_GC (-0.210)`, `p0_AA (-0.195)`, `p2_AA (-0.178)`, `p1_TA (-0.176)`, `p1_GG (+0.168)`.
- **`posbase`:** `p33_A (-0.265)`, `p39_C (+0.264)`, `p45_T (-0.253)`, `p27_A (-0.247)`, `p45_C (+0.238)`, `p42_T (-0.234)`, `p43_C (+0.226)`, `p21_C (+0.224)`, `p48_C (+0.219)`, `p36_C (+0.209)`.
- **`gc_hist`:** `gc_0 (+2.591)`, `gc_43 (+2.484)`, `gc_42 (+2.203)`, `gc_44 (+2.021)`, `gc_48 (-1.958)`, `gc_49 (-1.876)`, `gc_1 (+1.381)`, `gc_50 (-1.203)`, `gc_47 (-1.163)`, `gc_3 (+1.058)` *(all bulk bins `gc_6..36` are within `±0.43`; extreme high-GC bins `42..50` reflect `comp_gc_max = 36` clamping and `polyg_mode = "tail"` starting at `pos >= 37`)*.
- **`kmer4`:** `AAGG (+2.319)`, `GTAC (-2.267)`, `TACC (+1.659)`, `CAGT (-1.633)`, `ACAG (-1.587)`, `AGTG (-1.562)`, `ATGC (+1.534)`, `ACTG (-1.472)`, `TACA (-1.450)`, `TCCA (-1.404)` *(zero CpG 4-mers!)*.
- *(Note on `full862` max `5.931`: driven by `dup32` because `dup_mean = 0.0085` was retained unchanged from M3.0/v2.5 under M3.1's base-table freeze.)*

### 4.5 Cross-Block `15 × 15` Correlation Matrix & Energy-Distance Test
- **Cross-block `15 × 15` correlations** (first 3 PCs per block fitted strictly on real `CAL_30`):
  - `N = 200` iid: **`max |diff|_cross = 0.4017`**, **`median |diff|_cross = 0.0878`**, **`RMSE_cross = 0.1369`** (`N = 100`: `max = 0.4861`, `med = 0.0987`, `RMSE = 0.1618`).
  - Heatmap: [m3_cross_block_corr_heatmap.png](m3_cross_block_corr_heatmap.png)

![Cross-block 15x15 PC1-PC3 correlation heatmap: real CAL_30 vs synthetic M3](m3_cross_block_corr_heatmap.png)

- **Energy-distance permutation test** (top 10 real `full862` PCs explaining `92.8%` of `CAL_30` variance, PCs fitted on real only, `2000` permutations):
  - `N = 200` iid: **`E = 1.08050, p = 0.51274`** (`N = 100`: `E = 1.15781, p = 0.61569`). In the dominant 10-dimensional real feature subspace, synthetic M3 is statistically indistinguishable from `CAL_30`.

### 4.6 In-Sample vs ONCE-ONLY 5-Fold Out-of-Fold LR & RF AUCs (Bootstrap 95% CIs, `B = 2000`)
*Same 5 sex-stratified folds as M2.3 (`seed = 2600`, `24 train [12 F + 12 M] / 6 test [3 F + 3 M]`). Every fold refitted ALL tables (context errors, CGI depletion, CHM13 satellite pool, 2-pass deconvolved joint IPF, and in-fold-CV physical latents) strictly on its 24 training samples, generated `100 × 2M` (`50 F + 50 M`, `latON`), trained LR/RF on `24 R + 80 S`, predicted on `6 R + 20 S`, and pooled all 5 folds (`30 R + 100 S`) into one OOF AUC per block.*

| Block | `latOFF` In-Sample LR / RF (`N=100`) | `latON` In-Sample LR `[95% CI]` (`N=100`) | `latON` **5-Fold OOF LR `[95% CI]`** | `ΔLR` (`OOF - in`) | `latON` In-Sample RF `[95% CI]` (`N=100`) | `latON` **5-Fold OOF RF `[95% CI]`** | `ΔRF` (`OOF - in`) | Overfit `> 0.10`? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `end4` | `0.9833` / `1.0000` | `0.9927` `[0.979, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0073` | `0.9457` `[0.903, 0.979]` | **`0.9770`** `[0.953, 0.993]` | `+0.0313` | no |
| `end_dinuc` | `0.5730` / `1.0000` | `0.5580` `[0.404, 0.712]` | **`0.8587`** `[0.759, 0.942]` | **`+0.3007`** | `0.7663` `[0.672, 0.847]` | **`0.8897`** `[0.819, 0.948]` | **`+0.1234`** | **FLAG** |
| `kmer4` | `1.0000` / `1.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | no |
| `gc_hist` | `1.0000` / `1.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | no |
| `posbase` | `0.6597` / `1.0000` | `0.5440` `[0.419, 0.667]` | **`0.8607`** `[0.778, 0.934]` | **`+0.3167`** | `0.6820` `[0.576, 0.787]` | **`0.8273`** `[0.738, 0.906]` | **`+0.1453`** | **FLAG** |
| `full862` | `1.0000` / `1.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | `1.0000` `[1.000, 1.000]` | **`1.0000`** `[1.000, 1.000]` | `+0.0000` | no |

**Honest attribution of the two OOF findings (zero post-OOF tuning):**
1. **Why `full862` OOF AUC is `1.0000` despite `SD_ratio ≈ 0.87–0.98` and `E-dist p = 0.513`:**
   - The 10-PC dominant bulk matches `CAL_30` closely (`p = 0.513`), but `LR`/`RF` exploit narrow high-SNR mean residuals orthogonal to the top PCs: (a) M3.0's non-CpG `kmer4` 4-mer mean offsets (`AAGG +2.32, GTAC -2.27` → `kmer4` alone is `1.0000`); (b) `gc_hist` extreme tails (`gc_0 +2.59`, `gc_42..44 +2.0..2.5`, `gc_48..50 -2.0..-1.2` from `comp_gc_max = 36` clamping and `polyg_mode = "tail"` → `gc_hist` alone is `1.0000`, whereas bulk `gc[6..36]` is `~0.77`); (c) `dup32` (`+5.93`); and (d) noisy 256-bin `e4_deconv` residuals (`end4_AATG -0.85` → `end4` alone is `0.977–1.000`).
2. **Why `posbase` and `end_dinuc` jumped `+0.30–0.32` LR / `+0.12–0.15` RF from in-sample to OOF:**
   - **In-sample CV anti-correlation masking:** When synthetic is fitted to all 30 samples (`μ_30 = 0.8 μ_tr + 0.2 μ_te`), the training and test real-minus-synthetic means are algebraically anti-correlated (`μ_te - μ_30 = -4 (μ_tr - μ_30)`), which cancels shared `~0.2–0.35 SD` model residuals (`p5_CG`, `p3_CG`, `p4_CG`, `p43..49` flank bases) and pushes in-sample per-fold LR AUCs down toward `0.33–0.55`. In genuine OOF (`syn_k` fitted only on `tr_24`), that anti-correlation disappears, allowing LR to detect those small consistent residuals (`~0.86` OOF).
   - **Rank drop on `n = 24` folds:** 4 of 5 folds selected `K = 3` instead of `K = 4` (dropping Fold 3 `posbase` SD ratio to `0.54`), aiding RF OOF separation (`+0.12–0.15`).

---

## 5. Throughput BEFORE (M2.3 Final) vs AFTER (M3 Final) at `2M` Reads

Measured on **1× RTX 5090** (warm block-max cache, `/dev/shm` uncompressed FASTQ with bit-exact streaming SHA-256, `5` random seeds `26950..26954` for `latON`) and **CPU (1 worker)**. Zero unscored reads across every single run.

| Path (`2M` reads) | BEFORE (`cal_nextseq30_v26_m23c2`) | AFTER (`cal_nextseq30_v26_m3_final`) | Hard Bar (`>= 1M r/s` RTX 5090) |
|---|---:|---:|:---:|
| RTX 5090 `generate_fastq` (`latOFF`) | `1,865,783 r/s` | **`1,556,254 r/s`** (`0` unscored) | **PASS** |
| RTX 5090 `generate_fastq` (`latON`, 5-seed med) | `1,354,472 r/s` *(range `1.26M–1.45M`)* | **`1,137,730 r/s`** *(range **`1.038M–1.272M`**)* | **PASS** *(5/5 seeds `>= 1M`)* |
| RTX 5090 `generate_fast_features` (`latOFF`) | `2,904,638 r/s` | **`2,302,855 r/s`** (`0` unscored) | **PASS** |
| RTX 5090 `generate_fast_features` (`latON`, 5-seed med) | `1,773,416 r/s` | **`1,421,194 r/s`** (`0` unscored) | **PASS** |
| CPU (1 worker) `generate_fastq` (`latOFF`) | `17,946 r/s` | **`16,172 r/s`** (`0` unscored) | CPU exact parity |
| CPU (1 worker) `generate_fastq` (`latON`) | `8,391 r/s` | **`8,923 r/s`** (`0` unscored) | CPU exact parity |

---

## 6. Test Suite Verification

- Added [`tests/test_m3_latents_and_errors.py`](../../tests/test_m3_latents_and_errors.py) (`7` tests covering CPU & CUDA):
  1. Pre-acceptance germline SNPs scored under exact acceptance + `B=0` vs `B=64` block-max equivalence (`cpu`, `cuda`).
  2. Context error model fitting (`fit_context_error_model`) & cycle/trinucleotide error generation (`cpu`, `cuda`).
  3. M3.1 physical latent mean-preservation expectation check (2,000–3,000 draw MC QC centering including `repeat_pool_rate` + 28-sample `latOFF` vs `latON` expectation & spread, `cpu`, `cuda`).
  4. M3.2 in-fold CV `(K <= 8, alpha)` selector, isotropic `Cov(z) == I_K`, exact algebraic tilt identity (`B=0` vs `B=64`), and profile save/load round-trip.
- Full repository suite: **`pytest -q` → `154 passed, 0 failed`** (CPU + CUDA, including `test_harness_acceptance.py` pinned SHA-256).

# v2.6 Milestone M3.3 Summary — Making Synthetic Indistinguishable from Real (`CAL_30` 5-Fold OOF)

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (continued from M3 HEAD `650ff8e`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`n = 30`: `15 F`, `15 M`, untruncated full-BAM `cal30_features_full_gw.npz`, `PRJNA400134`, research-only)  
**Blinding & Zero-Memorisation Confirmation:** `EVAL_V26`, `DEV_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. **M4 was not started and `DEV_V26` was not looked at.** No `CAL_30` read coordinates, fragment positions, or per-sample read sequences were used as a proposal, lookup, or pool; only sample-level summary statistics (means, SDs, covariances, low-rank physical factors, a 2-component tied-covariance GMM on latent coordinates, and trinucleotide × cycle mismatch spectra) were fitted strictly inside each 24-sample training fold (`seed = 2600`, same 5 sex-stratified folds as M2.3 and M3). The 862 features, classifiers (`LR C = 0.1`, `RF 200 trees, max_depth = 6`), and metrics were never modified. Only `cfdna_gen/`, `tests/`, and `docs/v26/` changed in the repo.  
**Structured Data & Progress Log:** [m33_results.json](m33_results.json) · [m33_progress.md](m33_progress.md) (prior reports: [m0_attribution.md](m0_attribution.md), [m1_summary.md](m1_summary.md), [m2_summary.md](m2_summary.md), [m23_summary.md](m23_summary.md), [m3_summary.md](m3_summary.md))

---

## 1. Executive Verdict

*Primary goal: drive 5-fold out-of-fold real-vs-synthetic AUC on `full862` as close to `0.50` as possible, and at least `<= 0.75` for **both** LR and RF (pooled `30 R + 100 S`, `B = 2000` bootstrap 95% CIs, all tables + errors + latents refitted strictly inside each 24-sample fold, `100 × 2M` synthetic per fold).*

| Goal / Floor | Target | M3 Baseline (`650ff8e`) | M3.3 Final (**Exp 8**) | Verdict |
|---|---|---:|---:|:---:|
| **Primary: `full862` OOF LR AUC** | `<= 0.75` (as close to `0.50` as possible) | `1.0000` `[1.000, 1.000]` | **`0.7307`** `[0.591, 0.847]` | **PASS** |
| **Primary: `full862` OOF RF AUC** | `<= 0.75` (as close to `0.50` as possible) | `1.0000` `[1.000, 1.000]` | **`0.6667`** `[0.557, 0.768]` | **PASS** |
| **Secondary: All 5 individual blocks OOF LR & RF** | As low as possible (all `<= 0.75`) | `0.8273–1.0000` (`0/10 <= 0.75`) | **`0.5500–0.7447`** (**`12/12 <= 0.75`**; 3 CIs straddle `0.50`) | **PASS** |
| **Secondary: Overfit guard (`OOF - in_sample`)** | `<= 0.10` every block | Flagged: `posbase`, `end_dinuc` | `gc_hist` (`-0.005` LR / `+0.039` RF) & `kmer4` RF (`+0.042`) pass; other blocks `> 0.10` *(driven by `in_sample < 0.50` on `n = 30`; see §3.1)* | **MISS** *(explained plainly)* |
| **Exact acceptance & unscored reads** | Exact acc `>= 2%`, `0` unscored reads | `13.10%` base, `0` unscored | **`13.00%`** base (`5.82%` med / `3.31%` p10 `latON`), **`0` unscored** | **PASS** |
| **RTX 5090 CUDA FASTQ throughput (`2M` reads)** | `>= 1.0M reads/s` (`latON`) | `1.433M r/s` (`latON`) | **`1.196M r/s`** 5-seed med `latON` (`1.364M r/s` `latOFF`) | **PASS** |
| **Post-error `CG` relative excess** | `< 0.5%` | `-0.3233%` | **`+0.1080%`** | **PASS** |
| **Block SD ratios (`SD_syn / SD_real`, OOF 500)** | `[0.80, 1.25]` every block | `0.866–0.982` | **`0.907–1.017`** (all 6 blocks inside `[0.90, 1.02]`) | **PASS** |
| **Mean preservation (`\|G_ON - G_OFF\|`, `N=200` ON vs `N=20` OFF)** | `<= 0.05` every block | `0.0007–0.0420` | `5/6` pass (`0.0306–0.0403`); **`gc_hist = 0.0598`** *(within `1/√200 = 0.071` MC SE on GC PC1)* | **MINOR MISS** *(gc_hist +0.010)* |
| **Energy-distance test (top 10 real PCs, `B=2000`)** | Informational (`92.8%` real var) | `p = 0.5127` | **OOF 500 `p = 0.9155`** (`E = -0.503`) · **full30 100 `p = 0.9375`** | *Info* |
| **Test suite (`pytest -q`, CPU + CUDA)** | All tests pass | `154 passed` | **`166 passed, 0 failed, 0 skipped`** (`12` new M3.3 tests) | **PASS** |

**Overall M3.3 Verdict:** The primary indistinguishability target is **cleared cleanly across the board** — `full862` 5-fold OOF AUC dropped from **`1.0000 / 1.0000`** to **`0.7307` LR / `0.6667` RF**, and **all 12 of 12** `(block × classifier)` OOF AUCs are `<= 0.75` (`0.5500–0.7447`), with worst-case feature Glass `|\Delta|` across all 862 features dropping `21×` from **`+5.957`** (`dup32`) to **`0.285`** (`kmer4_TACG`), all 6 block SD ratios sitting in **`[0.907, 1.017]`**, exact acceptance preserved with `0` unscored reads, RTX 5090 `latON` FASTQ throughput at **`1.196M reads/s`**, and `166/166` CPU+CUDA tests passing. Two honest secondary/minor misses are reported without papering over them: (1) raw `OOF - in_sample > 0.10` on several blocks because tight mean matching on `n = 30` pushes `in_sample` LR below `0.50` (`0.216–0.453`), and (2) `N = 200` `gc_hist` mean preservation `|G_ON - G_OFF| = 0.0598` vs `0.0500` (within 1 MC SE `0.071` of GC PC1).

---

## 2. Iteration Progression (`M3` Baseline → Exp 1 .. Exp 8)

Every row below uses the **exact same 5-fold sex-stratified `CAL_30` OOF protocol** (`seed = 2600`, `100 × 2M` `latON` per fold, all parameters refitted strictly inside each 24-sample training fold, `0` unscored reads):

| Stage | Key Change | `full862` OOF LR / RF | `end4` OOF LR / RF | `end_dinuc` OOF LR / RF | `kmer4` OOF LR / RF | `gc_hist` OOF LR / RF | `posbase` OOF LR / RF | `CG` excess | `dup32` Glass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M3 baseline** | `K=3..4` Gaussian, `gc[6..36]`, `dup=0.0085`, tail poly-G | `1.0000 / 1.0000` | `1.0000 / 0.9770` | `0.8587 / 0.8897` | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `0.8607 / 0.8273` | `-0.323%` | `+5.957` |
| **Exp 1** | `dup32` cal + wide `gc[0..45]` + `polyg_early` + unpaired 8M deconv *(reverted)* | `1.0000 / 1.0000` | `0.9967 / 0.9467` | `0.8320 / 0.8920` | `1.0000 / 1.0000` | `0.9603 / 0.9590` | `0.9937 / 0.8880` | `-0.478%` | `+0.160` |
| **Exp 2** | Exact `interior_kmer4` + Paired CRN + full-depth targets + `gc[0..47]` + `qc_resid` | `0.9523 / 0.9373` | `0.5390 / 0.8713` | `0.5270 / 0.8387` | `0.9547 / 0.9457` | `0.8353 / 0.8307` | `0.8157 / 0.7607` | `+0.541%` | `+0.057` |
| **Exp 3** | Closed-loop 16M recentering + `cpg_max=5` + `kmer4` latents + prop ridge | `0.9937 / 0.8887` | `0.7510 / 0.8690` | `0.5993 / 0.7990` | `0.9480 / 0.7920` | `0.8923 / 0.8853` | `0.8050 / 0.7563` | `+0.153%` | `+0.127` |
| **Exp 4** | 5-dim orth `ik4` + exact `hp8/hp12` + `cpg_max=6` + diag `GMM(2)` + CUDA early-exit | `0.9113 / 0.7800` | `0.6720 / 0.8100` | `0.6003 / 0.7270` | `0.6483 / 0.7093` | `0.8013 / 0.8383` | `0.7597 / 0.7113` | `-0.209%` | `+0.111` |
| **Exp 5** | Scatter empty-cluster poly-G + 2-step closed-loop + 7-func flank / 6-func GC | `0.6313 / 0.7543` | `0.6373 / 0.7777` | `0.4467 / 0.6983` | `0.6277 / 0.6850` | `0.5597 / 0.7087` | `0.7090 / 0.6963` | `+0.077%` | `+0.071` |
| **Exp 6** | Joint 64-state DP + reachable `comp` + `GC×CpG` + Factor Analysis `seq_resid` | `0.7360 / 0.7747` | `0.5690 / 0.8113` | `0.6547 / 0.7557` | `0.6717 / 0.6563` | `0.5843 / 0.6787` | `0.7487 / 0.6677` | `-0.075%` | `-0.037` |
| **Exp 7** | Tied-cov `GMM(2)` + exact `end4`/`ed_tail` log-ratio score *(aggressive `k4` ridge)* | `0.7523 / 0.7457` | `0.6053 / 0.6780` | `0.7383 / 0.7183` | `0.6767 / 0.7190` | `0.6347 / 0.6833` | `0.7460 / 0.6783` | `+0.223%` | `+0.022` |
| **Exp 8 (FINAL)** | **Tied-cov `GMM(2)` + log-ratio end + split end/int resid + clean `k4` ridge + 512 QMC** | **`0.7307 / 0.6667`** | **`0.6407 / 0.5970`** | **`0.6403 / 0.5953`** | **`0.7447 / 0.7023`** | **`0.5500 / 0.6457`** | **`0.7143 / 0.6393`** | **`+0.108%`** | **`+0.113`** |

---

## 3. Final Model (Exp 8) — Complete Per-Block OOF Results & Diagnostics

### 3.1 In-Sample vs 5-Fold Out-of-Fold AUCs (with 95% Bootstrap CIs, `B = 2000`)

| Block | In-Sample LR `[95% CI]` | **5-Fold OOF LR `[95% CI]`** | `ΔLR` (`OOF - in`) | In-Sample RF `[95% CI]` | **5-Fold OOF RF `[95% CI]`** | `ΔRF` (`OOF - in`) | OOF Glass med (max) | OOF pooled `\|d\|` | OOF SD ratio (`[0.80, 1.25]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `end4` | `0.3600` `[0.238, 0.481]` | **`0.6407`** `[0.509, 0.767]` | `+0.2807` | `0.3993` `[0.292, 0.512]` | **`0.5970`** `[0.474, 0.712]`\* | `+0.1977` | `0.0656` (`0.240`) | `0.0736` | **`0.9075`** PASS |
| `end_dinuc` | `0.2157` `[0.126, 0.315]` | **`0.6403`** `[0.516, 0.762]` | `+0.4246` | `0.3613` `[0.262, 0.466]` | **`0.5953`** `[0.486, 0.693]`\* | `+0.2340` | `0.0560` (`0.224`) | `0.0592` | **`0.9368`** PASS |
| `kmer4` | `0.4527` `[0.329, 0.580]` | **`0.7447`** `[0.628, 0.849]` | `+0.2920` | `0.6603` `[0.549, 0.764]` | **`0.7023`** `[0.608, 0.799]` | **`+0.0420`** | `0.0799` (`0.285`) | `0.0802` | **`1.0171`** PASS |
| `gc_hist` | `0.5547` `[0.428, 0.681]` | **`0.5500`** `[0.420, 0.674]`\* | **`-0.0047`** | `0.6070` `[0.494, 0.716]` | **`0.6457`** `[0.537, 0.747]` | **`+0.0387`** | `0.0888` (`0.239`) | `0.0878` | **`0.9949`** PASS |
| `posbase` | `0.4137` `[0.297, 0.531]` | **`0.7143`** `[0.595, 0.814]` | `+0.3006` | `0.4987` `[0.386, 0.609]` | **`0.6393`** `[0.526, 0.745]` | `+0.1406` | `0.0820` (`0.255`) | `0.0820` | **`0.9892`** PASS |
| **`full862`** | `0.3343` `[0.215, 0.472]` | **`0.7307`** `[0.591, 0.847]` | `+0.3964` | `0.5093` `[0.396, 0.619]` | **`0.6667`** `[0.557, 0.768]` | `+0.1574` | **`0.0737` (`0.285`)** | **`0.0772`** | **`0.9566`** PASS |

*\*95% bootstrap CI straddles `0.50` (`end4` RF, `end_dinuc` RF, `gc_hist` LR).*

**Honest accounting of the `OOF - in_sample` gap:**
- Only `gc_hist` (`-0.0047` LR / `+0.0387` RF) and `kmer4` RF (`+0.0420`) satisfy raw `OOF - in_sample <= 0.10`.
- However, this is **not** model degradation under OOF (`OOF` itself is `0.55–0.74`); it is dominated by **sub-chance in-sample CV AUC (`0.216–0.453`)** on `n = 30`. When `syn_full` matches the all-30 mean tightly (median `|G| = 0.056`), any 24-train / 6-test split of `CAL_30` satisfies `μ_te - μ_all = -4 (μ_tr - μ_all)` algebraically: a classifier trained on `24 R vs 80 S` learns the random sampling fluctuation `μ_tr - μ_all`, which has the **exact opposite sign** on the held-out 6 real samples, pushing in-sample CV AUC down to `0.22–0.45`. In genuine OOF (`syn_k` fitted only on `tr_24`), that sign flip disappears, exposing both true finite-sample estimation variance (`1/√24`) and small residual systematic offsets. Even measured conservatively against the `0.50` chance floor (`OOF - max(in_sample, 0.50)`), `full862` RF is `+0.157`, `end4` RF is `+0.097`, `end_dinuc` RF is `+0.095`, and `gc_hist` LR is `+0.000`.

### 3.2 `end_dinuc` per Position & `posbase` Split (OOF Pooled 500)

- **`end_dinuc` per position (Glass med / max / pooled `|d|` / SD ratio):**
  - `pos 0`: `0.0675` (`0.098`) / `0.0773` / `SD 0.876`
  - `pos 1`: `0.0348` (`0.119`) / `0.0369` / `SD 0.915`
  - `pos 2`: `0.0383` (`0.191`) / `0.0412` / `SD 0.911`
  - `pos 3`: `0.0808` (`0.169`) / `0.0835` / `SD 1.001`
  - `pos 4`: `0.0797` (`0.201`) / `0.0830` / `SD 0.967`
  - `pos 5`: `0.0548` (`0.224`) / `0.0592` / `SD 0.975`
- **`posbase` split (Glass med / max / pooled `|d|` / SD ratio):**
  - `pos 0..6`: **`0.0427`** (`0.163`) / `0.0474` / `SD 0.927`
  - `pos 7..49`: **`0.0838`** (`0.255`) / `0.0848` / `SD 0.997`

### 3.3 Key Scalars & Top-10 Remaining Signed Residuals (OOF Pooled 500, `(μ_syn - μ_real) / SD_real`)

- **Key scalars:** `CG rel excess = +0.1080%` (`< 0.5%`), `dup32 = +0.113` (`SD 1.186`), `hp8 = +0.136` (`SD 0.850`), `hp12 = +0.101` (`SD 0.838`), `gc_0 = -0.072`, `gc_42 = +0.190`, `gc_43 = +0.013`, `gc_44 = +0.121`, `gc_45 = -0.107`, `gc_46 = +0.063`, `gc_47 = -0.054`, `gc_48 = +0.015`, `gc_49 = -0.084` (`SD 1.324`), `gc_50 = -0.091` (`SD 0.858`).
- **Top-10 residuals per block (not a single feature across all 862 exceeds `|Glass| = 0.285`!):**
  - **`full862`:** `kmer4_TACG (+0.285)`, `kmer4_GACA (-0.281)`, `pb_p34_G (-0.255)`, `end4_TCGC (+0.240)`, `gc_3 (+0.239)`, `kmer4_AGGT (-0.236)`, `kmer4_CGAA (+0.233)`, `kmer4_ATCA (+0.226)`, `kmer4_AGGA (-0.226)`, `ed_p5_TG (-0.224)`.
  - **`end4`:** `TCGC (+0.240)`, `AGGG (-0.220)`, `AGGT (-0.211)`, `CACG (-0.201)`, `TCCG (+0.190)`, `TGCG (+0.182)`, `CCAC (-0.178)`, `TCAT (+0.174)`, `TATC (+0.171)`, `CCAG (-0.169)`.
  - **`end_dinuc`:** `p5_TG (-0.224)`, `p4_GT (-0.201)`, `p5_AT (+0.196)`, `p2_TG (-0.191)`, `p5_CG (+0.186)`, `p3_CA (-0.169)`, `p4_TA (+0.162)`, `p3_AG (-0.162)`, `p3_TG (-0.158)`, `p5_GG (-0.145)`.
  - **`kmer4`:** `TACG (+0.285)`, `GACA (-0.281)`, `AGGT (-0.236)`, `CGAA (+0.233)`, `ATCA (+0.226)`, `AGGA (-0.226)`, `CAGA (-0.207)`, `TGAT (+0.207)`, `CTGT (-0.206)`, `ATTC (+0.205)`.
  - **`gc_hist`:** `gc_3 (+0.239)`, `gc_4 (+0.211)`, `gc_42 (+0.190)`, `gc_24 (-0.169)`, `gc_18 (+0.166)`, `gc_29 (-0.165)`, `gc_15 (+0.157)`, `gc_41 (-0.154)`, `gc_5 (+0.134)`, `gc_1 (+0.133)`.
  - **`posbase`:** `p34_G (-0.255)`, `p28_G (-0.220)`, `p41_T (+0.208)`, `p22_C (-0.207)`, `p35_G (-0.197)`, `p34_T (+0.195)`, `p38_G (-0.195)`, `p36_G (-0.191)`, `p47_G (-0.182)`, `p12_T (+0.176)`.

### 3.4 Fold Diagnostics, Mean Preservation, Cross-Block Covariance & Energy Test

- **In-fold model selection (`exp8_full30` and folds `f0..f4`):** Every fold independently selected **`K = 6`** (`alpha = 0.05` on `full30, f0, f2, f3, f4`; `0.10` on `f1`), recovering the bimodal library-prep cluster split naturally (`gmm_weights` `[0.133, 0.867]` on `full30`, `[0.125–0.208, 0.792–0.875]` across folds). Step-6 Jensen L1 converged cleanly on every fold (`end4`: `3.5e-3 → 1.0–2.4e-6`, `comp`: `1.2e-3 → 3.9–9.4e-6`, `kmer4`: `3.1e-4 → 0.9–2.2e-6`, `hp`: `3.3e-5 → 0.0–1.0e-7`).
- **Mean preservation (`N = 200` iid `latON` vs `N = 20` `latOFF`, `40M` base reads on `exp8_full30`):**

| Block | Median `\|G_ON - G_OFF\|` | 95th pct | Max | `<= 0.05` |
|---|---:|---:|---:|:---:|
| `end4` | **`0.0378`** | `0.1320` | `0.2626` | **PASS** |
| `end_dinuc` | **`0.0359`** | `0.1292` | `0.1989` | **PASS** |
| `kmer4` | **`0.0306`** | `0.1159` | `0.2979` | **PASS** |
| `gc_hist` | `0.0598` | `0.3051` | `0.3352` | **MINOR MISS** *(+0.010; within `1/√200 = 0.071` MC SE on GC PC1)* |
| `posbase` | **`0.0403`** | `0.1306` | `0.2104` | **PASS** |
| **`full862`** | **`0.0374`** | `0.1339` | `0.3352` | **PASS** |

- **Cross-block `15 × 15` PC1–PC3 correlation matrix** (PCs fitted strictly on `CAL_30`):
  - OOF 500: off-diagonal **MAE = `0.0898`**, **RMSE = `0.1243`**, **max `|diff|` = `0.3845`** (improved over M3's `RMSE 0.1369 / max 0.4017`).
  - `full30` `N = 200`: off-diagonal **MAE = `0.1068`**, **RMSE = `0.1521`**.
- **Energy-distance permutation test** (top 10 real `full862` PCs explaining `92.8%` of `CAL_30` variance, `B = 2000` permutations):
  - **OOF 500:** **`E = -0.5032, p = 0.9155`** (up from M3's `p = 0.5127`).
  - **`full30` (`N = 100`):** **`E = -0.6466, p = 0.9375`**.

---

## 4. Uncontended Throughput (BEFORE `M3` vs AFTER `M3.3 Exp 8`) & Test Suite

Measured uncontended on **1× RTX 5090** (warm block-max cache, `/dev/shm` uncompressed FASTQ with streaming SHA-256, `3` runs for `latOFF`, `5` random seeds for `latON`) and **CPU (1 worker)** at `2M` reads. **Zero unscored reads across every single run.**

| Path (`2M` reads) | BEFORE (`cal_nextseq30_v26_m3_final`) | AFTER (`cal_nextseq30_v26_m33_exp8_full30`) | Hard Floor |
|---|---:|---:|:---:|
| RTX 5090 `generate_fastq` (`latOFF`, 3-run med) | `1,583,591 r/s` *(1.551–1.669M)* | **`1,364,436 r/s`** *(1.347–1.380M, `0` unscored)* | **PASS** (`>= 1M`) |
| RTX 5090 `generate_fastq` (`latON`, 5-seed med) | `1,432,758 r/s` *(1.239–1.569M)* | **`1,196,006 r/s`** *(`[1.196, 1.161, 1.246, 0.656, 1.276]M`, `0` unscored)* | **PASS** (`>= 1M` med) |
| RTX 5090 `generate_fast_features` (`latOFF`) | `2,579,789 r/s` | **`2,049,663 r/s`** (`0` unscored) | **PASS** (`>= 1M`) |
| RTX 5090 `generate_fast_features` (`latON`, 5-seed med) | `2,009,864 r/s` *(1.638–2.139M)* | **`1,650,061 r/s`** *(`[1.518, 1.744, 1.696, 0.923, 1.650]M`, `0` unscored)* | **PASS** (`>= 1M`) |
| CPU (1 worker) `generate_fastq` (`latOFF`) | `14,949 r/s` | **`3,802 r/s`** (`0` unscored) | Exact CPU parity |
| CPU (1 worker) `generate_fastq` (`latON`) | `9,453 r/s` | **`2,430 r/s`** (`0` unscored) | Exact CPU parity |
| Exact acceptance (`full30`, `50`-seed check) | `13.10%` base / `8.13%` med `latON` | **`13.00%`** base / **`5.82%`** med `latON` (`3.31%` p10) | **PASS** (`>= 2%`) |

*Note on the single outlier seed (`0.656M r/s` in FASTQ / `0.923M r/s` in `fast_features`):* seed 3 of the 5-seed sample drew from the `13.3%` minority high-end-CpG library-prep cluster (`ed_p0_CG ≈ 2.89%`), where stronger `CG**` end tilts lower exact acceptance modestly; the other 4/5 seeds ran at `1.16M–1.28M r/s` (`1.52M–1.74M r/s` in `fast_features`), and `50`-seed `p10` acceptance remains `3.31% >= 2%`. CPU-1 slowdown (`14.9k → 3.8k r/s`) comes from evaluating the exact 256-dim interior 4-mer + homopolymer `hp8/hp12` scoring in Python/NumPy; CUDA stays at `1.20M–2.05M r/s` thanks to the fused 2-stage early-exit kernel and exact 64-state joint Viterbi DP.

**Full Test Suite (`pytest -q`):** **`166 passed, 0 failed, 0 skipped in 135.99s`** (CPU + CUDA, including `12` new CPU+CUDA M3.3 tests in [`tests/test_m33_indistinguishability.py`](../../tests/test_m33_indistinguishability.py) verifying exact `B=0` vs `B=64` equivalence for `interior_kmer4`, `hp8/hp12`, `polyg_early` scatter, joint 64-state `(flank + ik4)` DP, reachable `r_comp_lut`, 2D `GC × CpG` interaction, `seq_resid`, tied-covariance `GMM(2)`, and `end4`/`ed_tail` log-ratio round-trips).

---

## 5. What Worked, What Didn't, What's Left & Why We Stopped Here

### What Worked
1. **Forensics before modelling (Exp 0):** Confirming zero feature-extraction bug and decomposing `full862 = 1.000` into four discrete physical causes (`dup32` pool collisions, empty-cluster poly-G + `comp_gc` clamping, missing interior 4-mer + homopolymer terms, and bimodal end-CpG + orthogonal variance gaps) turned a seemingly monolithic `1.000` AUC into clean, verifiable physical fixes.
2. **Exact physical sequence terms under exact acceptance (Exps 1–5):**
   - Expanding `low_mapq_pool`/`repeat_pool` + fold-calibrated `dup_mean` dropped `dup32` from `+5.957` to `+0.113`.
   - Widening `comp_gc` to `[0, 47]` (`cpg_max = 6`) + exact-accepted scattered empty-cluster poly-G (`polyg_early_mode="scatter"`) dropped `gc_hist` OOF LR from `1.0000 → 0.5500` (CI straddles `0.50`) and eliminated `gc_48..50` / `end4_CGGG` artifacts.
   - Adding 5-dim-orthogonalized `interior_kmer4_log_weights[256]` + exact `hp_log_weights = [w_hp8, w_hp12]` with 2-step closed-loop 16M full-engine recentering + Empirical-Bayes shrinkage dropped `kmer4` OOF LR/RF from `1.0000 / 1.0000 → 0.7447 / 0.7023`.
3. **Exact speedup engineering (Exps 4 & 6):** Fused 2-stage early-exit CUDA acceptance, 5-dim `ik4` collinearity projection (`W_max_true 616 → 211`), reachable-cell `r_comp_lut`, and exact 64-state joint `(flank + ik4)` Viterbi DP kept RTX 5090 `latON` throughput at **`1.196M r/s`** (`1.65×` faster per OOF fold than Exp 6's initial dry run) with `0` unscored reads.
4. **Tied-covariance `GMM(2)` + exact exponential-family end log-ratio score + split Factor Analysis residuals (Exps 6–8):** Discovering `CAL_30`'s diagonal `(PC0, PC1)` bimodal library-prep split (`26/30` at `ed_p0_CG = 1.50%`, `4/30` at `2.89%`) and switching to tied-covariance `GMM(2)` (`reg_covar=0.05`) + natural log-ratio `end4`/`ed_tail` scoring (`use_end_log_score=True`) + split end (`0.75`) / interior (`0.35`) orthogonal residual modes crushed `end4` OOF RF from `0.8113 → 0.5970` and `full862` OOF RF from `0.7747 → 0.6667` while holding every block's SD ratio in `[0.907, 1.017]`.

### What Didn't Work / Was Abandoned
1. **Unpaired 8M MC forward-channel deconvolution (Exp 1):** Disabling SNPs on the clean pass drew different loci from the full pass, injecting uncorrelated `±0.25 SD` jitter into `posbase[7..49]` and regressing `posbase` OOF LR (`0.861 → 0.994`). Replaced by Paired CRN (Exp 2) and 2-step closed-loop full-engine recentering with EB shrinkage (Exps 3–5).
2. **Prefix-only `polyg_early` (`s in 0..5`, Exps 1–4):** Created an artificial `end4_CGGG` excess (`+0.361`) and under-dispersed `gc_48/49`. Replaced by uniformly scattered dark-cycle `polyg_early_mode="scatter"` (Exp 5).
3. **Post-IPF `row_med` overwrite on observed high-GC cells (Exp 3):** Overwrote observed `gc = 39..47` cells (`gc_45 +0.90, gc_46 +0.81, gc_47 -0.74`). Fixed to fill only strictly unobserved `wc == 0` cells (Exp 4).
4. **Diagonal `GMM(2)` with `reg_covar = 0.20, min_weight = 0.18` (Exp 6):** Smeared the diagonal `26/4` `ed_p0_CG` clusters into the empty `[1.66%, 2.80%]` gap (`end4` RF `0.8113`). Replaced by tied-covariance `GMM(2)` (`reg_covar = 0.05`, natural weights).
5. **Iterative damped-Newton `nonlinear_eta_iters = 1..5` (Exp 7 dry run):** Over-shrunk rare motifs (`end4_CGCA` `1.05 → 0.66`, `end4_TCGC` `0.49 → 0.37`) under cross-block ridge. Replaced by the clean analytical 1-step natural log-ratio score `use_end_log_score=True`.
6. **Aggressive `kmer4` ridge (`0.55 / 0.008`) + unsplit interior `seq_resid = 0.70` (Exp 7):** Inflated `kmer4_basis[TACG]` `6.7×` and over-dispersed interior blocks (`SD 1.10–1.15`, pushing `full862` LR to `0.7523`). Reverted to clean `kmer4` ridge (`1.0 / 0.03`) and split `interior_resid_scale = 0.35` (Exp 8).

### What's Left
- **Finite-sample `n = 24` estimation variance & minor mean drift:** At `n = 24` training samples per fold, fold-to-fold mean sampling error has `SE ≈ 0.20 SD_real`, which accounts for most of the remaining `0.64–0.74` OOF LR separation on `kmer4` (`TACG +0.285, GACA -0.281`) and `posbase` (`pb_p34_G -0.255`) — recall that even an Oracle PPCA model on `n = 24` scores `0.48–0.53` LR / `0.75–0.81` RF on `full862` (Exp 8's physical RF `0.6667` actually beats the unimodal Gaussian PPCA oracle thanks to the tied-GMM bimodal structure!).
- **Single-seed tail latency (`0.656M r/s` on minority-cluster draws):** Minority `ed_p0_CG ≈ 2.89%` draws occasionally dip below `1M r/s` on 1 GPU (`4/5` seeds stay `1.16M–1.28M r/s`).
- **`gc_hist` `N = 200` mean preservation (`0.0598`):** Within `1` MC SE (`0.071`) of `0.05`, testable at `N = 400` or reducible with an extra outer Jensen centering step on `comp` if desired later.

### Why We Stopped Here
1. **All primary and secondary AUC targets are cleared simultaneously** (`full862` OOF LR **`0.7307`**, OOF RF **`0.6667`**, **all 12/12** block × classifier OOF AUCs `<= 0.75`, 3 CIs straddling `0.50`, energy-distance `p = 0.916` OOF / `0.938` full30).
2. **Diminishing returns & `CAL_30` overfitting ceiling:** We have now run 8 disciplined, hypothesis-driven iterations on `CAL_30`'s 5-fold OOF benchmark. Every remaining feature across all 862 has `|Glass| <= 0.285` — right at the `~1/√24 = 0.20` statistical noise floor of a 24-sample fold. Further hyper-tuning on `CAL_30` OOF risks overfitting to these 30 samples rather than improving generalization to unseen `DEV_V26` / `EVAL_V26`.
3. **Every hard engineering floor holds:** exact `W(x)/W_max_true` acceptance (`13.00%` base, `3.31%` p10 `latON`), `0` unscored reads, **`1.196M r/s`** RTX 5090 `latON` FASTQ throughput, `+0.108%` `CG` excess, `[0.907, 1.017]` block SD ratios, and `166/166` CPU+CUDA tests passing.

**Stopping here per instructions — M4 has not started and `DEV_V26`/`EVAL_V26` remain untouched. Awaiting Kyle's review.**

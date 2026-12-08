# v2.6 Milestone M3.4 Progress Log — Robustness Audit & Candidate Freeze for M4

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (starting from M3.3 final commit `dd5c6c7`)  
**Goal:** Determine whether **Exp 5 (`e554919`)** or **Exp 8 (`dd5c6c7`)** is the more robust candidate to freeze for M4 across independent fold splits & seeds, diagnose the `OOF - in_sample` LR gap, profile 30-seed `latON` throughput tails, resolve `gc_hist` mean preservation (`N = 500`), and produce a clean, documented freeze for M4.  
**Hard Rules:** `CAL_30` only (`cal30_features_full_gw.npz`). Zero access to `DEV_V26`, `EVAL_V26`, `EVAL_97`, `EVAL_100`. No M4 start. No merge/push to `main`. No OOF hyper-tuning.

---

## Plan & Progress

- **Setup:** Created read-only detached scratch worktree of `e554919` at `/mnt/cc/v2_real_validation/v26_cal/m34/worktree_e554919` so Exp 5 executes literally unmodified `e554919` code and Exp 8 executes literal `dd5c6c7` (`HEAD`) code.
- **Wave 1A (CPU):** `OOF - in_sample` gap & sign-flip forensics (held-out fold-size sweep `K ∈ {2, 3, 5, 6, 10, 15, 30}`, synthetic-vs-synthetic null, algebraic sign-flip correlation, per-fold vs pooled AUC, classifier/eval-seed sensitivity on `seed = 2600`, parametric Oracle `K`-fold OOF sweep).
- **Wave 1B (GPU 0 uncontended):** 30-seed uncontended RTX 5090 throughput & exact acceptance tail profiling for Exp 5 (`e554919`) and Exp 8 (`dd5c6c7`), stratified by GMM cluster (`minority` vs `majority`).
- **Wave 1C (2× RTX 5090):** `N = 500` iid `latON` vs `N = 50` `latOFF` mean-preservation audit for both Exp 5 and Exp 8 (resolving `gc_hist` `0.0598` vs `0.05`).
- **Wave 2 (2× RTX 5090 parallel):** 4 fresh independent sex-stratified 5-fold splits (`split_seed ∈ {2601, 2602, 2603, 2604}`, giving `5` splits = `25` folds total per candidate including `2600`), refitting ALL Pass 1/2/3 base tables + Step-6 latents strictly inside every fold, plus actual full-engine `K = 2` and `K = 3` OOF fold-size check.
- **Wave 3:** Candidate selection, M4 freeze specification + regression test + full CPU/CUDA `pytest`, final `m34_summary.md` & `m34_results.json`, commit & push on `feat/v26-calibration`.

---

## Wave 1B — 30-Seed Uncontended RTX 5090 Throughput & Tail Profiling (Complete)

Measured uncontended on GPU 0 (`2M` reads/seed, `latON`, uncompressed `/dev/shm` FASTQ with streaming SHA-256, `seeds 27000..27029`, `0` unscored reads across all 75 runs; [wave1b_throughput_30seed.json](/mnt/cc/v2_real_validation/v26_cal/m34/wave1b_throughput_30seed.json)):

| Candidate (code) | Min | p05 | p10 | p25 | Median | Mean | Max | `>= 1.0M r/s` | Unscored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp 5** (`e554919`) | `0.281M` | `0.575M` | `0.619M` | `0.816M` | `1.130M` | `1.029M` | `1.362M` | `17/30 (56.7%)` | `0` |
| **Exp 8** (`dd5c6c7`) | **`0.572M`** | **`0.593M`** | **`0.620M`** | **`0.979M`** | **`1.205M`** | **`1.098M`** | **`1.371M`** | **`21/30 (70.0%)`** | `0` |

- **Minority-cluster (`cluster 0`, `w = 13.3%`, `n = 3/30` seeds) on Exp 8:** Reproducibly slower (`min 0.572M, med 0.622M, max 0.886M, 0/3 >= 1M`) specifically because `r_end7_max` jumps **2.97×** (`1.018` vs `0.343` in majority) to generate the `2.89%` `ed_p0_CG` cluster (`r_comp_max` and `delta_flank_ik4_max` unchanged).
- **Exact repro of `m33_final_verify` `seed 104` (`0.617M`, `0.656M` previously):** Actually a **majority-cluster** tail draw (`z_norm = 2.28`, joint `delta_flank_ik4_max = 0.755` + `r_end7_max = 0.536`), matching slow majority seeds `27000/27001/27029` (`0.585–0.652M`, ~10% of majority draws). Exp 8's 30-seed floor (`0.572M`) is `2.03×` higher than Exp 5's (`0.281M`, or `0.298M` even on `dd5c6c7` engine).

---

## Wave 1C — `N = 500` iid Mean Preservation (`latON` 500×2M vs `latOFF` 50×2M, Complete)

Measured on `full30` profiles (`1.0B` `latON` reads vs `100M` `latOFF` reads each, `0` unscored reads):

| Block | Exp 5 (`e554919`) `N=100 → 200 → 500` (`|dG|`) | Exp 5 `N=500` `G_ON` vs `G_OFF` | Exp 8 (`dd5c6c7`) `N=100 → 200 → 500` (`|dG|`) | Exp 8 `N=500` `G_ON` vs `G_OFF` |
|---|---:|---:|---:|---:|
| `end4` | `0.0624 → 0.0491 → 0.0302` | `0.0450` vs `0.0376` | `0.0733 → 0.0576 → 0.0399` | `0.0422` vs `0.0396` |
| `end_dinuc` | `0.1040 → 0.0883 → 0.0449` | `0.0522` vs `0.0300` | `0.0723 → 0.0689 → 0.0376` | `0.0325` vs `0.0303` |
| `kmer4` | `0.2328 → 0.1465 →` **`0.0809`** (FAIL) | `0.0922` vs `0.0369` | `0.1061 → 0.0755 →` **`0.0391`** (PASS) | `0.0386` vs `0.0299` |
| `gc_hist` | `0.2421 → 0.1554 →` **`0.0863`** (FAIL) | `0.1028` vs `0.0491` | `0.1138 → 0.0971 →` **`0.0453`** (PASS) | **`0.0488` vs `0.0487`** |
| `posbase` | `0.2476 → 0.1442 →` **`0.0773`** (FAIL) | `0.0888` vs `0.0424` | `0.1150 → 0.0815 →` **`0.0455`** (PASS) | `0.0510` vs `0.0399` |
| **`full862`** | `0.1717 → 0.1091 →` **`0.0563`** (FAIL) | `0.0743` vs `0.0389` | `0.0962 → 0.0735 →` **`0.0412`** (PASS) | `0.0424` vs `0.0352` |

- **Verdict:** **Exp 8 clears `<= 0.05` on all 6/6 blocks at `N = 500`** (`gc_hist = 0.0453`, `G_ON - G_OFF = +0.0001`), confirming M3.3's `0.0598` at `N = 200` was finite-sample MC noise (`1/√N` decay). **Exp 5 fails `<= 0.05` on 4/6 blocks even at `N = 500`** (`gc_hist 0.0863`, `kmer4 0.0809`, `posbase 0.0773`, `full862 0.0563`), with a systematic AT-rich bulk GC drift (`gc_0..18` positive, `gc_21..38` negative) caused by asymmetric diagonal-GMM `r_clip` truncation + 256-pair QMC.

---

## Wave 1A — `OOF - in_sample` Gap Forensics, Fold-Size Sweep, Sign-Flip Proof & Eval-Seed Sensitivity (Complete)

Pure CPU audit on `CAL_30` + existing `seed = 2600` `.npy` matrices ([wave1a_gap_forensics.json](/mnt/cc/v2_real_validation/v26_cal/m34/wave1a_gap_forensics.json)):

1. **Minority-cluster (`ed_p0_CG > 2.2%`, index `769`) fold distribution:**
   - All 4 minority samples are Male (`SRR5975093` `2.916%`, `SRR5975097` `2.857%`, `SRR5975098` `2.805%`, `SRR5975471` `2.992%`; other 26 samples in `[1.283%, 1.659%]`).
   - Test-fold minority counts: `2600`: `[0,2,1,1,0]`, `2601`: `[1,1,0,2,0]`, `2602`: `[1,1,1,0,1]` (most balanced), `2603`: `[1,0,2,1,0]`, `2604`: `[1,0,0,2,1]`.
   - On `seed = 2600`, Exp 5's per-fold `full862` RF correlates **`r = +0.937`** with fold minority count (diagonal GMM blurs the `26/4` split), dropping to `r = +0.498` under Exp 8's tied-GMM(2).
2. **Per-fold mean vs Pooled OOF AUC (`seed = 2600`):**
   - Pooling 5 folds into `30 R + 100 S` does **not** distort AUC: Exp 8 `full862` fold-mean `0.7467 ± 0.1496` LR / `0.6550 ± 0.0929` RF vs pooled `0.7307 / 0.6667`; Exp 5 fold-mean `0.6317 ± 0.3059` LR / `0.7533 ± 0.0542` RF vs pooled `0.6313 / 0.7543`.
3. **Classifier + 80/20 synthetic-subsampling seed sensitivity (`10` seeds on `seed = 2600` matrices):**
   - **Exp 8:** `full862` LR **`0.7623 ± 0.0174`** `[0.7360, 0.7840]`, RF **`0.6912 ± 0.0264`** `[0.6583, 0.7447]` (**10/10** RF `<= 0.75`; single-seed `0.7307` LR was at the low edge of eval-seed jitter).
   - **Exp 5:** `full862` LR **`0.6542 ± 0.0260`** `[0.6240, 0.7123]` (**10/10** LR `<= 0.75`), RF **`0.7786 ± 0.0166`** `[0.7553, 0.8090]` (**0/10** RF `<= 0.75`!).
4. **Algebraic Sign-Flip Proof & Held-Out Fold-Size Sweep (`K ∈ {2, 3, 5, 6, 10, 15, 30}`):**
   - **Synthetic-vs-Synthetic Null-A (`raw_iid`):** `full862` LR flat at `0.578–0.606` across `K = 2..30`, RF `0.519–0.539`.
   - **Synthetic-vs-Synthetic Null-B (`mean_matched` to `μ_30`):** `full862` LR collapses monotonically with `K`: **`0.0283 (K=2) → 0.0036 (K=3) → 0.0000 (K=5..30)`**!
   - **Direct sign-flip (`K=5, seed=2600`):** Exp 8 `full862` `in_sample` has `cos(μ_te - μ_syn, μ_tr - μ_syn) = -0.5196` (`s_tr = +3.403`, `s_te = -0.732`, **4/5 = 80% sign flips**; `end_dinuc` `cos = -0.7095`, **5/5 = 100% flips**). In genuine `OOF`, this reverses to `cos = +0.0763` (`s_te = +0.924`, **0/5 flips**). Exp 8 `in_sample` LR declines monotonically `0.3653 (K=2) → 0.3291 (K=5) → 0.2830 (K=30)`.
   - **Misspecification-free Parametric Oracle (`G*` tied-GMM(2) PPCA, `K = 2, 3, 5, 10`, 5 splits each):** Even when the generator matches the true data-generating distribution **exactly**, `in_sample` LR collapses `0.0792 (K=2) → 0.0014 (K=5) → 0.0006 (K=10)` while genuine OOF LR stays at **`0.4801`** (`dLR = +0.4787` at `K=5`!) and genuine OOF RF has an irreducible `n_train = 24` estimation floor of **`0.6107`** (`in_sample = 0.2997`, `dRF = +0.3110`).
   - **Parametric Oracle on actual `CAL_30` (`K = 5`):** Unimodal `ppca_k6` gives OOF LR `0.5145` / RF **`0.8387`** (`dLR = +0.4876`); bimodal `tied_gmm2_ppca_k6` gives OOF LR `0.5446` / RF **`0.7405`** (`dLR = +0.5264`).
   - **Conclusion on trusting OOF:** The `+0.396` `OOF - in_sample` LR gap is **an algebraic artifact of tight mean matching on `n = 30`**, NOT overfitting of the OOF number — in fact, even a zero-misspecification Oracle has `OOF - in_sample = +0.479` LR / `+0.311` RF at `K = 5`! True OOF AUC is the honest, trustworthy metric (with an irreducible `~0.61` RF floor at `n = 24`), whereas raw `OOF - in_sample` breaks whenever `in_sample < 0.50`.

---

## Wave 2 — Exp 8 (`dd5c6c7`) 5-Split Robustness Audit (`split_seed ∈ {2600..2604}`, Complete)

20 fresh folds (`2601..2604`) fitted strictly from scratch on `CUDA_VISIBLE_DEVICES=1` (`0` unscored reads across all 20 folds; `exact_block_accept_rate` in `12.71%–13.21%`; [wave2_exp8_summary.json](/mnt/cc/v2_real_validation/v26_cal/m34/wave2_exp8_summary.json)):

| Split | `full862` OOF LR `[95% CI]` | `full862` OOF RF `[95% CI]` | `end4` LR/RF | `end_dinuc` LR/RF | `kmer4` LR/RF | `gc_hist` LR/RF | `posbase` LR/RF | `CG` excess | `SD_med` | Pass (`<= 0.75` both) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `2600` | `0.7307` `[0.591, 0.847]` | `0.6667` `[0.557, 0.768]` | `0.641/0.597` | `0.640/0.595` | `0.745/0.702` | `0.550/0.646` | `0.714/0.639` | `+0.108%` | `0.957` | **PASS** |
| `2601` | `0.7713` `[0.670, 0.861]` | `0.7600` `[0.664, 0.849]` | `0.693/0.690` | `0.585/0.683` | `0.634/0.810` | `0.499/0.742` | `0.658/0.775` | `+0.250%` | `0.973` | FAIL |
| `2602` | `0.7543` `[0.643, 0.858]` | `0.6237` `[0.503, 0.737]` | `0.673/0.585` | `0.609/0.594` | `0.630/0.686` | `0.558/0.624` | `0.669/0.603` | `+0.347%` | `0.947` | FAIL *(LR +0.004)* |
| `2603` | `0.7510` `[0.643, 0.842]` | `0.6660` `[0.560, 0.757]` | `0.699/0.635` | `0.650/0.585` | `0.580/0.683` | `0.566/0.698` | `0.634/0.610` | `+0.197%` | `0.950` | FAIL *(LR +0.001)* |
| `2604` | `0.7533` `[0.641, 0.850]` | `0.7277` `[0.628, 0.814]` | `0.660/0.657` | `0.526/0.611` | `0.679/0.769` | `0.672/0.695` | `0.591/0.693` | `+0.438%` | `0.970` | FAIL *(LR +0.003)* |
| **5-Split Mean ± SD** | **`0.7521 ± 0.0144`** | **`0.6888 ± 0.0544`** | `0.673/0.633` | `0.602/0.614` | `0.654/0.730` | `0.569/0.681` | `0.653/0.664` | **`+0.268%`** | **`0.959`** | **`1/5` strict (`4/5` RF)** |

- **Critical honesty finding:** Exp 8's `full862` OOF LR is **exceptionally tight across splits** (`SD = 0.0144`, range `[0.7307, 0.7713]`), sitting literally **on the `0.750` knife-edge** (`mean = 0.7521`, with 3 of 4 misses at `+0.001` to `+0.004` above `0.75`), while `full862` OOF RF clears `<= 0.75` comfortably (`mean = 0.6888`, `4/5` splits) and **all 10 individual block means sit well below `0.75`** (`0.569–0.730`). `CG < 0.5%` holds on `5/5` splits (`+0.108%` to `+0.438%`), `dup32` Glass `0.117 ± 0.025`, `SD_med` `0.959 ± 0.012`, `0` unscored reads on `25/25` folds.
- Started **Wave 2B** on GPU 1: actual full-engine Exp 8 OOF held-out fold-size sweep (`K = 2` [`m = 15`] and `K = 3` [`m = 10`]) while GPU 0 finishes Exp 5 Splits `2603..2604`.

---

## Wave 2 — Exp 5 (`e554919`) 5-Split Robustness Audit (`split_seed ∈ {2600..2604}`, Complete)

20 fresh folds (`2601..2604`) fitted strictly from scratch on `CUDA_VISIBLE_DEVICES=0` using literal `e554919` code (`0` unscored reads across all 20 folds; [wave2_exp5_summary.json](/mnt/cc/v2_real_validation/v26_cal/m34/wave2_exp5_summary.json)):

| Split | `full862` OOF LR `[95% CI]` | `full862` OOF RF `[95% CI]` | `end4` LR/RF | `end_dinuc` LR/RF | `kmer4` LR/RF | `gc_hist` LR/RF | `posbase` LR/RF | `CG` excess | `gc_48` Glass | Pass (`<= 0.75` both) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `2600` | `0.6313` `[0.487, 0.762]` | `0.7543` `[0.661, 0.837]` | `0.637/0.778` | `0.447/0.698` | `0.628/0.685` | `0.560/0.709` | `0.709/0.696` | `+0.077%` | `+0.418` | FAIL |
| `2601` | `0.8630` `[0.783, 0.927]` | `0.8037` `[0.718, 0.877]` | `0.750/0.806` | `0.723/0.749` | `0.762/0.736` | `0.637/0.777` | `0.734/0.729` | `+0.286%` | `+0.500` | FAIL |
| `2602` | `0.8373` `[0.751, 0.918]` | `0.7683` `[0.677, 0.851]` | `0.769/0.835` | `0.706/0.704` | `0.715/0.763` | `0.680/0.696` | `0.692/0.722` | `-0.162%` | `+0.339` | FAIL |
| `2603` | `0.8197` `[0.707, 0.916]` | `0.8263` `[0.734, 0.902]` | `0.796/0.864` | `0.664/0.767` | `0.750/0.750` | `0.663/0.733` | `0.701/0.676` | `-0.131%` | `+0.378` | FAIL |
| `2604` | `0.8680` `[0.769, 0.944]` | `0.7543` `[0.662, 0.835]` | `0.683/0.804` | `0.526/0.750` | `0.681/0.670` | `0.516/0.699` | `0.721/0.687` | `+0.332%` | `+0.425` | FAIL |
| **5-Split Mean ± SD** | **`0.8039 ± 0.0984`** | **`0.7814 ± 0.0322`** | `0.727/0.817` | `0.613/0.734` | `0.707/0.721` | `0.611/0.723` | `0.711/0.702` | `+0.080%` | `+0.412` | **`0/5` (`0/5` RF, `1/5` LR)** |

- **Decisive Head-to-Head Verdict (Exp 8 vs Exp 5):**
  - Exp 5's `0.6313` LR on `seed = 2600` was a favorable split outlier: across the 4 fresh splits `2601..2604`, Exp 5 jumped to **`0.820–0.868`** LR (`mean 0.847 ± 0.023`) and failed RF on **5/5 splits** (`mean 0.781`, `end4` RF `0.817`).
  - **Exp 8 (`dd5c6c7`) wins unambiguously on every robustness metric:** `-0.090` better LR on fresh splits (`0.758` vs `0.847`), `-0.093` better RF across 5 splits (`0.689` vs `0.781`), `6.8×` smaller cross-split LR SD (`0.014` vs `0.098`), `6/6` pass vs `2/6` pass on `N = 500` mean preservation (`gc_hist 0.045` vs `0.086`), and `2.03×` higher 30-seed throughput floor (`0.572M` vs `0.281M`, med `1.205M`).
  - **Decision:** Stop tuning on `CAL_30`, **freeze Exp 8 (`dd5c6c7`) cleanly as the M4 candidate**, and disclose plainly that Exp 8's 5-split `full862` OOF LR sits right on the `0.750` boundary (`mean = 0.7521 ± 0.0144`, `1/5` strict pass, `3/4` misses within `+0.001..+0.004`) while `full862` RF (`0.6888`, `4/5`) and all 10 individual block means (`0.569–0.730`) clear `0.75` comfortably.

---

## Wave 2B — Actual Full-Engine Exp 8 Fold-Size Sweep (`K = 2, 3, 5`, Complete)

Full from-scratch Exp 8 fits on `CUDA_VISIBLE_DEVICES=1` (`split_seed = 2600`, `0` unscored reads across all folds, `exact_block_accept_rate` `12.81%–13.12%`; [wave2b_foldsize_exp8.json](/mnt/cc/v2_real_validation/v26_cal/m34/wave2b_foldsize_exp8.json)):

| `K` (`n_tr / m`) | `full862` `in_lr` | `full862` **OOF LR `[95% CI]`** | `d_lr` | `full862` `in_rf` | `full862` **OOF RF `[95% CI]`** | `d_rf` | `in_sample` sign-flip rate | `OOF` sign-flip rate | `CG` excess |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `K = 2` (`15 / 15`) | `0.5220` | `0.8010` `[0.694, 0.889]` | `+0.2790` | `0.5440` | `0.8040` `[0.725, 0.872]` | `+0.2600` | `0.00` | `0.00` | `+0.620%` |
| `K = 3` (`20 / 10`) | `0.3500` | `0.7547` `[0.637, 0.852]` | `+0.4047` | `0.4763` | `0.6997` `[0.601, 0.790]` | `+0.2234` | `1.00` | `0.00` | `-0.187%` |
| `K = 5` (`24 / 6`) | `0.3343` | `0.7307` `[0.591, 0.847]` | `+0.3964` | `0.5093` | `0.6667` `[0.557, 0.768]` | `+0.1574` | `0.80` | `0.00` | `+0.108%` |

- Confirms on the real engine both (a) the algebraic sign-flip mechanism (`in_lr` recovers to `0.522` with `0%` flips at `K = 2`, then drops to `0.350 / 0.334` with `80–100%` flips at `K = 3, 5`), and (b) monotonic true-OOF improvement as `n_train` increases (`15 → 20 → 24`: LR `0.801 → 0.755 → 0.731`, RF `0.804 → 0.700 → 0.667`), favorable for `full30` (`n_train = 30`) entering M4.

---

## Step 5 — M4 Freeze Packaging & Full Test Verification (Complete)

- Added frozen preset constants & helper (`V26_M34_FROZEN_CANDIDATE_ID`, `V26_M34_FROZEN_SOURCE_COMMIT`, `V26_M34_FROZEN_BASE_CONFIG`, `V26_M34_FROZEN_LATENT_KWARGS`, `get_v26_m34_frozen_config`) to `cfdna_gen/calibrate.py` and re-exported in `cfdna_gen/__init__.py` (zero behavioral change to existing calibration/engine code).
- Archived byte-identical frozen profile `/mnt/cc/v2_real_validation/v26_cal/profiles/cal_nextseq30_v26_m34_frozen.{json,npz}` (`.json` SHA-256 `2aba755f...8c2e`, `.npz` SHA-256 `1a2e935e...7bd9`) and pinned deterministic 100k-read GPU 0 smoke SHA-256s (`latOFF` & `latON`, `0` unscored, `2/2` bit-identical) in `docs/v26/m34_frozen_candidate.json`.
- Added `tests/test_m34_frozen_candidate.py` (`3` new tests); full CPU+CUDA suite `CUDA_VISIBLE_DEVICES=0 pytest -q` passed **`169 passed, 0 failed, 0 skipped` in `167.89s`**.
- **STOPPING HERE.** Writing `docs/v26/m34_results.json` and `docs/v26/m34_summary.md`, committing & pushing to `feat/v26-calibration`, and awaiting Kyle's morning review.

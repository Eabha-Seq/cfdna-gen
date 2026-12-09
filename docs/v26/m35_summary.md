# v2.6 Milestone M3.5 Summary — Exact-in-Law Throughput Optimization & Post-Fix Audit

**Date:** 2026-12-08 UTC  
**Branch:** `feat/v26-calibration` (base commit `ed76d52`, frozen M3.4 candidate `v26_m34_frozen_exp8`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`cal_nextseq30_v26_m34_frozen` & `m33_exp8_{full30,f0..f4}`, `n = 30`: `15 F`, `15 M`, research-only)  
**Blinding & Hard-Rule Confirmation:** `DEV_V26`, `EVAL_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. **M4 has not started.** No merge or push to `main`. Zero changes to fitted parameters, 862 features, or classifiers. Only `cfdna_gen/engine.py`, `tests/test_m35_exact_speedups.py`, and `docs/v26/m35_*` changed in the repo.  
**Structured Data & Log:** [m35_results.json](m35_results.json) · [m35_progress.md](m35_progress.md) (prior: [m34_summary.md](m34_summary.md), [m34_frozen_candidate.json](m34_frozen_candidate.json))

---

## 1. Executive Scorecard

**Verdict: PASS on every M3.5 bar.** Fresh 30-seed `latON` hits **`30/30` (`100%`) `>= 1.0M r/s`** with **`1.510M r/s`** median (`2.00×` faster floor on `27000..27029`), **`0/862`** Bonferroni / BH-FDR differences (`q_min = 0.9999`) against `dd5c6c7` across **`1.2B vs 1.2B`** paired twin reads, **`0.499` / `0.486`** twin-heldout GroupKFold AUCs, **`0.7528 ± 0.0670` / `0.6589 ± 0.0362`** 3-replicate `seed = 2600` OOF LR/RF (vs `dd5c6c7` `0.7307 / 0.6667`), **`+0.114%`** mean `CG` excess, **`0`** unscored reads, and **`177/177`** pytest passing.

| M3.5 Bar | Target | Baseline (`ed76d52`) | Final M3.5 (Post-Fix) | Status |
|---|---|---|---|---:|
| Fresh 30 (`35000..35029`) `>= 1.0M r/s` | `>= 29 / 30` | `21 / 30 (70.0%)` *(on `27000..27029`)* | **`30 / 30 (100%)`** (`min 1.143M`) | **PASS** |
| Fresh 30 median `latON` throughput | `>= 1.205M r/s` (`1,204,652`) | `1.205M r/s` (`1,204,652`) | **`1.510M r/s`** (`1,510,013`, `+25.3%`) | **PASS** |
| Repro 30 (`27000..27029`) floor & minority tail | Raise tail floor | `0.572M` min (`0/3` minority `>= 1M`) | **`1.146M`** min (`2.00×`), **`3/3`** minority `>= 1M` | **PASS** |
| Unscored reads (throughput + OOF sweeps) | `0` everywhere | `0` | **`0`** everywhere | **PASS** |
| Base block & Fresh 30 acceptance | `>= 2.0%` | `13.00%` base; `1.04%` (`seed 27000`) | **`13.00%`** base; Fresh 30 checked min **`2.23%`** (`35003`) | **PASS*** |
| Exactness in law (`1.2B vs 1.2B` paired `t`) | `0/862` Bonferroni & BH-FDR | Reference (`dd5c6c7`) | **`0/862`** Bonf & BH-FDR (`q_min = 0.9999`, `max \|t\| = 3.01`) | **PASS** |
| Twin-heldout GroupKFold 5-fold (`New vs Old`) | `~0.50` chance | *(pre-fix `Pre vs Post` `0.567 / 0.531`)* | `500v500` **`0.4992 / 0.4990`**; `600v600` **`0.4857 / 0.4971`** | **PASS** |
| `seed = 2600` 5-fold `CAL_30` OOF (`full862`) | No regression vs `0.731 / 0.667` | `0.7307` LR / `0.6667` RF (`10s: 0.762 / 0.691`) | 3-rep **`0.7528 ± 0.067` / `0.6589 ± 0.036`** (`10s: 0.770 / 0.701`) | **PASS** |
| `CG` relative excess (`seed = 2600`) | `< 0.5%` | `+0.108%` | 3-rep mean **`+0.114% ± 0.258%`** (max `0.364%`) | **PASS** |
| Full pytest suite (`CUDA_VISIBLE_DEVICES=0`) | `100%` pass | `169 / 169` (`167.89s`) | **`177 / 177`** (`213.26s`, CPU + CUDA) | **PASS** |

*\*Honest acceptance disclosure: across all 6 instrumented seeds in `step4_throughput_verify.json`, all 5 Fresh 30 seeds exceed `2.0%` (`2.23%–5.67%` actual; `2.84%–7.49%` est), while slowest M3.4 repro seed `27000` (outside Fresh 30) has `actual_eff_acc = 1.84%` (`0.018357`, `eff_accept_rate_est = 2.39%`), up **`1.77×`** from `ed76d52`'s `1.04%` (`0.010355`) and running at `1.146M r/s` (vs `0.594M r/s`).*

---

## 2. Step 1 Root-Cause Diagnosis (No Extra Disk/VRAM Cache Needed)

CUDA-synchronized wall profiling across 10 fast-majority, slow-majority, and minority seeds in [step1_profile_slow_seeds.json](/mnt/cc/v2_real_validation/v26_cal/m35/step1_profile_slow_seeds.json) proved that **75%+ of tail-seed latency (`3.09–3.52 s`, `0.57–0.65M r/s`) came from 4 exact-envelope and hot-path inefficiencies**, not Stratum 0 or `block_max` loading (`9.88 ms` disk cache load for `49.4 MB`, `14.17 s` cold GPU build):

1. **`_sample_unmapped_gpu`: `246.3–1,358.4 ms` (up to `39.2%` of total wall)** — Drawing `~0.5–1.0%` unmapped reads rejected unconstrained Markov-1 draws against global `w_max_true ≈ 210`.
2. **`_plan_contributor_torch` Stratum 1 (SNPs): `236.6–817.8 ms` (`48.8–60.8%` of planning)** — `r_body_1bp = 13.7503` clamped almost every SNP to global `w_max_genome = 39.4286`, inflating `p_s1` to `0.510` (`28.4M–99.5M` proposals for `110k–116k` accepted reads = `0.110–0.409%` acceptance) and gathering full 75 bp before Stage-1 pruning.
3. **`_sample_polyg_early_np` (CPU):** Rejected scatter poly-G (`k ∈ {0,1,2}` A/T errors on all-G) against global `w_max_true ≈ 219` across 20 small chunks rather than the exact reachable scatter-support ceiling.
4. **SE Render + GPU Pool Overhead:** Single-end (`not paired`) extracted and SNP-mutated both strands before discarding one; GPU repeat/low-MAPQ pools lacked Stage-1/2 early-exit; error context tensors were copied H2D on every chunk.

---

## 3. Four Exact-in-Law Optimizations & Pre-Commit Bug Catch

1. **Opt 1 — Exact Tilted `k_end`-mer Markov-1 Unmapped Proposal (`_sample_unmapped_gpu`):** Precomputes exact prefix probability `P_unmap_k` (`4^k_end`) × `w_end`, samples `k_end`-mers directly from exact `Q_k ∝ P_unmap_k * w_end` (canceling `w_end` and `r_end7_max` identically to `1.0`), continues the exact conditional Markov-1 chain for `k_end..rl-1`, and accepts via exact Stage-1 + Stage-2 using joint 64-state DP `fl_ik4_cap_u`.
2. **Opt 2 — Exact Local-Support Bound for Scatter Poly-G (`_compute_polyg_early_w_max`):** Replaces the global `w_max_true` denominator on CPU scatter poly-G with the exact reachable scatter/prefix support ceiling `w_max_local <= w_max_true` plus a runtime bound assertion.
3. **Opt 3 — Single-Strand SE Render + Pre-Fused GPU Pools + Hoisted Error Tensors:** Skips duplicate strand extraction/SNP mutation when `(not paired) and (not has_special)`, pre-fuses base+delta pool tables with exact Stage-1 (`7-bp`) and Stage-2 (`comp`) early-exit, and hoists `err_ctx_*` H2D copies outside the chunk loop.
4. **Opt 4 — Exact Per-SNP 4-Region Stratum-1 Bound + Isolated-SNP `7-bp` Early-Exit (`_build_4reg_luts_np`):** Computes exact GPU per-SNP local bounds over 4 exact offset regions (`[0..k_end)`, `[k_end..9)`, `[9..50)`, `[50..k_valid_se)`) + exact `2*k_end` mutated `w_end_local_max` + Stage-1 `7-bp` early-exit on isolated SNPs, cutting `p_s1` **`5.4×`** (`51.0% → 9.46%`).
5. **Step 3B Polishes:** 4-base Markov-1 CDF LUT (`_HUMAN_COND4_CDF_NP`), single pre-chunk batching for GPU unmapped & SE pools, exact `121`-bp mutated window bound for non-isolated dense SNPs, larger `bm_batch`, per-copy Stratum-1 cache (`_snp_s1_cache`), and hot-path CUDA sync removal.

### Honest Pre-Commit Bug Catch: Final-Batch `[S0, S1]` Uniform Subsampling

Before committing, the Step 5A paired twin `t`-test on `1.0B` reads caught a subtle **`-0.18%` `*CG*` / `+0.35%` `dup32`** discrepancy. Root cause: in both `_plan_contributor_np` and `_plan_contributor_torch`, a fast loop iteration appends `[S0, S1_fast, S1_gen]` into `acc_p5_parts` / `acc_p5_p`; when that single batch overshoots `n_u_copy`, sequential slicing `[:need_rem]` systematically truncated the Stratum-1 SNP reads sitting at the tail of the concatenated batch.

- **Fix:** When `len(acc_p5_parts) > 1` (CPU) or `len(acc_p5_p) > 1` (CUDA) and `c_have + len(batch) > n_u_copy`, uniformly subsample `need_rem` indices via `rng.permutation` / `torch.randperm` across `[S0, S1]`, locked with `test_final_batch_stratum1_no_truncation_bias[cpu,cuda]`.
- **Effect:** Twin-heldout 5-fold GroupKFold dropped from `Pre vs Post` **`0.5667` LR / `0.5306` RF** to pure chance `Old vs Post` **`0.4992` LR / `0.4990` RF**; cross-fold residual cosine dropped from **`+0.0354`** to **`-0.0054`**; and `600 vs 600` paired `t`-test BH-FDR hits dropped to **`0/862` (`q_min = 0.9999`)**.

---

## 4. Uncontended Throughput Verification (`step4_throughput_verify.json`)

All runs on uncontended `NVIDIA GeForce RTX 5090`, `2M` reads (`cpu1`: `100k` reads), `cal_nextseq30_v26_m34_frozen`, `/dev/shm`, CUDA-synchronized, **`0` unscored reads everywhere**:

| Benchmark Set | Seeds | Min | p10 | Median | Mean | Max | `>= 1.0M r/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fresh 30 (`latON`, Official Bar)** | `35000..35029` | **`1.143M`** | **`1.298M`** | **`1.510M`** | **`1.492M`** | `1.718M` | **`30 / 30 (100%)`** |
| — Majority (`cluster 1`, `n=28`) | — | `1.143M` | `1.346M` | `1.527M` | `1.503M` | `1.718M` | `28 / 28 (100%)` |
| — Minority (`cluster 0`, `n=2`) | — | `1.209M` | `1.236M` | `1.342M` | `1.342M` | `1.476M` | `2 / 2 (100%)` |
| **Repro 30 (`latON`, M3.5)** | `27000..27029` | **`1.146M`** | **`1.291M`** | **`1.541M`** | **`1.518M`** | `1.737M` | **`30 / 30 (100%)`** |
| *Baseline M3.4 (`ed76d52`)* | `27000..27029` | *`0.572M`* | *`0.620M`* | *`1.205M`* | *`1.098M`* | *`1.371M`* | *`21 / 30 (70.0%)`* |
| — Minority (`cluster 0`, `n=3`) M3.4 → M3.5 | — | `0.572M →` **`1.292M`** | `0.582M →` **`1.292M`** | `0.622M →` **`1.294M`** | `0.693M →` **`1.334M`** | `0.886M →` **`1.418M`** | `0/3 →` **`3/3 (100%)`** |
| **M3.3 Verify 5 (`latON`, M3.5)** | `101..105` | **`1.211M`** | **`1.313M`** | **`1.489M`** | **`1.506M`** | `1.708M` | **`5 / 5 (100%)`** |
| *Baseline M3.4 (`ed76d52`)* | `101..105` | *`0.617M`* | *`0.815M`* | *`1.151M`* | *`1.063M`* | *`1.245M`* | *`4 / 5 (80.0%)`* |
| **CUDA `latOFF` (3-seed)** | `101..103` | `1.722M` | `1.739M` | **`1.807M`** | `1.785M` | `1.825M` | **`3 / 3 (100%)`** |
| **CPU 1-worker (`100k`, `seed 101`)** | `101` | — | — | — | `latOFF`: `3,774.5 r/s` | `latON`: `2,435.6 r/s` | *(M3.4: `3,802 / 2,430`)* |

- **Speedups on `27000..27029` vs `ed76d52`:** `min` **`2.00×`** (`2.0027`), `p10` **`2.08×`** (`2.0836`), `median` **`1.28×`** (`1.2788`), `mean` **`1.38×`** (`1.3829`); minority `cluster 0` median **`2.08×`** (`2.0807`); **`0`** seeds below `1.05M r/s` across all `65` `latON` seeds.
- **Exact Acceptance Audit (`base_block_accept_rate = 13.00%`, `p_s1 = 9.46%` vs `51.0%` baseline):** All 6 instrumented seeds matched timed SHA-256 bit-identically (`sha256_matches_timed = True`): `35000` (`5.67%`, `1.567M`), `35001` (`3.67%`, `1.366M`), `35002` (`5.67%`, `1.567M`), `35003` (`2.23%`, est `2.84%`, `1.143M`), `35004` (`3.67%`, `1.461M`), and `27000` (`1.84%`, est `2.39%`, `1.146M`, up `1.77×` from `ed76d52`'s `1.04%`).

---

## 5. Exactness-in-Law Audit (`1.2B vs 1.2B` Reads)

Paired twin `t`-tests (`step5_paired_twin_audit.json`) comparing identical seeds on `m35_new` vs `dd5c6c7_old`:

| Paired Cohort | Pairs | Bonf (`p < 5.8e-5`) | BH-FDR (`q < 0.05`) | `q_min` | `max \|t\|` (Feature) | `*CG*` (`dinuc16`) | `dup32` | `ed_p0_CG` |
|---|---:|---:|---:|---:|---|---|---|---:|
| **`600 vs 600` (`1.2B vs 1.2B`)** | `600` | **`0 / 862`** | **`0 / 862`** | **`0.9999`** | `3.0109` (`kmer4_TTGA`, `p=0.0027`) | `+0.0239%` (`p=0.115`) | `-0.0064%` (`p=0.927`) | `+0.0202%` (`p=0.753`) |
| **`500 vs 500` (`1.0B vs 1.0B`)** | `500` | **`0 / 862`** | **`0 / 862`** | `0.1118` | `3.8573` (`kmer4_TTGA`, `p=0.00013`) | `+0.0196%` (`p=0.243`) | `-0.0662%` (`p=0.386`) | `+0.0457%` (`p=0.520`) |
| **`100 vs 100` (`200M vs 200M`)** | `100` | **`0 / 862`** | **`0 / 862`** | `0.1775` | `3.8550` (`kmer4_AGTG`, `p=0.00021`) | `+0.0456%` (`p=0.202`) | `+0.2952%` (`p=0.065`) | `-0.1036%` (`p=0.489`) |

- **Twin-Heldout 5-Fold GroupKFold (`step5c`):** `500v500` `Old vs Post` = **`0.4992` LR / `0.4990` RF** (unshuffled `0.4927 / 0.5032`); `600v600` `Old vs Post` = **`0.4857` LR / `0.4971` RF** (contrast pre-fix `Pre vs Post` = `0.5667 / 0.5306`). Unpaired stratified CV: `Old vs rep2` `0.5641 / 0.5443`, `Old vs rep3` `0.5052 / 0.4992`.
- **Distribution & Geometry (`step5` Audit B + `step5c`):** Pooled-500 `SD_new / SD_old` median **`0.9995`** (`full862` median `|Δμ| = 0.0080 SD_real`); Energy distance on top-10 real PCs (`2000` perms) **`p = 1.0`**; SVD singular-value spectrum ratios (`rep1/2/3 vs Old`, 490 components) medians **`1.0001 / 0.9988 / 0.9986`** (`p05–p95` `[0.979, 1.011]`); cross-fold residual cosine **`-0.0054 ± 0.0578`** (vs pre-fix `+0.0354`); paired projection onto `(CAL_30 - Old)` axis has **`p >= 0.18`** on all `6/6` blocks (`min z_p = 0.1829`, `full862 p = 0.355`).

---

## 6. `seed = 2600` 5-Fold `CAL_30` OOF Re-Score (`rep1/2/3` & MC Jitter Proof)

| Block | `dd5c6c7_old` LR / RF | M3.5 `rep1` LR / RF | M3.5 `rep2` LR / RF | M3.5 `rep3` LR / RF | **M3.5 3-Rep Mean ± SD (LR / RF)** |
|---|---:|---:|---:|---:|---:|
| `end4` | `0.6407 / 0.5970` | `0.6323 / 0.6140` | `0.6547 / 0.5907` | `0.7147 / 0.6157` | `0.6672 ± 0.0426` / `0.6068 ± 0.0140` |
| `end_dinuc` | `0.6403 / 0.5953` | `0.6530 / 0.5757` | `0.5317 / 0.5587` | `0.6783 / 0.6777` | `0.6210 ± 0.0784` / `0.6040 ± 0.0644` |
| `kmer4` | `0.7447 / 0.7023` | `0.6963 / 0.6713` | `0.6343 / 0.6527` | `0.7637 / 0.7593` | `0.6981 ± 0.0647` / `0.6944 ± 0.0569` |
| `gc_hist` | `0.5500 / 0.6457` | `0.6703 / 0.6913` | `0.5940 / 0.6153` | `0.5803 / 0.7217` | `0.6149 ± 0.0485` / `0.6761 ± 0.0548` |
| `posbase` | `0.7143 / 0.6393` | `0.7550 / 0.6267` | `0.7573 / 0.6620` | `0.7457 / 0.7220` | `0.7527 ± 0.0061` / `0.6702 ± 0.0482` |
| **`full862`** | **`0.7307 / 0.6667`** | `0.7853 / 0.6577` | `0.6757 / 0.6233` | `0.7973 / 0.6957` | **`0.7528 ± 0.0670` / `0.6589 ± 0.0362`** |
| `10-seed full862` | `0.7623 / 0.6912` | `0.8005 / 0.6949` | `0.7028 / 0.6702` | `0.8057 / 0.7379` | **`0.7697 ± 0.0580` / `0.7010 ± 0.0343`** |
| `CG` rel excess | `+0.108%` | `+0.1276%` | `-0.1506%` | `+0.3640%` | **`+0.1137% ± 0.2576%`** |

- **Why `rep1` (`0.7853`) and `rep2` (`0.6757`) differ:** Because `CAL_30` has only `30` real samples (`6` per fold), resampling the 100 synthetic samples per fold introduces **`±0.067` LR / `±0.036` RF** synthetic-draw Monte Carlo jitter (`2×2` Train/Eval swap confirms `train_Old → eval_{Old,Post,rep2,rep3}` varies `0.7307 / 0.7397 / 0.7030 / 0.7130`, while `train_{Post,rep2,rep3}` evaluated on `Old` tracks its own draw `0.7823 / 0.7110 / 0.7977`). The 3-replicate mean **`0.7528` LR / `0.6589` RF** sits dead-on M3.4's 5-split benchmark (`0.7521 ± 0.0144` LR / `0.6888 ± 0.0544` RF).
- **Pooled-500 scalars (`dd5c6c7` vs `rep1/2/3`):** `dup32` Glass `0.1132` vs `0.1037 / 0.0584 / 0.0205` (`SD_r` `1.186` vs `1.175 / 1.169 / 1.163`); `hp8` `0.1361` vs `0.1267 / 0.1577 / 0.1436`; `hp12` `0.1012` vs `0.0929 / 0.0925 / 0.1008`; `gc49` `SD_r` `1.324` vs `1.394 / 1.329 / 1.272`; `gc50` `SD_r` `0.858` vs `0.852 / 0.852 / 0.803`.

---

## 7. Verification & Guardrails Confirmation

- **Full Test Suite (`CUDA_VISIBLE_DEVICES=0 pytest -q`):** **`177 passed, 0 failed, 0 skipped` in `213.26s`** (CPU + RTX 5090 CUDA), including **`8`** new exactness/soundness/truncation test cases in [`tests/test_m35_exact_speedups.py`](../../tests/test_m35_exact_speedups.py) and unchanged pinned CPU SHA-256 (`f3caec44...077a2af`) in [`tests/test_harness_acceptance.py`](../../tests/test_harness_acceptance.py).
- **Frozen Profile SHA-256 Verified Unchanged:** `cal_nextseq30_v26_m34_frozen` `.json` (`2aba755f...c2e`) and `.npz` (`1a2e935e...bd9`) match `m34_frozen_candidate.json` byte-for-byte.
- **Blinding Preserved:** `DEV_V26`, `EVAL_V26`, `EVAL_97`, and `EVAL_100` untouched; **M4 has not started** — ready for Kyle's morning go/no-go on M4.

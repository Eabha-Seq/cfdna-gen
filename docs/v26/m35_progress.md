# v2.6 Milestone M3.5 Progress Log — Closing the `latON` Throughput Tail on Frozen Exp 8

**Date:** 2026-12-08 UTC  
**Branch:** `feat/v26-calibration` (starting from M3.4 frozen Exp 8 commit `ed76d52`)  
**Goal:** Achieve `>= 1.0M reads/s` CUDA FASTQ `latON` on **at least `29/30` seeds** of a fresh uncontended 30-seed run (median `>= 1.205M r/s`), with the sampled distribution **100% identical in law** to `dd5c6c7`/`ed76d52`, `0` unscored reads, exact acceptance `>= 2%`, no statistical regression on `seed = 2600` 5-fold `CAL_30` OOF (`full862` LR/RF near `0.731 / 0.667`, `CG < 0.5%`), and all tests passing.  
**Hard Rules:** `CAL_30` only (`cal_nextseq30_v26_m34_frozen` & `m33_exp8_{full30,f0..f4}`). Zero access to `DEV_V26`, `EVAL_V26`, `EVAL_97`, `EVAL_100`. No M4 start. No merge/push to `main`. Do not change fitted parameters, 862 features, or classifiers. Never trade exactness for speed.

---

## Step 1 — Profiling Slow vs Fast Seeds & Exact Envelope Tightening Potential

Launching GPU 0 profiler to measure:
1. Exact CUDA-synchronized wall-time breakdown (`setup`, `plan` Stages 1/2/3 + Stratum 1, `render + errors`, `FASTQ write + SHA-256`) on fast majority, slow majority (`104, 27000, 27001, 27029`), and slow minority (`27002, 27022, 27023`) seeds.
2. Exact tilt-bound decomposition (`cluster mean` vs `z - mu_c` vs `seq_resid`) and exact mathematical speedup potential of:
   - Multi-anchor / per-cluster cached exact `block_max`,
   - Exact Lagrangian `(λ_gc, λ_cpg)` joint coupling relaxation,
   - Base `build_genome_block_max` runtime (CPU vs GPU) & CUDA kernel/FASTQ hot-path overhead.

### Step 1 Findings (CUDA-synced breakdown on 10 seeds, `cal_nextseq30_v26_m34_frozen`, `0` unscored)

Profiling [step1_profile_slow_seeds.json](/mnt/cc/v2_real_validation/v26_cal/m35/step1_profile_slow_seeds.json) revealed that **75%+ of the slowdown on tail seeds (`3.09–3.52 s`, `0.57–0.65M r/s`) comes from 4 exact-envelope / hot-path inefficiencies**, NOT primarily Stratum 0 (`0.28–0.51 s` total for all `1.9M` genomic reads):

1. **`_sample_unmapped_gpu`: `246–1,358 ms` (up to 39% of total runtime!)** — Generating just `~0.5–1.0%` unmapped reads runs 20 chunk loops rejecting Markov-1 draws against global `w_max_true ≈ 210` (`p1_lut_gpu` + `comp_scale_gpu`).
2. **`_plan_contributor_torch` Stratum 1 (SNPs): `237–818 ms` (49–61% of planning!)** — `r_body_1bp = 13.75` (`r_c_1bp = 6.738` from rare `(44,1)→(45,2)` cell × `flank[7] = 1.581`) clamps almost every SNP to global `w_max_s1 = 39.43`, inflating `p_s1` to `0.510` (`28–100M` proposals to accept `111k` reads = `0.11–0.41%` acceptance) and extracting full 75 bp before Stage-1 pruning.
3. **`_sample_polyg_early_np` (CPU): `50–151 ms+` (worse across 20 small chunks on minority seeds)** — Rejects scatter poly-G (`k ∈ {0,1,2}` A/T errors on all-G) on CPU against global `w_max_true ≈ 219` instead of the exact scatter-support local max (`~50×` tighter).
4. **SE Render + GPU Pool waste:** Single-end (`not paired`) extracts BOTH `left` and `right` and runs `apply_copy_snps_window_torch` TWICE before discarding half; `_apply_pool_gpu` `rm_gpu` path evaluates base+delta flank/kmer4/hp 4 times with no Stage-1/2 early-exit; error tensors re-copied H2D on every chunk.

---

## Step 2 — Architecture of 4 Exact-in-Law Optimizations (Zero Parameter Changes, Zero Extra Disk Cache)

1. **Opt 1 — Exact Tilted `k_end`-mer Markov-1 Unmapped Proposal (`_sample_unmapped_gpu`):** Precompute exact Markov-1 prefix probability `P_unmap_k` (`4^k_end`) × `w_end` → draw `ke` directly from exact `Q_k ∝ P_unmap_k * w_end` (cancels `w_end` and `r_end7_max` identically to `1.0`), continue exact conditional Markov-1 chain for `k_end..rl-1`, accept via exact Stage-1 (`w_comp / w_comp_max`) + Stage-2 (`w_comp * w_tail / (w_comp_max * m_tail_u)`) using joint 64-state DP `fl_ik4_cap_u`.
2. **Opt 2 — Exact Local-Support Bound for `_sample_polyg_early_np`:** Compute exact tight `w_max_local <= w_max_true` over the reachable scatter/prefix support (with runtime belt-and-suspenders check `w <= w_max_local`).
3. **Opt 3 — Single-Strand SE GPU Render + Pre-Fused GPU Pools + Hoisted Error Tensors:** Extract and apply SNPs to `r1` strand only when `(not paired) and (not has_special)`; pre-fuse base+delta tensors and add exact Stage-1 (`7-bp`) + Stage-2 (`comp`) early-exit to `_apply_pool_gpu` `rm_gpu` path; hoist `err_ctx_*` H2D copies outside the chunk loop.
4. **Opt 4 — Exact Per-SNP 4-Region Stratum-1 Bound + Isolated-SNP Stage-1 `7-bp` Early-Exit:** For isolated SNPs (`gap >= k_valid_se`, `>94%` of SNPs), compute on GPU exact local `(dg, dc, gc_50_min, gc_50_max, cpg_50_max)` + exact `2*k_end`-window mutated `w_end_local_max` + exact `(48, 48, 7)` range-max LUTs across 4 exact offset regions (`[0..k_end)`, `[k_end..9)`, `[9..50)`, `[50..k_valid_se)`), plus Stage-1 `7-bp` early-exit before 75-bp gather on isolated body proposals (cutting `p_s1` from `0.51` → `~0.15` and `plan_s1_ms` by `~5–8×`).

---

## Step 3, Step 4 & Step 5 — Implementation, Bug Catch & Post-Fix Audit (Complete)

### Step 3 — Opts 1–4 + Step 3B Polishes + Final-Batch `[S0, S1]` Uniform-Subsampling Fix
- Implemented Opts 1–4 + Step 3B polishes (`_HUMAN_COND4_CDF_NP` 4-base Markov-1 LUT, single pre-chunk batching for GPU unmapped & SE pools, exact mutated `121`-bp window bound for non-isolated SNPs, larger `bm_batch`, per-copy `_snp_s1_cache`, hot-path sync removal) in [`cfdna_gen/engine.py`](../../cfdna_gen/engine.py).
- **Pre-Commit Step 5A Bug Catch & Fix:** The initial paired twin `t`-test on `1.0B` reads caught a subtle `-0.18%` `*CG*` / `+0.35%` `dup32` tail bias when a single loop iteration appended `[S0, S1_fast, S1_gen]` into `acc_p5_parts` / `acc_p5_p` and overshot `n_u_copy`: sequential slicing `[:need_rem]` truncated the Stratum-1 SNP tail at the end of the concatenated batch. Fixed in both CPU (`_plan_contributor_np` via `rng.permutation`) and CUDA (`_plan_contributor_torch` via `torch.randperm`) planners to uniformly subsample across `[S0, S1]` when `len(parts) > 1`, and locked with `test_final_batch_stratum1_no_truncation_bias[cpu,cuda]` in [`tests/test_m35_exact_speedups.py`](../../tests/test_m35_exact_speedups.py).

### Step 4 (Post-Fix) — Uncontended 30-Seed Throughput Verification
**Uncontended RTX 5090 FASTQ `latON` (`2M` reads, `cal_nextseq30_v26_m34_frozen`, `/dev/shm`, `0` unscored reads everywhere; [step4_throughput_verify.json](/mnt/cc/v2_real_validation/v26_cal/m35/step4_throughput_verify.json)):**

| Set | Seeds | Min | p10 | Median | Mean | Max | `>= 1.0M r/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fresh 30 (`latON`, Official Bar)** | `35000..35029` | **`1.143M`** | **`1.298M`** | **`1.510M`** | **`1.492M`** | `1.718M` | **`30 / 30 (100%)`** |
| **Repro 30 (`latON`, vs M3.4)** | `27000..27029` | **`1.146M`** | **`1.291M`** | **`1.541M`** | **`1.518M`** | `1.737M` | **`30 / 30 (100%)`** |
| *Baseline M3.4 (`ed76d52`)* | `27000..27029` | *`0.572M`* | *`0.620M`* | *`1.205M`* | *`1.098M`* | *`1.371M`* | *`21 / 30 (70.0%)`* |
| **M3.3 Verify 5 (`latON`)** | `101..105` | **`1.211M`** | **`1.313M`** | **`1.489M`** | **`1.506M`** | `1.708M` | **`5 / 5 (100%)`** |
| **CUDA `latOFF` (3-seed)** | `101..103` | `1.722M` | `1.739M` | **`1.807M`** | `1.785M` | `1.825M` | **`3 / 3 (100%)`** |
| **CPU 1-worker (`100k`, `seed 101`)** | `101` | — | — | `latOFF`: `3,774.5 r/s` | `latON`: `2,435.6 r/s` | — | — |

- **Speedups vs `ed76d52` (`27000..27029`):** floor (`min`) **`2.00×`**, `p10` **`2.08×`**, `median` **`1.28×`**, `mean` **`1.38×`**; minority `cluster 0` (`n=3`) jumped from `0.572M–0.886M` (`med 0.622M`) to **`1.292M–1.418M` (`med 1.294M`, `2.08×`)**; `p_s1` dropped `5.4×` (`0.510 → 0.0946`); `0` seeds `< 1.05M` across all `65` `latON` seeds; base acceptance `13.00% >= 2%`; Fresh 30 checked min (`35003`) `actual_eff_acc = 2.23%` (`est 2.84%`); slowest repro seed `27000` `actual_eff_acc = 1.84%` (`est 2.39%`, up `1.77×` from `ed76d52`'s `1.04%`); `0` unscored reads.

### Step 5 / 5B / 5C (Post-Fix) — Exactness-in-Law, `seed = 2600` OOF & 3-Replicate Jitter
- **Paired Twin `t`-Test ([step5_paired_twin_audit.json](/mnt/cc/v2_real_validation/v26_cal/m35/step5_paired_twin_audit.json)):** `600 vs 600` (`1.2B vs 1.2B`) has **`0/862` Bonferroni**, **`0/862` BH-FDR** (`q_min = 0.9999`, `max |t| = 3.0109`), `CG` `+0.0239%` (`p=0.115`), `dup32` `-0.0064%` (`p=0.927`), `ed_p0_CG` `+0.0202%` (`p=0.753`); `500 vs 500` (`1.0B vs 1.0B`) also **`0/862`** Bonferroni & BH-FDR.
- **Twin-Heldout 5-Fold GroupKFold & Geometry ([step5c_synth_draw_jitter_and_groupkfold.json](/mnt/cc/v2_real_validation/v26_cal/m35/step5c_synth_draw_jitter_and_groupkfold.json)):** `500v500` `Old vs Post` **`0.4992` LR / `0.4990` RF**, `600v600` **`0.4857` / `0.4971`** (down from pre-fix `Pre vs Post` `0.5667 / 0.5306`); SVD spectrum medians `1.0001 / 0.9988 / 0.9986`; Energy distance `p = 1.0`; `SD_new/SD_old = 0.9995`; cross-fold cosine **`-0.0054`** (down from `+0.0354`); `(CAL_30 - Old)` projection `p >= 0.18` on all `6/6` blocks.
- **`seed = 2600` 5-Fold `CAL_30` OOF ([step5_oof_rescore_and_equiv.json](/mnt/cc/v2_real_validation/v26_cal/m35/step5_oof_rescore_and_equiv.json) & `step5c`):** `rep1/2/3` `full862` LR = `0.7853 / 0.6757 / 0.7973` (**`0.7528 ± 0.0670`**, `10`-seed **`0.7697 ± 0.0580`**), RF = `0.6577 / 0.6233 / 0.6957` (**`0.6589 ± 0.0362`**, `10`-seed **`0.7010 ± 0.0343`**), matching `dd5c6c7_old` (`0.7307 / 0.6667`, `10`-seed `0.7623 / 0.6912`); `CG` rel excess = **`+0.1137% ± 0.2576%`** (`+0.128%, -0.151%, +0.364%`); `2×2` Train/Eval confirms `±0.06` LR / `±0.036` RF spread is pure synthetic-draw MC jitter.
- **Full Pytest Suite (`CUDA_VISIBLE_DEVICES=0 pytest -q`):** **`177 passed, 0 failed, 0 skipped` in `213.26s`** (CPU + CUDA, incl. `8` M3.5 exactness/soundness/truncation tests and pinned CPU SHA-256 `f3caec44...077a2af`).
- **Final Docs:** Written [m35_results.json](m35_results.json) & [m35_summary.md](m35_summary.md). M4 not started; `DEV_V26`, `EVAL_V26`, `EVAL_97`, `EVAL_100` untouched.

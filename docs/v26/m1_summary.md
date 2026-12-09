# v2.6 Milestone M1 Summary — Exact 6-mer 5'-End Model

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (branched off `feat/v26-split-lock` `e62695e`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`n = 30`: `15 F`, `15 M` from `PRJNA400134`, research-only)  
**Blinding Confirmation:** `EVAL_V26`, `DEV_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. No `PREREGISTRATION` file, `README`, HF model card, or website copy was modified.  
**Structured Data:** [m1_results.json](m1_results.json) (M0 baseline: [m0_attribution.md](m0_attribution.md), [m0_attribution.json](m0_attribution.json))

---

## 1. Exit Verdict (What Passed vs What Failed)

**M1 Exit Bar (`100` synth × `2M` reads vs `CAL_30` on fast path: `end4` and `end_dinuc` `median |d| <= 0.2`)**

| Configuration (`n_synth = 100`, `2M` reads/sample, `latents = OFF`) | `end4` `med \|d\|` | `end_dinuc` `med \|d\|` | `end_dinuc` `pos 0..4` `med \|d\|` | `end_dinuc` `pos 5` `(b5,b6)` `med \|d\|` | Exit Bar (`<= 0.2`) |
|---|---:|---:|---:|---:|:---:|
| M0 Rung 1 — dosage proposal only | `6.2889` | `10.4906` | — | — | FAIL (baseline) |
| M0 Rung 2 — `+ v2.5 theta` (no errors/pools) | `0.8669` | `1.1273` | — | — | FAIL (`v2.5` baseline) |
| M0 Rung 5 — full `v2.5` (`+ errors + pools + latents`) | `0.2788` | `0.3919` | — | — | FAIL (`v2.5` baseline) |
| **M1 Clean (`m1_clean`: dosage + exact 6-mer end table)** | **`0.0628`** | **`0.0405`** | **`0.0328`** | `12.1941` | **PASS** |
| **M1 + `v2.5` errors (`m1_plus_errors`: SNPs/indels/Q-errors/softclip)** | **`0.1328`** | **`0.1696`** | **`0.1364`** | `12.2428` | **PASS** |
| **M1 + `v2.5` errors + `v2.5` pools (`m1_plus_errors_and_pools`)** | **`0.5192`** | **`0.9858`** | `0.8706` | `11.6238` | **FAIL** |

### What Passed
1. **Exact 6-mer end model passes the M1 exit bar with wide margin on both `m1_clean` and `m1_plus_errors`** (scored vs untruncated full-BAM `CAL_30`, `cal30_features_full_gw.npz`):
   - `m1_clean` vs M0 Rung 2 (`+ v2.5 theta`): `end4` `median |d|` drops **13.8×** (`0.8669 → 0.0628`, `max |d| = 0.3340`, `p90 |d| = 0.1418`); `end_dinuc` `median |d|` drops **27.8×** (`1.1273 → 0.0405`; `pos 0..4` = `0.0098, 0.0237, 0.0355, 0.0522, 0.0699`).
   - `m1_plus_errors` vs M0 Rung 3 (`0.7551` / `1.0119`): both `end4` (`0.1328`) and `end_dinuc` (`0.1696`) still pass `<= 0.2` even without pre-compensating the 6-mer weights for post-acceptance sequencing errors.
2. **Exact acceptance & zero unscored reads (CPU + CUDA)**:
   - Removed all `0.9995`/`0.9998`/`0.999` quantile caps and removed the unfiltered proposal fallback in both `_plan_contributor_np` and `_plan_contributor_torch` (`cfdna_gen/engine.py`). Exhausting the rejection loop budget now raises `RuntimeError` loudly.
   - Replaced the legacy Stage-2 cap with an exact coupled DP supremum over all $4^{50}$ strings (`_stage2_true_max`, zero quantile clipping).
3. **Read-centric SE sampling & 5'-end-preserving epigenetic length shifts**:
   - In SE mode, `_ExactDosageSampler` proposes `p5` directly with symmetric left margin (`min_pos = 550`), evaluates 5' 6-mers at `p5` independent of fragment length, and draws `fl` after acceptance so minus-strand 5' ends are bit-for-bit invariant to length. Epigenetic shifts and `fragment_lengths` overrides preserve exact `p5` on both strands.
   - `+` vs `-` strand symmetry on `m1_clean` (`100 × 2M`): `end4` max abs diff = `0.000513` (mean `0.000042`); `end_dinuc` max abs diff = `0.001242` (mean `0.000254`).
4. **Full unit test suite**: **`pytest -q` → `128 passed, 0 failed`** across CPU and CUDA (`NVIDIA GeForce RTX 5090`), including `10` new M1 tests in `tests/test_m1_end_model.py` covering exact analytical proposal $\chi^2$, 4,096-entry 6-mer $\chi^2$ + spiked tail motifs + strand-conditional 6-mer $\chi^2$, zero unscored reads + loud `RuntimeError` on loop budget exhaustion, read-centric SE minus-strand length invariance, epigenetic shift 5'-end invariance, coupled DP Stage-2 true-max bound, and profile save/load round-trip.

### What Failed / Important Caveats for M2–M4
1. **Adding `v2.5`'s unscored post-acceptance pools breaks the exit bar (`m1_plus_errors_and_pools`: `end4 = 0.5192`, `end_dinuc = 0.9858` — FAIL)**:
   - In `cal_nextseq30_v25`, `low_mapq_rate = 4.32%`, `repeat_pool_rate = 1.50%`, `unmapped_rate = 0.68%`, `pileup_rate = 0.43%`, and `polyg_rate = 0.07%` (`~7.0%` combined) overwrite rendered reads *after* rejection sampling with sequences that do not follow the `CAL_30` 5' end-motif distribution. (In `v2.5`, closed-loop `theta` had been warped to compensate for this dilution; once the genomic end model is exact, uncalibrated pool overwrites actively corrupt `end4` by `+0.39` and `end_dinuc` by `+0.82`.) M2/M3 will need end-consistent or explicitly conditioned pools.
2. **`end_dinuc` position 5 (`bases 5..6`) lies outside the 6-mer window (`0..5`)**:
   - While `pos 0..4` (`80/96` dinucleotides) have `median |d| = 0.0328`, `pos 5` (`(5,6)`, `16/96` dinucleotides) sits at `median |d| = 12.1941` (`max |d| = 30.1692`), causing `end_dinuc` `LR AUC = 1.000` despite `median |d| = 0.0405`. Base 6 carries residual cleavage/position preference beyond the 6-mer table (to be addressed in M2 alongside bulk sequence/positional structure).
3. **Out-of-scope blocks (`kmer4`, `gc_hist`, `posbase`, `full862`) and cohort dispersion (`sdR`) are untouched in M1**:
   - Because M1 sets `theta = 0` (Stage-2 off) and `latents = OFF`, `kmer4` (`4.1589`), `gc_hist` (`2.9903`), `posbase` (`2.6337`), `full862` (`1.0379`), and `sdR ≈ 0.17–0.25` (`RF AUC = 1.000`) remain unaddressed until M2–M4. On `end4` (`m1_clean`), `LR AUC = 0.1833` (sub-0.5 nested-ball linear artifact from zero mean shift + `sdR = 0.205`, whereas `RF AUC = 1.000` detects the 5× variance mismatch).
4. **Legacy truncated `step6` `CAL_30` cache (`cal30_step6`)**:
   - Logged for auditability alongside the untruncated `cal30_gw` headline: `m1_clean` scores `end4 = 0.0947`, `end_dinuc = 0.2084` (`pos 0..4 = 0.1265`) vs `cal30_step6` because `step6`'s floor-stride truncation drops the trailing ~4.6% of each `CAL_30` BAM (`chrX`/`chrY`/`KI`/`GL`/unmapped).

---

## 2. 6-mer Fit Summary (`CAL_30` + Engine Proposal)

- **Real `CAL_30` counts** (`extract_bam_end6_counts`, all primary N-free reads across 30 BAMs): `362,788,539` reads (`min = 513`, `median = 60,903.5` per 6-mer). Equal-sample weighting (`mean_s P_s(k6)`) was used to match sample-level `CAL_30` means (max relative difference vs read-pooled counts: `17.14%` due to 8M–26M depth spread).
- **Engine proposal counts** (`build_proposal_end6_counts`, `100,000,000` proposals = `50M F + 50M M` from `cal_nextseq30_v25` dosage `bin_weights`, read-centric SE, exact N-free 50-bp filter): `95,808,919` N-free proposals in `7.1s` (`4,096 / 4,096` contexts present; `min = 348`, `median = 22,324.0`).
- **Fitted exact ratio table (`fit_end6_table`, `pseudocount = 0.5`)**:
  - `w_min = 0.007295`, `w_median = 0.851137`, `w_max = 11.749477`
  - **Expected exact acceptance rate (`w / max(w)`):** `8.511%` (zero loop-budget failures across all `100 × 2M` samples)
  - Saved M1 profile (local scratch): `/mnt/cc/v2_real_validation/v26_cal/profiles/cal_nextseq30_v26_m1.{npz,json}`

---

## 3. Full 6-Block Scorecard (`100` Synth × `2M` Reads vs Untruncated `CAL_30`)

| Config | Block | LR AUC | RF AUC | `med \|d\|` | `p90 \|d\|` | `max \|d\|` | `med sdR` |
|---|---|---:|---:|---:|---:|---:|---:|
| `m1_clean` (Rung 2 equiv) | **`end4`** | `0.1833` | `1.0000` | **`0.0628`** | `0.1418` | `0.3340` | `0.2049` |
| `m1_clean` (Rung 2 equiv) | **`end_dinuc`** | `1.0000` | `1.0000` | **`0.0405`** | `7.2332` | `30.1692` | `0.1663` |
| `m1_clean` (Rung 2 equiv) | `kmer4` | `1.0000` | `1.0000` | `4.1589` | `10.3315` | `15.7215` | `0.2037` |
| `m1_clean` (Rung 2 equiv) | `gc_hist` | `1.0000` | `1.0000` | `2.9903` | `6.2819` | `9.5248` | `0.2457` |
| `m1_clean` (Rung 2 equiv) | `posbase` | `1.0000` | `1.0000` | `2.6337` | `8.0973` | `23.8287` | `0.2536` |
| `m1_clean` (Rung 2 equiv) | `full862` | `1.0000` | `1.0000` | `1.0379` | `7.6379` | `30.1692` | `0.2153` |
| `m1_plus_errors` (Rung 3 equiv) | **`end4`** | `0.8003` | `1.0000` | **`0.1328`** | `0.5592` | `1.8279` | `0.2052` |
| `m1_plus_errors` (Rung 3 equiv) | **`end_dinuc`** | `1.0000` | `1.0000` | **`0.1696`** | `7.2671` | `30.1170` | `0.1657` |
| `m1_plus_errors` (Rung 3 equiv) | `kmer4` | `1.0000` | `1.0000` | `4.0960` | `9.9773` | `16.9689` | `0.2027` |
| `m1_plus_errors` (Rung 3 equiv) | `gc_hist` | `1.0000` | `1.0000` | `3.2684` | `6.4230` | `9.4045` | `0.2346` |
| `m1_plus_errors` (Rung 3 equiv) | `posbase` | `1.0000` | `1.0000` | `2.7678` | `8.2767` | `23.9229` | `0.2537` |
| `m1_plus_errors` (Rung 3 equiv) | `full862` | `1.0000` | `1.0000` | `1.2622` | `7.6221` | `30.1170` | `0.2165` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `end4` | `0.9667` | `1.0000` | `0.5192` | `2.1655` | `5.4573` | `0.2253` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `end_dinuc` | `1.0000` | `1.0000` | `0.9858` | `6.7834` | `25.6670` | `0.1707` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `kmer4` | `1.0000` | `1.0000` | `4.0435` | `8.2112` | `13.8873` | `0.2176` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `gc_hist` | `1.0000` | `1.0000` | `3.2613` | `4.5623` | `4.8897` | `0.2508` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `posbase` | `1.0000` | `1.0000` | `2.5791` | `7.9016` | `23.6663` | `0.2698` |
| `m1_plus_errors_and_pools` (Rung 4 equiv) | `full862` | `1.0000` | `1.0000` | `1.6953` | `6.5251` | `25.6670` | `0.2296` |

---

## 4. Commits on `feat/v26-calibration`

1. `d673fc5` — `feat(v2.6-m0): add FASTQ-level fast 862-feature extractor and in-memory engine fast path`
2. `8f4b33b` — `docs(v2.6-m0): add M0 attribution report, 5-rung ablation table, and male CAL_30 chrY yield`
3. `b8a6da2` — `feat(m1): exact 6-mer end model, read-centric SE, true-max rejection & tests`
4. *(this commit)* — `docs(v2.6-m1): add M1 summary and CAL_30 exit evaluation results`

**Stopped at M1 per plan. M2 has not been started.**

# `cfdna-gen` `v2.6` Pre-Registration (**DRAFT — NOT LOCKED; PENDING KYLE APPROVAL**)

> [!CAUTION]
> **DRAFT — NOT LOCKED; PENDING KYLE APPROVAL.**
> This document is a pre-unseal **DRAFT** prepared from `CAL_30` and `DEV_V26` dress-rehearsal evidence ([`m4_dev_rehearsal.md`](m4_dev_rehearsal.md), [`m4_dev_results.json`](m4_dev_results.json)).
> **`EVAL_V26` (`n = 100`) remains LOCKED and SEALED.** Zero `EVAL_V26` FASTQ downloads, alignments, feature extractions, or inspections are authorized until Kyle resolves the 4 morning sign-off decisions in Section 8, finalizes `PREREGISTRATION_V26.md` (updating/superseding the locked split stub [`PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md)), and locks it in git before execution.

---

## 1. Governance, Licensing & Single-Shot `EVAL_V26` Seal

- **Locked Split Stub & Integrity:** Split assignment is governed by [`PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md) and [`v26_split_manifest.json`](v26_split_manifest.json) (`sha256: e82ce2e8bcbf5946bcffb852577a1a70b4202a6dbf757963a16ebb1786d949c0`, `seed = 2600` over `185` eligible `≥ 8M` NextSeq 500 SE75 runs disjoint from `docs/v25/selected_170.json`): `EVAL_V26` (`100`), `DEV_V26` (`60`), `unused_reserve` (`25`).
- **Single-Shot `EVAL_V26` Rule:** Once unsealed under a locked `PREREGISTRATION_V26`, **`EVAL_V26` permits at most ONE (1) pre-registered promotion attempt**. Any rerun, post-hoc threshold change, or model edit after unsealing `EVAL_V26` MUST be labelled **`POST_HOC`** and **cannot count as a pre-registered pass**.
- **Prior & Untouched Cohorts:**
  - `v2.5` `EVAL_97` / `EVAL_100` is **SPENT** (`0/8` bars, `2026-12-06T22:56Z`).
  - `unused_reserve` (`n = 25`) and **Tartu EGA (`85 bp ~0.32×`)** remain **completely untouched**.
- **`PRJNA400134` Licensing & Label Boundaries:** Flagged explicitly as **internal / research-only pending commercial license review** — nothing from `PRJNA400134` is externally citable or cleared for public claims. `PRJNA400134` has **zero clinical outcome labels, zero fetal fraction measurements, and zero clinical fetal sex labels**; no new clinical claims may be invented from this evaluation.

---

## 2. Candidate Under Test & Frozen Artifact Hashes

| Artifact / Component | Exact Identifier / Specification | Verified Hash / Status |
|---|---|---|
| **Candidate Profile** | `v26_m34_frozen_exp8` (`cal_nextseq30_v26_m34_frozen`, fitted on `CAL_30` only) | `json`: `2aba755feb82da25381e70be190c5fdb23c416306f60cdf4ec38cf0ac8da8c2e`<br>`npz`: `1a2e935ef09dbe7f00da475fffe0d0ff69663ce10a5a2c2c372130219b047bd9` |
| **Engine Commit** | `feat/v26-calibration` M3.5 engine `fd003668c9819ce68e83c760d9e0260fe322a4ce` (`fd00366`) | `177/177` pytest; `1.2B vs 1.2B` paired `t`: `0/862` BH-FDR (`q_min = 0.9999`) |
| **M4-DEV Test Restoration** | Restored `rms_gc < 1.35` & matched `seed=3532` in `tests/test_m35_exact_speedups.py` | `8/8 passed in 55.79s`; commit `[TBD upon final lock]` |
| **BAM Feature Extractor** | **Bit-exact untruncated ceil-stride `500k` (`feat862_gw`)**: iterate all primary reads (`not (is_secondary or is_supplementary)`) with `stride = max(1, (total_approx + 499_999) // 500_000)` (`total_approx = max(1, mapped + unmapped)`), RC-orient reverse-mapped reads, keep first `500_000` clean (`all(a50 < 4)`), call `compute_feature_vector(x_arr, k=50)` | Verified `max_abs_diff = 0.0` on `SRR5975046` (`cal30_features_full_gw.npz[0]`) |
| **Banned Extractor** | Legacy `step6` floor-stride (`feat862_step6_legacy`) | **Explicitly banned**: injects `-5.16%` fake `CG` shift & `+0.165/+0.230` fake `full862` AUC |

---

## 3. Post-Unseal `EVAL_V26` QC & Independent Blind Aneuploidy Screen

Upon unsealing `EVAL_V26` (`n = 100`), apply the exact `v2.5`-matched technical QC and blind non-WisecondorX aneuploidy screen specified in [`PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md):

1. **Technical WGS QC:** Align with `bwa-mem2.avx2` against GRCh38 primary assembly (`read_len = 75 bp`), require BAM `> 100 MB` and `WisecondorX convert --binsize 5000` `wx_auto ≥ 4,000,000` (`--yfrac 0.000509` for fetal sex inference).
2. **Blind `100 kb` Non-WisecondorX Aneuploidy Screen:** `MAPQ ≥ 20` primary start-deduplicated counts in `100 kb` GRCh38 bins (`non_n ≥ 0.90`, `0.30 ≤ GC ≤ 0.62`, median `≥ 50`), degree-3 polynomial GC fit across autosomes excluding `chr13/18/21`, robust MAD Z-scores on `{chr13, chr18, chr21, chrX}` (`chrX` stratified by inferred fetal sex at `y_frac < 0.000509`).
3. **Dual Reporting (`EVAL_V26_clean` + `EVAL_V26_100`):** Primary screen-negative cutoff `|Z_rob| ≥ 4.0` (with `|Z_rob| ≥ 3.5` sensitivity check). For reference, `DEV_V26` flagged `2/60` (`3.3%`: `SRR5975249`, `SRR5975399`) and `v2.5` flagged `3/170` (`1.76%`). **Both filtered `EVAL_V26_clean` and unfiltered `EVAL_V26_100` MUST be reported side-by-side** in the final evaluation.

---

## 4. Comparators (All Scored Identically on `EVAL_V26`)

Every comparator below is scored with the exact same `feat862_gw` features, 5-fold stratified CV protocol, and cluster bootstrap:

1. **`v2.5` Baseline (`cal_nextseq30_v25`):** `100` synthetic samples (`50 F + 50 M`, `2M` reads/sample) from `m0_2_ablation_features.npz['rung5_plus_latents_full_v25']` (`json: b2c31a31…1184`, `npz: 1ce46293…cacb`).
2. **`v2.6` Frozen Exp 8 `latOFF` Ablation:** `200` synthetic samples (`100 F + 100 M`, `2M` reads/sample) with `enable_latents=False` (isolates sample-level dispersion & latent coupling contribution).
3. **Empirical Real-vs-Real & Exact Permutation Nulls + 80%-Power MDE:**
   - Pre-unseal real-vs-real reference (`CAL_30 vs DEV_V26`): `full862` LR `0.4256` / RF `0.3144` (`DEV_V26_clean`: `0.5230 / 0.4569`); `DEV_V26` internal 200-split `30v30` null: `full862` LR `0.5127 [0.318, 0.709]`, RF `0.5018 [0.294, 0.686]`, giving empirical CV inflation `1.369× LR / 1.347× RF` over Hanley-McNeil.
   - At `EVAL_V26` evaluation, compute exact 500-permutation Synth-vs-Real null (`p_perm = (1 + count >= obs) / 501`) per block/model.

| Design | HM `SE@0.50` | CV-Scaled `SE` (LR / RF) | 80% Power 1-Sided MDE (HM / CV LR) | 80% Power 2-Sided MDE (HM / CV LR) |
|---|---:|---:|---:|---:|
| **`100 vs 200` (`EVAL_V26` Primary)** | `0.0354` | `0.0485 / 0.0477` | `0.588 / 0.621` | `0.599 / 0.636` |
| `100 vs 100` (`EVAL_V26` Sensitivity) | `0.0409` | `0.0560 / 0.0551` | `0.602 / 0.639` | `0.615 / 0.657` |

---

## 5. Locked Multi-Draw Analysis Plan (`R = 5 × N_syn = 200` = `1,000` Samples = `2.0B` Reads)

- **Synthetic Generation:** `R = 5` independent draws of `N_syn = 200` samples (`1,000` total, `2,000,000` fragments/sample, `chunk_size = 200,000`, `collect_k = 50`, `collect_max_reads = 500,000`, `fetal_fraction = 0.10`, alternating sex `i % 2 == 0 -> 'F' else 'M'` giving `100 F + 100 M` per draw). Fixed disjoint seed ranges (separate from `DEV_V26`'s `40000..44199` / `45000..45199`): e.g. `draw0..4` = `50000..50199` through `54000..54199`, `latOFF` = `55000..55199` *(exact ranges locked at sign-off)*.
- **Classifiers & Stratified CV:** Exact 5-fold `StratifiedKFold(n_splits=5, shuffle=True)` stratified on `(y_real * 2 + is_male)` with `StandardScaler + LogisticRegression(C=0.1, max_iter=2000)` and `RandomForestClassifier(n_estimators=200, max_depth=6)` across all 6 blocks (`end4` 256, `posbase` 200, `gc_hist` 51, `kmer4` 256, `end_dinuc` 96, `full862` 862) plus scalars (`CG` from `kmer4` `dinuc16`, `dup32`, `hp8`, `hp12`, `gc_48..50`, `ed_p0_CG`).
- **Patient-Cluster Bootstrap & Permutations:** `B = 2,000` cluster-bootstrap replicates resampling the `N_real` real patients and per-draw `200` synthetic samples independently (preserving real-patient degrees of freedom across the `5` draws) for 95% CIs, plus 500-permutation exact `p`-values.
- **Secondary Matched-Power Diagnostic:** Score `20` random sex-stratified `30 vs 100` subsets of `EVAL_V26` (`15F+15M` vs `50F+50M`) to place `CAL_30 → DEV_V26 → EVAL_V26` on a single matched-power axis.

---

## 6. Formal Uncertainty, `"Can't Tell"`, and Boundary Decision Rules

| Tier | Condition | Required Label & Interpretation Rule |
|---|---|---|
| **Tier 1: Indistinguishable within power / `"can't tell"`** | 95% patient-cluster CI includes `0.50` **AND** `p_perm ≥ 0.05` | Label `"indistinguishable within power"` — ALWAYS paired with the `100 vs 200` 80%-power MDE (`0.599` HM / `0.636` CV-scaled). |
| **Tier 2: Detectable, within bar (`PASS-BAR`)** | 95% CI excludes `0.50` or `p_perm < 0.05`, **AND** 5-draw mean `≤ bar` | Label `PASS-BAR`. **Never describe as "indistinguishable"** (statistically detectable below bar). |
| **Tier 3: `FAIL`** | 5-draw mean `> bar` | Label `FAIL`. |
| **Boundary Tagging** | 95% patient-cluster CI straddles the pass bar | Append **`BORDERLINE PASS`** (if mean `≤ bar` and `CI_hi > bar`) or **`BORDERLINE FAIL`** (if mean `> bar` and `CI_lo ≤ bar`). |

---

## 7. Draft Pass / Fail Bars (Unloosened Baseline Bars + Empirical Evidence Reality Check)

The table below preserves the **existing unloosened `v2.6` bars verbatim** alongside the observed `CAL_30` and `DEV_V26` evidence and explicit `EVAL_V26` risk projections:

| Metric / Bar | Unloosened `v2.6` Bar | `CAL_30` Evidence (Exp 8) | `DEV_V26` Rehearsal Evidence (`60v200`) | `EVAL_V26` (`100v200`) Risk / Projection |
|---|---|---|---|---|
| `full862` OOF LR AUC | **`≤ 0.75`** | M3.4 `0.752 ± .014`; M3.5 `0.753 ± .067` | **`0.8528 ± 0.0177`** `[.785, .909]` (`30v100`: `0.759`) | **HIGH RISK FAIL:** Projected **`~0.88–0.92`** (`80` real train/fold) |
| `full862` OOF RF AUC | **`≤ 0.75`** | M3.4 `0.689 ± .054`; M3.5 `0.659 ± .036` | **`0.7772 ± 0.0173`** `[.718, .831]` (`30v100`: `0.696`) | **HIGH RISK FAIL:** Projected **`~0.81–0.85`** |
| `CG` relative excess | **`< 0.5%`** (`\|rel\|`) | M3.4 `+0.268%`; M3.5 `+0.114%` | **`-0.671% ± 0.138%`** (`-0.060%` vs `CAL_30`) | **HIGH RISK FAIL:** `n=30` vs `n=100` oracle `SE = 0.96%` (~60% fail rate) |
| Median `SD_ratio` (`full862`) | **`[0.75, 1.35]`** | M3.4 `0.959` | **`0.915`** (`p10–p90 [0.773, 1.118]`) | **LOW RISK (PASS)** |
| Throughput (`latON`, RTX 5090) | **`≥ 1.0M r/s` on `≥ 29/30` seeds** | Fresh30 `30/30` (`min 1.143M`, med `1.510M`) | Repro30 `30/30` (`min 1.146M`, med `1.541M`) | **PASS** (`65/65` `latON` seeds `≥ 1.14M r/s`) |
| Acceptance rate (`2M` reads) | **`≥ 2.0%`** (per-seed vs cohort) | Base `13.0%`; Fresh30 `30/30 ≥ 2.05%` | Full60 **`58/60 (96.7%)`**: `27000` `1.84%`, `27022` `1.98%` | **FAIL if strict per-seed `≥ 2%`** (`2/60` tail seeds `< 2%`) |
| Unscored reads | **`0`** | `0` everywhere | `0` across `2.4B` rehearsal reads | **PASS** |
| Improvement over `v2.5` | Strict superiority | — | LR `1.000 → 0.853`, `max \|Glass\|` `14.1×`, `CG` `10.4×` | **PASS** |

---

## 8. Required Morning Sign-Off Checklist for Kyle (4 Decisions Before Locking & Unsealing `EVAL_V26`)

1. **Decision 1 — Go/No-Go on Unsealing `EVAL_V26` with Frozen Exp 8 (`fd00366`) vs Holding `EVAL_V26` Sealed for One Bounded Pre-EVAL Fix:**
   - Frozen Exp 8 is projected to score `~0.88–0.92` LR / `~0.81–0.85` RF on `EVAL_V26` (`100v200`), failing an unloosened `≤ 0.75` bar.
   - **Choice A:** Hold `EVAL_V26` sealed and authorize one bounded pre-EVAL fix targeting the `CAL_30`-visible `gc_42/43`, `gc_3`, and 4-mer residuals (`kmer4_AGTC/TAGC`, `ed_p5_AC` / `kmer4_GTAC` dispersion), and explicitly decide whether **only `CAL_30` (`n = 30`)** or **`CAL_30 + DEV_V26` (`n = 90`)** may be used for that refit.
   - **Choice B:** Unseal and spend the single `EVAL_V26` shot on frozen Exp 8 as-is (requires revising or accepting failure on the `≤ 0.75` bar).
2. **Decision 2 — Acceptance Bar Definition:**
   - Lock either **(A) Cohort / percentile bar** (`base_block >= 2.0%`, `p05 >= 2.0%`, `median >= 2.0%`, `>= 95%` of 60 seeds `>= 2.0%` — which Exp 8 passes at `58/60 = 96.7%`, `p05 = 2.218%`, `med = 4.305%`), OR **(B) Strict `100%` per-seed `>= 2.0%`** (which requires tightening the worst-case bound on seeds `27000` [`1.836%`] and `27022` [`1.982%`]).
3. **Decision 3 — `CG` Bar Calibration:**
   - With `n = 30` calibration vs `n = 100` evaluation (`SE = 0.96%`), an exact oracle fails `|< 0.5%|` ~60% of the time (`DEV_V26` already drifted `+0.616%` from `CAL_30`, `z = +0.62`).
   - Lock either **(A)** keep `< 0.5%` on `CAL_30` only and set `EVAL_V26` to **`≤ 2.0%` / `|z| ≤ 2.0`** (or `≤ 1.5%` if fitted on `n = 90`, `SE = 0.67%`), OR **(B)** keep `< 0.5%` on `EVAL_V26` knowing it is dominated by sampling noise.
4. **Decision 4 — Evaluation Scope & Multi-Draw `R = 5 × 200` Confirmation:**
   - Confirm whether `EVAL_V26` M4-EVAL is scoped strictly as the **862-feature calibration-fidelity gate** (`feat862_gw`) or also includes full-depth `bwa-mem2` + WisecondorX clinical panel runs (`V26-1A/1B`), and confirm the **`R = 5 × N_syn = 200` (`1,000` samples, `2.0B` reads)** multi-draw protocol + `20 × 30v100` power-deconvolution diagnostic.

---
*FOOTER: **DRAFT — NOT LOCKED; PENDING KYLE APPROVAL.** `EVAL_V26` remains sealed until Kyle approves Decisions 1–4 and locks the final `PREREGISTRATION_V26.md` in git.*

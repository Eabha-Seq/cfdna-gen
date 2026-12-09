# `cfdna-gen` `v2.6` Pre-Registration (**DRAFT — READY FOR KYLE TO LOCK**)

> [!CAUTION]
> **DRAFT — READY FOR KYLE TO LOCK (NOT YET LOCKED).**
> This document incorporates Kyle's five pre-registration decisions (`2026-12-09T08:26Z`, set prior to any `RESERVE_25` scoring), the frozen M5 candidate manifest ([`m5_frozen_candidate.json`](m5_frozen_candidate.json), local commit `142bbe3`), and the `n = 90` (`CAL_90 = CAL_30 + DEV_V26`) empirical real-vs-real baseline ([`m5_real_vs_real_baseline.json`](file:///mnt/cc/v2_real_validation/v26_cal/m5/m5_real_vs_real_baseline.json)).
> **`EVAL_V26` (`n = 100`) remains LOCKED and SEALED (`0/100` files on disk).** Zero `EVAL_V26` downloads, alignments, feature extractions, or inspections are authorized until Kyle explicitly locks the final `PREREGISTRATION_V26.md` in git. **`unused_reserve` (`RESERVE_25`, `n = 25`) is strictly scoring-only, once, against the frozen candidate and the bars below.**

---

## 1. Governance, Licensing & Single-Shot `EVAL_V26` Seal

- **Locked Split Stub & Integrity:** Split assignment is governed by [`PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md) and [`v26_split_manifest.json`](v26_split_manifest.json) (`sha256: e82ce2e8bcbf5946bcffb852577a1a70b4202a6dbf757963a16ebb1786d949c0`, `seed = 2600` over `185` eligible `≥ 8M` NextSeq 500 SE75 runs disjoint from `docs/v25/selected_170.json`): `EVAL_V26` (`100`), `DEV_V26` (`60`), `unused_reserve` (`25`).
- **Authorized Fitting Data (`CAL_90`):** Per Kyle's 8 Dec 2026 decision, M5 calibration fitted on **`CAL_90 = CAL_30 (30) + DEV_V26 (60)`** (`n = 90`: `46 F, 44 M`, `6` Cluster-0 samples).
- **Reserve & Single-Shot `EVAL_V26` Rules (Decision 5):**
  - `unused_reserve` (`RESERVE_25`, `n = 25`) is scored **first**, strictly **scoring-only, once**, against the frozen M5 candidate (`142bbe3`) and the pre-specified bars below. Zero tuning, refits, or result-driven reruns on `RESERVE_25`.
  - **`EVAL_V26` (`n = 100`) stays sealed (`0/100` on disk) until Kyle explicitly locks `PREREGISTRATION_V26.md`.** Once unsealed under a locked `PREREGISTRATION_V26`, `EVAL_V26` permits at most **ONE (1)** pre-registered promotion attempt. Any rerun, post-hoc threshold change, or model edit after unsealing `EVAL_V26` MUST be labelled **`POST_HOC`** and **cannot count as a pre-registered pass**.
- **Prior & Untouched Cohorts:**
  - `v2.5` `EVAL_97` / `EVAL_100` is **SPENT** (`0/8` bars, `2026-12-06T22:56Z`).
  - `EVAL_V26` (`n = 100`, `0/100` on disk) and **Tartu EGA (`85 bp ~0.32×`)** remain untouched.
- **Single-Run Gate-of-Record Rule:** Every throughput and acceptance gate of record (`Fresh 30` + `Repro 30` = `60` seeds) MUST come from **one single uninterrupted, uncontended GPU 0 run of all seeds** — never spliced per-GPU or per-seed reruns.
- **`PRJNA400134` Licensing & Label Boundaries:** Flagged explicitly as **internal / research-only pending commercial license review** — nothing from `PRJNA400134` is externally citable or cleared for public claims. `PRJNA400134` has **zero clinical outcome labels, zero fetal fraction measurements, and zero clinical fetal sex labels**; no new clinical claims may be invented from this evaluation.

---

## 2. Candidate Under Test & Freeze Status (Decision 1 — FROZEN)

| Artifact / Component | Exact Identifier / Specification | Verified Hash / Status |
|---|---|---|
| **Frozen M5 Candidate (`Exp 6B r0`)** | `cal_nextseq90_v26_m5_exp6b_r0_frozen` (`cal_nextseq90_v26_m5_exp6b_full90`: `K=16`, `ica_1d_gmm2`, `ica_gmm_min_weight=0.030`, `ica_coord_clip=4.50`, `r_clip=4.95`, `kmer4_ridge_rel=0.85`, `kmer4_ridge_floor=0.030`, `ortho_kmer4_basis=True`, 3-pass `n_pairs=64` GC-decoupled recentering, fitted on `CAL_90` only) | **FROZEN** (`chmod 444`)<br>Manifest: [`docs/v26/m5_frozen_candidate.json`](m5_frozen_candidate.json) (`sha256: 85aaa145e690…6a556c7`, commit `142bbe3`, code commit `6975536`)<br>`.json`: `d19b226cbe793ecf70c458b0b8de8ce950f0efc6fd47018ce7b058e1d1268b22`<br>`.npz`: `c9bbbad4557224edfcfdfd9b5bf05dc2a84b999c8f4b6b86489e54c09027081d` |
| **Unspliced 60-Seed GPU 0 Gate of Record** | [`m5_exp6b_60seed_gate_of_record.json`](file:///mnt/cc/v2_real_validation/v26_cal/m5/m5_exp6b_60seed_gate_of_record.json) (single uninterrupted uncontended GPU 0 run, `chunk_size=100,000`, `2M` reads/seed) | `sha256: 9e8caa5c26d023ca14103d22bc7dcdcef40ccc0a53bab6702aac532df85b6300`<br>Throughput: Fresh30 **`30/30 >= 1.0M`** (`min 1.170M, med 1.462M`), All60 **`60/60 >= 1.0M`** (`min 1.071M, med 1.484M`)<br>Acceptance: `base 13.23%`, `p05 2.49%`, `med 4.80%`, All60 **`58/60 >= 2.0%`** (`35023: 1.72%`, `27018: 1.46%`); **`0` unscored** |
| **Prior Frozen Comparator (`M3.4/M3.5`)** | `v26_m34_frozen_exp8` (`cal_nextseq30_v26_m34_frozen`, fitted on `CAL_30` only, engine `fd00366`) | `.json`: `2aba755f…8c2e`<br>`.npz`: `1a2e935e…7bd9` |
| **BAM Feature Extractor** | **Bit-exact untruncated ceil-stride `500k` (`feat862_gw`)**: iterate all primary reads (`not (is_secondary or is_supplementary)`) with `stride = max(1, (total_approx + 499_999) // 500_000)` (`total_approx = max(1, mapped + unmapped)`), RC-orient reverse-mapped reads, keep first `500_000` clean (`all(a50 < 4)`), call `compute_feature_vector(x_arr, k=50)` | Verified `max_abs_diff = 0.0` on `SRR5975046` (`cal30_features_full_gw.npz[0]`) |
| **Banned Extractor** | Legacy `step6` floor-stride (`feat862_step6_legacy`) | **Explicitly banned**: injects `-5.16%` fake `CG` shift & `+0.165/+0.230` fake `full862` AUC |

*(Superseded exploratory checkpoint: `Exp 5C` failed the unspliced 60-seed throughput gate at `58/60` and left `CAL_90` OOF RF at `0.774`; replaced by frozen `Exp 6B r0` above.)*

---

## 3. Post-Unseal QC & Independent Blind Aneuploidy Screen

Upon unsealing `RESERVE_25` (`n = 25`) or `EVAL_V26` (`n = 100`), apply the exact `v2.5` / `DEV_V26`-identical technical QC and blind non-WisecondorX aneuploidy screen specified in [`PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md):

1. **Technical WGS QC:** Align with `bwa-mem2.avx2` against GRCh38 primary assembly (`read_len = 75 bp`), require `samtools quickcheck` PASS, BAM `> 100 MB`, and `WisecondorX convert --binsize 5000` `wx_auto ≥ 4,000,000` (`--yfrac 0.000509` for fetal sex inference).
2. **Blind `100 kb` Non-WisecondorX Aneuploidy Screen:** `MAPQ ≥ 20` primary start-deduplicated counts in `100 kb` GRCh38 bins (`non_n ≥ 0.90`, `0.30 ≤ GC ≤ 0.62`, median `≥ 50`), degree-3 polynomial GC fit across autosomes excluding `chr13/18/21`, robust MAD Z-scores on `{chr13, chr18, chr21, chrX}` (`chrX` stratified by inferred fetal sex at `y_frac < 0.000509`).
3. **Dual Reporting (`clean` + `all`):** Primary screen-negative cutoff `|Z_rob| ≥ 4.0` (with `|Z_rob| ≥ 3.5` sensitivity check). For reference, `DEV_V26` flagged `2/60` (`3.3%`: `SRR5975249`, `SRR5975399`) and `v2.5` flagged `3/170` (`1.76%`). **Zero quiet exclusions: every flagged sample and exclusion reason must be documented before scoring, and both filtered (`clean`) and unfiltered (`all`) cohorts MUST be reported side-by-side.**

---

## 4. Empirical Real-vs-Real Reference Baseline (`CAL_90`, `n = 90`) & Comparators

Every comparator is scored identically with untruncated `feat862_gw`, 5-fold sex-stratified CV (`StandardScaler + LogisticRegression(C=0.1, max_iter=2000)` and `RandomForestClassifier(n_estimators=200, max_depth=6)`), and cluster bootstrap:

1. **`v2.5` Baseline (`cal_nextseq30_v25`):** `100` synthetic samples (`50 F + 50 M`, `2M` reads/sample) from `m0_2_ablation_features.npz['rung5_plus_latents_full_v25']`.
2. **`v2.6` Frozen Exp 8 Comparator (`cal_nextseq30_v26_m34_frozen`, `fd00366`):** `R = 5 × 200` `latON` + `200` `latOFF` samples (quantifies `M3.5 → M5` improvement on identical unseen real cohorts).
3. **`v2.6` M5 `latOFF` Ablation:** `200` synthetic samples (`100 F + 100 M`, `2M` reads/sample, `enable_latents=False`).
4. **Empirical Real-vs-Real Reference (`CAL_90`, untruncated `feat862_gw`):**
   - **Between-cohort real-vs-real (`CAL_30` vs `DEV_V26`, `30 vs 60`, `20`-seed CV + 500 sex-stratified permutations):**
     - `full862`: **LR `0.4914 ± 0.0402`** (`p_perm = 0.533`, perm null `0.498 ± 0.086`, `med = 0.499`, `p95 = 0.636`); **RF `0.4016 ± 0.0483`** (`p_perm = 0.898`, perm null `0.498 ± 0.078`, `med = 0.503`, `p95 = 0.616`).
     - All 5 sub-blocks are indistinguishable (`p_perm >= 0.35`): `end4` `0.482/0.416`, `end_dinuc` `0.475/0.398`, `kmer4` `0.531/0.430`, `gc_hist` `0.375/0.382`, `posbase` `0.511/0.481`. `DEV_V26_clean` (`30v58`): `full862` `0.5033 / 0.4091`.
     - Real-vs-real distributional shift (`DEV_V26 / CAL_30`): `CG` rel diff `+0.616%`, `full862` med/max `|Glass Δ| = 0.140 / 0.643`, median `SD_ratio = 1.058`.
   - **Repeated sex-stratified random splits of `CAL_90` (`R = 200` splits each of `45v45`, `30v60`, `25v65`):**
     - `full862` observed: `45v45` LR `0.490 ± 0.081` (`p95 = 0.623, κ = 1.323`), RF `0.486 ± 0.077` (`p95 = 0.610, κ = 1.254`); `30v60` LR `0.484 ± 0.084` (`p95 = 0.621, κ = 1.299`), RF `0.487 ± 0.083` (`p95 = 0.629, κ = 1.275`); `25v65` LR `0.487 ± 0.092` (`p95 = 0.626, κ = 1.340`), RF `0.487 ± 0.085` (`p95 = 0.621, κ = 1.250`).
     - Stable pooled empirical CV inflation over Hanley-McNeil: **`κ_LR = 1.3231`**, **`κ_RF = 1.2542`** (per-block `κ`: `end4` `1.341/1.221`, `end_dinuc` `1.316/1.276`, `kmer4` `1.334/1.333`, `gc_hist` `1.404/1.342`, `posbase` `1.297/1.242`).

| Design (`n1 vs n2`) | `SE_HM@0.50` | CV-Scaled `SE_cv` (LR / RF) | Empirical Real-vs-Real `null_p95` (LR / RF) | 80% Power 1-Sided `MDE_80` (LR / RF) | 80% Power 2-Sided `MDE_80` (LR / RF) |
|---|---:|---:|---:|---:|---:|
| **`25 vs 200` (`RESERVE_25`)** | `0.0614` | `0.0812 / 0.0770` | **`0.634 / 0.627`** | `0.702 / 0.691` | `0.728 / 0.716` |
| `30 vs 100` (`CAL_30` matched) | `0.0603` | `0.0798 / 0.0757` | `0.631 / 0.625` | `0.698 / 0.688` | `0.724 / 0.712` |
| `60 vs 200` (`DEV_V26`) | `0.0426` | `0.0563 / 0.0534` | `0.593 / 0.588` | `0.640 / 0.633` | `0.658 / 0.650` |
| `90 vs 200` (`CAL_90` OOF) | `0.0367` | `0.0486 / 0.0460` | `0.580 / 0.576` | `0.621 / 0.614` | `0.636 / 0.629` |
| **`100 vs 200` (`EVAL_V26` Primary)** | `0.0354` | `0.0469 / 0.0444` | **`0.577 / 0.573`** | `0.617 / 0.610` | `0.631 / 0.625` |
| `100 vs 100` (`EVAL_V26` Sensitivity) | `0.0409` | `0.0541 / 0.0513` | `0.589 / 0.584` | `0.635 / 0.628` | `0.652 / 0.644` |

- **Empirical `CG` Real-Sample Variability (`CAL_90`, `n = 90`):** `CG` mean `= 0.010623`, `SD = 0.000487`, **`SD_rel = 4.581%`**. Two-sample sampling `SE` between an `n = 90` calibration cohort and an independent evaluation cohort: `SE(90 vs 100) = 0.666%` (`P(|ΔCG| >= 0.5%) = 45.3%`; `P(|ΔCG| >= 1.5%) = 2.4%`); `SE(90 vs 25) = 1.036%` (`P(|ΔCG| >= 0.5%) = 62.9%`).

---

## 5. Locked Multi-Draw Analysis Plan (`R = 5 × N_syn = 200` = `1,000` Samples = `2.0B` Reads)

- **Synthetic Generation:** `R = 5` independent draws of `N_syn = 200` samples (`1,000` total, `2,000,000` fragments/sample, `chunk_size = 200,000`, `collect_k = 50`, `collect_max_reads = 500,000`, `fetal_fraction = 0.10`, alternating sex `i % 2 == 0 -> 'F' else 'M'` giving `100 F + 100 M` per draw) using fixed disjoint seed ranges locked in [`docs/v26/m5_frozen_candidate.json`](m5_frozen_candidate.json) (`RESERVE_25`: `latON` `210000..210199` through `214000..214199`, `latOFF` `219000..219199`; `EVAL_V26` seeds to be locked at final sign-off), plus `200` `latOFF` samples.
- **Classifiers & Stratified CV:** Exact 5-fold `StratifiedKFold(n_splits=5, shuffle=True)` stratified on `(y_real * 2 + is_male)` with `StandardScaler + LogisticRegression(C=0.1, max_iter=2000)` and `RandomForestClassifier(n_estimators=200, max_depth=6)` across all 6 blocks (`end4` 256, `posbase` 200, `gc_hist` 51, `kmer4` 256, `end_dinuc` 96, `full862` 862) plus scalars (`CG` from `kmer4` `dinuc16`, `dup32`, `hp8`, `hp12`, `gc_48..50`, `ed_p0_CG`).
- **Patient-Cluster Bootstrap & Permutations:** `B = 2,000` cluster-bootstrap replicates resampling the `N_real` real patients and per-draw `200` synthetic samples independently (preserving real-patient degrees of freedom across the `5` draws) for 95% CIs, plus 500-permutation exact `p`-values (`p_perm = (1 + count >= obs) / 501`).
- **Secondary Matched-Power Diagnostic:** On `EVAL_V26`, score `20` random sex-stratified `30 vs 100` subsets (`15F+15M` vs `50F+50M`) to place `CAL_30 → DEV_V26 → EVAL_V26` on a single matched-power axis.

---

## 6. Pre-Registered Decision Tiers & Pass/Fail Bars (**READY FOR KYLE TO LOCK**)

### 6.1 Real-vs-Real Anchored AUC Decision Tiers (Decision 2 — Option R2 + Pre-Registered `NEAR MISS` Band)
Every `full862` and per-block AUC MUST be reported alongside: (a) the matched-`n` empirical real-vs-real null upper bound `AUC_rr_p95(n)` (`0.577` LR / `0.573` RF at `100v200`; `0.634 / 0.627` at `25v200`), (b) the 80%-power `MDE_80(n)` (`0.617–0.631 / 0.610–0.625` at `100v200`; `0.702–0.728 / 0.691–0.716` at `25v200`), (c) excess AUC above the real-vs-real median `ΔAUC_rr = AUC_syn - 0.50`, and (d) standardized distance `z_rr = (AUC_syn - 0.50) / SE_cv(n)`.

| Tier | Condition (Both `EVAL_V26` and `RESERVE_25`) | Required Label & Interpretation Rule |
|---|---|---|
| **Tier 1: Indistinguishable from Real-vs-Real within Power** | 5-draw mean `AUC_syn ≤ AUC_rr_p95(n)` (`0.577` LR / `0.573` RF at `100v200`; `0.634 / 0.627` at `25v200`), 95% cluster CI includes `0.50`, **AND** `p_perm ≥ 0.05` | Label **`INDISTINGUISHABLE WITHIN POWER`** — ALWAYS paired with `MDE_80(n)`. Counts as a **PASS**. |
| **Tier 2: Equivalence Pass (`PASS-BAR`)** | Detectable above `AUC_rr_p95(n)` (`p_perm < 0.05` or CI excludes `0.50`), **AND** 5-draw mean **`≤ 0.750`** | Label **`PASS-BAR`** alongside `ΔAUC_rr` and `z_rr`. **Never describe as "indistinguishable".** Counts as a **PASS**. |
| **Near Miss Band (`NEAR MISS`)** | 5-draw mean **`0.750 < AUC_syn ≤ 0.800`** | Label **`"near miss, not a pass"`** with the exact gap above `0.750` stated (`Δ = AUC_syn - 0.750`). **Does NOT count as a pass.** |
| **Fail (`FAIL`)** | 5-draw mean **`> 0.800`** | Label **`FAIL`**. |
| **Boundary Tagging** | 95% patient-cluster CI straddles `0.750` | Append **`BORDERLINE PASS`** (mean `≤ 0.750`, `CI_hi > 0.750`) or **`BORDERLINE NEAR MISS`** (mean `> 0.750`, `CI_lo ≤ 0.750`). |

*(Methodological context note — NOT used to loosen any bar: finite-`N_cal = 90` diagnostic simulations in `m5_real_vs_real_baseline.json` show that estimating an 862-dim mean from `n = 90` real samples introduces sampling drift between `CAL_90` and an independent `n = 100` cohort. That context informs interpretation of borderline LR/CG drift on `EVAL_V26`, but does NOT raise the pass ceiling above `0.750`.)*

### 6.2 Full Pre-Registered Bar Summary Table (Decisions 1–5 Incorporated)

| Metric / Gate | Pre-Registered Bar (Ready for Kyle to Lock) | Strict / Reference Metric Always Reported Alongside | Frozen `Exp 6B r0` (`142bbe3`) Pre-Reserve `CAL_90` Status |
|---|---|---|---|
| `full862` OOF **LR** AUC | **`PASS ≤ 0.750`** (`EVAL_V26` & `RESERVE_25`); `NEAR MISS` `(0.750, 0.800]` ("near miss, not a pass"); `FAIL > 0.800` | Real-vs-real Tier 1 anchor `null_p95 = 0.577` (`100v200`) / `0.634` (`25v200`) & `MDE_80` (`0.631` / `0.728`) | `CAL_90` `90v200` OOF: **`0.6061 [0.539, 0.671]`** (`10-seed 0.618 ± 0.017`); `30v100`: `0.514` (**PASS**) |
| `full862` OOF **RF** AUC | **`PASS ≤ 0.750`** (`EVAL_V26` & `RESERVE_25`); `NEAR MISS` `(0.750, 0.800]` ("near miss, not a pass"); `FAIL > 0.800` | Real-vs-real Tier 1 anchor `null_p95 = 0.573` (`100v200`) / `0.627` (`25v200`) & `MDE_80` (`0.625` / `0.716`) | `CAL_90` `90v200` OOF: **`0.6875 [0.619, 0.753]`** (`10-seed 0.678 ± 0.014`, avg-prob CI `[.630, .738]`); `30v100`: `0.560` (**PASS**) |
| `CG` relative excess (`\|rel\|`) *(Decision 4A)* | **`≤ 1.5%`** on `EVAL_V26`; **`≤ 2.1%`** on `RESERVE_25`; **`< 0.5%`** on internal `CAL_90` | **Always report strict `< 0.5%` result alongside** (plus real-to-real cohort `CG` shift and `SE`) | `CAL_90` pooled-1000 OOF: **`+0.0859%`**; frozen `5×200` vs `CAL_90`: **`-0.0747%`** (**PASS `< 0.5%`**) |
| Median `SD_ratio` (`full862`) | **`[0.75, 1.35]`** | Per-block median `(p10, p90)` | `CAL_90` pooled-1000 OOF: **`0.993`** `(0.903, 1.095)` (**PASS**) |
| Throughput (`latON`, RTX 5090, single uninterrupted run) | **`≥ 1.0M r/s` on `≥ 29/30` fresh AND `≥ 59/60` all-60** | Min / p05 / median `M r/s` | Unspliced 60-seed GPU 0 gate (`9e8caa5c`): Fresh30 **`30/30`**, All60 **`60/60`** (`min 1.071M, med 1.484M`) (**PASS**) |
| Acceptance rate (`2M` reads, single uninterrupted run) *(Decision 3A)* | **Cohort bar: `base ≥ 2.0%`, `p05 ≥ 2.0%`, `median ≥ 2.0%`, AND `≥ 57/60` (`≥ 95%`) of 60 seeds `≥ 2.0%`** | Per-seed min & any seed `< 2.0%` disclosed explicitly | Unspliced 60-seed GPU 0 gate (`9e8caa5c`): `base 13.23%`, `p05 2.49%`, `med 4.80%`, All60 **`58/60 ≥ 2.0%`** (`35023: 1.72%`, `27018: 1.46%`) (**PASS**) |
| Unscored reads | **`0`** | Total unscored across gate + eval cohorts | **`0`** across all `120M` gate + `2.4B` OOF reads (**PASS**) |
| Unit / Parity Test Suite | **`100%` pass (`pytest -q`, CPU+CUDA), zero loosened thresholds** | Full test count & wall time | **`186/186` passed in `244.63s`** (`0` failed, `0` skipped) (**PASS**) |
| Improvement over `v2.5` & `Exp 8` | Strict superiority | `full862` AUC, `Glass \|Δ\|`, `SD_ratio`, and `CG` | Confirmed on `CAL_90` (**PASS**) |

---

## 7. Kyle's Pre-Registration Decisions & Final Lock Gate

1. **Decision 1 — Candidate Freeze (DONE):** Frozen `Exp 6B r0` (`cal_nextseq90_v26_m5_exp6b_r0_frozen`, manifest [`docs/v26/m5_frozen_candidate.json`](m5_frozen_candidate.json), commit `142bbe3`, code commit `6975536`).
2. **Decision 2 — AUC Bar (DECIDED: Option R2 + `NEAR MISS` Band):** `PASS ≤ 0.750` on `full862` LR and RF for both `EVAL_V26` and `RESERVE_25` (with empirical real-vs-real `null_p95` and `MDE_80` defining Tier 1 "indistinguishable within power"); pre-registered `NEAR MISS` band `(0.750, 0.800]` reported as `"near miss, not a pass"` with exact gap; `FAIL > 0.800`.
3. **Decision 3 — Acceptance Bar (DECIDED: Option A):** Single uninterrupted 60-seed run cohort bar: `base ≥ 2.0%`, `p05 ≥ 2.0%`, `median ≥ 2.0%`, and `≥ 57/60` seeds at `≥ 2.0%`.
4. **Decision 4 — `CG` Bar (DECIDED: Option A):** `CG |rel| ≤ 1.5%` on `EVAL_V26` and `≤ 2.1%` on `RESERVE_25`, always reporting the strict `< 0.5%` result alongside; keep strict `< 0.5%` on internal `CAL_90`.
5. **Decision 5 — Unseal Sequence (DECIDED):** `RESERVE_25` is scored first against the frozen candidate and bars above; **`EVAL_V26` stays sealed (`0/100` on disk) until Kyle explicitly locks `PREREGISTRATION_V26.md` in git.**

---
*FOOTER: **DRAFT — READY FOR KYLE TO LOCK (NOT YET LOCKED).** `EVAL_V26` (`0/100` on disk) remains sealed until Kyle explicitly locks `PREREGISTRATION_V26.md`.*

# `cfdna-gen` `v2.6` Pre-Registration (**LOCKED**)

> [!IMPORTANT]
> **LOCKED BY KYLE AT `2026-12-09 09:33 GMT (London)` (`2026-12-09T09:33:00Z`).**
> Promoted verbatim from [`PREREGISTRATION_V26_DRAFT.md`](PREREGISTRATION_V26_DRAFT.md) (local commit `a3f62a5`, `sha256: 13c0710cbbac65a070ad5f2fb700eef54a8f323754a63b91119f5be12ed6fefa`) with zero changes to any bar, cohort rule, screen cutoff, or analysis step. **Nothing in this locked document may change after its lock commit.**
>
> **Single-Shot `EVAL_V26` Seal:** Prior to this lock commit, `EVAL_V26` (`n = 100`) remained strictly sealed (`0/100` files on disk). Unsealing after this commit permits **at most ONE (1) pre-registered promotion attempt** against the frozen candidate [`m5_frozen_candidate.json`](m5_frozen_candidate.json) (`142bbe3`). Any rerun, post-hoc threshold edit, or model change after unsealing MUST be labelled **`POST_HOC`** and cannot count as a pre-registered pass.

---

## 1. Governance, Split-Lock Provenance & Licensing

- **Original Pre-Development Split-Lock Stub (`2026-12-07T05:59:50Z`):** Split assignment is governed by [`v26_split_manifest.json`](v26_split_manifest.json) (`sha256: e82ce2e8bcbf5946bcffb852577a1a70b4202a6dbf757963a16ebb1786d949c0`, `seed = 2600` via `numpy.random.default_rng(2600).permutation(185)` over canonically sorted eligible `PRJNA400134` NextSeq 500 `SINGLE`, `75 bp`, `≥ 8,000,000`-read runs disjoint from all `170` runs in `docs/v25/selected_170.json`): **`EVAL_V26` (`100`)**, **`DEV_V26` (`60`)**, **`unused_reserve` (`RESERVE_25`, `25`)**.
- **Metadata Donor Uniqueness Audit:** Across all `355` eligible `≥ 8M` runs (`170` `v2.5` + `185` `v2.6` pool), ENA Portal metadata and NCBI BioSample XML (`355/355`) verified 1:1:1:1:1 uniqueness on `run_accession`, `sample_accession`, `secondary_sample_accession`, `sample_alias`, and `individual ID` (`0` duplicates, `0` overlap with `selected_170.json`). *(Caveat: sequential submission IDs without linked PubMed registry; rare unannotated repeat draws cannot be ruled out from SRA metadata alone.)*
- **Authorized Fitting Data (`CAL_90`):** Per Kyle's 8 Dec 2026 decision, M5 calibration fitted on **`CAL_90 = CAL_30 (30) + DEV_V26 (60)`** (`n = 90`: `46 F, 44 M`, `6` Cluster-0 samples).
- **Reserve & Single-Shot `EVAL_V26` Sequence (Decision 5):**
  - `RESERVE_25` (`n = 25`) was scored **first**, once, strictly scoring-only against the frozen candidate (`142bbe3`), with its result of record pinned in Section 2.1 below prior to unsealing `EVAL_V26`.
  - **`EVAL_V26` (`n = 100`)** is unsealed ONLY after this lock commit and permits **ONE (1)** uninterrupted scoring run of record.
- **Prior & Untouched Cohorts:**
  - `v2.5` `EVAL_97` / `EVAL_100` is **SPENT** (`0/8` bars, `2026-12-06T22:56Z`).
  - **Tartu EGA (`85 bp ~0.32×`)** remains untouched as the final external cohort.
- **Single-Run Gate-of-Record Rule:** Every throughput/acceptance gate of record and every evaluation of record MUST come from **one single uninterrupted run** — never spliced per-GPU or per-seed reruns. If something technical breaks mid-run, stop and report instead of splicing.
- **`PRJNA400134` Licensing & Label Boundaries:** Internal / research-only pending commercial license review — nothing from `PRJNA400134` is externally citable or cleared for public claims. `PRJNA400134` has zero clinical outcome labels, zero fetal fraction measurements, and zero clinical fetal sex labels; no clinical claims may be invented from this evaluation.

---

## 2. Frozen Candidate Under Test & Already-Scored `RESERVE_25` Record

### 2.1 Frozen Candidate & Pre-Eval Verification Hashes (Decision 1 — FROZEN)

| Artifact / Component | Exact Identifier / Specification | Verified Hash / Status |
|---|---|---|
| **Source Draft Promoted** | [`docs/v26/PREREGISTRATION_V26_DRAFT.md`](PREREGISTRATION_V26_DRAFT.md) (local commit `a3f62a5`) | `sha256: 13c0710cbbac65a070ad5f2fb700eef54a8f323754a63b91119f5be12ed6fefa` |
| **Frozen Candidate Manifest** | [`docs/v26/m5_frozen_candidate.json`](m5_frozen_candidate.json) (local commit `142bbe3`, code commit `697553696e5f33ec1dc7a2e190cf128e1d2a3e5c`) | `sha256: 85aaa145e690ddec93fe162a9a03bafa0622d6262dcd36904d6e536726a556c7` |
| **Frozen M5 Profile (`Exp 6B r0`)** | `cal_nextseq90_v26_m5_exp6b_r0_frozen` (`chmod 444`, fitted on `CAL_90` only: `K=16`, `ica_1d_gmm2`, `ica_gmm_min_weight=0.030`, `ica_coord_clip=4.50`, `r_clip=4.95`, `kmer4_ridge_rel=0.85`, `kmer4_ridge_floor=0.030`, `ortho_kmer4_basis=True`, 3-pass `n_pairs=64` GC-decoupled recentering) | `.json`: `d19b226cbe793ecf70c458b0b8de8ce950f0efc6fd47018ce7b058e1d1268b22`<br>`.npz`: `c9bbbad4557224edfcfdfd9b5bf05dc2a84b999c8f4b6b86489e54c09027081d` |
| **Unspliced 60-Seed GPU 0 Gate of Record** | `/mnt/cc/v2_real_validation/v26_cal/m5/m5_exp6b_60seed_gate_of_record.json` (single uninterrupted uncontended GPU 0 run, `chunk_size=100,000`, `2M` reads/seed) | `sha256: 9e8caa5c26d023ca14103d22bc7dcdcef40ccc0a53bab6702aac532df85b6300`<br>Throughput: Fresh30 **`30/30 >= 1.0M`**, All60 **`60/60 >= 1.0M`** (`min 1.071M, med 1.484M`)<br>Acceptance: `base 13.23%`, `p05 2.49%`, `med 4.80%`, All60 **`58/60 >= 2.0%`**; **`0` unscored** |
| **Prior Frozen Comparator (`M3.4/M3.5`)** | `v26_m34_frozen_exp8` (`cal_nextseq30_v26_m34_frozen`, fitted on `CAL_30` only, engine `fd00366`) | `.json`: `2aba755f…8c2e`<br>`.npz`: `1a2e935e…7bd9` |
| **BAM Feature Extractor** | **Bit-exact untruncated ceil-stride `500k` (`feat862_gw`)**: iterate all primary reads (`not (is_secondary or is_supplementary)`), `stride = max(1, (total_approx + 499_999) // 500_000)`, RC-orient reverse-mapped reads, keep first `500_000` clean (`all(a50 < 4)`), call `compute_feature_vector(x_arr, k=50)` | Verified `max_abs_diff = 0.0` on `SRR5975046` (`cal30_features_full_gw.npz[0]`) |
| **Banned Extractor** | Legacy `step6` floor-stride (`feat862_step6_legacy`) | **Explicitly banned** (`-5.16%` fake CG shift, `+0.165/+0.230` fake AUC) |

### 2.2 Already-Scored `RESERVE_25` Result of Record (Completed Prior to `EVAL_V26` Unseal)

| Artifact / Cohort | Verified Hash / Summary (`Exp 6B r0` frozen, `5 × 200 latON`, `0` unscored) |
|---|---|
| **Pre-Scoring QC Decision** | `/mnt/cc/v2_real_validation/v26_reserve/reserve_25_prescoring_qc_decision.md` (`sha256: 7500ba3e0de27e381465291fa523cb76c3fe49285b061945b47e0de49cb4fcca`) — `25/25` tech WGS QC pass; `0` autosome flags; `SRR5975428` flagged `|Z|>=4.0` (`Z_chrX=-6.092`); `SRR5975193` flagged `|Z|>=3.5` (`Z_chrX=+3.746`) |
| **Evaluation JSON of Record** | `/mnt/cc/v2_real_validation/v26_reserve/reserve_25_eval_of_record.json` (`sha256: f73ce675810ce4392f23cbf482b44f42d2cfd35629a6e376a8d71fee53cac9b6`) |
| **`clean_24`** *(pre-reg `\|Z\|<4.0`)* | `full862` **LR `0.6585 ± 0.0242 [0.523, 0.788]`** (PASS), **RF `0.5695 ± 0.0424 [0.445, 0.685]`** (PASS), **`CG -0.0141%`** (PASS `<=2.1%` & strict `<0.5%`), **`SD_ratio 0.978`** (PASS), all 12/12 blocks `<= 0.662` |
| **`all_25`** *(unfiltered)* | `full862` **LR `0.6951 ± 0.0156 [0.563, 0.819]`** (PASS), **RF `0.5811 ± 0.0309 [0.456, 0.708]`** (PASS), **`CG -0.7679%`** (PASS `<=2.1%`; misses strict `<0.5%` due to `SRR5975428` `+4.56 SD` CG), **`SD_ratio 0.934`** (PASS), all 12/12 blocks `<= 0.695` |
| **`clean_23`** *(sensitivity `\|Z\|<3.5`)* | `full862` **LR `0.6111 ± 0.0249 [0.459, 0.754]`**, **RF `0.5421 ± 0.0379 [0.418, 0.667]`**, **`CG -0.0499%`**, **`SD_ratio 0.999`** |

---

## 3. Post-Unseal QC & Independent Blind Aneuploidy Screen

Upon unsealing `EVAL_V26` (`n = 100`), apply the exact `v2.5` / `DEV_V26` / `RESERVE_25`-identical technical QC and blind non-WisecondorX aneuploidy screen:

1. **Technical WGS QC:** Align with `bwa-mem2.avx2` against GRCh38 primary assembly (`read_len = 75 bp`), require `samtools quickcheck` PASS, clean `bwa-mem2` completion (`AVG_SEEDS_PER_READ:`), BAM `> 100 MB`, and `WisecondorX convert --binsize 5000` `wx_auto ≥ 4,000,000` (`--yfrac 0.000509` for fetal sex inference).
2. **Blind `100 kb` Non-WisecondorX Aneuploidy Screen:** `MAPQ ≥ 20` primary start-deduplicated counts in `100 kb` GRCh38 bins (`non_n ≥ 0.90`, `0.30 ≤ GC ≤ 0.62`, median `≥ 50`), degree-3 polynomial GC fit across autosomes excluding `chr13/18/21`, robust MAD Z-scores on `{chr13, chr18, chr21, chrX}` (`chrX` stratified by inferred fetal sex at `y_frac < 0.000509`).
3. **Dual Reporting (`all` + `clean` + `sensitivity`):** Primary screen-negative cutoff `|Z_rob| ≥ 4.0` (`clean`), with `|Z_rob| ≥ 3.5` (`sensitivity`). **Zero quiet exclusions: every flagged sample and exclusion reason must be documented in writing BEFORE scoring, and `all`, `clean`, and `sensitivity` cohorts MUST all be reported side-by-side.**

---

## 4. Empirical Real-vs-Real Reference Baseline (`CAL_90`, `n = 90`) & Comparators

Every comparator is scored identically with untruncated `feat862_gw`, 5-fold sex-stratified CV (`StandardScaler + LogisticRegression(C=0.1, max_iter=2000)` and `RandomForestClassifier(n_estimators=200, max_depth=6)`), and cluster bootstrap:

1. **`v2.5` Baseline (`cal_nextseq30_v25`):** `100` synthetic samples (`50 F + 50 M`, `2M` reads/sample) from `m0_2_ablation_features.npz['rung5_plus_latents_full_v25']`.
2. **`v2.6` Frozen Exp 8 Comparator (`cal_nextseq30_v26_m34_frozen`, `fd00366`):** `R = 5 × 200` `latON` + `200` `latOFF` samples (quantifies `M3.5 → M5` improvement on identical unseen real cohorts).
3. **`v2.6` M5 `latOFF` Ablation:** `200` synthetic samples (`100 F + 100 M`, `2M` reads/sample, `enable_latents=False`).
4. **Empirical Real-vs-Real Reference (`CAL_90`, untruncated `feat862_gw`, [`m5_real_vs_real_baseline.json`](file:///mnt/cc/v2_real_validation/v26_cal/m5/m5_real_vs_real_baseline.json) `sha256: 75f2191626a6…64f4e9832`):**
   - **Between-cohort real-vs-real (`CAL_30` vs `DEV_V26`, `30 vs 60`, `20`-seed CV + 500 sex-stratified permutations):**
     - `full862`: **LR `0.4914 ± 0.0402`** (`p_perm = 0.533`, perm null `0.498 ± 0.086`, `med = 0.499`, `p95 = 0.636`); **RF `0.4016 ± 0.0483`** (`p_perm = 0.898`, perm null `0.498 ± 0.078`, `med = 0.503`, `p95 = 0.616`).
     - All 5 sub-blocks indistinguishable (`p_perm >= 0.35`). Real-vs-real shift (`DEV_V26 / CAL_30`): `CG` rel diff `+0.616%`, `full862` med/max `|Glass Δ| = 0.140 / 0.643`, median `SD_ratio = 1.058`.
   - **Repeated sex-stratified random splits of `CAL_90` (`R = 200` splits each of `45v45`, `30v60`, `25v65`):**
     - Stable pooled empirical CV inflation over Hanley-McNeil: **`κ_LR = 1.3231`**, **`κ_RF = 1.2542`** (per-block `κ`: `end4` `1.341/1.221`, `end_dinuc` `1.316/1.276`, `kmer4` `1.334/1.333`, `gc_hist` `1.404/1.342`, `posbase` `1.297/1.242`).

| Design (`n1 vs n2`) | `SE_HM@0.50` | CV-Scaled `SE_cv` (LR / RF) | Empirical Real-vs-Real `null_p95` (LR / RF) | 80% Power 1-Sided `MDE_80` (LR / RF) | 80% Power 2-Sided `MDE_80` (LR / RF) |
|---|---:|---:|---:|---:|---:|
| **`25 vs 200` (`RESERVE_25`)** | `0.0614` | `0.0812 / 0.0770` | **`0.634 / 0.627`** | `0.702 / 0.691` | `0.728 / 0.716` |
| `30 vs 100` (`CAL_30` matched) | `0.0603` | `0.0798 / 0.0757` | `0.631 / 0.625` | `0.698 / 0.688` | `0.724 / 0.712` |
| `60 vs 200` (`DEV_V26`) | `0.0426` | `0.0563 / 0.0534` | `0.593 / 0.588` | `0.640 / 0.633` | `0.658 / 0.650` |
| `90 vs 200` (`CAL_90` OOF) | `0.0367` | `0.0486 / 0.0460` | `0.580 / 0.576` | `0.621 / 0.614` | `0.636 / 0.629` |
| **`100 vs 200` (`EVAL_V26` Primary)** | `0.0354` | `0.0469 / 0.0444` | **`0.577 / 0.573`** | `0.617 / 0.610` | `0.631 / 0.625` |
| `100 vs 100` (`EVAL_V26` Sensitivity) | `0.0409` | `0.0541 / 0.0513` | `0.589 / 0.584` | `0.635 / 0.628` | `0.652 / 0.644` |

- **Empirical `CG` Real-Sample Variability (`CAL_90`, `n = 90`):** `CG` mean `= 0.010623`, `SD = 0.000487`, **`SD_rel = 4.581%`**. Two-sample sampling `SE`: `SE(90 vs 100) = 0.666%` (`P(|ΔCG| >= 0.5%) = 45.3%`; `P(|ΔCG| >= 1.5%) = 2.4%`); `SE(90 vs 25) = 1.036%` (`P(|ΔCG| >= 0.5%) = 62.9%`).

---

## 5. Locked Multi-Draw Analysis Plan (`R = 5 × N_syn = 200` = `1,000` Samples = `2.0B` Reads)

- **Synthetic Generation (`EVAL_V26` Locked Seed Ranges — Disjoint from `RESERVE_25` & `CAL_90`):**
  - `R = 5` independent `latON` draws of `N_syn = 200` samples (`1,000` total, `2,000,000` fragments/sample, `chunk_size = 200,000`, `collect_k = 50`, `collect_max_reads = 500,000`, `fetal_fraction = 0.10`, alternating sex `i % 2 == 0 -> 'F' else 'M'` giving `100 F + 100 M` per draw), generated from frozen `cal_nextseq90_v26_m5_exp6b_r0_frozen.{json,npz}` (`d19b226c…` / `c9bbbad4…`):
    - `draw_0`: `310000..310199`
    - `draw_1`: `311000..311199`
    - `draw_2`: `312000..312199`
    - `draw_3`: `313000..313199`
    - `draw_4`: `314000..314199`
  - `latOFF` ablation (`200` samples, `100 F + 100 M`): `319000..319199`.
  - *(For reference, `RESERVE_25` used disjoint seeds `210000..214199` and `219000..219199`.)*
- **Classifiers & Stratified CV:** Exact 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=26800)` stratified on `(y_real * 2 + is_male)` with `StandardScaler + LogisticRegression(C=0.1, max_iter=2000)` and `RandomForestClassifier(n_estimators=200, max_depth=6, random_state=26800 + draw * 100 + fold)` across all 6 blocks (`end4` 256, `posbase` 200, `gc_hist` 51, `kmer4` 256, `end_dinuc` 96, `full862` 862) plus scalars (`CG` from `kmer4` `dinuc16`, `dup32`, `hp8`, `hp12`, `gc_48..50`, `ed_p0_CG`).
- **Patient-Cluster Bootstrap & Permutations:** `B = 2,000` cluster-bootstrap replicates (`seed = 26850`) resampling the `N_real` real patients and per-draw `200` synthetic samples independently (preserving real-patient degrees of freedom across the `5` draws) for 95% CIs, plus `500`-permutation exact sex-stratified `p`-values (`seed = 26860`, `p_perm = (1 + count >= obs) / 501`).
- **Secondary Matched-Power Diagnostic:** On `EVAL_V26`, score `20` random sex-stratified `30 vs 100` subsets (`seed = 26870`, `15F+15M` vs `50F+50M`) to place `CAL_30 → DEV_V26 → EVAL_V26` on a single matched-power axis, plus empirical real-vs-real `EVAL_V26 vs CAL_90` check (`20`-seed CV + `500` sex-stratified perms).

---

## 6. Locked Decision Tiers & Pass/Fail Bars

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

### 6.2 Full Locked Bar Summary Table (Decisions 1–5 Locked)

| Metric / Gate | Locked Pre-Registered Bar | Strict / Reference Metric Always Reported Alongside | Frozen `Exp 6B r0` (`142bbe3`) Pre-Eval Status |
|---|---|---|---|
| `full862` OOF **LR** AUC | **`PASS ≤ 0.750`** (`EVAL_V26` & `RESERVE_25`); `NEAR MISS` `(0.750, 0.800]` ("near miss, not a pass"); `FAIL > 0.800` | Real-vs-real Tier 1 anchor `null_p95 = 0.577` (`100v200`) / `0.634` (`25v200`) & `MDE_80` (`0.631` / `0.728`) | `CAL_90` OOF: **`0.6061`** (`10s 0.618`); `RESERVE_25`: **`0.6585`** (`clean_24`) / **`0.6951`** (`all_25`) |
| `full862` OOF **RF** AUC | **`PASS ≤ 0.750`** (`EVAL_V26` & `RESERVE_25`); `NEAR MISS` `(0.750, 0.800]` ("near miss, not a pass"); `FAIL > 0.800` | Real-vs-real Tier 1 anchor `null_p95 = 0.573` (`100v200`) / `0.627` (`25v200`) & `MDE_80` (`0.625` / `0.716`) | `CAL_90` OOF: **`0.6875`** (`10s 0.678`); `RESERVE_25`: **`0.5695`** (`clean_24`) / **`0.5811`** (`all_25`) |
| `CG` relative excess (`\|rel\|`) *(Decision 4A)* | **`≤ 1.5%`** on `EVAL_V26`; **`≤ 2.1%`** on `RESERVE_25`; **`< 0.5%`** on internal `CAL_90` | **Always report strict `< 0.5%` result alongside** (plus real-to-real cohort `CG` shift and `SE`) | `CAL_90` OOF: **`+0.0859%`**; `RESERVE_25`: **`-0.0141%`** (`clean_24`) / **`-0.7679%`** (`all_25`) |
| Median `SD_ratio` (`full862`) | **`[0.75, 1.35]`** | Per-block median `(p10, p90)` | `CAL_90` OOF: **`0.993`**; `RESERVE_25`: **`0.978`** (`clean_24`) / **`0.934`** (`all_25`) |
| Throughput (`latON`, RTX 5090, single uninterrupted run) | **`≥ 1.0M r/s` on `≥ 29/30` fresh AND `≥ 59/60` all-60** | Min / p05 / median `M r/s` | Unspliced 60-seed GPU 0 gate (`9e8caa5c`): Fresh30 **`30/30`**, All60 **`60/60`** (`min 1.071M, med 1.484M`) (**PASS**) |
| Acceptance rate (`2M` reads, single uninterrupted run) *(Decision 3A)* | **Cohort bar: `base ≥ 2.0%`, `p05 ≥ 2.0%`, `median ≥ 2.0%`, AND `≥ 57/60` (`≥ 95%`) of 60 seeds `≥ 2.0%`** | Per-seed min & any seed `< 2.0%` disclosed explicitly | Unspliced 60-seed GPU 0 gate (`9e8caa5c`): `base 13.23%`, `p05 2.49%`, `med 4.80%`, All60 **`58/60 ≥ 2.0%`** (**PASS**) |
| Unscored reads | **`0`** | Total unscored across gate + eval cohorts | **`0`** across all `120M` gate + `2.4B` OOF + `2.4B` reserve reads (**PASS**) |
| Unit / Parity Test Suite | **`100%` pass (`pytest -q`, CPU+CUDA), zero loosened thresholds** | Full test count & wall time | **`186/186` passed in `244.63s`** (`0` failed, `0` skipped) (**PASS**) |
| Improvement over `v2.5` & `Exp 8` | Strict superiority | `full862` AUC, `Glass \|Δ\|`, `SD_ratio`, and `CG` | Confirmed on `CAL_90` and `RESERVE_25` (**PASS**) |

---

## 7. Lock Sign-Off Record

- **Approved & Locked By:** Kyle
- **Lock Timestamp:** `2026-12-09 09:33 GMT (London)` (`2026-12-09T09:33:00Z`)
- **Decisions Locked:** Decision 1 (Frozen `Exp 6B r0`, `142bbe3`), Decision 2 (Option R2 `≤ 0.750` + `NEAR MISS` `(0.750, 0.800]` + `FAIL > 0.800`), Decision 3 (Option A cohort acceptance bar), Decision 4 (Option A `CG ≤ 1.5%` `EVAL_V26` / `≤ 2.1%` `RESERVE_25` with strict `< 0.5%` alongside), Decision 5 (`RESERVE_25` scored first, `EVAL_V26` single-shot unsealed after this lock commit).
- **Immutability Rule:** Nothing in this file may change after the lock commit.

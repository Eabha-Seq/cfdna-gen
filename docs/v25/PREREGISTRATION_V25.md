# `cfdna-gen` `v2.5` Pre-Registration (LOCKED Pre-Execution)

> [!IMPORTANT]
> **Pre-Execution Git Lock**: Committed to `cfdna-gen` branch `v2` **before** any `v2.5` engine edits, calibrations, or `EVAL` runs. Promotion execution is gated by PR #10's `cfdna_gen.harness.prepare_run` (requires a clean worktree, this pre-registration commit as an ancestor of `HEAD`, and `timestamp_utc` strictly prior to run start).
>
> **Single Promotion Attempt Rule (`EVAL_97` / `EVAL_100`)**: **Exactly ONE (1) pre-registered promotion attempt is permitted for `v2.5` on `EVAL_97` / `EVAL_100`.** Any rerun after a failure MUST be labelled **`POST_HOC`** and **cannot count as a pre-registered pass**.

---

## 1. Governance, Licensing & Scope Guardrails

- **Target engine & branch**: `cfdna-gen` branch `v2` (`FastCfDNAEngine`, baseline commit `6077343` with PR #9 and PR #10 merged). Do **not** merge to `main`; no public claims.
- **`PRJNA400134` licensing boundary**: Flagged explicitly as **internal / research-only pending commercial license review** (originally deposited by Scisoon / Yunxun Medicine on NCBI SRA; not cleared for commercial product training or public claims).
- **Tartu EGA (`85 bp ~0.32×`)**: Kept **completely untouched** as the final external test cohort.
- **`PRJNA215135` (`n=17`)**: **Frozen — zero tuning or hyperparameter selection on `EVAL9`**. Used solely as a non-regression / mechanism check (`V25-REG`) and **NOT as evidence that `v2.5` generalizes** (the cohort has already been inspected across `v2.2–v2.4`).
- **Dev fast path vs Promotion**: PR #9/#10's `cfdna_gen.fast_bins` (truth-sidecar bin counts + survival mask) and `cfdna_gen.align` (`500k` QC budget) are **strictly dev-only** (`purpose="dev"`). All promotion panels and reported validation metrics MUST use full-depth `bwa-mem2.avx2` alignment (`purpose="promotion"`, enforced by `fast_bins.read_wx_npz`).
- **BAM retention & cleanup**: Per `cfdna_gen.harness.delete_bams_after_outputs`, **all synthetic and real BAMs are retained** until `features.json`, `nulls.json` (both 500-split real-vs-real and 500-permutation Synth-vs-Real), and `coverage.npz` are written and verified.
- **Locked synthetic cohort sizes**: **`n_ref = 100`** (`50F + 50M`) synthetic reference panel and **`n_synth = 100`** (`50F + 50M`) kept synthetic BAMs for `97 vs 100` / `100 vs 100` adversarial evaluation.

---

## 2. Cohort Selection, Depth Bias Audit & Unlabelled Cohort Limitations (`PRJNA400134`)

### Depth Selection & Tartu EGA Rehearsal
- Source: `PRJNA400134` (Illumina NextSeq 500 SE75 maternal plasma NIPT; `3,405` total unique runs / BioSamples / `nipt_scisoon_*` aliases).
- Depth filter: `read_count ≥ 8,000,000` selects the **top `10.43%` (`355 / 3,405`)** of the BioProject by depth.
- Staged draw (`docs/v25/selected_170.json`, deterministic `seed = 2500`): `170` unique runs (`170 / 170` passed technical WGS QC: `read_len = 75 bp`, `bam_mapped` min/med/max = `7.98M / 10.09M / 34.52M`, `wx_auto` min/med/max = `6.58M / 8.40M / 28.32M`, `chr1_frac ∈ [8.19%, 8.49%]`, `chr21_frac ∈ [1.31%, 1.36%]`).
- Coverage equivalence: `8–15M × 75 bp = 0.20×–0.38×` (median `0.25×`) is a close coverage and read-length rehearsal for **Tartu EGA (`85 bp`, `~0.32×`)**.

### Unlabelled Screening Cohort Caveat
- **`PRJNA400134` has NO clinical outcome labels, NO fetal fraction measurements, and NO clinical fetal sex labels.**
- Therefore:
  - **T21 sensitivity on `PRJNA400134` is injection-only** (in-silico `chr21` read spike-in at `FF = 4%` and `FF = 2%` onto `n = 50` held-out `EVAL_97` euploid `.npz`s, `seed = 2502`).
  - **T18 and T13 remain clinically untested** in `v2.5`.
  - Fetal sex for WisecondorX `--yfrac` (`0.000509`, crisp bimodal valley between `0.000497` and `0.000520`) is inferred from `Y` read fraction (`84F / 86M` across the `170` staged samples).

### Independent Non-WisecondorX Blind Pre-Split Aneuploidy Screen (`n = 170`)
Applied **blind to splits** across all `170` staged BAMs without running WisecondorX:
- Count `MAPQ ≥ 20` primary start-deduplicated reads in `100 kb` GRCh38 bins (`27,942` callable bins with `non_n ≥ 0.90`, `0.30 ≤ GC ≤ 0.62`, median count `≥ 50`).
- Within each sample, fit a degree-3 polynomial GC curve across autosomes `1..22` excluding `chr13`, `chr18`, and `chr21`; normalize bins and compute chromosome dosage ratios on `{chr13, chr18, chr21, chrX}`.
- Compute robust MAD Z-scores across all `170` samples (`chrX` stratified separately within inferred `F` and `M` fetal-sex clusters).
- **Post-inspection cutoff disclosure**: The locked **`|Z_rob| ≥ 4.0`** cutoff was **chosen after inspecting the blind `n = 170` tail distribution** (clean gap between `#3` at `4.060` and `#4` at `3.486`). It was applied without knowing splits, and both `|Z_rob| ≥ 4.0` and `≥ 3.5` flag the **exact same `3 / 170` (`1.76%`)** samples — all three on `chrX` (`SRR5975297: -5.058 F`, `SRR5975357: -4.456 M`, `SRR5975470: -4.060 F`; `0 / 170` on `chr13`, `chr18`, `chr21`).
- **Autosome vs `chrX` transparency**: All 3 flagged samples are on `chrX`, whereas the primary false-positive metric counts **autosomes only (`97 × 22 = 2,134` non-independent calls)**. Filtered **`EVAL_97`** is the headline specificity set, and unfiltered concordance on all **`EVAL_100`** (`100 × 22 = 2,200` calls) is reported right alongside it.
- **Depth-selection bias check**: Screen-positive rate **`1.76%`** sits within the expected `~1–2%` clinical baseline (not elevated). Screen-positives had *lower* median depth than screen-negatives (`8.47M` vs `10.18M`; Mann-Whitney `p_greater = 0.932`, `p_two_sided = 0.140`), ruling out high-depth aneuploidy enrichment in the top-10.4% depth slice.

### Locked Disjoint Split Manifest (`seed = 2501`, keyed by `sample_accession`)
Verified zero overlap across all pairs via `cfdna_gen.sample_ids.assert_manifest_disjoint` (`run_accession`, `sample_accession`, `woman_key`, paths). Full accession lists (including the deterministic `seed = 2502` `n = 50` injection subset of `EVAL_97`) are embedded in `docs/v25/preregistration_v25.json`:

| Split | `n` | Inferred Sex (`F / M`) | Blind Screen-Pos (`\|Z_rob\| ≥ 4.0`) | Role |
|---|---:|---:|---:|---|
| **`REAL_REF_30`** | `30` | `15 / 15` | `0` | Independent real WisecondorX control panel (identical caller, bin sizes, `--yfrac 0.000509`, and normalization; scores the exact same `EVAL_97`, `EVAL_100`, and `n = 50` spiked samples as `SYNTH_V25_NEXTSEQ100`) |
| **`CAL_30`** | `30` | `15 / 15` | `0` | Strictly calibration-only (`v2.5` Pillar A + Pillar B + internal LOO/CV rank selection) |
| **`EVAL_100`** | `100` | `50 / 50` | `3` *(all `chrX`)* | Strictly untouched by generator/calibration until single promotion attempt; headline **`EVAL_97`** (filtered) + unfiltered **`EVAL_100`** concordance vs `REAL_REF_30` |
| `unused_reserve` | `10` | `4 / 6` | `0` | Held unused |

---

## 3. Empirical 500-Split Real-vs-Real Null Bands & Smallest Detectable AUC (`REAL_REF_30 + EVAL_100`, `n = 130`)

> [!NOTE]
> **Disclosure on `EVAL_100` Real Features**: The empirical 500-split real-vs-real null bands below drew on **`EVAL_100`'s real BAM/WX feature matrices** alongside `REAL_REF_30`. **No synthetic data, generator parameters, or calibration outputs have ever been compared against `EVAL_100`**, and no `EVAL_100` feature means or distributions were inspected (only label-invariant random-split CV AUC quantiles were computed).

Computed across `500` random 5-fold stratified CV splits of `REAL_REF_30 + EVAL_100` (`n = 130`, `min(mapq30_primary) = 6.72M ≥ 4M`). The table below lists both the empirical 95% null intervals (`[p2.5, p97.5]`) and the **smallest AUC detectable above the empirical null** at one-sided `α = 0.05` (`p95`) and two-sided `α = 0.05` (`p97.5`) for each block (for reference, the analytic Hanley-McNeil 80%-power MDE at `97 vs 100` is `0.602` one-sided / `0.615` two-sided, `SE@0.50 = 0.0412`):

| Feature Block (`d`) | `30 vs 100` LR `[p2.5, p97.5]` (`p95`) | `65 vs 65` LR `[p2.5, p97.5]` (`p95`) | `65 vs 65` RF `[p2.5, p97.5]` (`p95`) | Smallest Detectable AUC (`65v65` LR `p95` / `p97.5`; `97v100` 80% MDE `1s/2s`) | Pre-Registered Bar |
|---|---|---|---|---|---|
| `auto22_wx` (`22`) | `[0.316, 0.648]` (`0.629`) | `[0.361, 0.638]` (`0.610`) | `[0.356, 0.625]` (`0.597`) | `> 0.610` / `> 0.638` (`0.602` / `0.615`) | `≤ 0.65` |
| `auto22_m1` (`22`) | `[0.334, 0.639]` (`0.623`) | `[0.352, 0.624]` (`0.606`) | `[0.362, 0.630]` (`0.611`) | `> 0.606` / `> 0.624` (`0.602` / `0.615`) | `≤ 0.65` |
| `auto22_m30` (`22`) | `[0.316, 0.651]` (`0.626`) | `[0.357, 0.632]` (`0.613`) | `[0.356, 0.625]` (`0.604`) | `> 0.613` / `> 0.632` (`0.602` / `0.615`) | *(diagnostic)* |
| `qc` (`8`) | `[0.334, 0.645]` (`0.629`) | `[0.357, 0.624]` (`0.608`) | `[0.360, 0.641]` (`0.608`) | `> 0.608` / `> 0.624` (`0.602` / `0.615`) | `≤ 0.65` |
| `qc_with_depth` (`9`) | `[0.338, 0.655]` (`0.637`) | `[0.354, 0.622]` (`0.606`) | `[0.364, 0.629]` (`0.610`) | `> 0.606` / `> 0.622` (`0.602` / `0.615`) | `≤ 0.65` |
| `end4` (`256`) | `[0.349, 0.662]` (`0.642`) | `[0.382, 0.620]` (`0.611`) | `[0.387, 0.632]` (`0.606`) | `> 0.611` / `> 0.620` (`0.602` / `0.615`) | `≤ 0.70` |
| `kmer4` (`256`) | `[0.340, 0.649]` (`0.622`) | `[0.372, 0.641]` (`0.608`) | `[0.360, 0.623]` (`0.610`) | `> 0.608` / `> 0.641` (`0.602` / `0.615`) | `≤ 0.70` |
| `full862` (`862`) | `[0.356, 0.664]` (`0.637`) | `[0.367, 0.624]` (`0.603`) | `[0.379, 0.618]` (`0.608`) | `> 0.603` / `> 0.624` (`0.602` / `0.615`) | `≤ 0.70` |

> **Honest wording policy**: Because the pre-registered adversarial bars (`≤ 0.65` for `auto22`/`qc`; `≤ 0.70` for `end4`/`kmer4`/`full862`) are looser than the upper tails of the `65 vs 65` empirical null bands (`~0.61–0.64`), **passing `V25-2A`/`2B`/`2C` means "5-fold CV AUC at or below the pre-registered bar" — it does NOT mean "indistinguishable."** At promotion, every block will also receive an exact 500-permutation Synth-vs-Real label-permutation `p`-value and 95% null band.

---

## 4. Planned `v2.5` Structural Model Changes & Complexity Caps

1. **Pillar A — Post-PCA Cross-Chromosome Covariance & 1 Mb Residual Calibration (`r_max ≤ 10`)**:
   - **Conservative rank cap**: Cap total cross-chromosome coverage PCs at **`r_max = 10`** (at most 5 modes `PC6..PC10` surviving WisecondorX `train_pca(5)`). Select exact rank `r ∈ [5, 10]` and eigenvalue shrinkage **strictly by internal LOO/CV within `CAL_30` only** (using `cfdna_gen.fast_bins` + `cfdna_gen.pairing.pairing_diagnostic` on `CAL_30` IDs only — `EVAL_100` completely untouched).
   - **Fix 1 Mb local residual noise inflation**: Replace the leverage-inflated `k_loo = 5` variance estimator with direct post-PCA (`train_pca(5)`) 1 Mb & 100 kb residual variance calibration against `CAL`, bringing synthetic 1 Mb `null_ratios` SD into line with real panels (`~0.010` vs `v2.4.2`'s `0.037`).
2. **Pillar B — Structural Cohort-Level Dispersion & Joint Composition Covariance**:
   - **Cohort `MAPQ` dispersion**: Couple post-alignment `mapq30_pct` variance to sample-level alignment/mappability latents calibrated on `CAL_30`.
   - **Locus-clustered + PCR duplication dispersion**: Sample-level PCR cluster dispersion + data-driven `CAL` duplicate-hotspot locus component (no hardcoded chromosome rules).
   - **Joint `theta` + `bin_weights` convergence & higher-rank composition covariance**: Run closed-loop `theta` refinement *after* `bin_weights` locks (preventing post-Pass-3 `kmer4` drift) and select `cohort_theta_basis` rank (capped `≤ 10` with Ledoit-Wolf shrinkage) strictly inside `CAL_30`.

---

## 5. Pre-Registered `v2.5` Pass / Fail Bars (`8` Bars Total; One Promotion Attempt Only)

- **Per-patient FPR power caveat**: Per-patient euploid FPR (`cfdna_gen.metrics.euploid_fpr`: Wilson 95% CI on patients with any false call + patient-cluster bootstrap 95% CI) is the headline clinical specificity bar. Even `0/100` (`0/97` filtered) has a **`3.70%` (`3.81%`) Wilson / `2.95%` (`3.04%`) exact Clopper-Pearson 95% upper bound**, so `n = 100` **does NOT certify `< 1%` per-patient FPR**. Per-call FPR (`2,134` / `2,200` calls) is always labelled **non-independent**.
- **`REAL_REF_30` comparator definition**: In `V25-1A`, `V25-1B-FF4`, and `V25-1B-FF2`, `REAL_REF_30` (`30` clean euploids, `15F/15M`, disjoint from `CAL_30` and `EVAL_100`) scores the **exact same** `EVAL_97` (and `EVAL_100` / `n = 50` spiked) samples with the **identical** WisecondorX `newref`/`predict` caller, bin sizes (`1 Mb` and `100 kb`), `--yfrac 0.000509`, and normalization.
- **`dup32 ≤ 10%` definition**: `dup32_500k` and `dup32_200k_gw` measure the exact-prefix 32-mer sequence collision rate (fraction of reads sharing an identical first-32-bp prefix) on genome-wide strided subsamples of `500,000` and `200,000` reads; `≤ 10%` requires `|mean_synth - mean_eval| / mean_eval ≤ 0.10` for both budgets.

| Bar ID | Cohort, Depth & Resolution | Pre-Registered Pass Criterion |
|---|---|---|
| **V25-1A** *(Headline Per-Patient Specificity)* | `PRJNA400134` **`EVAL_97`** (headline, `97` patients / `2,134` autosome calls) + **`EVAL_100`** (unfiltered concordance), native depth (`~10.1M` mapped / `~8.4M` WX auto), **1 Mb & 100 kb** | On `EVAL_97`: per-patient FPR (`\|Z\|≥5` on any autosome) **`≤ 2.1%` (`≤ 2/97`)** AND within **`+2.0 pp`** of `REAL_REF_30` on the identical `EVAL_97` samples; non-independent per-call FPR `< 0.5%`; `wg_z_sd ∈ [0.75, 1.35]`, `\|wg_z_mean\| ≤ 0.30`. Unfiltered concordance across all `100` `EVAL_100` samples vs `REAL_REF_30` MUST be reported alongside it. |
| **V25-1B-FF4** *(Injection-Only T21, `FF=4%`)* | `PRJNA400134` `n = 50` (`25F/25M`, `seed=2502`) `EVAL_97` euploids spiked `+2.0%` on `chr21`, native depth (`~8.4M` WX auto / `~0.25×`), **1 Mb & 100 kb** | Separate bar (`cfdna_gen.metrics.t21_sensitivity`, never pooled with `FF=2%`): at **`99.0%` empirical WG specificity** (99th percentile of positive autosome Z across unspiked `EVAL_97 = 2,134` calls, computed per panel), `SYNTH_V25_NEXTSEQ100` sensitivity **`≥ 95.0%` (`≥ 48/50`)** AND shortfall vs `REAL_REF_30` on the identical 50 spiked samples **`≤ 5.0 pp`** at **both** `1 Mb` and `100 kb`. |
| **V25-1B-FF2** *(Injection-Only T21, `FF=2%`)* | `PRJNA400134` `n = 50` (`25F/25M`, `seed=2502`) `EVAL_97` euploids spiked `+1.0%` on `chr21`, native depth (`~8.4M` WX auto / `~0.25×`), **1 Mb & 100 kb** | Separate bar: at **`99.0%` empirical WG specificity** (per panel on unspiked `EVAL_97`), `SYNTH_V25_NEXTSEQ100` sensitivity **`≥ 60.0%` (`≥ 30/50`)** AND shortfall vs `REAL_REF_30` on the identical 50 spiked samples **`≤ 15.0 pp`** at **both** `1 Mb` and `100 kb` (report `chr21` `ratio.mean` SD ratio `SYNTH / REAL_REF_30` explicitly). |
| **V25-REG** *(Frozen `PRJNA215135` Non-Regression Check — NOT Generalization Evidence)* | Frozen `PRJNA215135` (`CAL8` only, zero tuning on `EVAL9`), **1 Mb & 100 kb** | **Non-regression & mechanism check ONLY** (not generalization evidence because `PRJNA215135` has been inspected across `v2.2–v2.4`): preserve `0/9` per-patient (`0/198` non-independent) WG FPR & `chr21` EU `\|Z\|≥3 ≤ 1/9`; shrink `1 Mb` `null_ratios` median bin SD `0.0374 → ≤ 0.018` and `EVAL9` `chr21` `ratio.mean` SD `0.00564 → ≤ 0.0040`. **Reported diagnostic numbers only (NOT pass bars)**: native `2.3%`-FF `SRR5605772` empirical `EVAL9`-calibrated `chr21` Z & `ratio.mean`, and `16M` `FF = 2% / 4%` sensitivity at 99% WG specificity. |
| **V25-2A** *(`auto22` Adversarial)* | `PRJNA400134` `EVAL_97` (and `EVAL_100`) vs `Synth_100` | Both `auto22_wx` (deduped) AND `auto22_m1` (raw BAM) 5-fold CV LR & RF AUC **`≤ 0.65`** ("AUC at or below bar", not "indistinguishable"; report 500-split null and exact 500-perm Synth-vs-Real `p`-values). |
| **V25-2B** *(`qc` & Cohort Dispersion)* | `PRJNA400134` `EVAL_97` (and `EVAL_100`) vs `Synth_100` | `qc` (8) & `qc_with_depth` (9) LR & RF AUC **`≤ 0.65`**; strictly graded vs `EVAL`: median `qc8` `sd_ratio ∈ [0.75, 1.35]` AND every individual `qc8` metric `sd_ratio ∈ [0.50, 2.00]`. |
| **V25-2C** *(Composition & Duplication)* | `PRJNA400134` `EVAL_97` (and `EVAL_100`) vs `Synth_100` | `end4`, `kmer4`, and `full862` LR & RF AUC **`≤ 0.70`** ("AUC at or below bar", not "indistinguishable"); `kmer4 max\|d\| ≤ 1.50`; `dup32_200k_gw` & `dup32_500k` rel err vs `EVAL ≤ 10%` (exact-prefix 32-mer collision rate on 200k/500k strided reads). |
| **V25-DEV-FP** *(Fast-Path Validation Gate)* | `CAL_30` IDs only (`validate_fast_path.py`) | Before using `fast_bins` for any `CAL_30` internal CV sweep, `cfdna_gen.validate_fast_path.compare_panels` MUST pass on `CAL_30` aligned vs dev-fast `.npz`s under its fixed constant tolerances (`BIN_REL_TOL=0.05`, `RATIO_ABS_TOL=0.02`). |

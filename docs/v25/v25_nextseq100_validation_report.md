# cfDNA-Gen v2.5.0 — Phase 2 Structural Upgrade & Powered NextSeq 500 Validation Report

> [!IMPORTANT]
> **Raw Pre-Registered Scorecard (`attempt_number = 1`, single pre-registered promotion attempt): `0/8` unified bars passed (`0/6` `PRJNA400134` NextSeq promotion bars, `0/1` frozen `PRJNA215135` non-regression `V25-REG`, `0/1` `V25-DEV-FP`).**
>
> This report leads with the unvarnished pre-registered outcome. No retries, threshold edits, or post-hoc reruns were performed on `EVAL_97` / `EVAL_100`. Every adversarial block (`8/8`) separated `SYNTH_V25_NEXTSEQ100` (`n=100`) from `EVAL_97` (`n=97`) with exact 500-permutation `p = 0.00200`, establishing definitive statistical distinguishability at powered sample size even where individual clinical/marginal diagnostics improved markedly.

---

## 1. Provenance, Governance & Anti-Leakage Verification

| Item | Value |
|---|---|
| Engine & Branch | `cfdna-gen v2.5.0`, branch `v2` (NEVER merged to `main`) |
| Pre-Registration Commit (`prereg_sha`) | `01ba8433e4843ea6d63deb9a6f20975db087ba81` (`docs/v25/preregistration_v25.json`, committed strictly pre-execution) |
| Engine Implementation Commit (`engine_git_sha`) | `831eff51a44784d07a8074c4893d446dbf2d6161` (`400cc45` Pillar A/B + `831eff5` audit polish; `116/116` `cfdna-gen` pytest + `10/10` `eabhaseq-synthetic` tests passing) |
| Promotion Attempt | `attempt_number = 1` (`PREREGISTERED_PROMOTION_ATTEMPT_1`; single allowed attempt per pre-registration) |
| Locked Calibration Profile (`cal_nextseq30_v25`) | `sha256 = 1ce46293d30cb1cae8725a9bc3b7d09530916137dbf68e77585ef8e73b64cacb` |
| Harness Guards (`cfdna_gen.harness.prepare_run`) | **PASS** (clean worktree, `prereg_sha` ancestor of `HEAD`, timestamp strictly pre-run) |
| Split Disjointness (`cfdna_gen.sample_ids.assert_manifest_disjoint`) | **PASS** (`0` overlap on `run_accession`, `sample_accession`, `woman_key` across `REAL_REF_30`, `CAL_30`, `EVAL_100`, `unused_reserve`) |
| Zero-Leakage Audit (`assert_zero_leakage` on `docs/v25/calibration_audit.jsonl`) | **PASS** (`2` run IDs audited: `cal_se50_v25_locked` vs `21` `PRJNA215135` eval/T21/excl files; `cal_nextseq30_v25` vs `140` `PRJNA400134` `EVAL_100` + `REAL_REF_30` + reserve files; `0` absolute host paths in audit log) |
| Safe BAM Cleanup (`delete_bams_after_outputs`) | **PASS** (`200` promotion `.bam`/`.bam.bai` files deleted only after `features.json`, `nulls.json`, and `coverage.npz` were saved and verified) |
| `PRJNA400134` Licensing Status | **INTERNAL / RESEARCH-ONLY** pending commercial license review |
| Tartu EGA Final External Test | **COMPLETELY UNTOUCHED** |

### Mandatory Cohort & Design Disclosures
1. **Unlabelled Screening Cohort**: `PRJNA400134` (Illumina NextSeq 500 SE75) has **no clinical outcomes, no fetal fraction labels, and no fetal sex labels**. All T21 sensitivity results on `PRJNA400134` are **in-silico injection-only** (`n = 50`, `FF = 4%` and `FF = 2%` graded strictly separately and never pooled). **T18 and T13 remain untested.**
2. **Depth Selection**: Staged runs (`n = 170`, `seed = 2500`) were drawn from the `355 / 3,405` (`10.43%`) runs with `>= 8M` reads (staged `bam_mapped` `7.98M / 10.09M / 34.52M`, `wx_auto` `6.58M / 8.40M / 28.32M`, `~0.20x–0.38x` typical coverage, rehearsing Tartu EGA `85 bp ~0.32x`). Blind pre-split screen positivity (`3/170 = 1.76%`, consistent with `~1–2%` clinical baseline) showed **no high-depth enrichment** (Mann-Whitney one-sided `p_greater = 0.932`, two-sided `p = 0.140`).
3. **Blind Pre-Split Screen Cutoff**: The non-WisecondorX deg-3 GC-normalized 100 kb MAD cutoff `|Z_rob| >= 4.0` was chosen after inspecting the blind `n = 170` tail gap (`#3` at `4.060` vs `#4` at `3.486`). It was applied blind to splits, and `>= 4.0` and `>= 3.5` flag the exact same `3` samples (all on `chrX`: `SRR5975297 -5.058 F`, `SRR5975357 -4.456 M`, `SRR5975470 -4.060 F`), all landing in `EVAL_100`. Headline specificity uses filtered **`EVAL_97` (`97 × 22 = 2,134` non-independent autosomal calls)** with unfiltered **`EVAL_100` (`100 × 22 = 2,200`)** reported alongside.
4. **Empirical Null Disclosure**: The pre-registered 500-split real-vs-real null bands drew on `REAL_REF_30 + EVAL_100` real features prior to any synthetic generation or calibration; no synthetic data touched `EVAL_100` until this single promotion run.
5. **Adversarial Wording Policy**: Even where an adversarial block were to pass `<= 0.65` / `<= 0.70`, that threshold is looser than the `65 vs 65` empirical noise ceiling (`~0.61–0.64`) and means **"5-fold CV AUC at or below the pre-registered bar"**, NOT "indistinguishable". Here, every block failed both the pre-registered bar and the exact 500-permutation null (`p = 0.00200`).

---

## 2. Unified 8-Bar Pre-Registered Scorecard (`v2.5.0`)

| Bar ID | Scope & Requirement | Observed Result | Verdict |
|---|---|---|---|
| **`V25-1A`** | `EVAL_97` per-patient FPR `<= 2.1%` (`<= 2/97`), margin vs `REAL_REF_30 <= +2.0 pp`, per-call FPR `< 0.5%`, `wg_z_sd ∈ [0.75, 1.35]`, `|wg_z_mean| <= 0.30` at **both** `1 Mb` & `100 kb` | **1 Mb**: pat `2/97 = 2.06%` (PASS, `-35.1 pp` vs `REAL_REF_30`), call `0.094%` (PASS), `wg_z_mean = -0.094` (PASS), **`wg_z_sd = 1.3574` (>1.35 FAIL by `+0.0074`)**. **100 kb**: **pat `19/97 = 19.59%` (FAIL)**, **call `27/2,134 = 1.27%` (FAIL)**, **`wg_z_sd = 1.7643` (FAIL)** (margin `-52.6 pp` PASS, `wg_z_mean = -0.135` PASS). | **FAIL** |
| **`V25-1B-FF4`** *(inj-only; T18/T13 untested)* | `FF=4%` (`+2.0% chr21`, `n=50` `EVAL_97`, native `~8.4M` WX auto) at `99.0%` empirical WG spec: sens `>= 95.0%` (`>= 48/50`) & shortfall vs `REAL_REF_30 <= 5.0 pp` at **both** `1 Mb` & `100 kb` | **1 Mb**: **`50/50 = 100.0%`** (shortfall `0.0 pp`, PASS). **100 kb**: **`47/50 = 94.0%` (<95.0% FAIL by 1 sample)** (shortfall `-2.0 pp` PASS; beat `REAL_REF_30` `46/50 = 92.0%`). | **FAIL** |
| **`V25-1B-FF2`** *(inj-only; T18/T13 untested)* | `FF=2%` (`+1.0% chr21`, `n=50` `EVAL_97`, native `~8.4M` WX auto) at `99.0%` empirical WG spec: sens `>= 60.0%` (`>= 30/50`) & shortfall vs `REAL_REF_30 <= 15.0 pp` at **both** `1 Mb` & `100 kb` | **1 Mb**: **`26/50 = 52.0%` (<60.0% FAIL)** (shortfall `+14.0 pp <= 15.0 pp` PASS; `REAL_REF_30 = 33/50 = 66.0%`). **100 kb**: **`13/50 = 26.0%` (<60.0% FAIL)** (shortfall `-4.0 pp` PASS; beat `REAL_REF_30 = 11/50 = 22.0%`). | **FAIL** |
| **`V25-2A`** | `auto22_wx` & `auto22_m1` 5-fold LR & RF AUC `<= 0.65` (`EVAL_97` vs `Synth_100`) | `auto22_wx`: LR **`0.7851`**, RF **`0.7420`**; `auto22_m1`: LR **`0.7799`**, RF **`0.8007`** (all `perm_p = 0.00200`). | **FAIL** |
| **`V25-2B`** | `qc` (8) & `qc_with_depth` (9) LR & RF AUC `<= 0.65`; `median qc8 sd_ratio ∈ [0.75, 1.35]`; every individual `qc8 sd_ratio ∈ [0.50, 2.00]` | `qc`: LR **`0.7540`**, RF **`0.8625`**; `qc_with_depth`: LR **`0.7523`**, RF **`0.8754`** (FAIL); `median_qc8_sd_ratio = 0.9196` (PASS); `7/8` individual `qc8` metrics in `[0.50, 2.00]`, **`vmr_1mb_m30_exact4m = 0.4726` (<0.50 FAIL)**. | **FAIL** |
| **`V25-2C`** | `end4`, `kmer4`, `full862` LR & RF AUC `<= 0.70`; `kmer4 max\|d\| <= 1.50`; `dup32_200k_gw` & `dup32_500k` rel err `<= 10%` | `end4` `1.000 / 0.970`, `kmer4` `1.000 / 0.948`, `full862` `1.000 / 1.000` (FAIL); **`kmer4 max\|d\| = 1.0784` (PASS)**; **`dup32_200k_gw = +3.55%` (PASS)**; **`dup32_500k = +4.04%` (PASS)**. | **FAIL** |
| **`V25-REG`** *(Step 4; non-regression ONLY)* | Frozen `PRJNA215135` (`CAL8`-only): `0/9` WG FPR, `chr21 EU \|Z\|>=3 <= 1/9`, `1 Mb null_ratios med SD <= 0.018`, `1 Mb EVAL9 chr21 rmean SD <= 0.0040` | `2/4` sub-bars passed: **PASS** `null_ratios med SD = 0.01705` (down from `0.03742`) & **PASS** `EVAL9 chr21 rmean SD = 0.00307` (down from `0.00564`); **FAIL** WG FPR (`2/9` 1Mb, `4/9` 100kb) & `chr21 \|Z\|>=3` (`1/9` 1Mb, `4/9` 100kb, caused by Step 4 `theta`-after-`bin_weights` ordering bug fixed before Step 5). | **FAIL** |
| **`V25-DEV-FP`** *(Step 5A)* | `cfdna_gen.validate_fast_path.compare_panels` on `CAL_30` calibration IDs | `bins_agree = False` at both `5 kb` and `100 kb` (`ratios_agree = True`, `chr13/18/21 abs_delta <= 0.0020`). `fast_bins` was NOT used for CV or promotion. | **FAIL** |

---

## 3. Clinical WisecondorX Evaluation on `PRJNA400134` (`V25-1A`, `V25-1B-FF4`, `V25-1B-FF2`)

### 3.1 Euploid Specificity (`V25-1A`: Headline `EVAL_97` + Unfiltered `EVAL_100` Concordance)

*Comparator definition*: `REAL_REF_30` was built from the 30 disjoint clean euploid `PRJNA400134` samples (`15F/15M`) using the identical `WisecondorX newref` caller, bin sizes (`1 Mb`, `100 kb`), `--yfrac 0.000509`, normalization, and `WisecondorX predict` wrapper, scoring the identical `EVAL_97` / `EVAL_100` samples.

| Panel & Resolution | Cohort | Per-Patient FPR (`\|Z\|>=5`) | Wilson 95% CI | Clopper-Pearson 95% CI | Non-Independent Per-Call FPR (Cluster Boot 95% CI) | `wg_z_mean` | `wg_z_sd` | `q99_pos_z` (`99%` WG spec cut) | `chr21` `ratio.mean` (`mean ± SD`) |
|---|---|---:|---|---|---|---:|---:|---:|---|
| **`SYNTH_V25_NEXTSEQ100` (1 Mb)** | **`EVAL_97` (Headline)** | **`2/97` (`2.06%`)** | `[0.57%, 7.21%]` | `[0.25%, 7.25%]` | `2/2,134` (`0.094%`; `[0.00%, 0.23%]`) | `-0.094` | `1.357` | `2.931` | `-0.00134 ± 0.00697` |
| `SYNTH_V25_NEXTSEQ100` (1 Mb) | `EVAL_100` (Unfiltered) | `2/100` (`2.00%`) | `[0.55%, 7.00%]` | `[0.24%, 7.04%]` | `2/2,200` (`0.091%`) | `-0.090` | `1.376` | — | — |
| `REAL_REF_30` (1 Mb) | `EVAL_97` | `36/97` (`37.11%`) | `[28.17%, 47.04%]` | `[27.52%, 47.52%]` | `55/2,134` (`2.577%`) | `-0.099` | `2.029` | `4.764` | `-0.00009 ± 0.00642` |
| `REAL_REF_30` (1 Mb) | `EVAL_100` | `39/100` (`39.00%`) | — | — | `61/2,200` (`2.773%`) | — | — | — | — |
| **`SYNTH_V25_NEXTSEQ100` (100 kb)** | **`EVAL_97` (Headline)** | **`19/97` (`19.59%`)** | `[12.91%, 28.58%]` | `[12.23%, 28.89%]` | `27/2,134` (`1.265%`; `[0.75%, 1.87%]`) | `-0.135` | `1.764` | `3.721` | `-0.00443 ± 0.00751` |
| `SYNTH_V25_NEXTSEQ100` (100 kb) | `EVAL_100` (Unfiltered) | `21/100` (`21.00%`) | `[14.17%, 29.98%]` | `[13.49%, 30.29%]` | `31/2,200` (`1.409%`) | — | — | — | — |
| `REAL_REF_30` (100 kb) | `EVAL_97` | `70/97` (`72.16%`) | `[62.53%, 80.11%]` | `[62.13%, 80.79%]` | `243/2,134` (`11.387%`) | `-0.039` | `3.216` | `7.857` | `-0.00111 ± 0.00699` |
| `REAL_REF_30` (100 kb) | `EVAL_100` | `72/100` (`72.00%`) | — | — | `254/2,200` (`11.546%`) | — | — | — | — |

**Key `V25-1A` Findings**:
- **Statistical Power Note**: Even at `2/97 = 2.06%` (`1 Mb`), the exact Clopper-Pearson 95% upper bound is `7.25%` (`0/97` would still carry a `3.04%` exact / `3.81%` Wilson upper bound) — this cohort cannot certify `< 1%` per-patient clinical FPR.
- **`1 Mb` Near-Pass & Small-Panel Real-Ref Contrast**: At `1 Mb`, `SYNTH_V25_NEXTSEQ100` (`N=100`) achieved `2/97` (`2.06%`) per-patient FPR (`SRR5975187 chr13 Z=-7.67`, `SRR5975272 chr21 Z=-5.07`; `0` extra false calls from the 3 `chrX` screen-pos samples in `EVAL_100`) — **18× lower** than `REAL_REF_30`'s `36/97` (`37.11%`, driven by `N=30` small-panel Z-inflation `wg_z_sd = 2.029`). `V25-1A` at `1 Mb` missed only on `wg_z_sd = 1.3574` vs `1.35` (`+0.0074`).
- **`100 kb` Failure Root Cause (`chr19` Concentration)**: At `100 kb`, **`15 of 27` (`55.6%`) false calls on `EVAL_97` occurred on `chr19`** (plus `3` on `chr13`, `3` on `chr16`, `2` on `chr21`, and `1` each on `chr2/7/8/12`), predominantly negative Z-scores (`-5.2` to `-6.6`, `ratio_mean ≈ -0.04 to -0.05`). Two `chrX` screen-pos samples (`SRR5975357`, `SRR5975470`) added `4` autosomal calls in `EVAL_100` (also on `chr19`, `chr16`, `chr2`). This localizes the `100 kb` dispersion shortfall specifically to extreme-GC `100 kb` blocks (`chr19` `48.4% GC`, `chr16` `44.8% GC`).
- **Pillar A Cross-Chromosome Pairing Fix Verified Out-of-Sample**:
  - Ref-to-ref `1 Mb` `chr21` `null_ratios` median bin SD was `0.02313` (`SYNTH`) vs `0.01914` (`REAL_REF_30`) = **`1.21×`** (down from **`4.73×`** in `v2.4.2`).
  - `1 Mb` `chr21_median_dist / N_ref` was `0.000551` vs `0.000396` = **`1.39×`** (down from **`17.3×`** in `v2.4.2`).
  - Out-of-sample `EVAL_97` `chr21` `ratio.mean` SD ratio (`SYNTH / REAL_REF_30`) was **`1.087×`** at `1 Mb` (`0.00697` vs `0.00642`) and **`1.075×`** at `100 kb` (`0.00751` vs `0.00699`), down from **`2.32×`** in `v2.4.2`.

### 3.2 Injection-Only T21 Sensitivity (`V25-1B-FF4` & `V25-1B-FF2`, `n = 50`, `seed = 2502`)

*Empirical Poisson spike verification*: `FF = 4%` mean `chr21` count ratio `1.01994 ± 0.00038`; `FF = 2%` mean `1.00997 ± 0.00031`. Operating threshold = per-panel, per-resolution `q99_pos_z` (`99.0%` empirical WG specificity across unspiked `EVAL_97`, `2,134` calls).

| Bar & FF Level | Resolution | `SYNTH_V25_NEXTSEQ100` Sens @ `99%` WG Spec (W95 CI) | `REAL_REF_30` Sens @ `99%` WG Spec (W95 CI) | Shortfall (`REAL − SYNTH`) | `SYNTH` Spiked `chr21` `Z` / `ratio.mean` | `SYNTH` `Z>=3` / `Z>=5` |
|---|---|---:|---:|---:|---|---|
| **`V25-1B-FF4`** (`+2.0% chr21`) | **`1 Mb`** | **`50/50` (`100.0%`)** `[92.9%, 100%]` | `50/50` (`100.0%`) `[92.9%, 100%]` | `0.0 pp` (PASS) | `5.91 ± 1.36` / `0.0264 ± 0.0061` | `50/50` / `37/50` |
| **`V25-1B-FF4`** (`+2.0% chr21`) | **`100 kb`** | **`47/50` (`94.0%`)** `[83.8%, 97.9%]` | `46/50` (`92.0%`) `[81.2%, 96.9%]` | `-2.0 pp` (PASS; beat real) | `6.12 ± 1.72` / `0.0233 ± 0.0070` | `49/50` / `36/50` |
| **`V25-1B-FF2`** (`+1.0% chr21`) | **`1 Mb`** | **`26/50` (`52.0%`)** `[38.5%, 65.2%]` | `33/50` (`66.0%`) `[52.2%, 77.6%]` | `+14.0 pp` (PASS `<=15 pp`) | `2.77 ± 1.37` / `0.0123 ± 0.0061` | `23/50` / `1/50` |
| **`V25-1B-FF2`** (`+1.0% chr21`) | **`100 kb`** | **`13/50` (`26.0%`)** `[15.9%, 39.6%]` | `11/50` (`22.0%`) `[12.8%, 35.2%]` | `-4.0 pp` (PASS; beat real) | `2.64 ± 1.73` / `0.0091 ± 0.0071` | `21/50` / `5/50` |

**Key `V25-1B` Findings**:
- `SYNTH_V25_NEXTSEQ100` matched or beat `REAL_REF_30` on `3/4` `(FF, resolution)` cells and passed all four relative margin bars (`0.0 pp`, `-2.0 pp`, `+14.0 pp`, `-4.0 pp`).
- At shallow native NextSeq depth (`~8.4M` WX autosome reads, ~`115k` `chr21` reads — half the `16M` depth of `PRJNA215135`), a `+1.0%` (`FF=2%`) `chr21` shift approaches the Poisson SNR limit, so **both** `SYNTH` (`26%`) and `REAL_REF_30` (`22%`) fell well below `60%` at `100 kb`. At `1 Mb`, `SYNTH`'s `14 pp` gap vs `REAL_REF_30` (`52%` vs `66%`) tracks both the slight unspiked `chr21` mean offset (`-0.00134` vs `-0.00009` -> `-0.00125`, i.e. `+0.21%` synthetic `chr21` excess) and the `1.087×` wider `chr21` `ratio.mean` SD.

---

## 4. Powered Adversarial & Dispersion Audit (`V25-2A`, `V25-2B`, `V25-2C`)

### 4.1 5-Fold Stratified CV AUCs & Exact 500-Permutation Nulls (`EVAL_97` vs `Synth_100`)

| Feature Block (`d`) | Model | `EVAL_97` vs `Synth_100` AUC `[Boot95 CI]` | `EVAL_100` Concordance | `REAL_REF_30` vs `EVAL_97` Control | 500-Perm Synth-vs-Real Null `[p2.5, p97.5]` (`p`) | Pre-Reg 500-Split `65v65` Null `[p2.5, p97.5]` | Bar | Verdict |
|---|---|---:|---:|---:|---|---|---:|---|
| `auto22_wx` (22) | LR | **`0.7851`** `[0.716, 0.845]` | `0.7763` | `0.6258` | `[0.391, 0.601]` (`0.0020`) | `[0.361, 0.638]` | `<=0.65` | **FAIL** |
| `auto22_wx` (22) | RF | **`0.7420`** `[0.673, 0.802]` | `0.7151` | `0.5412` | `[0.377, 0.594]` (`0.0020`) | `[0.356, 0.625]` | `<=0.65` | **FAIL** |
| `auto22_m1` (22) | LR | **`0.7799`** `[0.717, 0.840]` | `0.7597` | `0.6110` | `[0.394, 0.600]` (`0.0020`) | `[0.352, 0.624]` | `<=0.65` | **FAIL** |
| `auto22_m1` (22) | RF | **`0.8007`** `[0.736, 0.860]` | `0.7746` | `0.5096` | `[0.394, 0.602]` (`0.0020`) | `[0.362, 0.630]` | `<=0.65` | **FAIL** |
| `auto22_m30` (22) *(diag)* | LR / RF | `1.0000` / `0.9952` | `1.000` / `0.993` | `0.586` / `0.567` | `[0.400, 0.602]` / `[0.394, 0.608]` (`0.0020`) | `[0.365, 0.632]` | — | *(diag)* |
| `qc` (8) | LR | **`0.7540`** `[0.687, 0.817]` | `0.7253` | `0.4921` | `[0.383, 0.599]` (`0.0020`) | `[0.357, 0.624]` | `<=0.65` | **FAIL** |
| `qc` (8) | RF | **`0.8625`** `[0.812, 0.908]` | `0.8563` | `0.5433` | `[0.397, 0.605]` (`0.0020`) | `[0.357, 0.641]` | `<=0.65` | **FAIL** |
| `qc_with_depth` (9) | LR | **`0.7523`** `[0.683, 0.817]` | `0.7297` | `0.5134` | `[0.384, 0.596]` (`0.0020`) | `[0.356, 0.622]` | `<=0.65` | **FAIL** |
| `qc_with_depth` (9) | RF | **`0.8754`** `[0.826, 0.919]` | `0.8634` | `0.5306` | `[0.395, 0.612]` (`0.0020`) | `[0.355, 0.629]` | `<=0.65` | **FAIL** |
| `end4` (256) | LR / RF | **`1.0000`** / **`0.9700`** | `1.000` / `0.974` | `0.434` / `0.474` | `[0.406, 0.623]` / `[0.403, 0.607]` (`0.0020`) | `[0.382, 0.620]` | `<=0.70` | **FAIL** |
| `kmer4` (256) | LR / RF | **`1.0000`** / **`0.9476`** | `1.000` / `0.959` | `0.573` / `0.422` | `[0.394, 0.610]` / `[0.391, 0.600]` (`0.0020`) | `[0.372, 0.641]` | `<=0.70` | **FAIL** |
| `full862` (862) | LR / RF | **`1.0000`** / **`0.9997`** | `1.000` / `1.000` | `0.533` / `0.449` | `[0.390, 0.616]` / `[0.403, 0.607]` (`0.0020`) | `[0.367, 0.624]` | `<=0.70` | **FAIL** |

### 4.2 Per-Metric QC Dispersion, `dup32`, & Motif Summary (`Synth_100` vs `EVAL_97`)

| Metric | `EVAL_97` (`mean ± SD`) | `Synth_100` (`mean ± SD`) | Mean Rel Err | `sd_ratio` (`SYNTH / EVAL_97`) | Sub-Bar Check |
|---|---:|---:|---:|---:|---|
| `mapq30_pct` *(qc8)* | `83.866 ± 0.724` | `83.787 ± 0.977` | `-0.09%` | `1.349` | `[0.50, 2.00]` PASS |
| `unmapped_pct` *(qc8)* | `0.715 ± 0.373` | `0.674 ± 0.280` | `-5.71%` | `0.751` | `[0.50, 2.00]` PASS |
| `softclip_read_pct` *(qc8)* | `2.753 ± 0.445` | `2.742 ± 0.453` | `-0.38%` | `1.017` | `[0.50, 2.00]` PASS |
| `ki_gl_pct` *(qc8)* | `1.115 ± 0.078` | `1.134 ± 0.114` | `+1.67%` | `1.466` | `[0.50, 2.00]` PASS |
| `nm_rate` *(qc8)* | `0.00418 ± 0.00089` | `0.00396 ± 0.00072` | `-5.21%` | `0.800` | `[0.50, 2.00]` PASS |
| `q_mean` *(qc8)* | `34.240 ± 0.447` | `34.339 ± 0.367` | `+0.29%` | `0.822` | `[0.50, 2.00]` PASS |
| **`vmr_1mb_m30_exact4m`** *(qc8)* | `70.742 ± 4.624` | `67.676 ± 2.185` | `-4.33%` | **`0.473`** | **`< 0.50` FAIL** |
| `dup32_500k` *(qc8 + V25-2C)* | `0.01673 ± 0.00106` | `0.01740 ± 0.00169` | **`+4.04%`** | `1.598` | `sd_ratio` PASS & `<=10%` **PASS** |
| **`median qc8 sd_ratio`** | — | — | — | **`0.920`** (`0.870` vs `EVAL_100`) | `[0.75, 1.35]` **PASS** |
| `dup32_200k_gw` *(V25-2C)* | `0.00951 ± 0.00074` | `0.00985 ± 0.00115` | **`+3.55%`** | `1.558` | `<= 10%` **PASS** |
| `total_primary` *(qc9)* | `11.985M ± 4.679M` | `12.124M ± 4.232M` | `+1.16%` | `0.905` | *(matched)* |
| `polyg_rate` *(NextSeq 500)* | `0.000693 ± 0.000305` | `0.000653 ± 0.000221` | `-5.82%` | `0.725` | *(matched)* |
| `kmer4 max\|d\|` *(V25-2C)* | — | — | — | **`1.078`** (`AGTG`; med `0.457`) | `<= 1.50` **PASS** |
| `end4 max\|d\|` *(diag)* | — | — | — | `1.404` (`GACG`) | *(diag)* |

**Key Structural Takeaways from Pillar B**:
1. **Huge marginal & dispersion progress**:
   - `fit_pileup_hotspots` (26 data-driven bins, top: `chr3:934`, `chr16:463`, `chr5:496`, `chr16:345`, `chr2:329`) eliminated the `-4.0% chr16` / `-1.3% chr3` `auto22_m1` gap (`chr3 +0.017%`, `chr21 +0.008%`, max `|%diff| = 0.678%` on `chr19`), dropping `auto22_m1` from `1.000` (`v2.4`) down to `0.780 / 0.801` (matching `auto22_wx` `0.785 / 0.742`).
   - Separating `low_mapq_pool` from `repeat_pool` fixed `mapq30_pct` (`-0.09%`, `sd_ratio = 1.349`) and `ki_gl_pct` (`+1.67%`, `sd_ratio = 1.466`) simultaneously; full-depth `12M` `(dup_mean, pcr_cluster_zipf_alpha=1.5)` calibration passed both `dup32_200k_gw` (`+3.55%`) and `dup32_500k` (`+4.04%`); `median_qc8_sd_ratio = 0.920` landed squarely in `[0.75, 1.35]`.
2. **Why powered `97 vs 100` classifiers still separated every block**:
   - **`qc` (`0.754 / 0.863`)**: Driven primarily by `vmr_1mb_m30_exact4m` (`-4.33%` mean shift and `0.473` `sd_ratio` — synthetic 1 Mb MAPQ30 VMR is `2.1×` too narrow) plus moderate joint covariance differences among `dup32_500k`, `ki_gl_pct`, and `mapq30_pct` (`sd_ratio = 1.35–1.60`).
   - **`auto22_wx` / `auto22_m1` (`0.785 / 0.780`)**: Even with per-chromosome mean errors `<= 0.68%` (max `|d| = 0.59`), small coherent `0.2–0.6%` shifts across 22 chromosomes (`chr19 +0.57%`, `chr12`, `chr2`, `chr14`) plus the rank-6 PCA subspace structure separate cleanly at `n = 97 vs 100`.
   - **`auto22_m30` (`1.000 / 0.995`)**: `fit_pileup_hotspots` selected a `70% MAPQ>=30 / 30% MAPQ 1..29` mix for public GRCh38 hotspot starts, leaving a `+3.0%` `chr16` excess in `MAPQ>=30` reads even while `MAPQ>=1` matched (`-0.07%`).
   - **`end4` / `kmer4` / `full862` (`1.000 / 0.95–1.00`)**: Although univariate `kmer4 max|d| = 1.078` passed `<= 1.50` (`median |d| = 0.457`), summing `O(0.3–0.5 SD)` residual tilts across `256` features yields a multivariate Mahalanobis distance `~5`, and `n_axes = 8` cohort latents confine synthetic samples to an 8-dim affine subspace of `R^256`.

---

## 5. Frozen `PRJNA215135` Non-Regression Check (`V25-REG`, Step 4 — NOT Generalization Evidence)

> [!NOTE]
> `PRJNA215135` (`n = 17`, `8 CAL / 9 EVAL`) was evaluated strictly as a frozen non-regression check using `CAL8`-only calibration (`cal_se50_v25_locked`). It is **not** evidence of generalization. `SRR5605772` and `16M FF=2%/4%` sensitivity are **reported diagnostic numbers only (not pass bars)**.

- **Pre-Registered `V25-REG` Sub-Bars (`2/4` PASS -> `V25-REG = FAIL`)**:
  - **Bar 3 (`1 Mb null_ratios med SD <= 0.018`)**: **PASS** — **`0.01705`** (`chr21 = 0.01605`, vs `v2.4.2` `0.03742` and `REAL_REF_LOO16` `0.00973`).
  - **Bar 4 (`1 Mb EVAL9 chr21 ratio.mean SD <= 0.0040`)**: **PASS** — **`0.00307`** (vs `v2.4.2` `0.00564` and `REAL_REF_LOO16` `0.00243`).
  - **Bar 1 (`EVAL9` WG FPR `== 0/9` at `1 Mb` & `100 kb`)**: **FAIL** — `1 Mb`: `2/9` patients (`2/198` non-independent calls, `wg_z_sd = 1.627`); `100 kb`: `4/9` patients (`6/198` calls, `wg_z_sd = 2.200`).
  - **Bar 2 (`EVAL9 chr21 EU |Z|>=3 <= 1/9`)**: **FAIL** — `1 Mb`: `1/9` (PASS); `100 kb`: `4/9` (FAIL, `chr21_eu_z_mean = +2.033 ± 1.484`).
  - *Root cause identified before Step 5*: In Step 4, running `fit_closed_loop_pipeline_theta` *after* `fit_clinical_bin_coverage` shifted synthetic `chr21` down by `-0.464%` (`+2.03 Z` euploid bias) and `chr19`/`chr22` by `-1.10% / -1.35%`. Locking `theta` *before* final `bin_weights` closure in Step 5 completely eliminated this bias on `PRJNA400134` (`EVAL_97 chr21` `Z = -0.268` at `1 Mb`).
- **Diagnostic-Only Numbers (`PRJNA215135`, NOT pass bars)**:
  - **`SRR5605772` (`FF ~ 2.3%`)**: `SYNTH_V25_SE50_N100` `1 Mb` `ratio.mean = 0.02124`, raw `Z = +7.09`, **empirical `EVAL9`-calibrated `Z = +4.95`** (vs `v2.4.2` `+2.40`); `100 kb` `ratio.mean = 0.00901`, raw `Z = +2.81`, empirical `EVAL9`-calibrated `Z = +0.53` (vs `v2.4.2` `+2.06`). *(Comparator `REAL_REF_LOO16` raw `Z = +16.70 / +12.00` suffers `2.5×–5.1×` small-panel Z-inflation [`EVAL9` `chr21` Z SD = `2.48` at 1 Mb / `5.11` at 100 kb]; its empirical `EVAL9`-calibrated Z is `+7.70` [`ratio.mean = 0.01913`] at 1 Mb and `+2.91` [`0.01155`] at 100 kb.)*
  - **`16M` in-silico T21 sensitivity (`99%` empirical WG spec)**: `SYNTH_V25_SE50_N100` `1 Mb`: `FF=2%` **`94.4%` (`17/18`)**, `FF=4%` **`100.0%` (`18/18`)** (vs `v2.4.2` `61.1%` / `100%`; `REAL_REF_LOO16` `77.8%` / `100%`); `100 kb`: `FF=2%` **`66.7%` (`12/18`)**, `FF=4%` **`100.0%` (`18/18`)** (vs `v2.4.2` `83.3%` / `100%`).

---

## 6. Dev Fast-Path Validation (`V25-DEV-FP`, Step 5A)

`cfdna_gen.validate_fast_path.compare_panels` was evaluated strictly on `CAL_30`-named calibration probes (`SRR5975046`, `SRR5975082`) at `depth = 12,000,000`:
- **Chromosome ratio agreement (`chr13`, `chr18`, `chr21`, tol `0.02`)**: **PASS** (`max abs_delta = 0.00200`).
- **Per-bin agreement (`max(1.0, 0.05 * aligned)`)**: **FAIL** at both native `5 kb` and rebinned `100 kb`, because `fast_bins` applies a deterministic bin survival mask and does not model stochastic aligner attrition or SE reverse-strand start shifts bin-by-bin within `5%`.
- Per pre-registration, `fast_bins` was **not** used for rank CV (`select_post_pca_rank_cv` ran directly on real `CAL_30` WX `.npz`s) and promotion used 100% full `bwa-mem2.avx2` alignment.

---

## 7. What This Does NOT Show

1. **Does NOT show indistinguishability**: All `8/8` adversarial feature blocks separated `Synth_100` from `EVAL_97` with `perm_p = 0.00200` (`AUC = 0.74–1.00`).
2. **Does NOT certify `< 1%` clinical per-patient FPR**: Even `SYNTH_V25_NEXTSEQ100`'s `2/97` (`2.06%`) at `1 Mb` has a `7.25%` exact Clopper-Pearson 95% upper bound, and `100 kb` had `19/97` (`19.59%`).
3. **Does NOT validate real clinical aneuploidy outcomes, T18, or T13**: `PRJNA400134` has no clinical labels; `V25-1B` is Poisson injection-only on `chr21`, and T18/T13 remain untested.
4. **Does NOT validate commercial deployment or external generalizability**: `PRJNA400134` is internal/research-only pending license review, and Tartu EGA remains completely untouched.

---

## 8. Root-Cause Summary & Candidate Next-Phase Priorities (Pause for Alignment)

1. **`100 kb` `chr19` / Extreme-GC Dispersion & `VMR` Dispersion (`V25-1A` & `V25-2B`)**:
   - `15/27` `100 kb` false calls came from `chr19` (`wg_z_sd = 1.764`), `1 Mb` `wg_z_sd` missed `1.35` by `+0.0074` (`1.3574`), and `vmr_1mb_m30_exact4m` `sd_ratio = 0.473` was the sole individual `qc8` `sd_ratio` failure. Addressing GC-stratified `100 kb` residual variance + sample-level VMR/coverage dispersion targets `V25-1A` (`1 Mb` & `100 kb`) and `V25-2B` (`qc` RF AUC & VMR `sd_ratio`) directly.
2. **High-Dimensional Sequence / Motif Subspace (`V25-2C`)**:
   - Achieving `end4` / `kmer4` / `full862` AUC `<= 0.70` at powered `n = 100 vs 100` requires closing both the `O(0.3–0.5 SD)` residual `end4`/`kmer4` drift introduced post-Stage-2 by `low_mapq_pool`/`repeat_pool`/`softclip`/`err_scale` AND the low-rank (`n_axes = 8`) covariance collapse in `R^256`.
3. **Clinical Target Clarification (`1 Mb` vs `100 kb` & Shallow-Depth `FF = 2%`)**:
   - At `~8.4M` WX autosome reads (`0.25x`), even `REAL_REF_30` only reaches `22%` sensitivity at `FF = 2%`, `100 kb` (`66%` at `1 Mb`) and suffers `37%` / `72%` euploid FPR (`N=30`). Decide before the next pre-registration whether clinical NIPT validation should target `1 Mb` primary calling (with `100 kb` sub-chromosomal CNV separately scoped) and depth-calibrated `FF = 2%` expectations vs a larger real control panel (`N >= 100`).
4. **External Test Holdout**: Keep Tartu EGA strictly untouched until a pre-registered release passes on internal cohorts.

---

## 9. Committed Provenance Files (`docs/v25/`, branch `v2`)
- `docs/v25/PREREGISTRATION_V25.md` & `docs/v25/preregistration_v25.json` (`01ba843`)
- `docs/v25/selected_170.json` (`01ba843`)
- `docs/v25/v25_nextseq100_validation_report.md` (this report)
- `docs/v25/v25_promotion_results.json` (single pre-registered promotion attempt master results)
- `docs/v25/v25_reg_results.json` (Step 4 frozen `PRJNA215135` non-regression results)
- `docs/v25/v25_dev_fp_report.json` (Step 5A `V25-DEV-FP` fast-path gate report)
- `docs/v25/calibration_audit.jsonl` (repo-relative zero-leakage calibration audit log)
- `docs/v25/cal_nextseq30_v25_diag.json` & `docs/v25/promo_build_manifest.json`
- `docs/v25/V25_STATUS_LOG.md`

---

## 10. Status Log

- **2026-12-07**: `PREREGISTERED_PROMOTION_ATTEMPT_1` failed all 8 bars (`v25_promotion_results.json`, 22:56 UTC 6 Dec 2026). `EVAL_97`/`EVAL_100` is now **spent for official claims**. Any future run on it must be labelled `POST_HOC` and used only as a dev reference.


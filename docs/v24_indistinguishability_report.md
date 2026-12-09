# `cfdna-gen` `v2.4.2` Indistinguishability & Clinical Validation Report

> [!IMPORTANT]
> **Branch & Scope**: Strictly `cfdna-gen` branch `v2` (`FastCfDNAEngine`, commits `c6a55fe` → `624d31a` → `b50f2fa`, compared against `v2.3` baseline `36bd77b`). Not merged to `main`; internal validation only; no public claims. All `8/8` calibration runs verified zero-leakage against held-out evaluation files via `assert_zero_leakage` in [calibration_audit.jsonl](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/calibration_audit.jsonl).

---

## 1. Headline Findings & Raw Pre-Registered Scorecard

### Raw Pre-Registered Scorecard: **2 / 7 PASS** (`1 / 6` SE50 + `1 / 1` Snyder)

Against the bars locked on `2026-12-04T15:36:20Z` in [PREREGISTRATION_V24.md](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/PREREGISTRATION_V24.md) and [preregistration_v24.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/preregistration_v24.json) (no post-hoc bar changes):

| Bar | Cohort / Split | Pre-Registered Pass Bar | `v2.4.2` Measured Result | Verdict |
|---|---|---|---|---|
| **V24-1A** | Split A (`EVAL_SE50_EU`, `n=9`, `198` calls) | 1 Mb & 100 kb WG FPR `< 1.0%` (`\|Z\|≥5` & `Z≥5`), `wg_z_sd ≤ 1.50`, `\|wg_z_mean\| ≤ 0.50` | 1 Mb: `0/198` (`0.00%`, Wilson 95% CI `[0.00%, 1.90%]`), `wg_z = +0.087 ± 0.931`; 100 kb: `0/198` (`0.00%`, CI `[0.00%, 1.90%]`), `wg_z = +0.059 ± 1.074` | **PASS** |
| **V24-1B** | Split A (`EVAL_SE50_T21`, `n=6` unique) | `100%` T21 at `Z≥3.0` (`6/6`), `100%` `FF≥4%` at `Z≥5.0` (`5/5`), `chr21` EU `\|Z\|≥3 ≤ 1/9` | `chr21` EU `\|Z\|≥3 = 0/9` (down from `3/9`), `FF≥4%` `Z≥5 = 5/5` (`100%`), **but** `Z≥3 = 5/6` (`83.3%`): native `2.3%`-FF `SRR5605772` dropped `+3.72 → +2.04` (1 Mb) / `+3.69 → +2.18` (100 kb) | **FAIL** |
| **V24-2A** | Split A (`EVAL9` vs `Synth30`) | `auto22` 5-fold LR & RF AUC `≤ 0.70` AND 95% CI includes `0.50` | `auto22_m1`: LR `1.000` `[1.000, 1.000]`, RF `0.944` `[0.822, 1.000]` (`p = 0.0020`); deduped `auto22_wx`: LR `0.896` `[0.770, 0.993]`, RF `0.811` `[0.607, 0.963]` (`p = 0.0020 / 0.0080`) | **FAIL** |
| **V24-2B** | Split A (`EVAL9` vs `Synth30`) | `qc` 5-fold LR AUC `≤ 0.92` AND median `qc8` `sd_ratio` vs `EVAL` `∈ [0.60, 1.50]` | `qc` LR `0.822` `[0.604, 0.974]` (`≤ 0.92`, `p = 0.0060`), **but** strictly graded median `qc8` `sd_ratio` vs `EVAL = 1.556` (`> 1.50`; diagnostic `vs CAL = 0.860`) | **FAIL** |
| **V24-2C** | Split A (`EVAL9` vs `Synth30`) | `kmer4 max\|d\| ≤ 2.50` AND `dup32_200k` & `dup32_500k` rel err `≤ 20%` | `dup32_200k_gw` `-2.04%` & `dup32_500k` `+5.99%` (both `≤ 20%`), **but** `kmer4 max\|d\| = 3.784` (`TGAC`; `> 2.50`) | **FAIL** |
| **V24-3A** | Split B (`RAND_EVAL9` vs `Synth30`) | `qc` LR `≤ 0.70`, `auto22` LR `≤ 0.70` (CI includes `0.50`), `end4` & `kmer4` LR `≤ 0.75` | `auto22_wx` LR `0.648` `[0.411, 0.845]` (`p = 0.1537`, indeterminate; RF `0.782`, `p = 0.0200`), **but** `qc` LR `0.911` (`p = 0.0020`, outside 500-split null `[0.167, 0.861]`), `auto22_m1` `1.000`, `end4` `0.889`, `kmer4` `1.000` | **FAIL** |
| **V24-4A** | External `Snyder2016-DS` & `SS` (`k=1..3`, `15M` PE) | `k=3` 100 kb FPR `≤ k=1` FPR on both `Snyder-DS` & `Snyder-SS` | `Snyder-DS` 100 kb: `43.94% → 33.33% → 25.76%`; `Snyder-SS` 100 kb: `24.24% → 24.24% → 18.18%` (monotonicity restored, **but** removing `5M` Poisson padding raised absolute FPR vs `v2.3`) | **PASS** |

---

### Headline Finding 1 — Why `PRJNA215135` (`n=17` / `n=9` eval) Cannot Establish Indistinguishability

> [!CAUTION]
> **500-Split Real-vs-Real Null Band (`n=8` vs `n=9` on `PRJNA215135`)**: Across 500 random splits of the 17 real euploids, 5-fold CV AUC spans **`[0.125, 0.806]`** on `auto22_wx` and `kmer4`, **`[0.167, 0.861]`** on `qc`, and **`[0.097, 0.833]`** on `end4`. Against `n=30` synthetic samples, `n=9` held-out real samples have Hanley-McNeil SE = `0.1111` at `AUC = 0.50` and **80% power MDE of `AUC ≥ 0.767` (one-sided) / `0.798` (two-sided)**.
>
> **Plain conclusion**: This cohort (`n=17` total / `n=9` eval) **cannot establish statistical indistinguishability regardless of generator quality**. Even a zero-error oracle generator (`P_synth == P_real`) would routinely produce AUCs anywhere inside `[0.13, 0.86]` and wide, indeterminate CIs (such as Split B `auto22_wx` LR `0.648 [0.411, 0.845]`). Similarly, `0/198` euploid WG FPR still carries a **`1.90%` Wilson 95% upper bound** (`[0.00%, 1.90%]`). **A formal power calculation (Section 4) and a substantially larger external cohort (`n_eval ≥ 50–100+`) are mandatory prerequisites before investing in any further realism tuning.**

### Headline Finding 2 — Internal Clinical Takeaway

> **Internal clinical takeaway (`SYNTH_V24_LOCKED_N100` vs `REAL_REF_LOO16` on `PRJNA215135`)**:
> **Better specificity (0/198 vs 11/198 FPR), comparable at FF ≥ 4% (100%), worse at FF = 2% (61.1% vs 100% at 1 Mb, and misses native 2.3%-FF SRR5605772; tied 83.3% at 100 kb).**

---

## 2. Specificity-vs-Sensitivity Tradeoff & WisecondorX `chr21` Pairing Diagnosis (`V24-1A`, `V24-1B`)

### What Changed Between `v2.3` and `v2.4.2`

In `v2.3`, `SYNTH_V23_N100` had a **`+0.4%` (`+2.48` Z) positive `chr21` bias** on `EVAL_SE50_EU` (`chr21` mean `ratio.mean = +0.01058`, mean `Z = +2.482 ± 1.472` at 1 Mb), which caused **3/9 euploid `chr21` alarms at `|Z| ≥ 3`** (`SRR5605791..799`). In `v2.4.2`, Pass-3 frozen-`theta` `bin_weights` + balanced repeat pool eliminated that bias cleanly (`chr21` mean `ratio.mean = +0.00190`, mean `Z = +0.412 ± 1.124` at 1 Mb; **`0/9` euploid `chr21` `|Z| ≥ 3` alarms**; total whole-genome `|Z| ≥ 3` alarms dropped from `3/198` to `1/198`, solely `SRR5605797 chr13: -3.25 / -3.61`).

However, removing that `+0.4%` bias exposed that **part of `v2.3`'s low-FF T21 sensitivity had been flattered by the bias**:
- Native `2.3%`-FF `SRR5605772` raw `chr21` Z dropped from **`+3.72 → +2.04`** (1 Mb) and **`+3.69 → +2.18`** (100 kb), causing `V24-1B` (`Z ≥ 3.0`) to **FAIL (`5/6 = 83.3%`)** despite `V24-1B` being softer than `v2.3` Bar `1C` (`Z ≥ 5` on `FF ≥ 4%` still passed `5/5 = 100%`, range `+6.12..+25.93` at 1 Mb and `+7.74..+30.48` at 100 kb).
- On the Outcome 2 `16M` in-silico titration spot-check (`18` replicates per FF), `SYNTH_V24` `FF = 2%` sensitivity at 99% whole-genome specificity dropped at 1 Mb from **`88.9%` (`v2.3`) → `61.1%` (`11/18`, `v2.4.2`)** vs `REAL_REF_LOO16` **`100.0%` (`18/18`)**, while remaining **tied at `83.3%` (`15/18`) at 100 kb** and **`100.0%` (`18/18`) at `FF = 4%`** at both resolutions.

### Whole-Genome Clinical Comparison (`EVAL_SE50_EU` `n=9` / `198` autosomes & `16M` Titration)

| Panel | Res | EU9 FPR `\|Z\|≥5` (`n/198`, Wilson 95% CI) | EU9 `\|Z\|≥3` (`chr21` `\|Z\|≥3`) | EU9 `wg_z` (`mean ± SD`) | `16M FF=4%` Sens @99% WG Spec | `16M FF=2%` Sens @99% WG Spec |
|---|---|---|---|---|---|---|
| **`SYNTH_V24_LOCKED_N100`** | 1 Mb | **0.00%** (`0/198`, `[0.00%, 1.90%]`) | `1/198` (**`0/9`**) | `+0.087 ± 0.931` | **`100.0%`** (`18/18`) | **`61.1%`** (`11/18`) |
| `SYNTH_V23_N100` | 1 Mb | `0.00%` (`0/198`, `[0.00%, 1.90%]`) | `3/198` (`3/9`) | `+0.230 ± 1.092` | `100.0%` (`18/18`) | `88.9%` (`16/18`) |
| `REAL_REF_LOO16` | 1 Mb | `5.56%` (`11/198`, `[3.13%, 9.67%]`) | `48/198` (`2/9`) | `-0.082 ± 2.663` | `100.0%` (`18/18`) | `100.0%` (`18/18`) |
| `REAL_REF_CAL8` | 1 Mb | `75.25%` (`149/198`, `[68.8%, 80.7%]`) | `166/198` (`7/9`) | `-1.866 ± 32.975` | `100.0%` (`18/18`) | `88.9%` (`16/18`) |
| **`SYNTH_V24_LOCKED_N100`** | 100 kb | **0.00%** (`0/198`, `[0.00%, 1.90%]`) | `1/198` (**`0/9`**) | `+0.059 ± 1.074` | **`100.0%`** (`18/18`) | **`83.3%`** (`15/18`) |
| `SYNTH_V23_N100` | 100 kb | `0.00%` (`0/198`, `[0.00%, 1.90%]`) | `3/198` (`3/9`) | `+0.172 ± 1.158` | `100.0%` (`18/18`) | `100.0%` (`18/18`) |
| `REAL_REF_LOO16` | 100 kb | `22.73%` (`45/198`, `[17.4%, 29.1%]`) | `79/198` (`4/9`) | `-0.552 ± 4.917` | `100.0%` (`18/18`) | `83.3%` (`15/18`) |
| `REAL_REF_CAL8` | 100 kb | `82.32%` (`163/198`, `[76.4%, 87.0%]`) | `178/198` (`9/9`) | `-26.50 ± 136.1` | `100.0%` (`18/18`) | `72.2%` (`13/18`) |

### Correcting the `REAL_REF_LOO16` Comparison: Raw Z vs `ratio.mean` & Empirical `EVAL9`-Calibrated Z

> [!WARNING]
> **Do not compare raw Z-scores between `SYNTH_V24` and `REAL_REF_LOO16`**: `REAL_REF_LOO16` (`n=16` real panel) exhibits **`2.5×–5.1×` small-panel Z-inflation** on held-out `EVAL9` euploid `chr21` (`Z SD = 2.481` at 1 Mb and `5.114` at 100 kb), which inflates its raw `SRR5605772` Z-scores to `+16.70` (1 Mb) and `+12.00` (100 kb). Comparing panels fairly requires **`ratio.mean` and empirical `EVAL9`-calibrated Z** `((x_772 - mean_EVAL9) / sd_EVAL9)`:

| Panel | Res | `EVAL9` `chr21` Raw Z (`mean ± SD`) | `EVAL9` `chr21` `ratio.mean` (`mean ± SD`) | `SRR5605772` Raw Z | `SRR5605772` `ratio.mean` | Empirical `EVAL9`-Calibrated Z (`ratio.mean`) | Empirical `EVAL9`-Calibrated Z (`raw Z`) |
|---|---|---|---|---|---|---|---|
| **`SYNTH_V24_LOCKED_N100`** | 1 Mb | `+0.412 ± 1.124` | `+0.00190 ± 0.00564` | `+2.04` | `+0.01006` | **`+1.45`** | `+1.45` |
| `SYNTH_V23_N100` | 1 Mb | `+2.482 ± 1.472` | `+0.01058 ± 0.00648` | `+3.72` | `+0.01604` | `+0.84` | `+0.84` |
| `REAL_REF_LOO16` | 1 Mb | `+0.353 ± 2.481` *(2.5× inflated)* | `+0.00042 ± 0.00243` | `+16.70`* | `+0.01913` | **`+7.70`** | `+6.59` |
| `REAL_REF_CAL8` | 1 Mb | `+4.385 ± 21.855` *(22× inflated)* | `+0.00066 ± 0.00331` | `+135.00`* | `+0.02042` | `+5.98` | `+5.98` |
| **`SYNTH_V24_LOCKED_N100`** | 100 kb | `+0.317 ± 1.314` | `+0.00011 ± 0.00541` | `+2.18` | `+0.00777` | **`+1.42`** | `+1.42` |
| `SYNTH_V23_N100` | 100 kb | `+1.916 ± 1.196` | `+0.00723 ± 0.00537` | `+3.69` | `+0.01521` | `+1.49` | `+1.49` |
| `REAL_REF_LOO16` | 100 kb | `-0.271 ± 5.114` *(5.1× inflated)* | `-0.00016 ± 0.00403` | `+12.00`* | `+0.01155` | **`+2.91`** | `+2.40` |
| `REAL_REF_CAL8` | 100 kb | `+75.34 ± 227.88` *(228× inflated)* | `+0.00176 ± 0.00535` | `+417.11`* | `+0.00979` | `+1.50` | `+1.50` |

**Root-cause diagnosis of the `FF = 2%` gap (`1 Mb`)**:
1. Once debiased by `EVAL9`, `SYNTH_V24` actually *improved* true `1 Mb` `chr21` SNR over `SYNTH_V23` (`+0.84 → +1.45`), confirming `v2.3`'s raw `+3.72` came from its `+2.482` euploid bias.
2. However, even after removing `REAL_REF_LOO16`'s `2.5×–5.1×` small-panel Z-inflation, `REAL_REF_LOO16` still achieves **`+7.70` vs `+1.45` at 1 Mb** (and **`+2.91` vs `+1.42` at 100 kb**) on `SRR5605772`.
3. **Why**: `SYNTH_V24`'s `EVAL9` `chr21` `ratio.mean` SD at 1 Mb is **`2.32×` wider (`0.00564` vs `0.00243`)** AND its `SRR5605772` `ratio.mean` is half as large (`+0.01006` vs `+0.01913`). This is a **WisecondorX cross-chromosome reference-bin pairing gap**: `WisecondorX newref` pairs each `chr21` bin with its top-100 nearest cross-chromosome control bins by Euclidean distance across the reference panel's PCA-normalized bin profiles. Because `v2.4` injects only 5 low-rank `t_data` PCs plus independent per-chromosome/local Gaussian residuals, `chr21` bins in `SYNTH_V24` get paired with cross-chromosome control bins that match synthetic noise rather than true lab-specific inter-chromosomal co-variation — failing to cancel real `chr21` technical fluctuations at 1 Mb and widening `ratio.mean` SD by `2.3×`.

---

## 3. Dual-Split Adversarial Evaluation, 500-Split Null Bands & 500-Permutation Synth-vs-Real Nulls (`V24-2A`–`V24-3A`)

To separate cross-run drift from genuine synthetic-vs-real tells without relying on noisy single-split real-vs-real CV numbers, every feature block below is reported against **both**:
1. The **500-split real-vs-real 95% null band** (500 random `8 vs 9` splits of the 17 real `PRJNA215135` euploids), and
2. The **exact 500-permutation Synth-vs-Real label-permutation null** (500 permutations of `y = [0]*9 + [1]*30` under identical 5-fold stratified CV, yielding exact one-sided `p = (1 + #{null ≥ obs}) / 501` and 95% null band).

### Table 3A — Split A (`PRJNA215135_LOCKED`, `CAL8 → EVAL9` vs `Synth30`)

| Feature Block | `v2.3` LR AUC | `v2.4.2` LR AUC `[Boot 95% CI]` | `v2.4.2` RF AUC `[Boot 95% CI]` | 500-Split Real-vs-Real Null 95% (LR) | 500-Perm Synth-vs-Real Null 95% (LR / RF) | Exact Perm `p` (LR / RF) |
|---|---|---|---|---|---|---|
| `auto22_wx` *(deduped)* | — | `0.8963` `[0.770, 0.993]` | `0.8111` `[0.607, 0.963]` | `[0.125, 0.806]` | `[0.181, 0.761]` / `[0.185, 0.762]` | `0.0020` / `0.0080` |
| `auto22_m1` *(raw BAM)* | `1.0000` | `1.0000` `[1.000, 1.000]` | `0.9444` `[0.822, 1.000]` | `[0.118, 0.813]` | `[0.163, 0.752]` / `[0.217, 0.746]` | `0.0020` / `0.0020` |
| `auto22_m30` | `1.0000` | `0.9370` `[0.837, 1.000]` | `0.9259` `[0.789, 1.000]` | `[0.132, 0.813]` | `[0.185, 0.765]` / `[0.208, 0.739]` | `0.0020` / `0.0020` |
| `qc` *(8 metrics)* | `0.9963` | `0.8222` `[0.604, 0.974]` | `0.8296` `[0.611, 0.978]` | `[0.167, 0.861]` | `[0.191, 0.754]` / `[0.212, 0.735]` | `0.0060` / `0.0060` |
| `qc_with_depth` *(9)* | — | `0.8111` `[0.585, 0.970]` | `0.7981` `[0.559, 0.982]` | `[0.167, 0.847]` | `[0.194, 0.769]` / `[0.220, 0.733]` | `0.0080` / `0.0100` |
| `end4` *(256)* | `1.0000` | `0.8963` `[0.678, 1.000]` | `0.9852` `[0.948, 1.000]` | `[0.097, 0.833]` | `[0.228, 0.757]` / `[0.229, 0.742]` | `0.0020` / `0.0020` |
| `kmer4` *(256)* | `1.0000` | `1.0000` `[1.000, 1.000]` | `1.0000` `[1.000, 1.000]` | `[0.125, 0.806]` | `[0.205, 0.743]` / `[0.189, 0.754]` | `0.0020` / `0.0020` |
| `full862` *(862)* | `1.0000` | `0.9444` `[0.800, 1.000]` | `1.0000` `[1.000, 1.000]` | `[0.097, 0.806]` | `[0.200, 0.744]` / `[0.206, 0.734]` | `0.0020` / `0.0020` |

### Table 3B — Split B (`PRJNA215135_BALANCED_RAND`, `seed=2401`, `RAND_CAL8 → RAND_EVAL9` vs `Synth30`)

| Feature Block | `v2.4.2` LR AUC `[Boot 95% CI]` | `v2.4.2` RF AUC `[Boot 95% CI]` | 500-Split Real-vs-Real Null 95% (LR) | 500-Perm Synth-vs-Real Null 95% (LR / RF) | Exact Perm `p` (LR / RF) | Interpretation |
|---|---|---|---|---|---|---|
| `auto22_wx` *(deduped)* | `0.6481` `[0.411, 0.845]` | `0.7815` `[0.582, 0.937]` | `[0.125, 0.806]` | `[0.201, 0.780]` / `[0.179, 0.771]` | `0.1537` / **`0.0200`** | **LR CI is underpowered/indeterminate at `n=9` (NOT proof of indistinguishability); RF still detects residual structure at `p=0.020`** |
| `auto22_m1` *(raw BAM)* | `1.0000` `[1.000, 1.000]` | `0.9852` `[0.944, 1.000]` | `[0.118, 0.813]` | *(see Split A `n=9 vs 30`)*\* | `< 0.002`\* | Separable via real `chr16` raw-BAM same-pos pileup (`+3.8–4.0%` vs WX deduped) |
| `auto22_m30` | `0.9259` `[0.807, 1.000]` | `0.8481` `[0.696, 0.959]` | `[0.132, 0.813]` | *(see Split A `n=9 vs 30`)*\* | — | Above 500-split real-vs-real upper bound |
| **`qc`** *(8 metrics)* | **`0.9111`** `[0.804, 0.996]` | **`0.9111`** `[0.756, 1.000]` | **`[0.167, 0.861]`** | `[0.133, 0.765]` / `[0.181, 0.759]` | **`0.0020` / `0.0020`** | **Clearly distinguishable**: outside BOTH 500-split real-vs-real null AND Synth-vs-Real permutation null |
| `qc_with_depth` *(9)* | `0.8926` `[0.715, 1.000]` | `0.8778` `[0.693, 0.993]` | `[0.167, 0.847]` | `[0.148, 0.752]` / `[0.168, 0.739]` | `0.0020` / `0.0040` | Outside both null bands |
| `end4` *(256)* | `0.8889` `[0.667, 1.000]` | `0.9963` `[0.978, 1.000]` | `[0.097, 0.833]` | *(see Split A `n=9 vs 30`)*\* | — | Above 500-split real-vs-real upper bound (`0.833`); RF `0.996` |
| `kmer4` *(256)* | `1.0000` `[1.000, 1.000]` | `1.0000` `[1.000, 1.000]` | `[0.125, 0.806]` | *(see Split A `n=9 vs 30`)*\* | — | Fully separable (`max\|d\| = 3.44`) |
| `full862` *(862)* | `0.8889` `[0.667, 1.000]` | `1.0000` `[1.000, 1.000]` | `[0.097, 0.806]` | *(see Split A `n=9 vs 30`)*\* | — | Above 500-split real-vs-real upper bound; RF `1.000` |

*\*Note: `v24_se50_rand8_bams` were deleted immediately after Step 4 feature extraction per storage hygiene; Split B exact 500-perm nulls were computed directly from the kept 30 `wx_v24_se50_rand8` `.npz` files (`auto22_wx`) and saved `per_sample` QC tables (`qc`, `qc_with_depth`). Exact `n=9 vs n=30` permutation null bands for the remaining 5 blocks are established in Table 3A (`[0.163, 0.765]`).*

### QC Means & Inter-Sample Dispersion (`sd_ratio`) — Why `V24-2B` Failed & Why Split B `qc = 0.911`

On Split A (`locked`), **`V24-2B` is graded strictly as FAIL**: median `qc8` `sd_ratio` vs `EVAL` = **`1.556`** (`> 1.50`), driven by `CAL8` having wider real run-to-run dispersion than `EVAL9` on `unmapped_pct` (`sd_ratio vs EVAL = 2.201`, `vs CAL = 0.967`), `q_mean` (`2.974` vs `EVAL`, `0.753` vs `CAL`), and `vmr_1mb_m30_exact4m` (`2.984` vs `EVAL`, `1.250` vs `CAL`). More importantly, on clean **Split B (`rand8`)**, where `CAL` and `EVAL` come from the same run distribution, median `qc8` `sd_ratio` vs `EVAL = 0.736` (`vs CAL = 0.968`), **yet `qc` LR AUC = `0.911` (`p = 0.0020`, outside `[0.167, 0.861]`)** because of **two specific under-dispersed metrics**:

| QC Metric | `v2.3` Split A `sd_ratio` vs `EVAL` | `v2.4.2` Split A `EVAL` vs `Synth` (`sd_ratio` vs `EVAL` / `CAL`) | `v2.4.2` Split B `EVAL` vs `Synth` (`sd_ratio` vs `EVAL` / `CAL`) |
|---|---|---|---|
| `mapq30_pct` | `0.311` | `79.54±0.98` vs `78.85±0.41` (**`0.417`** / `0.305`) | `78.82±1.65` vs `79.74±0.39` (**`0.237`** / `0.333`, `+1.17%`) |
| `unmapped_pct` | `0.016` | `0.602±0.134` vs `0.777±0.295` (`2.201` / `0.967`) | `0.687±0.273` vs `0.653±0.197` (`0.720` / `0.906`, `-4.85%`) |
| `softclip_read_pct` | `0.046` | `1.128±0.098` vs `1.234±0.139` (`1.422` / `0.710`) | `1.223±0.187` vs `1.208±0.137` (`0.733` / `1.030`, `-1.26%`) |
| `ki_gl_pct` | `0.086` | `1.098±0.059` vs `1.131±0.084` (`1.424` / `1.245`) | `1.118±0.074` vs `1.106±0.079` (`1.067` / `1.266`, `-1.10%`) |
| `nm_rate` | `0.421` | `0.00218±5.7e-5` vs `0.00216±9.6e-5` (`1.688` / `1.264`) | `0.00218±6.2e-5` vs `0.00222±1.0e-4` (`1.624` / `1.448`, `+1.70%`) |
| `q_mean` | `2.874` | `37.78±0.033` vs `37.79±0.099` (`2.974` / `0.753`) | `37.81±0.090` vs `37.77±0.110` (`1.231` / `0.859`, `-0.11%`) |
| `vmr_1mb_m30_exact4m` | `2.180` | `76.68±1.55` vs `76.07±4.63` (`2.984` / `1.250`) | `76.59±3.25` vs `75.82±2.40` (`0.738` / `1.106`, `-0.99%`) |
| `dup32_500k` | `0.098` | `0.0160±0.0025` vs `0.0170±0.0010` (**`0.413`** / `0.450`, `+5.99%`) | `0.0172±0.0031` vs `0.0141±0.0008` (**`0.248`** / `0.310`, **`-18.10%`**) |
| `dup32_200k_gw` | *(prefix `-24%`)* | `0.0090±0.0015` vs `0.0088±0.0006` (`0.370` / `0.442`, **`-2.04%`**) | `0.0096±0.0018` vs `0.0071±0.0005` (`0.258` / `0.327`, `-25.96%`) |
| `total_primary` | `0.000` *(fixed)* | `33.09M±2.47M` vs `33.23M±3.21M` (`1.296` / `0.960`, `+0.43%`) | `33.71M±3.64M` vs `31.84M±1.83M` (`0.503` / `1.490`, `-5.53%`) |
| **Median `qc8` `sd_ratio`** | `0.205` | **`1.556`** vs `EVAL` (**FAIL `>1.50`**) / `0.860` vs `CAL` | `0.736` vs `EVAL` / `0.968` vs `CAL` |

**Diagnosis of the 4 structural tells remaining in `v2.4.2`**:
1. **`mapq30_pct` dispersion collapse (`sd_ratio = 0.237–0.417`)**: `repeat_pool_rate` drives only ~`20%` of real inter-sample `mapq30_pct` variance; real cohorts vary in fragment-length / adapter / mappability-boundary alignment quality beyond a single scalar repeat-pool draw.
2. **Localized locus/cluster duplication (`dup32` `sd_ratio = 0.248–0.413` & `chr16` raw-BAM pileup)**: `v2.4`'s global Zipf PCR cluster model fixed the `dup32_200k_gw` vs `dup32_500k` scaling ratio (`-2.04%` / `+5.99%` on Split A), **but** real `PRJNA215135` BAMs exhibit both (a) 3–4× wider sample-to-sample PCR/optical duplicate dispersion than global `dup_mean` captures and (b) localized same-position SE pileups (especially on `chr16`, `+3.75%–4.01%` raw BAM excess over WisecondorX deduplicated counts), keeping `auto22_m1` at `1.000`.
3. **256-dim `kmer4` / 862-dim composition residual & low-rank covariance (`kmer4 max|d| = 3.784` locked / `3.437` rand8, `AUC = 1.000`)**: Although key CpG 4-mers dropped cleanly (`TACG d = -0.16`, `CGTA d = +0.56`, `CGCG d = +0.82`, `ACGA d = +1.01`, vs `v2.3` `CGTT d = 3.96`), Pass-3 updated `bin_weights` (up to `4.7%` per chrom) *after* Pass-2 closed-loop `theta` was locked, shifting full-depth `32M` `kmer4` means (`TGAC -3.78`, `CTAG -3.65`, `GATG -3.25`) while `n_axes = 3` `cohort_theta_basis` cannot match 256-dim inter-sample covariance (`RF` detects dispersion/correlation mismatch even when marginal similarity is `98.5%–98.7%` and `overall_rms_z = 0.735–1.238`).
4. **WisecondorX cross-chromosome reference-bin pairing (`chr21` `ratio.mean` SD `2.3×` wider at 1 Mb)**: Explained in Section 2; low-rank 5-PC `t_data` + independent chromosome residuals do not reproduce fine-grained inter-chromosomal co-variation needed by WisecondorX's nearest-neighbor bin-pairing step.

---

## 4. Formal Power Calculation — Required Cohort Size Before Further Realism Tuning

To ground next-phase planning quantitatively, the table below computes exact Hanley-McNeil SE at `AUC = 0.50`, exact Minimum Detectable Effect (`MDE`, 80% and 90% power at `α = 0.05`) for distinguishing `Synth` from `Real`, and the Wilson 95% upper bound on `0 / (22 × n_eval)` whole-genome euploid false positives:

| Held-Out Real `n_eval` | Synthetic `n_synth` | Total Autosome Calls (`22 × n_eval`) | Hanley-McNeil SE @ `AUC=0.50` | 80% Power MDE (1-sided / 2-sided `α=0.05`) | 90% Power MDE (2-sided `α=0.05`) | Wilson 95% Upper Bound on `0` FPs |
|---|---|---|---|---|---|---|
| **`9`** *(current `PRJNA215135`)* | **`30`** | **`198`** | **`0.1111`** | **`0.767` / `0.798`** | **`0.832`** | **`1.90%`** |
| `25` | `50` | `550` | `0.0712` | `0.675` / `0.696` | `0.723` | `0.69%` |
| `50` | `100` | `1,100` | `0.0502` | `0.624` / `0.640` | `0.661` | `0.35%` |
| `100` | `100` | `2,200` | `0.0409` | `0.601` / `0.614` | `0.630` | `0.17%` |
| `100` | `200` | `2,200` | `0.0354` | `0.588` / `0.599` | `0.615` | `0.17%` |
| `200` | `200` | `4,400` | `0.0289` | `0.572` / `0.581` | `0.593` | `0.09%` |

**Concrete gating criteria implied by this table**:
- Certifying `< 1.0%` clinical WG FPR with a 95% upper confidence bound strictly `< 1.0%` on zero false positives requires **`n_eval ≥ 25`** (`0/550` upper bound = `0.69%`).
- Meaningfully testing adversarial closeness (detecting `AUC ≥ 0.60–0.62` with 80–90% power rather than only `AUC ≥ 0.80`) requires **`n_eval ≥ 100` held-out real samples** (and `≥ 100` synthetic samples) from an external cohort — **never tuning further on `PRJNA215135` (`n=17`)**.

---

## 5. External Multi-Lab Re-Test: `Snyder2016-DS` (PE101) & `Snyder2016-SS` (PE39) (`V24-4A`)

### `V24-4A` Pre-Registered Verdict: **PASS** — With an Important Depth-Exposure Caveat

Fixing `df_scale = 1.0` for `S_cal < 4` (`chrom_resid_sd_mean = 0.00688–0.00690` held constant across `k = 1, 2, 3`, eliminating `v2.3`'s `0.00397` collapse at `k = 3`), applying consistent 2-pass calibration across `k = 1..3`, and running pre-registered **`15M` PE fragments (`N_ref = 20`, `10F + 10M`)** restored monotonic `k = 1 → 3` improvement on **both** external protocols (`V24-4A = PASS`):

| Cohort | `k` | Res | `v2.3` (`5M`) FPR `\|Z\|≥5` | `v2.4.2` (`15M`) FPR `\|Z\|≥5` (`n/66`) | `v2.4.2` Wilson 95% CI | `v2.4.2` `wg_z` (`mean ± SD`) | `v2.3` `wg_z` (`mean ± SD`) | `df_scale` / `chr_sd` |
|---|---|---|---|---|---|---|---|---|
| `Snyder-DS` (PE101) | 1 | 1 Mb | `10.61%` | `25.76%` (`17/66`) | `[16.75%, 37.43%]` | `-0.736 ± 4.255` | `-0.292 ± 2.783` | `1.0` / `0.00688` |
| `Snyder-DS` (PE101) | 1 | 100 kb | `6.06%` | `43.94%` (`29/66`) | `[32.63%, 55.92%]` | `-0.368 ± 6.005` | `+0.010 ± 2.833` | `1.0` / `0.00688` |
| `Snyder-DS` (PE101) | 2 | 1 Mb | `9.09%` | `16.67%` (`11/66`) | `[9.57%, 27.43%]` | `+0.112 ± 3.564` | `-0.293 ± 2.352` | `1.0` / `0.00688` |
| `Snyder-DS` (PE101) | 2 | 100 kb | `12.12%` | `33.33%` (`22/66`) | `[23.16%, 45.34%]` | `-0.547 ± 5.953` | `-0.393 ± 2.920` | `1.0` / `0.00688` |
| `Snyder-DS` (PE101) | **3** | 1 Mb | `9.09%` | `13.64%` (`9/66`) | `[7.34%, 23.93%]` | `-0.033 ± 3.543` | `-0.344 ± 2.978` | `1.0` / `0.00688` |
| `Snyder-DS` (PE101) | **3** | **100 kb** | `19.70%` | **`25.76%`** (`17/66`) | `[16.75%, 37.43%]` | `-0.650 ± 4.997` | `-0.362 ± 4.154` | `1.0` / `0.00688` |
| `Snyder-SS` (PE39) | 1 | 1 Mb | `4.54%` | `7.58%` (`5/66`) | `[3.28%, 16.54%]` | `+0.085 ± 3.039` | `-0.480 ± 1.874` | `1.0` / `0.00690` |
| `Snyder-SS` (PE39) | 1 | 100 kb | `6.06%` | `24.24%` (`16/66`) | `[15.51%, 35.81%]` | `-0.398 ± 4.660` | `+0.055 ± 2.604` | `1.0` / `0.00690` |
| `Snyder-SS` (PE39) | 2 | 1 Mb | `9.09%` | `15.15%` (`10/66`) | `[8.44%, 25.69%]` | `+0.613 ± 3.284` | `-0.562 ± 2.910` | `1.0` / `0.00690` |
| `Snyder-SS` (PE39) | 2 | 100 kb | `7.58%` | `24.24%` (`16/66`) | `[15.51%, 35.81%]` | `-0.451 ± 5.183` | `+0.173 ± 2.645` | `1.0` / `0.00690` |
| `Snyder-SS` (PE39) | **3** | 1 Mb | `9.09%` | **`6.06%`** (`4/66`; `Z≥5`: `1.52%`) | `[2.38%, 14.57%]` | `+0.058 ± 3.148` | `-0.704 ± 4.062` | `1.0` / `0.00689` |
| `Snyder-SS` (PE39) | **3** | **100 kb** | `10.61%` | **`18.18%`** (`12/66`) | `[10.72%, 29.15%]` | `-0.201 ± 4.558` | `-0.149 ± 4.005` | `1.0` / `0.00689` |

**Honest diagnostic caveat on absolute `15M` FPR**: While monotonicity (`k=3 ≤ k=1`) passed cleanly on both cohorts, **absolute FPRs at `15M` were substantially higher than `v2.3`'s `5M` panels across `k=1..3`** (except `Snyder-SS k=3` 1 Mb, which improved `9.09% → 6.06%`). The mechanism is identical to `V24-1B`: in `v2.3`, shallow `5M` PE panels (`~7–8.5M` WX counts vs real `~59–66M`) injected ~`2.2×` extra reference bin Poisson noise (`chr21 null_ratios sd = 0.109` vs `0.049` at `15M`), artificially cushioning WisecondorX Z-scores. Removing that Poisson cushion at `15M` exposed that for `S_cal < 4`, the biophysical chromosome prior (`chrom_resid_sd_mean = 0.0069`) is **too narrow** for `Snyder`'s multi-patient biological variance (where `EVAL_DS` shows `±10%` `chr19` variation) and residual `~3%` `chr19`/`chr22` bias on `Snyder-DS` remains uncompensated.

### Descriptive PE101 QC `sd_ratio` (`Snyder-DS k=3`, `12` Synth BAMs vs `EVAL n=3` & `CAL n=3`)

`fit_qc_latents()` transferred cleanly to PE101, recovering previously collapsed QC variances (**median `sd_ratio = 1.075` vs `EVAL` / `0.962` vs `CAL`** across the 8 standard QC metrics; **`0.906` / `0.881`** across all 11 non-depth metrics):
- `unmapped_pct`: `sd_ratio` vs `EVAL` **`0.016 → 1.306`** (`0.010 → 0.866` vs `CAL`)
- `ki_gl_pct`: **`0.121 → 1.115`** (`0.092 → 0.847` vs `CAL`)
- `indel_rate`: **`0.020 → 0.712`** (`0.019 → 0.680` vs `CAL`)
- `dup32_500k_mean`: **`2.090 → 1.171`** (`1.931 → 1.083` vs `CAL`)
- `softclip_read_pct`: **`0.218 → 0.492`** (`0.285 → 0.642` vs `CAL`)
- Descriptive 3-fold CV AUCs (`n=3` vs `n=12`; **severely underpowered**, Hanley-McNeil SE = `0.1925`, 80% MDE `≥ 0.881`): `auto22_wx` LR `0.722` / RF `0.681`, `auto22_m1` LR `0.750` / RF `0.722`, `qc` LR/RF `0.944`, `end4_r1` `1.000`, `kmer4_r1` `1.000` (`max|d| = 5.36`).

---

## 6. Anti-Leakage Audit & Complete Provenance

All `8/8` calibration runs in [calibration_audit.jsonl](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/calibration_audit.jsonl) passed programmatic `assert_zero_leakage` verification (`0` overlap with held-out evaluation BAMs and WX `.npz` files):
- `cal_se50_v24_locked` (checked vs `36` held-out `EVAL_SE50_EU` + `T21` files), `cal_se50_v24_rand8` (checked vs `18` held-out `RAND_EVAL9` files), `v24_snyder_ds_k1..3` (checked vs `6` `EVAL_SNYDER_DS` files each), `v24_snyder_ss_k1..3` (checked vs `6` `EVAL_SNYDER_SS` files each).

All committed provenance files on branch `v2`:
- Pre-registration: [PREREGISTRATION_V24.md](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/PREREGISTRATION_V24.md), [preregistration_v24.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/preregistration_v24.json)
- Audit log: [calibration_audit.jsonl](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/calibration_audit.jsonl)
- Raw results: [v24_outcome1_results.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/v24_outcome1_results.json), [v24_outcome4_dual_results.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/v24_outcome4_dual_results.json), [v24_snyder_results.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/v24_snyder_results.json), [v24_step6_diagnostics.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indist/v24_step6_diagnostics.json)
- Master summary JSON: [v24_indistinguishability_results.json](file:///home/kyle/Github/cfdna-gen/docs/v24_indistinguishability_results.json)
- Engine commits on `v2`: `c6a55fe` (`v2.4.0`), `624d31a` (`v2.4.1`), `b50f2fa` (`v2.4.2`, dynamic `max_loops` starvation fix; `85/85` `cfdna-gen` tests + `10/10` 107-condition tests passing).

---

## 7. What This Does NOT Show

1. **It does NOT show statistical indistinguishability.** Every feature block on Split A (`p ≤ 0.010`), plus `qc` (`0.911`, `p = 0.0020`), `auto22_m1` (`1.000`), `end4` (`0.889`), `kmer4` (`1.000`), and `auto22_wx` RF (`0.782`, `p = 0.0200`) on Split B remain significantly separable from real data. Even Split B `auto22_wx` LR (`0.648 [0.411, 0.845]`, `p = 0.1537`) is an underpowered/indeterminate result at `n=9`, not evidence of indistinguishability.
2. **It does NOT show clinical readiness below `4%` fetal fraction.** At `1 Mb`, `SYNTH_V24` loses sensitivity at `FF = 2%` (`61.1%` vs `100%` for `REAL_REF_LOO16`) and misses native `2.3%`-FF `SRR5605772` (`+2.04` raw Z, `+1.45` `EVAL9`-calibrated Z vs `+7.70` for `REAL_REF_LOO16`).
3. **It does NOT certify `< 1.0%` clinical FPR with 95% confidence.** `0/198` euploid calls across `n=9` patients has a Wilson 95% upper bound of `1.90%` (and requires `n_eval ≥ 25` to bring the 95% upper bound below `1.0%`).
4. **It does NOT show clinical FPR on `Snyder2016` PE101/PE39 at `k ≤ 3`.** Although `V24-4A` restored monotonic `k = 1 → 3` improvement, absolute `k = 3` FPRs at `15M` depth (`13.6%` / `25.8%` on DS; `6.1%` / `18.2%` on SS) are nowhere near `< 1%` clinical usability and are evaluated on only `n = 3` held-out patients (`66` autosomes).
5. **It does NOT validate sub-chromosomal CNVs, T13/T18, sex-chromosome aneuploidies, variant/SNP realism, nucleosome WPS phasing, or modern NovaSeq/AVITI platforms.** `PRJNA215135` (`2013` SE50) and `Snyder2016` (`2016` PE101/PE39) are legacy HiSeq cohorts; real-data validation on large modern cohorts remains untested.

---

## 8. Hard Stop & Next-Phase Alignment Agenda

Per protocol, **execution stops here** — no feature-by-feature tuning on `PRJNA215135` (`n=17`) and no new runs until we align on the next phase (with its pre-registration committed to git *before* any execution). Three structural problems should anchor the next-phase design:

1. **Cohort sample size & statistical power first**: Acquire or stage an external held-out evaluation cohort with **`n_eval ≥ 50–100+` euploids** (per Section 4 power table) so both `< 1.0%` FPR (`Wilson 95% hi ≤ 0.35%`) and adversarial closeness (`80% MDE ≤ 0.61–0.64`) are actually testable.
2. **Closing the `FF = 2%` sensitivity gap (`WisecondorX` cross-chromosome reference-bin pairing)**: Replace or augment low-rank 5-PC `t_data` + independent chromosome residuals with a **higher-rank / locus-coupled inter-chromosomal covariance model** (and/or calibrated non-parametric residual resampling when `S_cal` permits, plus wider empirical-Bayes prior for `S_cal < 4`) so WisecondorX pairs `chr21` bins with truly co-varying cross-chromosome control bins and shrinks `chr21` `ratio.mean` SD from `0.00564` toward `0.00243`.
3. **Structural cohort-level dispersion & composition covariance**: Address the three remaining generative gaps jointly rather than metric-by-metric: (a) cohort-level `MAPQ` / alignment-quality dispersion beyond a single `repeat_pool_rate`, (b) locus-clustered / optical+PCR duplication dispersion (fixing both `dup32` `sd_ratio = 0.25` and localized raw-BAM pileups like `chr16`), and (c) joint `theta` + `bin_weights` convergence with higher-rank composition covariance (closing `kmer4` post-Pass-3 drift and `end4`/`kmer4` RF separability).

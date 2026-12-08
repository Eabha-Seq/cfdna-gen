# v2.6 M4-DEV Dress Rehearsal Report (`DEV_V26`, `n = 60`)

**Date:** 2026-12-08 UTC · **Branch:** `feat/v26-calibration` · **Base Commit:** `fd00366`  
**Candidate:** Frozen M3.4 Exp 8 (`v26_m34_frozen_exp8`, `json: 2aba755f…`, `npz: 1a2e935e…`)  
**Split Lock:** [`v26_split_manifest.json`](v26_split_manifest.json) (`sha256: e82ce2e8…`) · **Structured Results:** [`m4_dev_results.json`](m4_dev_results.json)  
**Blinding & Licensing:** **Scoring-only on `DEV_V26` (`n = 60`, `31F/29M`) — zero tuning or refitting.** `EVAL_V26` (`100`), `EVAL_97/100` (spent), `unused_reserve` (`25`), and Tartu EGA remain untouched. `PRJNA400134` is internal/research-only (not externally citable; zero clinical outcome, fetal fraction, or clinical fetal sex labels).

---

## 1. Executive Summary & Blunt Generalisation Verdict

On `DEV_V26` (`60` real vs `200` Exp 8 synthetic × `5` draws = `2.0B` reads, `0` unscored; plus `200` `latOFF` = `2.4B` total), frozen Exp 8 scores **`full862` LR `0.8528 ± 0.0177` (`95% CI [0.785, 0.909]`)**, **RF `0.7772 ± 0.0173` (`[0.718, 0.831]`)** (`p_perm = 0.0020`), and **`CG` relative excess `-0.671% ± 0.138%`**. Four mechanistic findings govern the path to `EVAL_V26`:

1. **Power lift, not generalisation collapse:** When down-sampled to `CAL_30`'s exact size (`20` sex-stratified `30 vs 100` subsets), Exp 8 scores **`0.7585 ± 0.069` LR / `0.6959 ± 0.029` RF** — essentially identical to `CAL_30` OOF (M3.4 5-split `0.7521 / 0.6888`; M3.5 3-rep `0.7528 / 0.6589`). Doubling real training samples per fold (`24 → 48`) gives LR/RF `+0.094 / +0.081` power to lock onto persistent `~0.3σ` `gc_42/43`, `gc_3`, and 4-mer residuals already present in `CAL_30`.
2. **`CG` `-0.671%` is `CAL_30` finite-sample noise:** Exp 8 hits **`-0.060%`** vs `CAL_30` (`0.010573` vs `0.010580`), while real `DEV_V26 (60)` sits `+0.616%` above real `CAL_30 (30)` (`0.010645`, `z = +0.62`, combined two-sample `SE = 1.00%`; an exact `n = 30 vs n = 100` oracle already has `SE = 0.96%` and misses `< 0.5%` ~60% of the time).
3. **Massive leap over `v2.5` baseline:** On `DEV_V26`, Exp 8 cuts `full862` LR `1.0000 → 0.8528`, RF `0.9998 → 0.7772`, `max |Glass Δ|` `8.387 → 0.595` (`14.1×`), `CG` `-6.983% → -0.671%`, and lifts median `SD_ratio` `0.761 → 0.915`.
4. **Warning for `EVAL_V26`:** At `100 vs 200` (`80` real train per fold), frozen Exp 8 is projected to score **`~0.88–0.92` LR** and **`~0.81–0.85` RF**. **Spending the single `EVAL_V26` shot on frozen Exp 8 against an unchanged `≤ 0.75` bar would very likely fail.**

---

## 2. Resolution of Two M3.5 Audit Items

### Audit 1A — 60-Seed Acceptance Audit (`audit_1a_60seed_acceptance.json`)

| Cohort | Seeds (`2M` reads) | Pass `≥ 2%` | Min | `p05` | `p10` | Median | Mean | Failing Seeds (`ed76d52` → M3.5) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Full 60** | `35000..35029` + `27000..27029` | **`58 / 60 (96.7%)`** | `1.836%` | `2.218%` | `2.684%` | `4.305%` | `4.777%` | `2` (`27000`, `27022`) |
| Fresh 30 | `35000..35029` | **`30 / 30 (100%)`** | `2.048%` | `2.446%` | `2.713%` | `4.301%` | `4.717%` | None |
| Repro 30 | `27000..27029` | **`28 / 30 (93.3%)`** | `1.836%` | `2.092%` | `2.427%` | `4.306%` | `4.837%` | `27000`: `1.036% → 1.836%` (`1.77×`); `27022`: `1.117% → 1.982%` (`1.77×`) |

- **Verdict:** **NOT a clean per-seed `≥ 2%` pass** (`27000` at `1.836%`, `27022` at `1.982%`, both `1.77×` above `ed76d52` and running at `1.146M / 1.294M r/s`). Flagged for Kyle's morning decision in [`PREREGISTRATION_V26_DRAFT.md`](PREREGISTRATION_V26_DRAFT.md).

### Audit 1B — `B=0` vs `B=64` GC Parity (`audit_1b_b0_b64_gc.json`)

- **Matched-seed (`20` pairs, `120k` reads):** **`0/20`** `rms_gc >= 1.35` (`mean = 0.978`, `max = 1.241`, `at_3532 = 1.008`); `rms_e4 = 1.001`, `rms_pb = 0.994`, `rms_k4 = 0.151`.
- **Mismatched-seed (`20` pairs, `seed_b64 = seed_b0 + 100`):** **`5/20`** `rms_gc >= 1.35` (`2/20 >= 1.50`, `mean = 1.234`, `max = 1.616`) caused solely by distinct `SampleHaplotypeTable` draws on the 120 kb synthetic genome.
- **1M-read matched pair (`seed=3532`):** Pearson **`χ² = 34.10` (`df = 30`, `p = 0.277`)**, `rms_gc = 1.064`, `mean_gc_diff = -0.0069`.
- **Action taken:** Restored `rms_gc < 1.35` and matched `seed=3532` in [`tests/test_m35_exact_speedups.py`](../../tests/test_m35_exact_speedups.py) (**`8/8 passed in 55.79s`**).

---

## 3. Untruncated `DEV_V26` Extraction & Real-vs-Real Cohort Check

- **Bit-exact ceil-stride proof:** `extract_bam_gw` (`stride = ceil((mapped+unmapped)/500_000)`) matches `cal30_features_full_gw.npz[0]` (`SRR5975046`, `total_approx = 18,773,088`, `total_primary = 18,761,085`, `stride = 38`, `n_used = 493,479`) with **`max_abs_diff = 0.0`**. Across all `60` `DEV_V26` BAMs (`23.7s`), `n_used_gw` spans `472,419–498,750` (med `487,336`), `stride = 17–59`, primary reads `8.03M–29.29M` (med `9.83M`), `31F/29M`; `2` blind screen-positive runs (`|Z_rob| ≥ 4.0`: `SRR5975249`, `SRR5975399`) are excluded in `DEV_V26_clean (58)`.
- **Legacy `step6` truncation trap avoided:** Legacy `feat862_step6_legacy` vs `feat862_gw` on `DEV_V26` shows **`-5.16%` fake `CG` shift** and `max |Glass Δ| = 2.009` (`kmer4_TCCA`); scoring `draw0` vs legacy `DEV_V26` produces a **`+0.165` LR / `+0.230` RF fake `full862` AUC jump** (`0.9983 / 0.9930` vs `0.8337 / 0.7629`).

| Real-vs-Real / Null Benchmark | `end4` LR / RF | `posbase` LR / RF | `gc_hist` LR / RF | `kmer4` LR / RF | `end_dinuc` LR / RF | `full862` LR / RF |
|---|---:|---:|---:|---:|---:|---:|
| `CAL_30 (30) vs DEV_V26 (60)` | `0.454 / 0.371` | `0.433 / 0.392` | `0.307 / 0.275` | `0.448 / 0.347` | `0.426 / 0.374` | **`0.426 / 0.314`** |
| `CAL_30 (30) vs DEV_V26_clean (58)` | `0.526 / 0.499` | `0.530 / 0.492` | `0.422 / 0.413` | `0.530 / 0.473` | `0.509 / 0.464` | **`0.523 / 0.457`** |
| `DEV_V26` 200-split `30v30` null mean | `0.505 / 0.498` | `0.496 / 0.500` | `0.503 / 0.506` | `0.513 / 0.505` | `0.503 / 0.494` | `0.513 / 0.502` |
| `DEV_V26` 200-split `[p2.5, p97.5]` (`LR`) | `[.289, .700]` | `[.301, .688]` | `[.328, .691]` | `[.339, .685]` | `[.292, .700]` | `[.318, .709]` |

- **Cluster-0 prevalence (`ed_p0_CG > 0.022`):** `CAL_30` **`4/30 (13.3%)`** vs `DEV_V26` **`2/60 (3.3%)`** (Fisher `p = 0.093`; `clean58` `2/58 = 3.4%`, `p = 0.175`).
- **Analytic HM vs CV-scaled MDE (`1.369× LR / 1.347× RF` CV inflation):**

| Design (`n_real vs n_syn`) | HM `SE@0.50` | CV-Scaled `SE` (LR / RF) | 80% Power 1-Sided MDE (HM / CV LR) | 80% Power 2-Sided MDE (HM / CV LR) |
|---|---:|---:|---:|---:|
| `60 vs 200` (`DEV_V26` primary) | `0.0426` | `0.0583 / 0.0574` | `0.606 / 0.645` | `0.619 / 0.663` |
| `60 vs 100` (`DEV_V26` sens B) | `0.0473` | `0.0648 / 0.0637` | `0.618 / 0.661` | `0.633 / 0.681` |
| `100 vs 200` (`EVAL_V26` primary) | `0.0354` | `0.0485 / 0.0477` | `0.588 / 0.621` | `0.599 / 0.636` |
| `100 vs 100` (`EVAL_V26` sens) | `0.0409` | `0.0560 / 0.0551` | `0.602 / 0.639` | `0.615 / 0.657` |

---

## 4. Primary Multi-Draw `DEV_V26` Results & Sensitivities

| Block (`d`) | Primary `60v200 × 5` LR Mean ± SD (`95% CI`) | Primary `60v200 × 5` RF Mean ± SD (`95% CI`) | `draw0` `p_perm` (`[p2.5, p97.5]`) | `clean58` LR / RF | `60v100` LR / RF (`sd_100/sd_200`) | `v2.5` (`60v100`) LR / RF | `latOFF` (`60v200`) LR / RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `end4` (`256`) | `0.7729 ± .0365` `[.700, .839]` | `0.7249 ± .0166` `[.667, .779]` | `.0020` (`[.391, .613]`) | `0.7759 / 0.7156` | `0.7809 / 0.7205` (`0.77 / 1.40×`) | `0.9992 / 0.9887` | `0.7993 / 1.0000` |
| `posbase` (`200`) | `0.7849 ± .0209` `[.713, .850]` | `0.7487 ± .0175` `[.686, .809]` | `.0020` (`[.381, .608]`) | `0.7664 / 0.7477` | `0.7566 / 0.7010` (`1.79 / 0.99×`) | `1.0000 / 0.9647` | `0.8127 / 1.0000` |
| `gc_hist` (`51`) | `0.7131 ± .0108` `[.636, .782]` | `0.7655 ± .0333` `[.713, .819]` | `.0020` (`[.388, .602]`) | `0.7200 / 0.7581` | `0.7053 / 0.7115` (`2.65 / 1.38×`) | `1.0000 / 1.0000` | `0.6978 / 1.0000` |
| `kmer4` (`256`) | `0.7819 ± .0212` `[.710, .846]` | `0.7578 ± .0298` `[.696, .813]` | `.0020` (`[.377, .618]`) | `0.8028 / 0.7558` | `0.7689 / 0.7354` (`1.06 / 0.84×`) | `0.9997 / 0.9957` | `0.8004 / 1.0000` |
| `end_dinuc` (`96`) | `0.7185 ± .0113` `[.631, .800]` | `0.7409 ± .0242` `[.678, .802]` | `.0020` (`[.395, .606]`) | `0.6930 / 0.7520` | `0.6966 / 0.6992` (`1.61 / 1.58×`) | `0.9872 / 0.9453` | `0.7602 / 1.0000` |
| **`full862`** (`862`) | **`0.8528 ± .0177`** `[.785, .909]` | **`0.7772 ± .0173`** `[.718, .831]` | **`.0020`** (`[.396, .616]`) | **`0.8468 / 0.7765`** | **`0.8428 / 0.7536`** (`1.21 / 1.63×`) | `1.0000 / 0.9998` | `0.8261 / 1.0000` |

- **Per-draw `full862` (`60v200`):**

| Draw (`200` syn × `2M` reads) | Seeds | `full862` LR (`95% CI`) | `full862` RF (`95% CI`) | `CG` Rel Excess |
|---|---|---|---|---|
| `draw0` | `40000..40199` | `0.8337` (`[.757, .902]`) | `0.7629` (`[.695, .825]`) | `-0.715%` |
| `draw1` | `41000..41199` | `0.8493` (`[.777, .916]`) | `0.7852` (`[.712, .850]`) | `-0.598%` |
| `draw2` | `42000..42199` | `0.8766` (`[.814, .932]`) | `0.7547` (`[.685, .822]`) | `-0.883%` |
| `draw3` | `43000..43199` | `0.8397` (`[.761, .909]`) | `0.7943` (`[.728, .858]`) | `-0.517%` |
| `draw4` | `44000..44199` | `0.8648` (`[.787, .930]`) | `0.7889` (`[.716, .852]`) | `-0.643%` |
| **5-Draw Summary** (`SE = 0.0079 / 0.0077`) | `1,000` samples | **`0.8528 ± 0.0177`** (`[.785, .909]`) | **`0.7772 ± 0.0173`** (`[.718, .831]`) | **`-0.671% ± 0.138%`** |

- **`N_syn = 200` variance reduction:** Median `sd_100 / sd_200 = 1.388×` (`1.39×`), shrinking 5-draw `SE` below `0.008`. `clean58` moves `full862` by `-0.0060` LR / `-0.0007` RF; `v2.5 → Exp 8` slashes `max |Glass Δ|` `8.387 → 0.595` (`14.1×`), `CG` `-6.983% → -0.671%`, and lifts `SD_ratio` `0.761 → 0.915`.

---

## 5. Power Deconvolution (`DEV 30v100` vs `DEV 60v200` vs `CAL_30 OOF`)

| Block | `DEV 30v100` (`×20`) LR / RF | Power Lift (`60v200 − 30v100`) | `CAL_30` M3.4 5-Split LR / RF | `CAL_30` M3.5 3-Rep LR / RF | Gen Gap (`DEV 30v100 − M3.4 5-Split`) |
|---|---:|---:|---:|---:|---:|
| `end4` | `0.7212 ± .056` / `0.6487 ± .051` | `+0.0517` / `+0.0762` | `0.6732 / 0.6328` | `0.6672 / 0.6068` | `+0.0480` / `+0.0159` |
| `posbase` | `0.6934 ± .060` / `0.6836 ± .033` | `+0.0915` / `+0.0651` | `0.6531 / 0.6639` | `0.7527 / 0.6702` | `+0.0403` / `+0.0197` |
| `gc_hist` | `0.6606 ± .069` / `0.6959 ± .067` | `+0.0525` / `+0.0696` | `0.5688 / 0.6812` | `0.6149 / 0.6761` | `+0.0918` / `+0.0147` |
| `kmer4` | `0.7157 ± .073` / `0.6665 ± .053` | `+0.0662` / `+0.0913` | `0.6535 / 0.7301` | `0.6981 / 0.6944` | `+0.0622` / `-0.0636` |
| `end_dinuc` | `0.6502 ± .062` / `0.6612 ± .049` | `+0.0683` / `+0.0797` | `0.6021 / 0.6135` | `0.6210 / 0.6040` | `+0.0481` / `+0.0477` |
| **`full862`** | **`0.7585 ± .069` / `0.6959 ± .029`** | **`+0.0943` / `+0.0813`** | **`0.7521 / 0.6888`** | **`0.7528 / 0.6589`** | **`+0.0064` / `+0.0071`** |

*(Against M3.5 3-rep `CAL_30` OOF, `DEV 30v100` `full862` differs by `+0.0057` LR / `+0.0370` RF; against M3.5 `rep1`, `-0.0268` LR / `+0.0382` RF.)*

---

## 6. Distributional & Residual Forensics (`DEV_V26` vs `Pooled-1000` Exp 8)

| Block (`Pooled 1000`) | Med `\|Glass Δ\|` | Max `\|Glass Δ\|` | Med `SD_ratio` (`p10–p90`) | Key Scalar (`Pooled 1000`) | `Glass_DEV` | `Glass_CAL` | `SD_ratio_DEV` |
|---|---:|---:|---:|---|---:|---:|---:|
| `end4` (`256`) | `0.194` | `0.595` | `0.939` (`[.796, 1.173]`) | `dup32` | `+0.088` | `+0.059` | `1.101` |
| `posbase` (`200`) | `0.156` | `0.370` | `0.881` (`[.768, 1.064]`) | `hp8` | `+0.278` | `+0.077` | `0.803` |
| `gc_hist` (`51`) | `0.111` | `0.448` | `0.903` (`[.840, 0.980]`) | `hp12` | `+0.222` | `+0.091` | `0.720` |
| `kmer4` (`256`) | `0.148` | `0.591` | `0.926` (`[.772, 1.166]`) | `gc_48 / gc_49 / gc_50` | `+0.087 / -0.027 / +0.037` | `+0.231 / +0.007 / -0.011` | `1.066 / 1.184 / 0.945` |
| `end_dinuc` (`96`) | `0.133` | `0.566` | `0.882` (`[.703, 0.988]`) | `ed_p0_CG` | `+0.516` | `-0.024` | `1.630` |
| **`full862`** (`862`) | **`0.158`** | **`0.595`** | **`0.915`** (`[.773, 1.118]`) | `CG` rel excess | **`-0.671%`** | **`-0.060%`** | `DEV−CAL +0.616% (z=+0.62)` |

### Top LR `|coef|` Drivers & Persistent `CAL_30` Residuals

| Rank | Feature | Mean `\|coef\|` | Direction | `Glass_DEV` | `Glass_CAL` | `SD_ratio_DEV` | Diagnostic Note |
|---:|---|---:|---|---:|---:|---:|---|
| 1 | `gc_42` | `0.2693` | Higher in syn | `+0.372` | `+0.293` | `1.006` | Persistent `CAL_30` bias |
| 2 | `gc_43` | `0.2217` | Higher in real | `-0.346` | `-0.309` | `0.935` | Persistent `CAL_30` bias |
| 3 | `ed_p5_AC` | `0.1958` | Higher in real | `-0.282` | `-0.091` | `0.635` | Under-dispersed in syn |
| 4 / 5 | `end4_TTCG / GCGC` | `0.1888 / 0.1843` | Higher in syn | `+0.170 / +0.058` | `-0.049 / +0.066` | `1.077 / 1.039` | Multivariate end4 weight |
| 6 / 7 | `kmer4_GTAC / ACGT` | `0.1745 / 0.1736` | Syn / Real | `+0.135 / -0.412` | `+0.185 / +0.170` | `0.575 / 0.894` | `GTAC` dispersion; `ACGT` shift |
| 12 / 14 | `kmer4_AGTC / TAGC` | `0.1527 / 0.1488` | Higher in real | `-0.404 / -0.388` | `-0.196 / -0.296` | `0.934 / 1.078` | Persistent `CAL_30` bias |
| 13 | `gc_3` | `0.1495` | Higher in syn | `+0.448` | `+0.284` | `0.980` | Persistent `CAL_30` bias |

- **Worst raw residuals (`end4_CGTT +0.595`, `kmer4_GCTT -0.591`, `ed_p4_TG -0.566`):** Sit near `~0σ` in `CAL_30` (`-0.010`, `+0.018`, `-0.126`), reflecting real-cohort sampling noise rather than model drift.
- **`CG` real-SE math:** `DEV_V26` `SE = 0.610%`, `CAL_30` `SE = 0.788%`, combined `DEV−CAL SE = 0.999%` (`z = +0.62`); `n = 30 vs n = 100` pooled oracle `SE = 0.957%` (`60.1%` prob of `|err| >= 0.5%`).
- **Cluster-0 & Geometry:** Excluding Cluster-0 (`ed_p0_CG > 0.022`: `3.3%` in `DEV` vs `13.0%` in `Syn1000`, Fisher `p = 0.025`) moves `full862` by **`+0.0004` LR (`0.8532`)** and **`-0.0077` RF (`0.7695`)** (`< 0.008` of AUC). Energy distance on top-10 real PCs (`89.7%` var, `2000` perms): `draw0` **`p = 0.064`** (`V = 1.222`), `pooled-1000` **`p = 0.030`** (`V = 1.143`).

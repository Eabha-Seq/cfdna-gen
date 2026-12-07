# v2.6 Milestone M2 Summary — 7-mer Ends, Pools Under Exact Acceptance & `GC × CpG` Composition

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (branched off `feat/v26-split-lock` `e62695e`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`n = 30`: `15 F`, `15 M`, untruncated full-BAM `cal30_features_full_gw.npz`, `PRJNA400134`, research-only)  
**Blinding Confirmation:** `EVAL_V26`, `DEV_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. No `PREREGISTRATION` file, `README`, HF model card, or website copy was modified.  
**Structured Data:** [m2_results.json](m2_results.json) (M0: [m0_attribution.md](m0_attribution.md), M1: [m1_summary.md](m1_summary.md))

---

## 1. Metric Convention & Executive Exit Verdict

Starting in M2, the **primary effect size is Glass's $|\Delta| = |\mu_{\text{syn}} - \mu_{\text{real}}| / \text{SD}_{\text{real}}$** (`CAL_30` SD only, `ddof=1`), reported as **median and max** per block so synthetic under-dispersion (`sdR ≈ 0.2` when latents are OFF) cannot inflate effect sizes. Old pooled `|d|` is reported alongside for M0/M1 comparability, `end_dinuc` is always reported per-position (`pos 0..5`), and every exit evaluation (`n_synth = 100` × `2M` reads) is run **twice** — with **latents OFF** and with **latents ON (`v2.5` latents)**.

| Sub-Milestone | Exit Bar (Glass's $\|\Delta\| \le 0.2$ vs Untruncated `CAL_30`, `100 × 2M`) | Latents OFF | Latents ON (`v2.5`) | Verdict |
|---|---|---|---|:---:|
| **M2.0** End window fix (`6-mer → 7-mer`) | `end_dinuc pos 5` drops from `6.20` Glass (`12.19` pooled `\|d\|`) into `pos 0..4` range | `pos 5 = 0.0468` (`pos 0..4 = 0.0054..0.0379`) | `pos 5 = 0.0696` (`pos 0..4 = 0.0368..0.0636`; `RF AUC = 0.5110`) | **PASS** |
| **M2.1** Pools under acceptance + refit | Zero unscored reads; with errors + pools ON, `end4` & ALL 6 `end_dinuc` pos `<= 0.2` | `unscored = 0`; `M2.1`: `end4 = 0.0612`, max pos `= 0.0689`; `M2 full`: `end4 = 0.0580`, max pos `= 0.0735` | `unscored = 0`; `M2.1`: `end4 = 0.0786`, max pos `= 0.0713`; `M2 full`: `end4 = 0.1616`, max pos `= 0.1519` | **PASS** |
| **M2.2** Composition (`GC × CpG`) + audits | With errors + pools ON: `gc_hist`, `kmer4`, `posbase` `<= 0.2` while ends stay `<= 0.2` | **`gc_hist = 0.1432` (PASS)**; `ends <= 0.0735` (PASS); **`kmer4 = 1.1354` (FAIL)**; **`posbase = 1.0236` (FAIL)** | **`gc_hist = 0.1835` (PASS)**; `ends <= 0.1616` (PASS); **`kmer4 = 1.1221` (FAIL)**; **`posbase = 1.0238` (FAIL)** | **FAIL** *(partial: `gc_hist` + ends PASS; `kmer4` & `posbase` FAIL)* |

### Plain-English Summary of What Passed vs What Failed
- **Passed (`M2.0` + `M2.1` + `M2.2 gc_hist`):**
  1. Widening the exact end table from 6-mer (`4,096`) to **7-mer (`16,384`, bases `0..6`)** eliminates the `end_dinuc pos 5` cliff completely (`6.1995 → 0.0468` Glass's $|\Delta|$; `12.1941 → 0.0861` pooled `|d|`; `m20_clean_latON` achieves `end_dinuc` `RF AUC = 0.5110` with `max Glass |Delta| = 0.1825` across all 96 dinucleotides).
  2. Routing **all 5 read sources** (`genomic`, `repeat_pool`, `low_mapq_pool`, `unmapped`, `pileup_starts`, plus `poly-G`) through the **same exact combined acceptance** (`W(x) / W_max_true`, zero caps, loud `RuntimeError` on budget exhaustion) achieves **`0` unscored reads** across all `800 × 2M = 1.6B` generated reads (and enforced by CPU + CUDA unit tests). With errors + refitted pools ON, `end4` (`0.0580` OFF / `0.1616` ON) and **all 6 `end_dinuc` positions** (`0.0288–0.0735` OFF / `0.0544–0.1519` ON) pass `<= 0.2` cleanly, cutting `end_dinuc` `LR AUC` from `1.0000` (M0/M1) to `0.7597` (OFF) / `0.8353` (ON).
  3. Adding the **`GC × CpG` (`gc[6..36] × CpG[0..2]`, `93` bins)** composition factor under the same exact combined acceptance via mixture-aware IPF crushes `gc_hist` Glass's $|\Delta|$ by **~10×** (`1.8352` in M1 + pools / `1.3961` in M2.1 → **`0.1432` OFF / `0.1835` ON**, both **PASS `<= 0.2`**) while preserving `end4` and all 6 `end_dinuc` positions `<= 0.2` and cutting `full862` median Glass's $|\Delta|$ from `0.9131` (M1 + pools) and `0.4843` (`v2.5` Rung 5) to **`0.2222` (OFF) / `0.3015` (ON)**.
- **Failed (`M2.2 kmer4` and `posbase`, real numbers reported without bar-tuning):**
  1. **`kmer4` (`1.1354` OFF / `1.1221` ON, `max = 8.31` — FAIL vs `<= 0.2`)**: Improved from `2.0461` (M1 + pools) and `1.7177` (M2.0), but a `(GC, CpG)`-only composition weight cannot close two physical components: (a) **HSAT2/3 pericentromeric satellite enrichment** in `CAL_30` `MAPQ==0` reads (`TTCC -6.00`, `TGGA -4.80`, `CCAT -4.72` Glass's $|\Delta|$ — in `CAL_30`, `MAPQ==0` reads are `21.5%` HSAT2/3 vs `5.9%` in `MAPQ>=20`, and our KI/GL-only `repeat_pool` at `1.48%` under-represents canonical/centromeric HSAT2/3); and (b) **rare internal CpG + non-CpG chromatin 4-mers** (`TACC +8.31`, `ACGT +6.95`, `TACG +5.76`, `CGTA +4.74`) from `cpg_max = 2` clamping, post-acceptance `TG→CG` transitions, and chromatin-specific internal 4-mer preferences outside `(GC, CpG)`.
  2. **`posbase` (`1.0236` OFF / `1.0238` ON, `max = 10.38` — FAIL vs `<= 0.2`)**: Sharp structural split between **`pos 0..6` (`0.0443` OFF / `0.1227` ON, max `0.1311` OFF — completely solved)** and **`pos 7..49` (`1.2424` OFF / `1.2414` ON — FAIL)**. The top 8 outliers are literally `pos7_T (-10.38: real 35.6% vs syn 29.4%)`, `pos7_G (+9.22)`, `pos7_C (+7.70)`, `pos8_T (-7.33)`, `pos9_A (+5.55)`, `pos8_A (+5.29)`, `pos19_G (-4.88)`, `pos10_A (+4.63)` — biological **cfDNA cleavage-flank T-enrichment at `pos 7..10` and `10.4 bp` nucleosome rotational phasing** across `pos 7..49`, which no position-invariant `(end7 × GC × CpG)` weight can model.

---

## 2. M2.0 / M2.1 / M2.2 Calibration, Refit & Audit Details

### 2.1 Exact 7-mer & Joint `(end7 × GC × CpG)` Fit Diagnostics
- **Untruncated `CAL_30` target (`m2_cal30_audit.npz`, 30 BAMs, all primary N-free 50-bp reads):** `362,788,539` reads; **`16,384 / 16,384`** 7-mers present (`min = 55`, `median = 13,381.0`), equal-sample weighted (`mean_s P_s`).
- **Engine proposal joint matrices (`m2_proposal_joints.npz`, `(16384, 93)` for `gc[6..36] × CpG[0..2]`):** `100M` genomic (`50M F + 50M M` → `95,810,066` N-free proposals, `16,384/16,384` present, `min = 50`, `median = 5,225.0`), plus `5M` each for `repeat_pool`, `low_mapq_pool`, `unmapped`, and exact enumeration of all `2 × len(pileup_starts)` directed `pileup` reads.

| Fit / Profile | Contexts Present | `w_end7_max` | `w_comp_max` | Exact `W_max_true` | Expected Exact Accept Rate | IPF Marginal L1 Err (`end7` / `comp`) |
|---|---:|---:|---:|---:|---:|---|
| **M2.0** (`cal_nextseq30_v26_m20`, 7-mer genomic-only) | `16,384 / 16,384` | `31.2011` (`CCATTCG`) | — | `31.2011` | **`3.2050%`** | exact ratio (`0`) |
| **M2.1** (`cal_nextseq30_v26_m21`, 7-mer mixture-aware IPF) | `16,384 / 16,384` | `14.2053` (`CATCGAA`) | `1.0000` | `14.2053` | **`6.6801%`** (gen `6.69%`, rep `6.77%`, lmq `6.40%`, unm `6.92%`, pil `7.06%`) | `1.2e-16` / `0.0` |
| **M2.2 / Full** (`cal_nextseq30_v26_m2`, `end7 × GC × CpG` mixture-aware IPF) | `16,384 / 16,384` × `93 / 93` | `13.4386` (`CCCGAAT`) | `1.7708` | `19.4243` | **`4.7435%`** (gen `4.74%`, rep `4.91%`, lmq `4.60%`, unm `4.90%`, pil `5.41%`) | `1.5e-16` / `1.4e-15` |

- **Why mixture-aware IPF raises exact acceptance (`3.21% → 6.68% / 4.74%`)**: In genomic-only `M2.0`, canonical GRCh38 lacks KI/GL pericentromeric HSAT2/3 satellites, forcing `w(CCATTCG) = 31.20` and `w(CATTCGA) = 28.90`. Once `repeat_pool` is included in the mixture-aware proposal (`M2.1`/`M2.2`), it supplies HSAT2/3 natively and cuts `w_end7_max` by >2× (`31.20 → 14.21 / 13.44`).
- **Why `gc[6..36] × CpG[0..2]` (`93` bins) was chosen**: Unbinned `(51 × 26)` or `gc_max >= 38` mixes NextSeq dark-cycle optical `polyg_full80` (`gc = 50, cpg = 0`, `109.9×` enriched vs HQ) into a near-empty genomic corner (`wc_max = 131.95`, crushing acceptance to `0.06%`). Clamping to `gc[6..36] × CpG[0..2]` covers `99.5%` of reads cleanly with `wc_max = 1.77` and exact combinatorial `W_max_true = 19.42` (`4.74%` acceptance). All 8 top `gc_hist` tail residuals (`gc = 0..2`, `gc = 45..49`) lie strictly outside `[6..36]`.

### 2.2 Untruncated `CAL_30` Pool / Error / Poly-G Audit & Refit (`2 × 500k` `bwa-mem2` Probes)
Category end-motif audit on untruncated `CAL_30` confirmed non-HQ reads carry genuine cfDNA nuclease cleavage structure (`end4` correlation vs `MAPQ>=20`: `low_mapq 1–19` `r = 0.9066`, `MAPQ==0` `r = 0.8766`, `unmapped` `r = 0.7037`), justifying gating all pools through exact acceptance.

| Alignment / QC Metric | Untruncated `CAL_30` Target (`n=30`) | BWA Probe 1 (`v2.5` rates + M2 exact acceptance) | BWA Probe 2 (**M2 Refitted Rates**) | Profile Scalar Change (`v2.5 → M2`) |
|---|---:|---:|---:|---|
| `unmapped_rate` | `0.6865%` | `0.6941%` | **`0.6852%`** | `unmapped_rate`: `0.00681 → 0.00674` |
| `hq_mapq20_rate` | `85.8044%` | `85.7043%` | **`85.8197%`** | `low_mapq_rate`: `0.04324 → 0.04323` |
| `mapq30_rate` | `83.8999%` | `83.8737%` | **`83.9782%`** | *(matched)* |
| `kigl_of_mapped_rate` | `1.1331%` | `1.1518%` | **`1.1271%`** | `repeat_pool_rate`: `0.01504 → 0.01480` |
| `softclip_3p_rate` | `2.1723%` | `2.6526%` *(+22% high)* | **`2.1375%`** | `softclip_3p_rate`: `0.02336 → 0.01913` |
| `indel_read_rate` | `1.4143%` | `2.5523%` *(+80% high)* | **`1.4097%`** | `seq_indel_rate`: `0.000335 → 0.000150` |
| `polyg_tail8_rate` | `0.0645%` | `0.0633%` | **`0.0647%`** | `polyg_rate`: `0.000687 → 0.000700` |
| `sub_rate_hq` | `0.2846%` | `0.3438%` *(+21% high)* | **`0.2707%`** | `err_scale_r1`: `4.013 → 2.863` |

- **Error / poly-G vs `posbase` audit conclusion**: `v2.5` over-generated indels (`2.55%` vs `1.41%`), 3' soft-clips (`2.65%` vs `2.17%`), and HQ substitutions (`0.344%` vs `0.285%`). Refitting those scalars closed all alignment/QC metrics against untruncated `CAL_30`. Direct substitution-matrix auditing on `CAL_30` showed sequencing errors/poly-G perturb `pos 5..49` base fractions by `< 0.1` SD (`±0.0001`), confirming they do **not** cause the `posbase pos 7..49` residual (`1.24` Glass's $|\Delta|$).
- **End4 transition residual note**: With errors ON (`m2_plus_errors_pools_latOFF`), all 8 largest `end4` outliers (`CCGT +0.95`, `ACGT +0.92`, `CCGA +0.82`, `ACGA +0.68`, `ACGG +0.67`, `AGCG +0.67`, `GCGA +0.64`, `AACG +0.63`) are rare `CG`-containing 4-mers elevated by post-acceptance `67%` transition-biased SNP/seq mutations (`TG/CA → CG`), compared to `max = 0.156` when errors are OFF (`m20_clean_latOFF`).

### 2.3 Base-Measure Mismatches Found & Fixed
1. **Post-acceptance unscored pools (~6.8% of reads in `v2.5`)**: `repeat_pool`, `low_mapq_pool`, `unmapped`, `pileup_starts`, and `poly-G` previously overwrote rendered reads *after* rejection sampling with unscored sequences. Fixed so every source passes through exact `W(x) / W_max_true` acceptance (CPU + CUDA) and `(w_end7, w_comp)` is solved by **mixture-aware IPF** with exact per-source normalizers `Z_s(W)`. (Verified empirically: stripping pools off `cal_nextseq30_v26_m2` raises `end_dinuc pos 5` from `0.0598 → 0.23–0.28` and `gc_hist` from `0.1432 → 0.62–0.71`; turning pools ON snaps both right back onto `CAL_30`!)
2. **Interior indel boundary `pos >= 6` overlapped 7-mer base 6**: Shifted `apply_indels_np` and `apply_indels_gpu` to `pos >= 7` to protect the full 7-mer (`0..6`).
3. **M1 `fetal_end4_shift` / `ctdna_end4_shift` bit-shift bug**: `np.arange(4096) >> 2` (1,024 indices into a 256-entry array) would raise `IndexError` for any non-zero shift; fixed to `>> 4` (6-mer) and `>> 6` (7-mer) and unit-tested.
4. **`v2.5` `qc_latent_mean` drift**: Shifted `qc_latent_mean` by `log(new_rate / old_rate)` to center `latents = ON` on the refitted untruncated `CAL_30` rates.
5. **Degenerate `gc_min/gc_max` clamping in `compute_exact_combined_max` and `_build_exact_acceptance_spec`**: Fixed GC bin range clamping (`10f42a4`) so degenerate 1-bin tables (`gc_min = gc_max = 0`) compute exact `w_max_true` rather than skipping `g_k > gc_max`.

---

## 3. Full Per-Config Scorecard (`100` Synth × `2M` Reads vs Untruncated `CAL_30`)

*Primary metric: **Glass's $|\Delta|$** (`G_med`, `G_max`). Comparability metric: **pooled `|d|`** (`d_med`). All M2 configs verified **`total_unscored_reads = 0`** across all 100 samples (`50 F + 50 M`). `+` vs `-` strand symmetry on `m2_plus_errors_pools_latOFF` (`10 × 2M = 20M` reads): `end4` max abs diff `= 0.000588` (mean `0.000065`); `end_dinuc` max abs diff `= 0.001154` (mean `0.000318`).*

### 3.1 Per-Block Metrics (Baselines + M2.0 + M2.1 + M2.2 Progression, Latents OFF & ON)

| Config (`100 × 2M`) | Latents | Block | **Glass $\|\Delta\|$ med** | **Glass $\|\Delta\|$ max** | Pooled `\|d\|` med | LR AUC | RF AUC | `med sdR` |
|---|:---:|---|---:|---:|---:|---:|---:|---:|
| `m0_rung5` (`v2.5` full baseline) | ON | `end4` | `0.2401` | `1.1246` | `0.2788` | `1.0000` | `0.9597` | `0.8012` |
| `m0_rung5` (`v2.5` full baseline) | ON | `end_dinuc` | `0.3438` | `1.0837` | `0.3919` | `1.0000` | `0.9117` | `0.8070` |
| `m0_rung5` (`v2.5` full baseline) | ON | `kmer4` | `0.7125` | `2.2808` | `0.8303` | `1.0000` | `0.9990` | `0.7883` |
| `m0_rung5` (`v2.5` full baseline) | ON | `gc_hist` | `0.8195` | `7.3999` | `0.9091` | `1.0000` | `1.0000` | `0.8256` |
| `m0_rung5` (`v2.5` full baseline) | ON | `posbase` | `0.7600` | `1.7754` | `0.8457` | `1.0000` | `0.9700` | `0.8164` |
| `m0_rung5` (`v2.5` full baseline) | ON | `full862` | `0.4843` | `7.3999` | `0.5715` | `1.0000` | `1.0000` | `0.8064` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `end4` | `0.2729` | `3.2147` | `0.5192` | `0.9667` | `1.0000` | `0.2253` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `end_dinuc` | `0.4874` | `16.1194` | `0.9858` | `1.0000` | `1.0000` | `0.1707` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `kmer4` | `2.0461` | `9.5697` | `4.0435` | `1.0000` | `1.0000` | `0.2176` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `gc_hist` | `1.8352` | `4.9260` | `3.2613` | `1.0000` | `1.0000` | `0.2508` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `posbase` | `1.3599` | `11.9816` | `2.5791` | `1.0000` | `1.0000` | `0.2698` |
| `m1_plus_errors_and_pools` (M1 baseline) | OFF | `full862` | `0.9131` | `16.1194` | `1.6953` | `1.0000` | `1.0000` | `0.2296` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `end4` | **`0.0272`** | `0.1561` | `0.0544` | `0.1633` | `1.0000` | `0.2042` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `end_dinuc` | **`0.0199`** | `0.1538` | `0.0406` | `0.1923` | `1.0000` | `0.1622` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `kmer4` | `1.7177` | `10.9370` | `3.1842` | `1.0000` | `1.0000` | `0.1977` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `gc_hist` | `1.3200` | `5.9088` | `2.1793` | `1.0000` | `1.0000` | `0.2377` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `posbase` | `0.9897` | `10.8878` | `1.8269` | `1.0000` | `1.0000` | `0.2527` |
| **`m20_clean_latOFF`** (M2.0 7-mer clean) | OFF | `full862` | `0.2545` | `10.9370` | `0.5046` | `1.0000` | `1.0000` | `0.2114` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `end4` | **`0.0561`** | `0.3258` | `0.0573` | `0.3747` | `0.8337` | `0.9331` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `end_dinuc` | **`0.0494`** | `0.1825` | `0.0599` | `0.3040` | **`0.5110`** | `0.9067` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `kmer4` | `1.7696` | `10.8158` | `2.0836` | `1.0000` | `1.0000` | `0.7656` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `gc_hist` | `1.2898` | `5.8994` | `1.7290` | `1.0000` | `1.0000` | `0.7685` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `posbase` | `1.0044` | `10.9403` | `1.1321` | `1.0000` | `0.9997` | `0.8321` |
| **`m20_clean_latON`** (M2.0 7-mer clean, seq/cov latents) | ON | `full862` | `0.2894` | `10.9403` | `0.3401` | `1.0000` | `1.0000` | `0.8501` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `end4` | **`0.0612`** | `0.9133` | `0.1208` | `0.7690` | `1.0000` | `0.2229` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `end_dinuc` | **`0.0542`** | `0.8152` | `0.1021` | `0.7430` | `1.0000` | `0.1762` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `kmer4` | `1.3442` | `9.0187` | `2.6542` | `1.0000` | `1.0000` | `0.2199` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `gc_hist` | `1.3961` | `5.1726` | `2.6108` | `1.0000` | `1.0000` | `0.2513` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `posbase` | `0.9661` | `10.8626` | `1.8361` | `1.0000` | `1.0000` | `0.2755` |
| **`m21_err_pools_latOFF`** (M2.1 7-mer + err + pools) | OFF | `full862` | `0.3635` | `10.8626` | `0.6357` | `1.0000` | `1.0000` | `0.2303` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `end4` | **`0.0786`** | `0.9794` | `0.0857` | `0.8947` | `0.8643` | `0.8807` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `end_dinuc` | **`0.0547`** | `0.8809` | `0.0626` | `0.8627` | `0.7643` | `0.8370` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `kmer4` | `1.3454` | `9.0770` | `1.5990` | `1.0000` | `1.0000` | `0.7697` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `gc_hist` | `1.3494` | `5.2144` | `1.5779` | `1.0000` | `1.0000` | `0.7968` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `posbase` | `0.9446` | `10.8225` | `1.0611` | `1.0000` | `1.0000` | `0.8273` |
| **`m21_err_pools_latON`** (M2.1 7-mer + err + pools) | ON | `full862` | `0.3827` | `10.8225` | `0.4247` | `1.0000` | `1.0000` | `0.8288` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `end4` | `0.1133` | `1.4962` | `0.2252` | `1.0000` | `1.0000` | `0.2032` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `end_dinuc` | `0.1610` | `1.1245` | `0.3311` | `1.0000` | `1.0000` | `0.1614` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `kmer4` | `1.3185` | `10.5326` | `2.5870` | `1.0000` | `1.0000` | `0.2009` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `gc_hist` | `0.7106` | `5.7381` | `1.3232` | `1.0000` | `1.0000` | `0.2258` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `posbase` | `1.0510` | `10.4091` | `1.9460` | `1.0000` | `1.0000` | `0.2553` |
| **`m2_clean_latOFF`** (M2 full profile, clean ablation) | OFF | `full862` | `0.4212` | `10.5326` | `0.8249` | `1.0000` | `1.0000` | `0.2100` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `end4` | `0.1311` | `1.0149` | `0.2601` | `0.9693` | `1.0000` | `0.2051` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `end_dinuc` | `0.1639` | `0.7772` | `0.3079` | `0.9900` | `1.0000` | `0.1617` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `kmer4` | `1.3163` | `11.2622` | `2.5486` | `1.0000` | `1.0000` | `0.1975` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `gc_hist` | `0.6155` | `4.7343` | `1.2319` | `1.0000` | `1.0000` | `0.2383` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `posbase` | `1.0566` | `10.4090` | `1.9677` | `1.0000` | `1.0000` | `0.2601` |
| **`m2_plus_errors_latOFF`** (M2 full + errors, pools OFF) | OFF | `full862` | `0.4216` | `11.2622` | `0.8043` | `1.0000` | `1.0000` | `0.2137` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | **`end4`** | **`0.0580`** | `0.9476` | `0.1117` | `0.7567` | `1.0000` | `0.2199` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | **`end_dinuc`** | **`0.0535`** | `0.8170` | `0.1072` | `0.7597` | `1.0000` | `0.1768` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | `kmer4` | `1.1354` | `8.3061` | `2.1988` | `1.0000` | `1.0000` | `0.2159` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | **`gc_hist`** | **`0.1432`** | `4.3055` | `0.2815` | `1.0000` | `1.0000` | `0.2392` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | `posbase` | `1.0236` | `10.3791` | `1.9053` | `1.0000` | `1.0000` | `0.2725` |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, latents OFF**) | OFF | `full862` | **`0.2222`** | `10.3791` | `0.4218` | `1.0000` | `1.0000` | `0.2283` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | **`end4`** | **`0.1616`** | `0.9015` | `0.1690` | `0.8907` | `0.8667` | `0.8958` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | **`end_dinuc`** | **`0.0933`** | `0.9162` | `0.1118` | `0.8353` | `0.8423` | `0.8212` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | `kmer4` | `1.1221` | `8.3726` | `1.3680` | `1.0000` | `1.0000` | `0.7439` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | **`gc_hist`** | **`0.1835`** | `4.4763` | `0.2287` | `1.0000` | `1.0000` | `0.7627` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | `posbase` | `1.0238` | `10.3556` | `1.1451` | `1.0000` | `1.0000` | `0.8056` |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` latents ON**) | ON | `full862` | **`0.3015`** | `10.3556` | `0.3277` | `1.0000` | `1.0000` | `0.8123` |

*Diagnostic notes:*
- **`posbase` split (`pos 0..6` vs `pos 7..49`, Glass's $|\Delta|$ median / max)**: `m2_plus_errors_pools_latOFF` has `pos 0..6 = 0.0443 / 0.1311` vs `pos 7..49 = 1.2424 / 10.3791`; `m2_full_latON` has `pos 0..6 = 0.1227 / 0.2344` vs `pos 7..49 = 1.2414 / 10.3556`.
- **`m2_full_latON` vs `m2_plus_errors_pools_latOFF` on `end4`**: `end4` shifts modestly from `0.0580 → 0.1616` (still `<= 0.2`) under `v2.5` latents because `v2.5`'s `basis_theta` (trained before M1/M2 exact `end7 × GC × CpG`) injects non-centered Stage-2 tilt interacting with `w_comp` via Jensen's inequality (contrast `m21_err_pools_latON` without `w_comp`: `0.0612 → 0.0786`). Refitting latents on top of the M2 model is out of scope for M2 (scheduled for M3).

### 3.2 Per-Position `end_dinuc` Breakdown (`pos 0..5`, Median Glass's $|\Delta|$ [and Pooled `|d|`])

| Config | `pos0 (b0,b1)` | `pos1 (b1,b2)` | `pos2 (b2,b3)` | `pos3 (b3,b4)` | `pos4 (b4,b5)` | **`pos5 (b5,b6)`** | All 6 `<= 0.2`? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `m0_rung5` (`v2.5` full, lat ON) | `0.2219` (`0.2617`) | `0.3029` (`0.3651`) | `0.2924` (`0.3441`) | `0.4512` (`0.4985`) | `0.4873` (`0.5446`) | `0.5478` (`0.6018`) | FAIL |
| `m1_clean` (6-mer, lat OFF) | `0.0047` (`0.0098`) | `0.0115` (`0.0237`) | `0.0171` (`0.0355`) | `0.0261` (`0.0522`) | `0.0352` (`0.0699`) | **`6.1995` (`12.1941`)** | FAIL |
| `m1_plus_errors_and_pools` (6-mer, lat OFF) | `0.2482` (`0.5186`) | `0.4874` (`0.9639`) | `0.4400` (`0.8695`) | `0.4244` (`0.8164`) | `0.5177` (`1.0254`) | **`5.9160` (`11.6238`)** | FAIL |
| **`m20_clean_latOFF`** (M2.0 7-mer, lat OFF) | **`0.0054`** (`0.0114`) | **`0.0178`** (`0.0363`) | **`0.0095`** (`0.0196`) | **`0.0295`** (`0.0607`) | **`0.0379`** (`0.0754`) | **`0.0468`** (`0.0861`) | **PASS** |
| **`m20_clean_latON`** (M2.0 7-mer, lat ON) | **`0.0443`** (`0.0459`) | **`0.0636`** (`0.0656`) | **`0.0368`** (`0.0423`) | **`0.0546`** (`0.0640`) | **`0.0397`** (`0.0391`) | **`0.0696`** (`0.0766`) | **PASS** |
| **`m21_err_pools_latOFF`** (M2.1, lat OFF) | **`0.0345`** (`0.0721`) | **`0.0495`** (`0.1002`) | **`0.0689`** (`0.1419`) | **`0.0658`** (`0.1260`) | **`0.0670`** (`0.1282`) | **`0.0474`** (`0.0891`) | **PASS** |
| **`m21_err_pools_latON`** (M2.1, lat ON) | **`0.0399`** (`0.0436`) | **`0.0713`** (`0.0875`) | **`0.0567`** (`0.0630`) | **`0.0598`** (`0.0698`) | **`0.0558`** (`0.0636`) | **`0.0421`** (`0.0505`) | **PASS** |
| `m2_clean_latOFF` *(mixture profile, pools stripped)* | `0.0613` (`0.1280`) | `0.1454` (`0.2984`) | `0.2110` (`0.4283`) | `0.1868` (`0.3688`) | `0.1193` (`0.2385`) | `0.2329` (`0.4526`) | *(ablation)* |
| `m2_plus_errors_latOFF` *(mixture profile, pools stripped)* | `0.0479` (`0.0992`) | `0.1175` (`0.2339`) | `0.2144` (`0.4386`) | `0.2320` (`0.4553`) | `0.1573` (`0.2831`) | `0.2811` (`0.5570`) | *(ablation)* |
| **`m2_plus_errors_pools_latOFF`** (**M2 EXIT, lat OFF**) | **`0.0288`** (`0.0603`) | **`0.0598`** (`0.1214`) | **`0.0573`** (`0.1177`) | **`0.0524`** (`0.0998`) | **`0.0735`** (`0.1354`) | **`0.0598`** (`0.1098`) | **PASS** |
| **`m2_full_latON`** (**M2 EXIT, `v2.5` lat ON**) | **`0.1519`** (`0.1669`) | **`0.0544`** (`0.0720`) | **`0.0818`** (`0.0958`) | **`0.1172`** (`0.1326`) | **`0.0997`** (`0.1177`) | **`0.0814`** (`0.1033`) | **PASS** |

---

## 4. Acceptance Rate & Throughput at `2M` Reads — Before (M1) vs After (M2)

*Uncompressed FASTQ generation to `/dev/shm`, `2,000,000` reads (`seed=26999`, `latents=OFF`), measured on 1 CPU worker (Threadripper 7980X) and NVIDIA GeForce RTX 5090 CUDA.*

| Configuration | Exact Accept Rate | CPU 1-Worker (`reads/s`) | CPU 1-Worker (`s`) | CUDA RTX 5090 (`reads/s`) | CUDA RTX 5090 (`s`) | Unscored Reads |
|---|---:|---:|---:|---:|---:|---:|
| **Before — M1 clean** (`end6`, pools OFF) | `8.51%` | `131,391` | `15.22s` | `3,677,404` | `0.54s` | `0` |
| **Before — M1 + pools** (`end6`, pools under exact acceptance) | `8.51%` | `129,592` | `15.43s` | `2,925,105` | `0.68s` | `0` |
| **After — M2.0** (`end7` genomic-only, `w_max = 31.20`) | `3.21%` | `82,473` | `24.25s` | `2,688,989` | `0.74s` | `0` |
| **After — M2 Full** (`end7 × GC × CpG` + refitted pools under exact acceptance, `W_max_true = 19.42`) | **`4.74%`** | **`93,943`** | **`21.29s`** | **`2,719,091`** | **`0.74s`** | **`0`** |

Full M2 (`end7 × GC × CpG` + all pools under exact acceptance) achieves **93.9k reads/s per CPU worker** (`0.72×` M1, and `+14%` *faster* than genomic-only M2.0 because mixture-aware IPF drops `w_end7_max` from `31.20` to `13.44`) and **2.72M reads/s on RTX 5090 CUDA** (`0.93×` M1 + pools).

---

## 5. Unit Tests & Commits on `feat/v26-calibration`

- **Full test suite (`pytest -q`)**: **`136 passed, 0 failed`** across CPU and CUDA (`NVIDIA GeForce RTX 5090`), including `8` new M2 tests in `tests/test_m2_pools_and_composition.py` covering:
  - zero unscored reads with all pools/artifacts ON (`repeat_pool`, `low_mapq_pool`, `unmapped`, `pileup_starts`, `poly-G`) plus loud `RuntimeError` checks when `polyg_mode="full"`, `pileup_starts`, or `repeat_pool` has zero acceptance weight or exhausts loop budget (CPU + CUDA);
  - 16,384-context 7-mer $\chi^2$ + spiked tail motifs + all 6 `end_dinuc` positions (`pos 0..5`) on toy genome (CPU + CUDA);
  - single combined weight `(w_end7 * w_comp) / W_max_true` exact acceptance recovering both 7-mer and `GC × CpG` marginals on toy genome (CPU + CUDA);
  - mixture-aware IPF with biased `repeat_pool` + `unmapped` ON recovering both `end4` and `gc_hist` with zero unscored reads;
  - profile `.save()`/`.load()` round-trip, `fetal_end4_shift` bit-shift regression (`>> 4` / `>> 6`), and degenerate 1-bin `compute_exact_combined_max` clamping.
- **Commits on `feat/v26-calibration`** (base `e62695e`):
  1. `d673fc5` — `feat(v2.6-m0): add FASTQ-level fast 862-feature extractor and in-memory engine fast path`
  2. `8f4b33b` — `docs(v2.6-m0): add M0 attribution report, 5-rung ablation table, and male CAL_30 chrY yield`
  3. `b8a6da2` — `feat(m1): exact 6-mer end model, read-centric SE, true-max rejection & tests`
  4. `366f2ff` — `docs(v2.6-m1): add M1 summary and CAL_30 exit evaluation results`
  5. `59d2e53` — `feat(m2): 7-mer end table, pools under exact acceptance, GCxCpG composition & tests`
  6. `10f42a4` — `fix(m2): clamp gc bounds in exact combined max for degenerate comp tables`
  7. *(this commit)* — `docs(v2.6-m2): add M2 summary and CAL_30 exit evaluation results`

**Stopped at M2 per plan. M3 (latents / dispersion) has not been started and `DEV_V26`/`EVAL_V26` have not been touched.**

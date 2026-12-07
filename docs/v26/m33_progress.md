# v2.6 Milestone M3.3 Progress Log — Real-vs-Synthetic Indistinguishability

**Branch:** `feat/v26-calibration` (starting from M3 HEAD `650ff8e`)  
**Protocol:** Exact same 5-fold sex-stratified `CAL_30` out-of-fold protocol (`seed = 2600`, `24 train [12F+12M] / 6 test [3F+3M]`, all tables + error model + latents refitted strictly inside each fold, `100 × 2M` synthetic per fold, pooled `30R + 100S` LR & RF OOF AUC with `B = 2000` bootstrap 95% CIs). Zero DEV/EVAL access; zero feature/classifier/metric changes.

---

## Exp 0 — Baseline & Root-Cause Forensics (Read-Only Audit)

- **Baseline (`650ff8e`, M3 final):**
  - OOF LR / RF AUCs: `full862` `1.0000 / 1.0000`, `kmer4` `1.0000 / 1.0000`, `gc_hist` `1.0000 / 1.0000`, `end4` `1.0000 / 0.9770`, `end_dinuc` `0.8587 / 0.8897`, `posbase` `0.8607 / 0.8273`.
  - `OOF - in_sample` gaps `> 0.10`: `posbase` (`+0.317` LR / `+0.145` RF), `end_dinuc` (`+0.301` LR / `+0.123` RF).
- **Feature-extraction parity audit (`cal30_features_full_gw.npz` vs BAMs & `generate_fast_features`):**
  - Verified **zero extraction mismatch**: `feat862_gw` is a true genome-wide 500k uniform sample across entire `CAL_30` BAMs (including unmapped reads, `gc_50`, and `dup32 = 0.0168`). All 862 features are fair and apples-to-apples; no feature or metric needs changing.
- **Top OOF LR & RF separation drivers identified (by exact feature importance & subset ablation):**
  1. **`dup32` (`#1` in both LR & RF, Glass `+5.957`):** Legacy `dup_mean = 0.0085` PLUS fixed offset-0 slicing of finite `repeat_pool` (`12,000 × 300 bp`) and `low_mapq_pool` (`2,048 × 350 bp`) tiles created artificial 32-mer collisions (`dup_mean = 0.0` alone already produced `dup32 = 0.0171` vs real `0.0168`).
  2. **`gc_hist` extreme tails (`#2, #3, #6, #7, #12, #17, #18` in LR & RF; core `gc[8..34]` OOF LR is already `0.5970`!):**
     - `95.9%` (`1,780 / 1,857`) of real `CAL_30` `gc >= 48` reads (`0.0331%` of all reads: `gc50=0.000199`, `gc49=0.000098`, `gc48=0.000034`) are **full-read NextSeq empty-cluster poly-G** (`>= 45 G`s in 50 bp, Poisson `λ ≈ 0.5` non-G errors). Our engine used `polyg_mode = "tail"` (`pos >= 37`), generating zero `gc = 48..50` (`SD_rat = 0.007–0.038`, `kmer4_GGGG = -1.11`) while piling reads into `gc = 42..44` (`+2.07..+2.30`).
     - `comp_gc_min = 6` / `comp_gc_max = 36` clamped `w_comp` flat outside `[6, 36]`, overproducing `gc = 0` by `~4×` (`real/prop = 0.20`, Glass `+2.85`) and `gc = 42..44`.
  3. **`kmer4` (`GTAC -2.32`, `AAGG +2.30`, `ATGC +2.20`, `CAGT -1.73`, `ACAG -1.65`, `AGTG -1.53`, `TCCA -1.48`, `TACA -1.47`, `CTAG -1.35`):** Relative ratios are only `0.967–1.026` (`±1–3%`), RC-pair correlated (`r = +0.474`), living primarily in HQ genomic cfDNA (plus `TCCA/TTCC` in `HSAT2/3`). Our model currently has 1-mer (`flank`) and 2-mer (`dinuc16`) interior weights but zero 3-mer/4-mer interior sequence terms.
  4. **`end4` (`1.00 / 0.98`), `end_dinuc` (`0.86 / 0.89`), `posbase` (`0.86 / 0.83`) vs Oracle PPCA null:**
     - An Oracle PPCA model fitted strictly on 24 real samples achieves **OOF LR `0.48–0.53` on `full862`** (`0.42–0.59` on every individual block) and **OOF RF `0.75–0.81` on `full862`** (`0.57–0.74` on all blocks except `end4` `0.84–0.91`).
     - This proves our `0.86–1.00` OOF LR AUCs are fixable systematic mean residuals (noisy 2M-read `e4_deconv` adding `~1.6%` Poisson bias to all 256 `end4` bins; undeconvolved `end_dinuc[2..5]` `CG` and `posbase[33..49]`), while `K=3` fold drops and under-dispersed orthogonal directions (`SD_rat = 0.44–0.65`) inflate OOF RF.
- **Decision:** Keep all 862 features/metrics unchanged; execute targeted model improvements starting with Exp 1 (`dup32` + `gc_hist` tails + `polyg_full` + high-precision deconvolution), then Exp 2 (exact interior 4-mer sequence model), then Exp 3 (latent rank/dispersion/shrinkage).

---

## Exp 1 — `dup32` Calibration + Wide `comp_gc[0..45]` + Exact-Accepted `polyg_early` + 8M Unpaired Deconvolution

- **What we tried & why:**
  1. Added exact-accepted NextSeq early-onset poly-G (`polyg_early_rate`, `polyg_early_start_probs[0..5]`, CPU + CUDA, `0` unscored reads) + widened `comp_gc` from `[6, 36]` to `[0, 45]` (matching within-row CpG shares to the genomic proposal for `gc >= 39` so rare zero-CpG cells don't spike `W_max_true`) to fix `gc_0..5`, `gc_42..44`, `gc_48..50`, and `kmer4_GGGG`.
  2. Expanded pure-GRCh38 `low_mapq_pool` (`8,192 × 350 bp`), `4,000/class` CHM13 `repeat_pool`, scaled `pileup_rate` to 2M depth (`×0.35`), and calibrated `dup_mean` per fold (`~0.0022`) to fix `dup32` (`+5.96`).
  3. Tried an 8M-read unpaired GPU forward-channel deconvolution for `end4`, `end_dinuc[3..5]`, `posbase[7..49]`, `comp`, and `dinuc16`.
- **5-Fold OOF Results (`100 × 2M` latON per fold, `0` unscored, `acc = 12.93%–13.26%`, `74–82s`/fold):**
  - `CG` rel excess: **`-0.4783%`** (PASS `< 0.5%`).
  - **`dup32` Glass:** `+5.957` → **`+0.160`** (huge win; `SD_rat = 1.866`, needs slightly damped `dup_mean` latent scale).
  - **`gc_hist` tails Glass:** `gc_0` `+2.845 → +0.126`, `gc_42..44` `+2.07..+2.30 → +0.02..+0.32`, `gc_48..50` `-2.01..-1.20 → -0.45..+0.09`; `gc_hist` Glass median halved (`0.1135 → 0.0644`); in-sample LR dropped `1.000 → 0.745`.
  - OOF LR / RF AUCs (`in → OOF`):
    - `end4`: LR `0.9377 → 0.9967 [0.989, 1.000]`, RF `0.8220 → 0.9467 [0.904, 0.979]` (`SD_oof = 0.864`)
    - `end_dinuc`: LR `0.6207 → 0.8320 [0.731, 0.916]`, RF `0.7033 → 0.8920 [0.828, 0.946]` (`SD_oof = 0.863`)
    - `kmer4`: LR `1.0000 → 1.0000`, RF `1.0000 → 1.0000` (`SD_oof = 0.904`)
    - `gc_hist`: LR `0.7447 → 0.9603 [0.925, 0.987]`, RF `0.8847 → 0.9590 [0.921, 0.988]` (`SD_oof = 0.904`)
    - `posbase`: LR `0.9180 → 0.9937 [0.982, 1.000]`, RF `0.7097 → 0.8880 [0.813, 0.949]` (`SD_oof = 0.933`)
    - `full862`: LR `1.0000 → 1.0000`, RF `1.0000 → 1.0000` (`SD_oof = 0.891`)
- **Autopsy of remaining / regressed signals:**
  1. **Unpaired 8M `pb_deconv`/`e4_deconv` regressed `posbase` LR (`0.861 → 0.994`):** Because `p_clean` disabled pre-acceptance SNPs, `f_clean` and `f_full` drew different loci (unpaired MC noise), injecting `±0.25 SD` uncorrelated position-to-position jitter across `p7..49` — huge in Mahalanobis space! Fix: **paired Common Random Numbers (CRN)** forward-channel pass on the exact same 10M accepted reads (`1,000×` variance reduction!).
  2. **`gc_hist` OOF `0.960`:** Driven purely by `gc_46 (-0.694)` and `gc_47 (-0.496)` (still clamped at `comp_gc_max = 45`) plus `gc_50` under-dispersion (`SD_rat = 0.464`, because `polyg_early_rate` was bottlenecked through shared `K=3..4` factors). Fix: widen `comp_gc_max → 47` + independent orthogonal QC variance for `polyg_early_rate`.
  3. **RF importances across all blocks:** Top splits are zero-mean under-dispersed features (`pb_p7_G/pb_p8_T` `SD_rat = 0.46–0.52` missing a cleavage-adjacent `pos 7..10` flank latent basis; `end4`/`end_dinuc` `SD_rat = 0.47–0.65` from `K=3` fold drops).
- **Decision:** **KEEP** `polyg_early` infrastructure, wide `comp_gc`, and `dup32` calibration; **REVERT** unpaired MC deconvolution in favor of CRN paired deconvolution; next implement **Exp 2** (exact interior 4-mer sequence model `interior_kmer4_log_weights[256]` + CRN deconvolution + `comp_gc[0..47]` + `pos 7..10` flank latent basis).

---

## Exp 2 — `interior_kmer4` + Paired CRN + Full-Depth Targets + `gc[0..47]` + `qc_resid_sd` (2026-12-07)

**What we tried & why:**
1. Wired exact 256-dim `interior_kmer4_log_weights` (offsets `7..46`, 64-state Viterbi DP bound + O(1)/bp `float64` prefix-sum `build_genome_block_max` on CPU & GPU, zero-bias parity verified across `B=0` vs `B=64` on CPU & CUDA) into GPU IPF (`fit_joint_end7_comp_flank_table`, `k4_l1 = 0.00023–0.00026`).
2. Replaced Exp 1's noisy 500k `mat_cal` targets and unpaired 8M MC deconvolution with full-depth (~18M reads/sample) `m2_cal30_audit.npz` targets (`end7_all`, `gc_cpg_all`, `posbase_all`, `kmer4_by_cat`) + exact **Paired CRN** post-acceptance channel deconvolution on 4M base-accepted reads (~400× variance reduction).
3. Extended `comp_gc` to `[0, 47]` (with genomic-CpG within-row prior for `gc >= 39`), added 5th cleavage-adjacent flank latent basis `exp(-(p-7)/2)`, added exact orthogonal QC residual variance (`qc_resid_names=("polyg_early_rate", "dup_mean")`), and calibrated exact linear SD for `dup_mean`.

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `acc = 12.89–13.20%`):**
- `CG` rel excess: `+0.5413%` (OOF pooled; `+1.1694%` on `full30`), `dup32`: Glass `+0.057`, `SD_rat = 1.099`, `gc_50 SD_rat = 0.765`.
- `end4`: **OOF LR `0.5390` `[0.4093, 0.6763]`** (in `0.3507`, dLR `+0.1883`), OOF RF `0.8713` `[0.7957, 0.9360]` (in `0.8603`), `G_oof = 0.0383`, `SD = 0.831`.
- `end_dinuc`: **OOF LR `0.5270` `[0.3796, 0.6687]`** (in `0.3330`, dLR `+0.1940`), OOF RF `0.8387` `[0.7617, 0.9100]` (in `0.7277`), `G_oof = 0.0380`, `SD = 0.881`.
- `posbase`: OOF LR `0.8157` `[0.7137, 0.9040]` (in `0.5090`, dLR `+0.3067`), **OOF RF `0.7607` `[0.6710, 0.8477]`** (in `0.6163`), `G_oof = 0.0540`, `SD = 1.013`.
- `gc_hist`: OOF LR `0.8353` `[0.7440, 0.9100]` (in `0.6510`, dLR `+0.1843`), OOF RF `0.8307` `[0.7370, 0.9073]` (in `0.7617`), `G_oof = 0.0743`, `SD = 1.000`.
- `kmer4`: OOF LR `0.9547` `[0.9120, 0.9860]` (in `0.8117`, dLR `+0.1430`), OOF RF `0.9457` `[0.9010, 0.9790]` (in `0.8763`), `G_oof = 0.0676`, `SD = 0.967`.
- `full862`: OOF LR `0.9523` `[0.8980, 0.9903]` (in **`0.6503`**, dLR `+0.3020`), OOF RF `0.9373` `[0.8950, 0.9717]` (in `0.8950`), `G_oof = 0.0514`, `SD = 0.910`.

**Verdict: KEEP** (huge win across every single block: `end4` & `end_dinuc` OOF LR dropped to `0.53–0.54`, `posbase` OOF RF to `0.76`, `dup32` nailed at `+0.057` / `SD 1.10`, `full862` in-sample LR `1.00 → 0.65`). Two clear bugs/gaps found for Exp 3: (1) pre-acceptance germline SNPs (`p=0.001, Ti=0.68`) create `+1.18%` CG not yet included in Paired CRN, plus `cpg_max=4` truncation pushed `psi[*CG*]` to the `+0.04` clamp (slowing GPU generation from `80s → 153s`); (2) top RF splits are all low-SD features (`SD_rat = 0.35–0.65`) caused by flat ridge `lam=5e-4` crushing rare `*CG*` motifs, `repeat_pool_rate`/`sat_shares` bottlenecked in `K=3`, and `gc_u` clipped at `gc = 10.5..30.5`.

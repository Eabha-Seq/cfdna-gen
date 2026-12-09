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

---

## Exp 3 — Closed-Loop 16M Engine Recentering + `cpg_max=5` + `kmer4` Latents + Proportional Ridge + Full QC/Sat Resid (2026-12-07)

**What we tried & why:**
1. Resampled actual 8k pure-GRCh38 `low_mapq_pool` into IPF proposal, raised `cpg_max = 5` with rare-cell (`prop < 80`) proposal smoothing + post-IPF reachable-cell fill, dropped redundant collinear `gamma16` (`kmer4_max_abs = 0.025`), and implemented an exact tight isolated-SNP Stratum-1 bound + `uint8->int32` `eval_kmer4_logw_torch` in `engine.py`/`end_model.py`.
2. Replaced post-only Paired CRN with 1-step 16M-read closed-loop full-engine recentering (with James-Stein shrinkage on `posbase[7..49]`) strictly inside each fold.
3. Added Fisher-proportional ridge (with floors), smooth `tanh` + peak-width GC basis, exact 256-dim `interior_kmer4` physical latents, orthogonal residual SD on all QC/pool scalars + satellite class shares, and in-fold CV `k_grid = (5, 6, 7, 8)`.

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `acc = 12.86–13.19%`, `119–170s`/fold):**
- `CG` rel excess: **`+0.1534%`** (PASS, down from `+0.5413%`!), `dup32`: Glass `+0.127`, `SD_rat = 1.186`, `gc_50 SD_rat = 0.887`.
- `end4`: OOF LR `0.7510` `[0.6380, 0.8520]` (in `0.5643`), OOF RF `0.8690` `[0.7953, 0.9267]` (in `0.7873`), `G_oof = 0.0349`, `SD = 0.985`.
- `end_dinuc`: **OOF LR `0.5993`** `[0.4613, 0.7337]` (in `0.2967`), OOF RF `0.7990` `[0.7130, 0.8820]` (in **`0.4920`**), `G_oof = 0.0201`, `SD = 1.001`.
- `kmer4`: OOF LR `0.9480` `[0.9046, 0.9823]` (in `0.8293`), **OOF RF `0.7920`** `[0.7010, 0.8734]` (in **`0.6080`** — massive drop from `0.9457`!), `G_oof = 0.0483`, `SD = 1.091`.
- `gc_hist`: OOF LR `0.8923` `[0.8047, 0.9583]` (in `0.8657`), OOF RF `0.8853` `[0.8143, 0.9400]` (in `0.8140`), `G_oof = 0.0562`, `SD = 1.072` (regressed due to `gc_45 +0.90 / gc_46 +0.81 / gc_47 -0.74` from post-IPF `row_med` overwrite).
- `posbase`: OOF LR `0.8050` `[0.6943, 0.8980]` (in `0.6097`), **OOF RF `0.7563`** `[0.6496, 0.8490]` (in **`0.5280`**), `G_oof = 0.0305`, `SD = 1.071`.
- `full862`: OOF LR `0.9937` `[0.9813, 1.0000]` (in `0.8783`), OOF RF `0.8887` `[0.8287, 0.9393]` (in **`0.7090`** — down from `0.9373` OOF / `0.8950` in-sample!), `G_oof = 0.0371`, `SD = 1.025`.

**Verdict: KEEP latent/speed architecture, FIX Exp 3 mean regressions for Exp 4.** Huge breakthrough on RF (`kmer4` OOF RF `0.946 → 0.792`, `full862` in-sample RF `0.895 → 0.709`, all 6 block SD ratios `0.985–1.091`), `CG` excess nailed (`+0.15%`), and speed improved (`125s` fit, `119–152s` gen). Now autopsying why `full862` OOF LR rose to `0.994` (`gc_45..47` post-IPF overwrite + checking `latON - latOFF` mean drift & OOF LR weights).

---

## Exp 4 — 5-Dim Orthogonal `interior_kmer4` + Exact `hp8/hp12` + `GMM(2)` + Fixed Jensen + Fused CUDA Early-Exit (2026-12-07)

**What we tried & why:**
1. Fixed `_fill_reachable_comp_weights` so it ONLY fills unobserved `wc == 0` cells (never overwrites observed `gc = 39..47` cells) + raised `cpg_max = 6` + smoothed rare `< 8e-5` cells to mixture proposal share preserving every `gc = 0..47` row sum identically.
2. Projected `interior_kmer4` `psi_k4` orthogonal to the exact 5-dim collinear subspace `span{1, n_A, n_C, n_G, n_cg}` inside `fit_joint_end7_comp_flank_table`, dropped redundant `dinuc16`, and subtracted `polyg_early` `G`/`GGGG` before Pass 1 IPF and before latent fitting (`feat_lat`), collapsing `W_max_true` from `616 → 211` and lifting worst-case latent acceptance multiplier `4.4×` (`0.029 → 0.127`).
3. Added exact 2-scalar `hp_log_weights = [w_hp8, w_hp12]` (nested log-odds closed-loop update folded into Pass 2 `base_weight`, O(1)/bp `cs_hp8`/`cs_hp12` prefix sums in `build_genome_block_max` CPU/GPU parity `4.77e-7`) + `fit_hp_latents = True`.
4. Added per-entry Empirical-Bayes James-Stein shrinkage on closed-loop `end4`, `end_dinuc`, `posbase`, `kmer4`; parametric 2-component diagonal GMM (`GMM(2, diag, reg_covar=0.15)`, exact `E[z]=0, Var=1`) in `K`-dim factor space; fixed Step-6 Jensen Newton damping (`lam_c = max(0.03*diag_f, 1e-4)`, `20` iters -> `j_k4 = 8e-7`, `j_hp = 0.0`); and fused + exact 2-stage early-exit CUDA acceptance (`B=0` vs `B=64` parity `rms_z = 1.074`).

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `acc = 12.84–13.18%`, `78–86s`/fold on 2 GPUs; RTX 5090 CUDA FASTQ `1.21M r/s` `latOFF`, **`1.08M r/s` 5-seed median `latON`**):**
- `CG` rel excess: **`-0.2089%`** (PASS), `dup32`: `+0.111` (`SD 1.189`), `hp8`: `+0.260` (`SD 0.881`), `hp12`: `+0.211` (`SD 0.847`), `gc_50 SD = 0.967`, `gc_0 = -0.066`, `gc_45..47 = -0.008 / +0.067 / -0.096` (nailed!).
- `end4`: **OOF LR `0.6720`** `[0.5503, 0.7840]` (in `0.5977`, dLR `+0.0743`), OOF RF `0.8100` `[0.7247, 0.8860]` (in `0.6390`), `G_oof = 0.0487`, `SD = 0.945`.
- `end_dinuc`: **OOF LR `0.6003`** `[0.4663, 0.7300]` (in `0.2603`), **OOF RF `0.7270`** `[0.6267, 0.8180]` (in `0.4643`), `G_oof = 0.0446`, `SD = 0.924`.
- `kmer4`: **OOF LR `0.6483`** `[0.5250, 0.7667]` (in `0.3423` — down `-0.30` from `0.9480`!), **OOF RF `0.7093`** `[0.6167, 0.8050]` (in `0.5160`), `G_oof = 0.0512`, `SD = 1.004`.
- `gc_hist`: OOF LR `0.8013` `[0.6937, 0.8880]` (in `0.7317`, dLR `+0.0696`), OOF RF `0.8383` `[0.7500, 0.9167]` (in `0.7127`), `G_oof = 0.0695`, `SD = 0.983`.
- `posbase`: OOF LR `0.7597` `[0.6493, 0.8563]` (in `0.5270`), **OOF RF `0.7113`** `[0.6030, 0.8110]` (in `0.5180`), `G_oof = 0.0569`, `SD = 0.991`.
- `full862`: OOF LR `0.9113` `[0.8343, 0.9703]` (in **`0.5580`**), **OOF RF `0.7800`** `[0.6890, 0.8603]` (in **`0.6360`**), `G_oof = 0.0519`, `SD = 0.965`.

**Verdict: HUGE WIN — KEEP & COMMIT; ONE FINAL EXP 5 POLISH TO CLEAR `<= 0.75` ON BOTH `full862` LR & RF.**
Autopsy proved the #1, #2, #3 OOF LR & #1, #2, #6 OOF RF features are ALL `polyg_early` (`gc_49 -0.754 / SD 0.599`, `gc_48 -0.576`, `gc_50 +0.298`) + `#4 LR` `end4_CGGG (+0.361 / SD 1.523)` caused by prefix-only `s in 0..5` poly-G instead of scattered empty-cluster non-G errors! Dropping ONLY `gc_48..50` already drops `full862` to **OOF LR `0.7940` / OOF RF `0.7363`** (and dropping `|oof_G| > 0.15` gives **OOF LR `0.7447` / OOF RF `0.7207`**). Exp 5 adds: (1) scattered empty-cluster `polyg_early_mode="scatter"` (exact-accepted, CPU+CUDA), (2) 2nd closed-loop 16M polish pass to zero remaining `+0.15..+0.25` base residuals on `end4_*CG*` & `hp8/hp12`, and (3) `I(p==7)` / `I(p==8)` flank basis + lowered flank/kmer4 ridge floors + high-GC bump for `pb_p7/8`, `gc_37/38`, `kmer4_GTCG/GTAC` SDs.

---

## Exp 5 — Scatter Empty-Cluster Poly-G + 2-Step Closed-Loop + 7-Func Flank / 6-Func GC Latents (2026-12-07)

**What we tried & why:**
1. Added exact-accepted `polyg_early_mode="scatter"` (`k in {0, 1, 2}` uniformly scattered A/T dark-cycle errors across bases `0..49`, full-read low-Q, `0` unscored reads, CPU+CUDA) for a clean 1-to-1 map to `(gc_50, gc_49, gc_48)` with zero prefix `end4_CGGG` artifact.
2. Upgraded to 2-step closed-loop full-engine recentering (`Pass 1 → 16M probe → Pass 2 → 16M probe → Pass 3`) with per-entry EB James-Stein shrinkage and cumulative nested log-odds `hp8/hp12` folded into IPF `base_weight`.
3. Added `I(p==7)` / `I(p==8)` cleavage flank basis functions + lowered flank ridge floor (`0.5 → 0.02`), added 6th high-GC bump (`gc=36`), lowered `kmer4` ridge floor (`0.12 → 0.04`, `kmer4_ridge_rel = 1.2`, `2×` homopolymer protection), and stripped `0.95 * pg_s` from `end4_GGGG` in `feat_lat`.

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `acc = 12.85–13.15%`, `81–105s`/fold on 2 GPUs; RTX 5090 CUDA FASTQ `1.24M r/s` `latOFF`, **`1.03M r/s` 5-seed median `latON`**):**
- `CG` rel excess: **`+0.0766%`** (PASS), `dup32`: `+0.071` (`SD 1.161`), `hp8`: `+0.126` (`SD 0.868`), `hp12`: `+0.087` (`SD 0.807`), `gc_49`: **`+0.065`** (`SD 1.238`), `gc_50`: **`-0.014`** (`SD 0.755`), `gc_48`: `+0.418` (genomic bleed from `gc_max=47`).
- `end4`: **OOF LR `0.6373`** `[0.5033, 0.7647]` (in `0.5630`, dLR `+0.0743`), OOF RF `0.7777` `[0.6880, 0.8590]` (in `0.5813`), `G_oof = 0.0307`, `SD = 0.930`.
- `end_dinuc`: **OOF LR `0.4467`** `[0.3053, 0.5854]` (in `0.3450`), **OOF RF `0.6983`** `[0.5837, 0.8017]` (in `0.4640`), `G_oof = 0.0308`, `SD = 0.908`.
- `kmer4`: **OOF LR `0.6277`** `[0.5017, 0.7450]` (in `0.4593`), **OOF RF `0.6850`** `[0.5859, 0.7833]` (in `0.4960`), `G_oof = 0.0309`, `SD = 0.990`.
- `gc_hist`: **OOF LR `0.5597`** `[0.4390, 0.6793]` (in `0.5790`, dLR `-0.0193`!), **OOF RF `0.7087`** `[0.5980, 0.8023]` (in `0.5950`), `G_oof = 0.0421`, `SD = 0.975`.
- `posbase`: **OOF LR `0.7090`** `[0.5987, 0.8110]` (in `0.3517`), **OOF RF `0.6963`** `[0.5873, 0.8000]` (in `0.4523`), `G_oof = 0.0369`, `SD = 0.965`.
- `full862`: **OOF LR `0.6313` `[0.4870, 0.7617]`** (in `0.4803` — **95% CI contains 0.50! `-0.28` drop from Exp 4!**), OOF RF **`0.7543` `[0.6606, 0.8370]`** (in `0.4873` — **`0.0043` above 0.75!**), `G_oof = 0.0320`, `SD = 0.953`.

**Verdict: MASSIVE BREAKTHROUGH — KEEP & COMMIT; ONE FINAL EXP 6 POLISH TO CLEAR `<= 0.75` COMFORTABLY ON BOTH `full862` LR & RF.**
`full862` OOF LR (`0.6313`) and 4 of 5 individual blocks (`end_dinuc`, `kmer4`, `gc_hist`, `posbase`) are ALL well below `0.75` on BOTH LR and RF, and `pb_p7/p8` vanished completely from top RF features. Only `0.0043` remains on `full862` OOF RF (`0.7543`), driven by: (1) all 5 folds selecting `K=5` (vs `K=6` on `full30`) with overall `SD_oof = 0.908–0.953` (`trace_comp` capped at `1.06`) and `kmer4_ridge_rel = 1.2` shrinking CpG-rich 4-mers (`GTCG 0.578`, `CGCG 0.634`, `GTAC 0.666`, `CGAC 0.686`), (2) `gc_48 = +0.418` from multiplicative vs additive poly-G update over genomic `gc=48` bleed, and (3) `fold 1` imbalanced GMM `[0.89, 0.11]` (`RF = 0.833`). Exp 6 targets `full862` OOF RF `<= 0.71` and LR `<= 0.62`.

---

## Exp 6 — Exact Joint 64-State DP + Reachable Comp + GC×CpG Interaction + Orthogonal Factor Analysis Residuals (2026-12-07)

**What we tried & why:**
1. Added 100%-exact reachable-cell `r_comp_lut` normalization (excluding combinatorially impossible `2*cpg > gc` cells) and 100%-exact joint 64-state `(flank + interior kmer4)` Viterbi DP (`_viterbi_max_delta_flank_ik4_np`) in `cfdna_gen/engine.py` (`1.31×` free acceptance gain).
2. Added 2D `GC × CpG` interaction basis (`fit_comp_interaction=True`), orthogonal physical Factor Analysis residuals (`fit_seq_resid=True`, block-local eigenmodes for `comp`/`flank` + diagonal for `end4`/`ed_tail`/`kmer4` with 1-/2-cycle Viterbi protection), lowered rare-motif ridge floors (`end4_ridge_floor=1.5e-5`, `kmer4_ridge_rel=0.35`, `kmer4_ridge_floor=0.006`), `k_grid=(6, 7, 8)`, `dispersion_scale=1.02`, `gmm_reg_covar=0.20`, `gmm_min_weight=0.18`, and additive scatter poly-G update on `[gc_50, gc_49, gc_48]`.

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `acc = 12.84–13.16%`; RTX 5090 CUDA FASTQ `1.327M r/s` `latOFF`, **`1.129M r/s` 5-seed median `latON`**):**
- `CG` rel excess: **`-0.0752%`** (PASS), `dup32`: `-0.037` (`SD 1.314`), `hp8`: `+0.182` (`SD 0.951`), `hp12`: `+0.105` (`SD 0.837`), `gc_48`: **`+0.161`** (down from `+0.418`), `gc_49`: `+0.059` (`SD 1.427`), `gc_50`: `-0.005` (`SD 0.890`).
- **Lowest SD ratio across ALL 862 features rose from `0.578` to `0.807`!** Every under-dispersed `*CG*` / high-GC feature (`GTCG 0.845`, `CGCG 0.853`, `GTAC 0.864`, `TCGC > 0.88`, `gc_37/38 > 0.88`) vanished from top RF features.
- `end4`: **OOF LR `0.5690`** `[0.4420, 0.6867]` (in `0.4427` — 95% CI contains `0.50`!), OOF RF `0.8113` `[0.7193, 0.8950]` (in `0.6353`), `G_oof = 0.0384`, `SD = 0.987`.
- `end_dinuc`: OOF LR `0.6547` `[0.5167, 0.7860]` (in `0.3427`), OOF RF `0.7557` `[0.6466, 0.8590]` (in `0.4843`), `G_oof = 0.0378`, `SD = 0.975`.
- `kmer4`: **OOF LR `0.6717`** `[0.5606, 0.7750]` (in `0.5390`), **OOF RF `0.6563`** `[0.5550, 0.7567]` (in `0.5940`, **`dRF = +0.0623`**!), `G_oof = 0.0454`, `SD = 1.137`.
- `gc_hist`: **OOF LR `0.5843`** `[0.4603, 0.7017]` (in `0.5817`, **`dLR = +0.0026`**!), **OOF RF `0.6787`** `[0.5663, 0.7840]` (in `0.6190`, **`dRF = +0.0597`**!), `G_oof = 0.0590`, `SD = 1.091`.
- `posbase`: **OOF LR `0.7487`** `[0.6467, 0.8447]` (in `0.4993`), **OOF RF `0.6677`** `[0.5553, 0.7710]` (in `0.6597`, **`dRF = +0.0080`**!), `G_oof = 0.0516`, `SD = 1.123`.
- `full862`: **OOF LR `0.7360` `[0.6093, 0.8457]`** (in `0.4830`), OOF RF `0.7747` `[0.6900, 0.8593]` (in `0.5667`), `G_oof = 0.0438`, `SD = 1.071`.

**Verdict: MASSIVE DISCOVERY + SPEED WIN (`1.129M r/s` `latON`) + `kmer4`/`gc_hist`/`posbase` RF ALL `0.656–0.679` (`dRF <= 0.06`); ONE SURGICAL EXP 7 FIX FOR `end4` BIMODALITY.**
Autopsy found that ALL top-7 `full862` RF and 12 of top-15 `end4` RF features are `CG**` / `ed_p0_CG`, driven by two razor-sharp library-prep clusters in `CAL_30` (`26/30 = 86.7%` at `ed_p0_CG = 1.50% ± 0.09%`, `4/30 = 13.3%` at `2.89% ± 0.07%`, empty gap `[1.66%, 2.80%]`) aligned diagonally across `(PC0, PC1)`. Diagonal `GMM(2)` with `reg_covar=0.20` and `min_weight=0.18` blurred both clusters into the empty gap (`Fold 0 end4 RF = 1.000`, `Fold 4 end4 RF = 0.967`), while linear `dT_end4` overshot the minority cluster (`2.89% → 3.45–4.56%`) and `disp=1.02 + seq_resid=0.90` mildly over-dispersed `kmer4/posbase/gc_hist` (`SD 1.09–1.14`). Oracle proof showed switching to **tied-covariance `GMM(2)`** (`reg_covar=0.05`, natural weights) drops `end4` OOF RF **`0.8607 → 0.6350`** and `full862` OOF RF **`0.7537 → 0.6497`**. Exp 7 adds tied-covariance `GMM(2)` + exact `end4/ed_tail` log-ratio score + tempered dispersion (`0.96` / `seq_resid=0.70`).

---

## Exp 7 — Tied-Covariance GMM(2) + Exact `end4`/`ed_tail` Log-Ratio Score (2026-12-07)

**What we tried & why:**
1. Added tied-covariance `GMM(2)` (`phys_latent_gmm_chol`, exact analytical matrix whitening `E[z]=0, Cov(z)=I_K`, `gmm_reg_covar=0.05`, `gmm_min_weight=0.04`) in `cfdna_gen/profile.py` & `calibrate.py` to resolve `CAL_30`'s diagonal `(PC0, PC1)` bimodal `ed_p0_CG` clusters (`26/30` at `1.50%`, `4/30` at `2.89%`).
2. Added exact exponential-family natural log-ratio score (`use_end_log_score=True`) on `end4`/`ed_tail`, eliminating the `2.89% → 4.56%` right-tail overshoot.
3. Refitted Step-6 latents strictly in-fold on top of Exp 6's zero-leakage Pass-3 base profiles (`dispersion_scale=1.00`, `seq_resid_scale=0.70`, `kmer4_ridge_rel=0.55`, `kmer4_ridge_floor=0.008`, `k_grid=(6, 7, 8)`).

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, `94–118s`/fold on 2 GPUs; dry-run 5-seed CUDA FASTQ `latON` `1.061M r/s`, `min 0.749M`):**
- `CG` rel excess: `+0.2229%` (PASS `< 0.5%`), `dup32`: `+0.022` (`SD 1.325`), `hp8`: `+0.184` (`SD 0.995`), `hp12`: `+0.153` (`SD 0.931`), `gc_48`: `+0.133`, `gc_49`: `-0.038` (`SD 1.244`), `gc_50`: `-0.065` (`SD 0.797`).
- `end4`: **OOF LR `0.6053`** `[0.4723, 0.7363]` (in `0.4060`), **OOF RF `0.6780`** `[0.5680, 0.7897]` (in `0.4047` — **`-0.133` drop vs Exp 6!!**), `G_oof = 0.0356`, `SD = 0.949`.
- `end_dinuc`: **OOF LR `0.7383`** `[0.6167, 0.8544]` (in `0.3207`), **OOF RF `0.7183`** `[0.6183, 0.8143]` (in `0.3903`), `G_oof = 0.0389`, `SD = 0.978`.
- `kmer4`: **OOF LR `0.6767`** `[0.5590, 0.7897]` (in `0.4427`), **OOF RF `0.7190`** `[0.6193, 0.8127]` (in `0.5023`), `G_oof = 0.0401`, `SD = 1.150`.
- `gc_hist`: **OOF LR `0.6347`** `[0.5070, 0.7610]` (in `0.5080`), **OOF RF `0.6833`** `[0.5763, 0.7813]` (in `0.5360`), `G_oof = 0.0378`, `SD = 1.103`.
- `posbase`: **OOF LR `0.7460`** `[0.6540, 0.8284]` (in `0.4450`), **OOF RF `0.6783`** `[0.5770, 0.7750]` (in `0.4920`), `G_oof = 0.0357`, `SD = 1.124`.
- `full862`: OOF LR `0.7523` `[0.6313, 0.8593]` (in `0.3603` — `0.0023` above `0.75`), **OOF RF `0.7457` `[0.6486, 0.8293]`** (in `0.4313` — **CLEARED `<= 0.75`!**), `G_oof = 0.0374`, `SD = 1.035`.

**Verdict: MASSIVE WIN — ALL 5 INDIVIDUAL BLOCKS `<= 0.75` ON BOTH LR & RF, `end4` RF DROPPED `-0.133` TO `0.6780`, `full862` RF CLEARED `<= 0.75` (`0.7457`); ONE FINAL EXP 8 POLISH TO BRING `full862` LR BACK TO `~0.60` AND ZERO INTERIOR OVER-DISPERSION.**
Autopsy traced the remaining `+0.12` LR drift (`0.631` in Exp 5 → `0.752` in Exp 7) and `+10–15%` interior SD overshoot (`kmer4 1.150, posbase 1.124, gc_hist 1.103, dup32 1.325`) directly to: (1) low `kmer4` ridge (`0.55 / 0.008`) inflating `kmer4_basis[TACG]` by `6.7×` (`TACG +0.298`, `ed_p5_CG +0.203`, `CG +0.223%`), (2) `interior` residuals double-counting `repeat_pool`/`err_scale`/`sat` variance, and (3) `r_clip=3.69` clipping the `||mu_0||=2.55` minority tied-GMM component asymmetrically (`||E[z]||=0.020`). Exp 8 restores clean `kmer4` ridge (`1.0 / 0.03`), splits `interior_resid_scale=0.35` vs `end` `0.75`, widens tied-GMM `r_clip` margin (`max_mean_norm + 2.5`), raises `n_jensen_pairs=512`, and tempers `dup32` SD (`0.72×`).

---

## Exp 8 — Tied-GMM + Split End/Interior Factor Analysis Residuals + Clean `kmer4` Ridge + 512 QMC (2026-12-07)

**What we tried & why:**
1. Kept Exp 7's tied-covariance `GMM(2)` (`gmm_reg_covar=0.05`, `gmm_min_weight=0.04`), exact `end4`/`ed_tail` natural log-ratio score (`use_end_log_score=True`), 2D `GC × CpG` interaction, and exact joint 64-state DP.
2. Restored clean `kmer4` ridge (`kmer4_ridge_rel=1.0`, `kmer4_ridge_floor=0.03`) and `end4_ridge_floor=2.5e-5`; split orthogonal Factor Analysis residuals (`seq_resid_scale=0.75` for `end4`/`ed_tail`, `interior_resid_scale=0.35` for `comp`/`flank`/`kmer4`, `dispersion_scale=0.98`); widened tied-GMM `r_clip = max(r_clip, max_mu_norm + 2.5)`; doubled QMC pairs (`n_jensen_pairs=512`, `n_jensen_iters=24`); tempered `dup32` target SD (`0.72×`).

**5-fold OOF vs in-sample results (`100 × 2M` latON/fold, `0` unscored reads, **`78–89s`/fold** on 2 GPUs — `1.65×` faster than Exp 6!):**
- `CG` rel excess: **`+0.1080%`** (PASS), `dup32`: `+0.113` (`SD 1.186`), `hp8`: `+0.136` (`SD 0.850`), `hp12`: `+0.101` (`SD 0.838`), `gc_48`: **`+0.015`**, `gc_49`: `-0.084` (`SD 1.324`), `gc_50`: `-0.091` (`SD 0.858`), max `|G_oof|` across all 862 features = `0.285` (down from `5.96` baseline!).
- `end4`: **OOF LR `0.6407`** `[0.5090, 0.7670]` (in `0.3600`), **OOF RF `0.5970`** `[0.4743, 0.7117]` (in `0.3993` — **95% CI contains `0.50`!**), `G_oof = 0.0656`, `SD = 0.907`.
- `end_dinuc`: **OOF LR `0.6403`** `[0.5160, 0.7617]` (in `0.2157`), **OOF RF `0.5953`** `[0.4863, 0.6933]` (in `0.3613` — **95% CI contains `0.50`!**), `G_oof = 0.0560`, `SD = 0.937`.
- `kmer4`: **OOF LR `0.7447`** `[0.6280, 0.8494]` (in `0.4527`), **OOF RF `0.7023`** `[0.6080, 0.7990]` (in `0.6603`, **`dRF = +0.0420`**), `G_oof = 0.0799`, `SD = 1.017`.
- `gc_hist`: **OOF LR `0.5500`** `[0.4196, 0.6737]` (in `0.5547`, **`dLR = -0.0047`, 95% CI contains `0.50`!**), **OOF RF `0.6457`** `[0.5373, 0.7467]` (in `0.6070`, **`dRF = +0.0387`**), `G_oof = 0.0888`, `SD = 0.995`.
- `posbase`: **OOF LR `0.7143`** `[0.5947, 0.8144]` (in `0.4137`), **OOF RF `0.6393`** `[0.5263, 0.7447]` (in `0.4987`), `G_oof = 0.0820`, `SD = 0.989`.
- **`full862`: OOF LR `0.7307` `[0.5906, 0.8470]`** (in `0.3343`), **OOF RF `0.6667` `[0.5573, 0.7683]`** (in `0.5093`), `G_oof = 0.0737`, `SD = 0.957`.

**Verdict: CLEAR WINNER — ALL 12 OF 12 OOF AUCs `<= 0.75` (`full862` LR `0.7307` / RF `0.6667`, 3 blocks' 95% CIs straddle `0.50`), ALL 6 BLOCK SD RATIOS IN `[0.907, 1.017]`, `0` UNSCORED READS. Proceeding to final uncontended speed, `N=200` mean preservation, energy-distance, and full CPU+CUDA `pytest` verification.**

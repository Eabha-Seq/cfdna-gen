# Pre-Registration: `cfdna-gen` v2.4 (Phase 1 Indistinguishability & Small-k Fix)

**Timestamp (UTC)**: `2026-12-04T15:36:20Z`  
**Baseline Commit**: `cfdna-gen` branch `v2` @ `36bd77b` (`v2.3.0`)  
**Status**: LOCKED PRIOR TO ANY `v2.4` CODE EDITS, CALIBRATION, OR EVALUATION.

## Ground Rules
1. **Strict Zero Leakage**: Every calibration file read by any `v2.4` calibrator is logged to `/mnt/cc/v2_real_validation/v24_indist/calibration_audit.jsonl`. Every evaluation programmatically asserts `0` overlap via `cfdna_gen.assert_zero_leakage`. Excluded patient replicates (`SRR5605777, 5781, 5783`) are never evaluated.
2. **Dual Real-vs-Real Controls & 95% CIs**:
   - **Split A (Locked Cross-Run Split, apples-to-apples with `v2.2`/`v2.3`)**: `CAL_SE50` (`n=8`) → `EVAL_SE50_EU` (`n=9`) + `EVAL_SE50_T21` (`n=6` uniq / `9` all). Real-vs-Real cross-run baseline (`CAL8` vs `EVAL9`): `QC LR AUC = 0.9028`, `auto22 LR AUC = 0.5417`.
   - **Split B (Balanced Stratified Random Split, `seed=2401`, zero overlap)**: `RAND_CAL8` (`SRR5605780, 5782, 5785, 5786, 5793, 5796, 5797, 5798`) → `RAND_EVAL9` (`SRR5605776, 5784, 5787, 5788, 5791, 5792, 5794, 5795, 5799`). Real-vs-Real baseline: **`QC LR AUC = 0.5000`**, **`auto22 LR AUC = 0.1250`**.
   - **External Small-k Split**: `Snyder2016-DS` (`CAL n=3` → `EVAL n=3`) & `Snyder2016-SS` (`CAL n=3` → `EVAL n=3`).
   - All AUCs report 1,000-resample stratified bootstrap 95% CIs + 500-split real-vs-real null + Hanley-McNeil power/MDE limits.
3. **Git Discipline**: Commit incrementally on `cfdna-gen` branch `v2`, push to `origin/v2`, never merge to `main`, no public claims.

## Pre-Registered Pass / Fail Bars (`v2.4`)

| Bar ID | Split / Target | Criterion | **PASS Threshold** |
|---|---|---|---|
| **V24-1A** | Locked `CAL8 → EVAL9` | Clinical WisecondorX WG FPR (`\|Z\|>=5` & `Z>=5`, 1 Mb & 100 kb) & Z calibration | All FPR **`< 1.0%`** (`<= 1/198`), `wg_z_sd <= 1.50`, `\|mean\| <= 0.50` |
| **V24-1B** | Locked `CAL8 → EVAL9` | Held-out real T21 (`Z>=3` all 6, `Z>=5` for `FF>=4%` 5/5) & reduced `chr21` euploid `\|Z\|>=3` calls | **`100%` (`6/6` at `Z>=3`, `5/5` `FF>=4%` at `Z>=5`)** AND `chr21` EU `\|Z\|>=3` **`<= 1/9`** (down from `3/9` in `v2.3`) |
| **V24-2A** | Locked `CAL8 → EVAL9` | `auto22` (`MAPQ>=1`) 5-fold LR & RF AUC (`EVAL n=9` vs `Synth n=30`) | **Both `<= 0.70`** AND **95% CI includes `0.50`** (down from `1.000`) |
| **V24-2B** | Locked `CAL8 → EVAL9` | `qc` (`8`-feat) 5-fold LR AUC (vs real cross-run ceiling `0.903`) & QC `sd_ratio` | **LR AUC `<= 0.92`** (down from `0.996`) AND median QC `sd_ratio ∈ [0.60, 1.50]` (up from `0.02–0.10`) |
| **V24-2C** | Locked `CAL8 → EVAL9` | `kmer4` `max \|Cohen's d\|` (256 motifs) & `dup32` scaling (`200k` & `500k`) | **`max \|d\| <= 2.50`** (down from `3.96`) AND both `dup32_200k` & `dup32_500k` within `20%` of real |
| **V24-3A** | Balanced `RAND_CAL8 → RAND_EVAL9` | True in-distribution indistinguishability (`RAND_EVAL9 n=9` vs `Synth n=30`, where real-vs-real = `0.500`) | **`qc` LR `<= 0.70` (CI includes `0.50`)**, **`auto22` LR `<= 0.70` (CI includes `0.50`)**, **`end4` & `kmer4` LR `<= 0.75`** (down from `1.000`) |
| **V24-4A** | External `Snyder2016-DS` & `SS` (`k=1..3`) | Fix `S_cal < 4` `df_scale` bug + depth-matched PE ref (`15M` frags) | **`k=3` 100 kb FPR `<= k=1` FPR** on both `Snyder-DS` & `Snyder-SS` (eliminating `6.1% → 19.7%` regression!) |

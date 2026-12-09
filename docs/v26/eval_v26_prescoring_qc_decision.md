# EVAL_V26 Pre-Scoring Technical QC & Blind Aneuploidy Screen Decision

- **Written (UTC):** `2026-12-09` (strictly BEFORE any synthetic vs `EVAL_V26` scoring)
- **Locked Preregistration:** `/home/kyle/Github/cfdna-gen/docs/v26/PREREGISTRATION_V26.md` (`commit 51e3268`, `sha256: 22fff01b936c2477a6cfec3c221652b8b500b162e0b4faa72a34f3173dfac5e3`)
- **Frozen Candidate Manifest:** `/home/kyle/Github/cfdna-gen/docs/v26/m5_frozen_candidate.json` (`commit 142bbe3`, `code_commit_sha 697553696e5f33ec1dc7a2e190cf128e1d2a3e5c`)
- **Staging Summary:** `/mnt/cc/v2_real_validation/v26_eval/eval_100_staging_summary.json` (`sha256: 4c84ab86f3f362ab52ee1b4adaa1bda670fa7a5003e76a4a7c0469baa995071a`)
- **Feature Matrix:** `/mnt/cc/v2_real_validation/v26_eval/eval_100_features_full_gw.npz` (`sha256: 027d77c272b745d829b2f191bdea96a693220daadff2654f41caf3a732af59fe`)

## 1. Technical WGS QC Verdict: **100 / 100 PASS**
- `samtools quickcheck -v`: `100/100 PASS` (exit code `0`)
- Clean `bwa-mem2` completion (`AVG_SEEDS_PER_READ:`): `100/100 PASS`
- `BAM > 100 MB`: `100/100 PASS` (`399.41 – 1501.13 MiB`)
- `WisecondorX wx_auto >= 4,000,000`: `100/100 PASS` (`6,599,123 – 21,659,793`)
- `bam_read_len_mode == 75`: `100/100 PASS`
- `chr1_frac` (`[0.08203, 0.08448]`) and `chr21_frac` (`[0.01307, 0.01363]`): `100/100 PASS`
- Bit-exact `feat862_gw` parity (`SRR5975046.bam` vs `cal30_features_full_gw.npz[0]`): `max_abs_diff = 0.0`
- Inferred fetal sex (`y_frac >= 0.000509 -> M`): `52 F, 48 M` (`y_frac_max_F = 0.00049516`, `y_frac_min_M = 0.00052639`)
- Cluster-0 (`ed_p0_CG > 0.022`): `6/100` (`6.0%`: `SRR5975090`, `SRR5975091`, `SRR5975092`, `SRR5975096`, `SRR5975163`, `SRR5975476`) — all 6 pass technical QC and blind screen (`max|Z| <= 2.086`), retained.

## 2. Blind 100 kb Non-WisecondorX Aneuploidy Screen & Pre-Scoring Exclusion Rules
1. **Primary cutoff `|Z_rob| >= 4.0` — Flags `1 / 100` (`1.0%`):**
   - **`SRR5982861` (`idx 88`, `M`)**: `Z_chr13 = -4.1945` (`chr18 = -0.2782`, `chr21 = -0.4435`, `chrX = +0.5135`).
   - **Pre-scoring decision:** Excluded from `clean_99` per pre-registered `|Z_rob| >= 4.0` rule; retained in `all_100`.
2. **Pre-registered sensitivity cutoff `|Z_rob| >= 3.5` — Flags the EXACT same `1 / 100` (`SRR5982861`):**
   - Zero samples fall in `3.5 <= |Z_rob| < 4.0`, so `sensitivity_3p5` (`n = 99`) is identical to `clean_99`.
3. **Informational `3.0 <= |Z_rob| < 3.5` (below both pre-registered cutoffs; retained in `all_100` and `clean_99`):**
   - **`SRR5975179` (`idx 19`, `F`)**: `Z_chrX = -3.1358` (`y_frac = 0.00049516`, `bam_y_frac_mapq20 = 0.00020185`, highest F `y_frac`).
   - **`SRR5975481` (`idx 68`, `M`)**: `Z_chrX = -3.0013` (`y_frac = 0.00103564`, `bam_y_frac_mapq20 = 0.00066372`).
   - Reported additionally in an exploratory `sensitivity_3p0` (`n = 97`) check alongside the primary pre-registered cohorts.

## 3. Cohorts to Score in ONE Single Uninterrupted Run of Record (Zero Quiet Drops)
- **`all_100` (`n = 100`: `52 F, 48 M`):** Full unfiltered `EVAL_V26` (`100/100` technical WGS QC pass).
- **`clean_99` (`n = 99`: `52 F, 47 M`):** Primary pre-registered screen-negative (`|Z_rob| < 4.0`, identical to pre-registered `|Z_rob| < 3.5` sensitivity; excludes `SRR5982861` only).
- **`sensitivity_3p0` (`n = 97`: `51 F, 46 M`):** Additional transparency check (`|Z_rob| < 3.0`; excludes `SRR5982861`, `SRR5975179`, `SRR5975481`).

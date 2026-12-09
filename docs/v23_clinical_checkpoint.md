# cfDNA-Gen v2.3 Clinical Validation Summary (Branch `v2`)

**Date (UTC)**: `2026-12-04`  
**Commit**: `cfdna-gen` branch `v2` @ `5b16689` (`76/76` `cfdna-gen` tests + `10/10` `eabhaseq-synthetic` 107-condition tests passing)  
**Pre-Registration**: `/mnt/cc/v2_real_validation/v23_clinical/PREREGISTRATION_CLINICAL_V23.md` (locked `2026-12-02T14:44:00Z`)  
**Audit Log**: `/mnt/cc/v2_real_validation/v23_clinical/calibration_audit.jsonl` (`47` entries across `24` `run_id`s, **0** leakage overlaps verified)

## Pre-Registered Pass / Fail Scorecard (**11 / 15 PASS, 4 / 15 FAIL**)

- **Outcome 1 — Clinical WisecondorX FPR (`EVAL_SE50_EU` `n=9`, `198` autosomes + `EVAL_SE50_T21` `n=6` uniq / `9` all)**:
  - `1A-1Mb`: **PASS** — `0.00%` (`0/198`, W95 `[0.0%, 1.9%]`) at `|Z|>=5` & `Z>=5` (vs `REAL_REF_CAL8` `75.25%`, `REAL_REF_LOO16` `5.56%`)
  - `1A-100kb`: **PASS** — `0.00%` (`0/198`, W95 `[0.0%, 1.9%]`) at `|Z|>=5` & `Z>=5` (vs `REAL_REF_CAL8` `82.32%`, `REAL_REF_LOO16` `22.73%`)
  - `1B-1Mb`: **PASS** — `mean = +0.230, SD = 1.092` (`<= 1.50`)
  - `1B-100kb`: **PASS** — `mean = +0.045, SD = 1.198` (`<= 1.50`)
  - `1C-T21`: **FAIL** — `5/6 (83.3%)` unique / `8/9 (88.9%)` all at `Z >= 5.0` (`6/6 = 100%` at `Z >= 3.0` & 100 kb 99% WG spec; sole miss `2.32%`-FF `SRR5605772` at `Z = +3.72 / +3.69`)
- **Outcome 2 — Hard-Case Low-FF (`2%–6%`) & Low-Depth (`2M–16M`) Real-Read Dilutions (`378` `.npz`s)**:
  - `2A-FF4`: **PASS** — `100.0%` (`18/18`) at `FF=4%, 16M` (1 Mb & 100 kb, `0.0 pp` vs `CAL8` & `LOO16`)
  - `2A-FF23`: **PASS** — `16M`: 1 Mb `88.9% / 100%` (`0.0 pp` vs `CAL8`, `-11.1 pp` vs `LOO16`); 100 kb `100% / 100%` (`+27.8 pp` vs `CAL8`, `+16.7 pp` vs `LOO16`)
  - `2B-Depth`: **PASS** — `FF=4%` at `4M/8M`: `100%/100%` (1 Mb & 100 kb); EU `|Z|>=5` FPR `0.51%/0.25%` (1 Mb) and `0.00%/0.00%` (100 kb) vs `LOO16` `30.6%/18.2%` and `56.8%/36.1%`
- **Outcome 3 — Cross-Lab Zero-Shot & Few-Shot Transfer**:
  - `3A-ZeroShot`: **PASS** — Lab 1 → `Snyder-DS`, `Snyder-SS`, `IonProton` beat `LOO16` by `26.5–60.6 pp` & `CAL8` by `76.5–90.9 pp` (still `6%–17%` FPR; reverse `DS→SE50` `REAL_DS6` crashed while `SYNTH_DS6` dropped T21 sens to `17%–50%`)
  - `3B-FewShot`: **FAIL** — `PRJNA215135` FPR hit `0.00%` by `k=1` (real-only crashed for all `k<=5`), `100%` T21 at 100 kb 99% spec by `k=5`, but fixed `Z>=5` T21 was `66.7%` at `k=5`; on `Snyder-DS/SS`, `k=1` halved FPR (`18.2%→10.6%` / `12.1%→6.1%`) while `k=3` regressed due to `df_scale = sqrt((k-2)/k)` shrinking the biophysical prior when `S_cal < 4`
- **Outcome 4 — Residual Tells & Adversarial CIs (`EVAL_SE50_EU` `n=9` vs `30` Synth)**:
  - `4A-MAPQ30`: **PASS** (`78.54%` vs `79.54%`, `|Δ| = 1.00 pp <= 1.5 pp`)
  - `4B-VMR`: **PASS** (`77.64` vs `76.69`, `+1.24% <= 10%`)
  - `4C-Kmer4`: **FAIL** (`max |d| = 3.96` on `CGTT` vs `<= 3.5`; `TACG = -2.37`, `3/256 > 3.5`)
  - `4D-Dup32`: **PASS** (`0.01595` vs `0.01602`, `-0.43% <= 25%`)
  - `4E-AdvCI`: **FAIL** (`auto22` LR `1.000`, `qc` LR `0.996` vs 500-split real-vs-real null `0.48–0.50 [0.14, 0.82]`; driven by zero sample-level jitter on scalar artifact rates + `-0.61%` post-Pass-2 `chr21` residual + `CAL`/`EVAL` sub-batch shift)

## Locked Result Files on `/mnt/cc/v2_real_validation/v23_clinical/`
- `outcome1_results.json`, `outcome2_results.json`, `outcome3_part1_results.json`, `outcome3_part2_results.json`, `outcome4_results.json`, `calibration_audit.jsonl`
- Internal validation only; branch `v2` (do not merge to `main`; no public claims).

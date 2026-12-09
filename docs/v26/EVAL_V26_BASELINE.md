# `cfdna-gen` `v2.6` `EVAL_V26` Baseline of Record

> [!CAUTION]
> **PRE-REGISTERED VERDICT (`PREREGISTERED_PROMOTION_ATTEMPT_1` on `EVAL_V26`): `FAIL`.**
>
> **`EVAL_V26` (`n = 100`) IS NOW SPENT.** Do not tune, refit, or rescore against `EVAL_V26`. Any future run on `EVAL_V26` must be labelled **`POST_HOC`** and cannot count as a pass. Any future promotion pass claim requires a new, untouched held-out cohort.

---

## 1. Governance, Commits & Audit Trail

- **Candidate Evaluated:** Frozen `M5-Exp 6B r0` (`cal_nextseq90_v26_m5_exp6b_r0_frozen`), pinned by manifest [`docs/v26/m5_frozen_candidate.json`](m5_frozen_candidate.json) (local freeze commit `142bbe3`, code commit `697553696e5f33ec1dc7a2e190cf128e1d2a3e5c`).
- **Locked Preregistration:** [`docs/v26/PREREGISTRATION_V26.md`](PREREGISTRATION_V26.md) — local lock commit **`51e3268`** (`51e3268a7bb02466025217e3c97a5e7621cfe96b`, approved & locked by Kyle at `2026-12-09 09:33 GMT`).
- **Lock Audit Erratum:** [`docs/v26/PREREGISTRATION_V26_LOCK_ERRATUM.md`](PREREGISTRATION_V26_LOCK_ERRATUM.md) — local commit **`15faa6f`** (`sha256: 354cb5cff22154a0e55f28e4bc84344d9f8d7bbd2c2fa5f48726579fc64ecd3b`).
  - **Audit-trail timing note:** Kyle approved the wording amendment at `09:37 GMT` (queued `09:38:18Z`), correcting the inaccurate `"promoted verbatim"` wording in `51e3268`. That instruction was not picked up in time before `EVAL_V26` scoring started at `2026-12-09T11:02:46Z` (completed `11:14:48Z`, `721.81s`), so erratum commit `15faa6f` landed afterward (`11:18Z`) as a companion file leaving `PREREGISTRATION_V26.md` byte-identical (`22fff01b…`) to the file verified during scoring. No bars, cutoffs, seeds, or analysis steps were altered.
- **Pre-Scoring QC Decision:** [`docs/v26/eval_v26_prescoring_qc_decision.md`](eval_v26_prescoring_qc_decision.md) (`sha256: bd06b616266109c3539aa53cd5afd27a8af102e53a7c7fc0c4b2ddb056a28b83`, written `10:59:35Z` before scoring). `100/100` passed technical WGS QC (`samtools quickcheck`, clean `bwa-mem2`, `wx_auto >= 6.60M`, `read_len = 75`, `52 F / 48 M`, `6/100` Cluster-0). Blind `100 kb` screen flagged `1/100` (`SRR5982861`, `Z_chr13 = -4.1945`) under both `|Z_rob| >= 4.0` and `>= 3.5` (`clean_99` is identical to pre-registered `sensitivity_3p5`).
- **Evaluation JSON of Record:** [`docs/v26/eval_v26_eval_of_record.json`](eval_v26_eval_of_record.json) (`sha256: 9780621d7705894df5f45ffdcffd448f8cda1b3f1868bb51664927dee1136768`, single uninterrupted run on `128` CPU cores, `8/8` input SHA-256 assertions verified).
- **Prior `RESERVE_25` Record:** `/mnt/cc/v2_real_validation/v26_reserve/reserve_25_eval_of_record.json` (`sha256: f73ce675810ce4392f23cbf482b44f42d2cfd35629a6e376a8d71fee53cac9b6`).

---

## 2. Primary `EVAL_V26` Results (`full862`, `100 vs 200`, `R = 5 × 200 latON`)

Locked bars (`PREREGISTRATION_V26.md` Section 6): `full862` LR & RF `PASS <= 0.750`, `NEAR MISS` `(0.750, 0.800]` ("near miss, not a pass"), `FAIL > 0.800`; `CG |rel| <= 1.5%` (strict `< 0.5%` always reported alongside); `SD_ratio` median `∈ [0.75, 1.35]`; `0` unscored reads.

| Cohort | `full862` LR (`5-draw mean ± SD`, `95% CI`, `p_perm5`) | LR Verdict | `full862` RF (`5-draw mean ± SD`, `95% CI`, `p_perm5`) | RF Verdict | `CG` rel excess (`<=1.5%` / `<0.5%`) | `SD_ratio` med `[p10, p90]` | `|Glass Δ|` med / max |
|---|---|---|---|---|---|---|---|
| **`all_100`** (`52F, 48M`) | **`0.8102 ± 0.0256`** `[0.7589, 0.8541]`, `p=0.002` | **`FAIL`** (`+0.0602` vs `0.750`) | **`0.7659 ± 0.0160`** `[0.7182, 0.8084]`, `p=0.002` | **`near miss, not a pass` (BORDERLINE NEAR MISS)** (`gap +0.0159`) | **`-1.5363%`** (`±0.153%`) — **FAIL / FAIL** | `0.8595` `[0.655, 1.042]` (**PASS**) | `0.1551 / 0.4569` |
| **`clean_99`** *(`= sensitivity_3p5`, excl. `SRR5982861`)* | **`0.8049 ± 0.0319`** `[0.7552, 0.8486]`, `p=0.002` | **`FAIL`** (`+0.0549` vs `0.750`) | **`0.7599 ± 0.0172`** `[0.7147, 0.8033]`, `p=0.002` | **`near miss, not a pass` (BORDERLINE NEAR MISS)** (`gap +0.0099`) | **`-1.5176%`** (`±0.153%`) — **FAIL / FAIL** | `0.8734` `[0.664, 1.054]` (**PASS**) | `0.1474 / 0.4437` |
| **`sensitivity_3p0`** *(exploratory `\|Z\|<3.0`, `n=97`)* | **`0.8036 ± 0.0267`** `[0.7537, 0.8491]` | **`FAIL`** (`+0.0536` vs `0.750`) | **`0.7712 ± 0.0175`** `[0.7262, 0.8168]` | **`near miss, not a pass` (BORDERLINE NEAR MISS)** (`gap +0.0212`) | **`-1.6023%`** (`±0.153%`) — **FAIL / FAIL** | `0.8684` `[0.660, 1.046]` (**PASS**) | `0.1518 / 0.4472` |

- **Per-draw `full862` AUCs:**
  - `all_100`: LR `[0.7657, 0.8283, 0.8143, 0.8164, 0.8266]`; RF `[0.7598, 0.7779, 0.7778, 0.7407, 0.7736]`.
  - `clean_99`: LR `[0.7507, 0.8321, 0.8237, 0.8062, 0.8116]`; RF `[0.7490, 0.7834, 0.7730, 0.7443, 0.7499]`.
- **Unscored reads:** `0` across all `2.4B` frozen `EVAL_V26` synthetic reads (`5 × 200 latON + 200 latOFF`).
- **Secondary pre-registered sensitivities (informational, not primary bars):**
  - `100 vs 100` (`50F+50M` syn): `all_100` LR `0.7527 ± 0.0307` (`near miss, +0.0027`) / RF `0.7361 ± 0.0327` (`PASS-BAR`, `CG -1.4175%`); `clean_99` LR `0.7461 ± 0.0338` / RF `0.7296 ± 0.0291` (`CG -1.3987%`).
  - `20 × 30v100` matched-power: `all_100` LR `0.6533 ± 0.0594` / RF `0.6541 ± 0.0520`; `clean_99` LR `0.6632 ± 0.0697` / RF `0.6543 ± 0.0445`.

---

## 3. Per-Family Results (`all_100` and `clean_99`, `100 vs 200`)

| Family | Cohort | LR `mean ± SD` `[95% CI]` | LR `p_perm5` / `z_rr` | LR Tier | RF `mean ± SD` `[95% CI]` | RF `p_perm5` / `z_rr` | RF Tier | `|Glass Δ|` med/max | `SD_ratio` med |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| `end4` | `all_100` | `0.7410 ± 0.0122` `[.690, .786]` | `0.002 / +5.07` | PASS-BAR (BL) | `0.7181 ± 0.0137` `[.668, .765]` | `0.002 / +5.05` | PASS-BAR (BL) | `0.167 / 0.402` | `0.781` |
| `end4` | `clean_99` | `0.7349 ± 0.0144` `[.681, .783]` | `0.002 / +4.95` | PASS-BAR (BL) | `0.7130 ± 0.0121` `[.663, .762]` | `0.002 / +4.93` | PASS-BAR (BL) | `0.168 / 0.388` | `0.805` |
| `posbase` | `all_100` | `0.7300 ± 0.0289` `[.675, .786]` | `0.002 / +5.01` | PASS-BAR (BL) | `0.6880 ± 0.0155` `[.635, .740]` | `0.002 / +4.27` | PASS-BAR | `0.140 / 0.330` | `0.870` |
| `posbase` | `clean_99` | `0.7186 ± 0.0255` `[.659, .771]` | `0.002 / +4.76` | PASS-BAR (BL) | `0.6819 ± 0.0273` `[.630, .730]` | `0.002 / +4.13` | PASS-BAR | `0.126 / 0.313` | `0.878` |
| `gc_hist` | `all_100` | `0.6430 ± 0.0375` `[.587, .698]` | `0.002 / +2.88` | PASS-BAR | `0.7561 ± 0.0166` `[.710, .800]` | `0.002 / +5.39` | near miss (`+0.0061`) | `0.142 / 0.324` | `0.901` |
| `gc_hist` | `clean_99` | `0.6448 ± 0.0390` `[.591, .698]` | `0.002 / +2.91` | PASS-BAR | `0.7615 ± 0.0176` `[.718, .804]` | `0.002 / +5.50` | near miss (`+0.0115`) | `0.138 / 0.327` | `0.909` |
| `kmer4` | `all_100` | `0.6890 ± 0.0219` `[.631, .748]` | `0.002 / +4.00` | PASS-BAR | `0.7837 ± 0.0115` `[.740, .826]` | `0.002 / +6.01` | near miss (`+0.0337`) | `0.160 / 0.357` | `0.910` |
| `kmer4` | `clean_99` | `0.6879 ± 0.0242` `[.630, .743]` | `0.002 / +3.98` | PASS-BAR | `0.7816 ± 0.0048` `[.737, .823]` | `0.002 / +5.96` | near miss (`+0.0316`) | `0.150 / 0.352` | `0.923` |
| `end_dinuc` | `all_100` | `0.6718 ± 0.0121` `[.618, .721]` | `0.002 / +3.69` | PASS-BAR | `0.6863 ± 0.0103` `[.633, .737]` | `0.002 / +4.12` | PASS-BAR | `0.175 / 0.457` | `0.817` |
| `end_dinuc` | `clean_99` | `0.6711 ± 0.0157` `[.617, .722]` | `0.002 / +3.67` | PASS-BAR | `0.6793 ± 0.0209` `[.629, .727]` | `0.002 / +3.97` | PASS-BAR | `0.170 / 0.444` | `0.823` |

### Locked Comparators on `EVAL_V26` (`full862`)

| Comparator | `all_100` LR / RF | `all_100` `CG` / `SD_ratio` | `clean_99` LR / RF | `clean_99` `CG` / `SD_ratio` |
|---|---:|---:|---:|---:|
| `v2.5` baseline (`100` syn) | `1.0000 / 0.9997` | `-7.978% / 0.643` | `1.0000 / 0.9997` | `-7.960% / 0.654` |
| `M3.5` Frozen Exp 8 (`5×200`) | `0.8992 / 0.8638` | `-1.734% / 0.776` | `0.8814 / 0.8609` | `-1.715% / 0.791` |
| `M5 Exp 6B r0` `latOFF` (`200`) | `0.8615 / 1.0000` | `-1.344% / 0.174` | `0.8396 / 1.0000` | `-1.326% / 0.175` |
| **`M5 Exp 6B r0` frozen (`5×200`)** | **`0.8102 / 0.7659`** | **`-1.536% / 0.860`** | **`0.8049 / 0.7599`** | **`-1.518% / 0.873`** |

---

## 4. Real-vs-Real Anchors (`CAL_90` Reference & `EVAL_V26 vs CAL_90`)

- **Pre-registered `100 vs 200` `CAL_90` real-vs-real null anchor (`m5_real_vs_real_baseline.json`):** `full862` `null_p95 = 0.577` LR / `0.573` RF; `SE_cv = 0.0469 / 0.0444`; `MDE_80` 1-sided `0.617 / 0.610`, 2-sided `0.631 / 0.625`; two-sample real `CG SE(90 vs 100) = 0.666%`.
- **Empirical `EVAL_V26 vs CAL_90` real-vs-real (`20`-seed 5-fold CV + `500` sex-stratified permutations):**

| Real-vs-Real Pair | `CG` rel diff (`z` vs `0.666%`) | Block | LR `20-seed mean ± SD` (`p_perm`) | RF `20-seed mean ± SD` (`p_perm`) | `|Glass Δ|` med/max | `SD_ratio` (`EVAL/CAL_90`) |
|---|---:|---|---:|---:|---:|---:|
| **`all_100 vs CAL_90`** (`100v90`) | **`+1.2883%`** (`+1.934`) | **`full862`** | `0.5550 ± 0.0219` (`p=0.1936`) | `0.6061 ± 0.0247` (`p=0.0439`) | `0.1639 / 0.6877` | `1.1975` |
| | | `end4` / `posbase` | `0.5331 (0.291)` / `0.5733 (0.128)` | `0.5758 (0.086)` / `0.5591 (0.138)` | — | `1.219` / `1.220` |
| | | `gc_hist` / `kmer4` / `end_dinuc` | `0.527 (0.309)` / `0.522 (0.371)` / `0.546 (0.226)` | `0.6305 (0.012)` / `0.6225 (0.014)` / `0.554 (0.176)` | — | `1.178` / `1.168` / `1.210` |
| **`clean_99 vs CAL_90`** (`99v90`) | **`+1.2690%`** (`+1.905`) | **`full862`** | `0.5684 ± 0.0183` (`p=0.1297`) | `0.6012 ± 0.0176` (`p=0.0499`) | `0.1566 / 0.7043` | `1.1811` |
| | | `end4` / `posbase` | `0.5425 (0.252)` / `0.5824 (0.092)` | `0.5758 (0.100)` / `0.5624 (0.116)` | — | `1.206` / `1.202` |
| | | `gc_hist` / `kmer4` / `end_dinuc` | `0.537 (0.264)` / `0.534 (0.311)` / `0.556 (0.174)` | `0.6394 (0.006)` / `0.6227 (0.016)` / `0.558 (0.162)` | — | `1.167` / `1.150` / `1.184` |

---

## 5. Complete Verified SHA-256 Hash Manifest

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Locked Preregistration (`51e3268`) | `docs/v26/PREREGISTRATION_V26.md` | 19,672 | `22fff01b936c2477a6cfec3c221652b8b500b162e0b4faa72a34f3173dfac5e3` |
| Lock Audit Erratum (`15faa6f`) | `docs/v26/PREREGISTRATION_V26_LOCK_ERRATUM.md` | 6,465 | `354cb5cff22154a0e55f28e4bc84344d9f8d7bbd2c2fa5f48726579fc64ecd3b` |
| Split Manifest (`seed=2600`) | `docs/v26/v26_split_manifest.json` | — | `e82ce2e8bcbf5946bcffb852577a1a70b4202a6dbf757963a16ebb1786d949c0` |
| Frozen Candidate Manifest (`142bbe3`) | `docs/v26/m5_frozen_candidate.json` | 10,245 | `85aaa145e690ddec93fe162a9a03bafa0622d6262dcd36904d6e536726a556c7` |
| Frozen Profile JSON (`Exp 6B r0`) | `/mnt/cc/v2_real_validation/v26_cal/m5/frozen/cal_nextseq90_v26_m5_exp6b_r0_frozen.json` | 2,901 | `d19b226cbe793ecf70c458b0b8de8ce950f0efc6fd47018ce7b058e1d1268b22` |
| Frozen Profile NPZ (`Exp 6B r0`) | `/mnt/cc/v2_real_validation/v26_cal/m5/frozen/cal_nextseq90_v26_m5_exp6b_r0_frozen.npz` | 2,933,039 | `c9bbbad4557224edfcfdfd9b5bf05dc2a84b999c8f4b6b86489e54c09027081d` |
| Frozen `EVAL_V26` Syn Cohort NPZ (`5×200 + 200`) | `/mnt/cc/v2_real_validation/v26_cal/m5/frozen/frozen_exp6b_r0_eval_syn_5x200_latON_and_200_latOFF.npz` | 8,291,140 | `5618a6ed768c6910209bc7186ef70ea0f6304e413d5b0795b0e208bbb4a9cd6a` |
| `EVAL_V26` Features NPZ (`100 × 862`) | `/mnt/cc/v2_real_validation/v26_eval/eval_100_features_full_gw.npz` | 637,125 | `027d77c272b745d829b2f191bdea96a693220daadff2654f41caf3a732af59fe` |
| `EVAL_V26` Staging Summary JSON | `/mnt/cc/v2_real_validation/v26_eval/eval_100_staging_summary.json` | 167,360 | `4c84ab86f3f362ab52ee1b4adaa1bda670fa7a5003e76a4a7c0469baa995071a` |
| `CAL_90` Real-vs-Real Baseline JSON | `/mnt/cc/v2_real_validation/v26_cal/m5/m5_real_vs_real_baseline.json` | 78,127 | `75f2191626a651dd2c15f9326abf62eb4fbee52f2ccc49a492005bf64f4e9832` |
| 60-Seed GPU 0 Gate of Record JSON | `/mnt/cc/v2_real_validation/v26_cal/m5/m5_exp6b_60seed_gate_of_record.json` | — | `9e8caa5c26d023ca14103d22bc7dcdcef40ccc0a53bab6702aac532df85b6300` |
| `EVAL_V26` Pre-Scoring QC Decision | `docs/v26/eval_v26_prescoring_qc_decision.md` | 3,394 | `bd06b616266109c3539aa53cd5afd27a8af102e53a7c7fc0c4b2ddb056a28b83` |
| `EVAL_V26` Evaluation JSON of Record | `docs/v26/eval_v26_eval_of_record.json` | 483,457 | `9780621d7705894df5f45ffdcffd448f8cda1b3f1868bb51664927dee1136768` |

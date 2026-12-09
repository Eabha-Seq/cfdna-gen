# Pre-Registration: Clinical-Grade Synthetic WisecondorX Validation (`v2.3`)

**Timestamp (UTC)**: `2026-12-02T14:44:00Z`  
**Baseline Commit**: `cfdna-gen` branch `v2` @ `f6256ef` (`v2.2`)  
**Status**: LOCKED PRIOR TO ANY DIAGNOSTIC, TUNING, OR EVALUATION RUNS.

## Ground Rules & Anti-Leakage Enforcement

1. **Strict Zero Calibration Overlap**: No sample used in any calibration step may appear in any evaluation set for that model. All calibration scripts MUST log every input file path (absolute path, cohort, size, mtime) to `/mnt/cc/v2_real_validation/v23_clinical/calibration_audit.jsonl`. Every evaluation script MUST load `calibration_audit.jsonl` and programmatically assert zero intersection between calibrated files and evaluated files (including excluding technical replicates of calibrated patients).
2. **Real-vs-Real Controls & 95% CIs Everywhere**: Every synthetic reference evaluation is paired against (a) a matched-sample real-reference control built from the exact same calibration BAMs (`REAL_REF_CAL8` / `REAL_REF_K`), and (b) a larger real-reference leave-one-out control (`REAL_REF_LOO16`) representing the clinical lab ceiling. Every proportion reports Wilson/Clopper-Pearson 95% CIs; whole-genome chromosome rates also report patient-cluster bootstrap 95% CIs (accounting for within-patient correlation across 22 autosomes); adversarial AUCs report 1,000-resample stratified bootstrap 95% CIs plus real-vs-real null permutation distributions.
3. **Sample-Size Honesty**: Never declare indistinguishability from small samples (e.g., `6 vs 6` or `3 vs 3`). Explicitly report statistical power / minimum detectable AUC and CI widths for every cohort size.
4. **Git Discipline**: All `cfdna-gen` code changes stay on branch `v2` (never merged to `main`), committed incrementally with passing tests.

---

## Locked Datasets & Zero-Leakage Splits (`/mnt/cc`)

### Lab 1: `PRJNA215135` (WEHI Australia, Lun et al. 2014 — Illumina HiSeq 2000 SE50, ~24M–39M reads)
- **`CAL_SE50` (`n=8` independent euploid patients — calibration ONLY)**:
  `SRR5605776`, `SRR5605780`, `SRR5605782`, `SRR5605784`, `SRR5605785`, `SRR5605786`, `SRR5605787`, `SRR5605788`
- **Excluded Replicates of Calibrated Patients (NEVER evaluated to prevent patient leakage)**:
  `SRR5605777` (rep of `5776`), `SRR5605781` (rep of `5780`), `SRR5605783` (rep of `5782`)
- **`EVAL_SE50_EU` (`n=9` unseen independent euploid patients — `198` autosome calls)**:
  `SRR5605791`, `SRR5605792`, `SRR5605793`, `SRR5605794`, `SRR5605795`, `SRR5605796`, `SRR5605797`, `SRR5605798`, `SRR5605799`
- **`EVAL_SE50_T21` (`n=6` unseen independent confirmed T21 patients)**:
  `SRR5605772` (`~2.7%` FF), `SRR5605774` (`~4.2%` FF), `SRR5605790` (`~5.8%` FF), `SRR5605778` (`~10.8%` FF), `SRR5605800` (`~11.3%` FF), `SRR5605789` (`~18.2%` FF).
  *(Replicates `5773, 5775, 5779` reported separately as `all_9_t21` sensitivity check only.)*

### Lab 2A: `Snyder2016-DS` (UW Shendure Lab — Illumina HiSeq PE101 double-stranded healthy plasma, `n=6`, ~73M–82M reads)
- **`CAL_SNYDER_DS` (`n=3`)**: `SRR2129993` (`BH01`), `SRR2129998` (`IA05`), `SRR2129999` (`IA06`)
- **`EVAL_SNYDER_DS` (`n=3`, `66` autosomes)**: `SRR2130000` (`IA07`), `SRR2130001` (`IA08`), `SRR2130050` (`IH01`)
- *(For Lab 1 → Lab 2A zero-shot transfer, all `n=6` = `132` autosomes are strictly unseen.)*

### Lab 2B: `Snyder2016-SS` (UW Shendure Lab — Illumina PE39/PE50 single-stranded healthy plasma, `n=6`, ~66M–88M reads)
- **`CAL_SNYDER_SS` (`n=3`)**: `SRR2129994` (`IA01`), `SRR2129995` (`IA02`), `SRR2129996` (`IA03`)
- **`EVAL_SNYDER_SS` (`n=3`, `66` autosomes)**: `SRR2129997` (`IA04`), `SRR2130051` (`IH02`), `SRR2130052` (`IH03`)
- *(For Lab 1 or Lab 2A → Lab 2B zero-shot transfer, all `n=6` = `132` autosomes are strictly unseen.)*

### Lab 3: `SRP044689` (Xiamen Hospital China, Liao et al. 2014 — Ion Proton SE ~135–140 bp, `n=4`, ~4.6M–12.3M reads)
- **`EVAL_IONPROTON` (`n=4`, `88` autosomes)**: `SRR1521965`, `SRR1521966`, `SRR1521967`, `SRR1521968`
- *Caveat*: Only 4 of 155 SRA runs from `SRP044689` are present on `/mnt/cc`, and individual SRR karyotype annotations are absent from `/mnt/cc/SRP044689/data.md`. We will report per-sample chromosome Z-scores transparently (flagging any potential true aneuploid rather than hiding or silently mislabeling it).

### Data Limitations Noted Upfront
- Only **one** cohort on `/mnt/cc` (`PRJNA215135`) has verified karyotyped real T21 pregnancies (`n=6` unique patients). Therefore, cross-lab transfer of real clinical T21 sensitivity is tested in the **Lab 2A (`Snyder2016-DS`) → Lab 1 (`PRJNA215135`)** direction, and cross-lab euploid specificity/FPR is tested across all 4 distinct lab/protocol groups; real T18/T13/microdeletion calls and a second independent lab's real T21 cohort cannot be validated from `/mnt/cc` alone.

---

## Pre-Registered Pass / Fail Bars

### Outcome 1 (Priority #1): Clinically Usable WisecondorX False Positive Rate
Evaluated on strictly held-out `EVAL_SE50_EU` (`n=9`, `198` autosome calls) + `EVAL_SE50_T21` (`n=6` unique T21) using a WisecondorX reference built **ONLY from synthetic `cfdna-gen` euploids** (calibrated strictly on `CAL_SE50` `n=8` euploids):

| Bar ID | Criterion | **PASS Threshold** |
|---|---|---|
| **1A-1Mb** | 1 Mb WG euploid FPR (`\|Z\| ≥ 5.0` AND `Z ≥ 5.0`) on `EVAL_SE50_EU` (`198` autosomes) | **Both `< 1.0%`** (`≤ 1 / 198` autosomes) |
| **1A-100kb** | 100 kb WG euploid FPR (`\|Z\| ≥ 5.0` AND `Z ≥ 5.0`) on `EVAL_SE50_EU` (`198` autosomes) | **Both `< 1.0%`** (`≤ 1 / 198` autosomes) |
| **1B-1Mb** | 1 Mb WG euploid Z calibration (`SD` and `\|mean\|`) on `198` autosomes | **`SD ≤ 1.50`** AND **`\|mean\| ≤ 0.50`** |
| **1B-100kb** | 100 kb WG euploid Z calibration (`SD` and `\|mean\|`) on `198` autosomes | **`SD ≤ 1.50`** AND **`\|mean\| ≤ 0.50`** |
| **1C-T21** | Held-out real T21 sensitivity at `chr21 Z ≥ 5.0` (1 Mb AND 100 kb) | **`100.0%` (`6/6` unique; `9/9` all)** |

*Secondary transparency metrics (always reported alongside): FPR at `\|Z\| ≥ 3.0` and `Z ≥ 3.0`, per-chromosome Z breakdown, and exact comparison to `REAL_REF_CAL8` and `REAL_REF_LOO16`.*

### Outcome 2 (Priority #2): Hard-Case Stress Tests (Low FF 2%–4% & Low Depth 2M–16M)
Constructed by **true read-level mixing** of unseen real T21 reads (`SRR5605778, 5789, 5800` + `5774, 5790`) into unseen real euploid reads (`EVAL_SE50_EU`, `SRR5605791–5799`) to hit exact target fetal fractions **`FF ∈ {2.0%, 3.0%, 4.0%, 6.0%}`** (`18` distinct T21×euploid pairings per FF cell) and downsampled depths **`{2M, 4M, 8M, 16M}`** reads, alongside depth-matched negative controls (`9` held-out euploids × 2 seeds = `18` euploid controls per depth, `396` autosome calls/depth).

| Bar ID | Criterion | **PASS Threshold** |
|---|---|---|
| **2A-FF4** | Sensitivity at fixed **99% WG empirical specificity** (threshold set on held-out euploid WG null, plus fixed `Z ≥ 5` & `Z ≥ 3`) at **`FF = 4%`, `16M` reads** (1 Mb & 100 kb) | Sensitivity **≥ 90%** AND within **`≤ 10 pp`** of `REAL_REF_CAL8` |
| **2A-FF23** | Sensitivity at fixed **99% WG empirical specificity** at **`FF = 2%` and `3%`**, `16M` reads (1 Mb & 100 kb) | Within **`≤ 15 pp`** of `REAL_REF_CAL8` (report exact gap & where both break) |
| **2B-Depth** | Sensitivity at fixed **99% WG empirical specificity** at **`FF = 4%`**, **`4M` and `8M` reads** (and native T21s downsampled to `2M/4M/8M`) | Within **`≤ 15 pp`** of `REAL_REF_CAL8` at `4M` & `8M`, AND euploid `\|Z\| ≥ 5` WG FPR stays **`< 2.0%`** at `4M` & `8M` |

### Outcome 3 (Priority #3): Transfer Across Labs & Few-Shot Adaptation
| Bar ID | Criterion | **PASS Threshold** |
|---|---|---|
| **3A-ZeroShot** | Cross-lab zero-shot transfer (`PRJNA215135 → Snyder-DS/SS & IonProton`; `Snyder-DS → PRJNA215135` EU + T21) at 1 Mb & 100 kb | Synthetic zero-shot WG FPR within **`≤ 5 pp`** of Real-Ref zero-shot control on each target lab (and report honestly whether zero-shot meets `<1%` — expected to fail across distinct platforms/preps) |
| **3B-FewShot** | Few-shot calibration curve on `PRJNA215135` (`k ∈ {0, 1, 2, 3, 5, 8}` real euploids from `CAL_SE50`, tested on `EVAL_SE50_EU` + `T21`) and `Snyder2016` (`k ∈ {0, 1, 2, 3}` tested on held-out `n=3`) | On `PRJNA215135`: reaches **`< 1.0%` WG FPR (`\|Z\| ≥ 5`)** and **`100%` T21 sens** by **`k ≤ 5`**, AND outperforms real-only WX panel built from the same `k` BAMs at `k ≤ 5` |

### Outcome 4 (Secondary): Residual Tells & Honest Adversarial CIs
Evaluated strictly on `EVAL_SE50_EU` (`n=9`) vs `30` synthetic euploids (and `Snyder2016-DS` `n=6` vs `12` with explicit small-N caveat):

| Bar ID | Criterion | **PASS Threshold** |
|---|---|---|
| **4A-MAPQ30** | Held-out SE50 `MAPQ ≥ 30` share absolute gap vs real (`79.5%` on `EVAL_SE50_EU`) | **`\|ΔMAPQ≥30\| ≤ 1.5 pp`** (down from `+2.3–3.0 pp`) |
| **4B-VMR** | SE50 1 Mb within-sample bin VMR vs real (`76.1`) | Within **`10%`** of real (**`68.5–83.7`**, up from `61.5`) |
| **4C-Kmer4** | Max `\|Cohen's d\|` across all 256 `kmer4` (including CpG 4-mers) on `EVAL_SE50_EU` | **`max \|d\| ≤ 3.5`** (down from `7.4–9.0`) |
| **4D-Dup32** | SE50 `dup32` (exact 32-bp prefix duplicate rate) vs real (`0.0187`) | Within **`25%`** of real (**`0.0140–0.0234`**, up from `0.0104`) |
| **4E-AdvCI** | Adversarial 5-fold CV AUC with 1,000-bootstrap 95% CIs + real-vs-real null | SE50 22-autosome AUC 95% CI includes `0.50` AND SE50 QC LR AUC **`≤ 0.80`** (down from `0.95–1.00`) |

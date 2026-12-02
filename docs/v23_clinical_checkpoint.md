# cfDNA-Gen v2.3 Clinical Validation Checkpoint (Resume Guide)

**Checkpoint UTC**: `2026-12-02T21:08:00Z`  
**Branch**: `cfdna-gen` `v2` @ `5b16689` (`76/76` unit tests + `10/10` `eabhaseq-synthetic` 107-condition tests passing)  
**Pre-Registration**: `/mnt/cc/v2_real_validation/v23_clinical/PREREGISTRATION_CLINICAL_V23.md` (locked `2026-12-02T14:44:00Z`)  
**Calibration Audit Log**: `/mnt/cc/v2_real_validation/v23_clinical/calibration_audit.jsonl` (zero leakage verified)

---

## Completed & Locked Results on `/mnt/cc/v2_real_validation/v23_clinical/`

### 1. Code & Calibration (DONE)
- `cfdna-gen` `v2.3.0` (`604cb4e`, `5b16689`): unblurred `t_data` 5-PC subspace + per-chromosome zero-meaned local dispersion + Empirical-Bayes GC-prior 22×22 `chrom_resid_cov`, public GRCh38 `KI/GL` + pericentromeric repeat pool, CpG-depleted Markov-1 unmapped/soft-clip + post-alignment closed-loop `theta`, `compress=False` fast FASTQ streaming (**3.08M–4.23M SE50 frag/s** on RTX 5090), maternal `female_chry_floor` fix for male-fetus plasma, and built-in `log_calibration_inputs` / `assert_zero_leakage`.
- Locked profile: `profiles/cal_se50_v23.{npz,json}` (calibrated strictly on `CAL_SE50` `n=8` euploids ONLY).
- Locked full end-to-end panel (`100 × 20M` SE50 reads through `bwa-mem2.avx2`):
  - `wx_v23_se50/ref_v23_se50_N100_{1Mb,100kb}.npz` + `100` `.npz` files
  - `30` kept `20M` BAMs (`syn_000..029`) in `v23_se50_bams/` ready for Outcome 4.

### 2. Outcome 1 — Clinical WisecondorX FPR (`outcome1_results.json`) — **DONE (4/5 PASS, 1 HONEST FAIL)**
Evaluated strictly on held-out `EVAL_SE50_EU` (`n=9`, `198` autosomes) + `EVAL_SE50_T21` (`n=6` unique / `9` all):

| Bar | Criterion | `SYNTH_V23_N100` | `REAL_REF_CAL8` | `REAL_REF_LOO16` | Status |
|---|---|---:|---:|---:|---|
| **1A-1Mb** | 1 Mb WG FPR (`\|Z\|>=5` / `Z>=5`) `< 1.0%` | **`0.00% / 0.00%`** (`0/198`) | `75.25% / 36.87%` | `5.56% / 2.53%` | **PASS** |
| **1A-100kb** | 100 kb WG FPR (`\|Z\|>=5` / `Z>=5`) `< 1.0%` | **`0.00% / 0.00%`** (`0/198`) | `82.32% / 32.83%` | `22.73% / 10.10%` | **PASS** |
| **1B-1Mb** | 1 Mb WG Z `SD <= 1.50` & `\|mean\| <= 0.50` | **`+0.230 ± 1.092`** | `-1.866 ± 32.975` | `-0.082 ± 2.663` | **PASS** |
| **1B-100kb** | 100 kb WG Z `SD <= 1.50` & `\|mean\| <= 0.50` | **`+0.045 ± 1.198`** | `-26.504 ± 136.122` | `-0.552 ± 4.917` | **PASS** |
| **1C-T21** | Held-out T21 sens at `Z >= 5.0` = `100%` | **`83.3% (5/6)`** (`100%` at `Z>=3.0` & 99% WG spec) | `100.0% (6/6)` | `100.0% (6/6)` | **FAIL** |

*Note on `1C-T21` clean fail*: The sole miss at `Z >= 5.0` is ultra-low-FF `SRR5605772` (`FF_native = 2.32%`), which scored `chr21 Z = +3.72` (1 Mb) / `+3.69` (100 kb) under the truly `N(0, 1.1)` calibrated synthetic null (vs `Z = +8.34 / +8.13` for `4.05%`-FF `SRR5605774`).

### 3. Outcome 2 — Low-FF (2%–6%) & Low-Depth (2M–16M) Real-Read Dilutions (`outcome2_results.json`) — **DONE (3/3 PASS)**
All `378` real-read mixed `.npz`s locked in `outcome2_dilutions_npz/` + `outcome2_manifest.json` + `outcome2_real_controls.json`:
- **2A-FF4 (`FF=4%, 16M` @ 99% WG spec)**: **PASS** — `100.0%` (`18/18`) at 1 Mb and 100 kb (`0.0 pp` vs `REAL_REF_CAL8` & `REAL_REF_LOO16`).
- **2A-FF23 (`FF=2% & 3%, 16M` @ 99% WG spec)**: **PASS** — 1 Mb `88.9% / 100.0%` (matches `CAL8` `88.9%/100%`, `-11.1 pp` vs `LOO16` `100%/100%`); 100 kb **`100.0% / 100.0%`** (beats `CAL8` `72.2%/100%` by `+27.8 pp` and beats `LOO16` `83.3%/100%` by `+16.7 pp`).
- **2B-Depth (`FF=4%` at `4M / 8M` & EU FPR `< 2.0%`)**: **PASS** — `100.0% / 100.0%` at 1 Mb and 100 kb; EU `|Z|>=5` FPR = `0.51% / 0.25%` (1 Mb) and `0.00% / 0.00%` (100 kb) vs `REAL_REF_LOO16` `30.6% / 18.2%` (1 Mb) & `56.8% / 36.1%` (100 kb).

### 4. Outcome 3 — Cross-Lab Transfer & Few-Shot Adaptation (IN PROGRESS — CLEANLY PAUSED)
- **Part 1A (Lab 1 → Snyder-DS, Snyder-SS, IonProton Zero-Shot)**: **DONE** (`outcome3_part1_ab.json`).
- **Part 1B (Real-Only WisecondorX `k=1,2,3,5` Controls)**: **DONE** (`outcome3_part1_ab.json`).
- **Part 1C (`PRJNA215135` Few-Shot `k ∈ {0_biophys, 1, 2, 3, 5}`)**:
  - `se50_k0_biophys`: `50/50` `.npz` + BOTH `ref_se50_k0_biophys_{1Mb,100kb}.npz` **DONE** (needs only predict/eval step!).
  - `se50_k1`: `24/50` `.npz` saved (script `run_outcome3_part1_fewshot.py` supports clean resume — delete any partial tmp fastq/bam in `se50_k1` before resuming!).
  - `se50_k2`, `se50_k3`, `se50_k5`: pending.
- **Part 2 (`Snyder2016-DS` `k=1,2,3,6` + `Snyder2016-SS` `k=1,2,3` + `Snyder-DS → PRJNA215135` zero-shot)**: pending.

### 5. Outcome 4 — Residual Tells, Adversarial 95% CIs, Final Anti-Leakage Audit & Final Report (PENDING)
- All `30` `20M` SE50 synthetic BAMs are already saved in `v23_se50_bams/` (`syn_000..029`).
- On resume:
  1. Resume `/mnt/cc/v2_real_validation/v23_clinical/run_outcome3_part1_fewshot.py` + `assemble_outcome3_part1.py` (clean any partial `.fastq`/`.bam` in `outcome3_fewshot/se50_k1/` first).
  2. Run Outcome 3 Part 2 (`Snyder-DS` & `Snyder-SS` few-shot + `Snyder-DS → PRJNA215135` zero-shot; keep 12 `Snyder-DS` BAMs).
  3. Run Outcome 4 (`EVAL_SE50_EU` `n=9` vs `30` `v23_se50_bams` + `Snyder-DS` small-N check with 1,000-bootstrap 95% CIs & 500-split real-vs-real null + full `calibration_audit.jsonl` verification).
  4. Write final report artifact (`clinical_wx_validation_v23_report.md`) with full pass/fail table, biggest remaining gap & cause, and "What this does NOT show" section.

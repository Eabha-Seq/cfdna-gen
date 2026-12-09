# v2.6 Milestone M2.3 Summary — Interior Composition (Flank, Satellites, CpG) & GPU Speed

**Date:** 2026-12-07 UTC  
**Branch:** `feat/v26-calibration` (continued from M2 commit `0494e4a`)  
**Calibration & Evaluation Cohort:** `CAL_30` only (`n = 30`: `15 F`, `15 M`, untruncated full-BAM `cal30_features_full_gw.npz`, `PRJNA400134`, research-only)  
**Blinding & Zero-Memorisation Confirmation:** `EVAL_V26`, `DEV_V26`, and spent `EVAL_97`/`EVAL_100` were never downloaded, read, or scored. No `CAL_30` read coordinates or fragment positions were used as a proposal, lookup, or pool; all spatial/satellite/CpG-island inputs come strictly from sequence models and public annotations (T2T-CHM13 v2.0 CenSat, UCSC hg38 `cpgIslandExt`). `v2.5` latents were **not** refit or modified (M3). Only `cfdna_gen/`, `tests/`, and `docs/v26/` were touched.  
**Structured Data:** [m23_results.json](m23_results.json) (prior reports: [m0_attribution.md](m0_attribution.md), [m1_summary.md](m1_summary.md), [m2_summary.md](m2_summary.md))

---

## 1. Executive Exit Verdict

*Primary effect size: **Glass's $|\Delta| = |\mu_{\text{syn}} - \mu_{\text{real}}| / \text{SD}_{\text{real}}$** (`CAL_30` SD only, `ddof=1`). Pooled `|d|` is reported alongside. Every exit evaluation uses **`100` synthetic samples × `2M` reads (`50 F + 50 M`)** run twice: **latents OFF** and **latents ON (`v2.5` as-is)**.*

| Check / Sub-Milestone | Target / Exit Bar (`100 × 2M`, Errors + Pools ON) | Latents OFF | Latents ON (`v2.5`) | Out-of-Fold (`5-fold CAL_30`) | Verdict |
|---|---|---:|---:|---:|:---:|
| **SPEED** | GPU counting + 2× RTX 5090 eval + GPU IPF + exact integer parity gate | `112.20s → 14.10s` steady (`7.96×`); IPF `1.129s → 0.064s` (`17.64×`) | exact integer parity on `3` synth + `3` `CAL_30` BAMs | — | **PASS** |
| **M2.3a** Flank model | `posbase` whole & `pos 7..49` `<= 0.2`; exact acc `>= 2%` | whole **`0.0468`** / `pos 7..49` **`0.0524`** (max `0.237`) | whole **`0.0996`** / `pos 7..49` **`0.0996`** (max `0.340`) | `0.0474 / 0.0482` OFF; `0.0984 / 0.0997` ON | **PASS** |
| **M2.3b** CHM13 satellite pool | Match `CAL_30` CenSat classes (`MAPQ==0`/unmapped), clear satellite `kmer4` | `TTCC/TGGA/CCAT` `-6.0..-4.7 → -1.3..-0.1`; `kmer4` `0.872 → 0.684` | `HQ MAPQ>=20 = 85.86%` vs `85.80%`; `0` unscored | `rep_rate` SD `0.032%` across 5 folds | **PASS** |
| **M2.3c** CpG & open chromatin | `kmer4 <= 0.2` (max 2 honest attempts per Stop Rule) | **`0.3942`** (`max 2.485`; down `2.9×` from M2 `1.1354`) | **`0.4770`** (`max 3.273`; down `2.4×` from M2 `1.1221`) | `0.3873` OFF; `0.4666` ON (gap `<= +0.026`) | **FAIL** *(stopped after 2 attempts)* |
| **Ends (`end4` & `end_dinuc`)** | `end4 <= 0.2` and every `end_dinuc` pos `0..5 <= 0.2` | `end4` **`0.0572`**; `pos 0..5` **`0.0322..0.0664`** | `end4` **`0.1167`**; `pos 0..5` **`0.0960..0.1814`** | `end4` `0.0554/0.0960`; all 6 pos `<= 0.075 / <= 0.171` | **PASS** |
| **`gc_hist`** | `gc_hist <= 0.2` | **`0.1588`** (`max 2.892`) | **`0.1814`** (`max 2.846`) | `0.1656` OFF; `0.1357` ON | **PASS** |
| **Overfitting Check** | 5-fold sex-stratified `CAL_30`; flag any block `OOF - in_sample > 0.1` | `0` blocks flagged (max paired gap `+0.0739`) | `0` blocks flagged (max paired gap `+0.0767`) | all passing blocks `<= 0.2` OOF | **PASS** |
| **Exactness & Speed Bars** | `0` unscored reads; exact acc `>= 2%`; RTX 5090 `>= 1M r/s` @ `2M` | `0` unscored; acc **`13.20%`**; **`1.505M r/s`** FASTQ | `0` unscored; acc **`13.20%`**; **`1.271M r/s`** FASTQ | `13.05%–13.37%` across 5 folds | **PASS** |

**Overall M2.3 Verdict: Partial PASS (8 of 9 exit bars PASS; `kmer4` misses `<= 0.2` at `0.3942` OFF / `0.4770` ON and stops cleanly after 2 honest M2.3c attempts per Stop Rule).** Every block except `kmer4` — `end4`, all 6 `end_dinuc` positions, `posbase` (both whole and `pos 7..49`), and `gc_hist` — passes `<= 0.2` Glass's $|\Delta|$ with **latents OFF**, **latents ON (`v2.5`)**, and **out-of-fold**, while `full862` median Glass's $|\Delta|$ drops `2.6×` from `0.2222 → 0.0848` (OFF) and `0.3015 → 0.1551` (ON) with `0` unscored reads and `1.505M reads/s` on RTX 5090.

---

## 2. SPEED — Profiling, 2× GPU Migration & Parity Gate

Hardware: **2× NVIDIA GeForce RTX 5090** (33.6 GB VRAM each) + AMD Threadripper 7980X (128 threads).

### 2.1 Before vs After Wall Time (`m2_plus_errors_pools_latOFF`, `100 × 2M` reads)

| Pipeline Stage | BEFORE (M2 Baseline) | AFTER (M2.3 GPU Pipeline) | Speedup |
|---|---:|---:|---:|
| Generation (`100 × 2M` reads) | `82.37s` *(1× RTX 5090 → `/dev/shm` FASTQ)* | **`12.74s` steady** (`16.00s` cold spawn; 2× RTX 5090 zero-disk `generate_fast_features`, `cuda:0 = 12.74s`, `cuda:1 = 11.94s`) | **`6.47×`** *(combined gen+feat: `8.41×`)* |
| Feature extraction (`100 × 500k` reads) | `24.80s` wall *(12 CPU workers: `59.36s` FASTQ read + `171.0s` NumPy sum)* | **`0.00s` separate** *(fused on GPU via `torch.bincount` + `unfold` + 64-bit 32-bp pack)* | **eliminated** |
| Scoring / classifiers (`6` blocks × `5`-fold LR + RF) | `4.96s` *(`0.08s` LR + `4.89s` RF sequential)* | **`1.36s`** *(6-worker parallel CV across blocks)* | **`3.65×`** |
| **Total one exit eval (`100 × 2M`)** | **`112.20s` unpipelined** (`90.10s` M2 pipelined) | **`14.10s` steady** (`17.36s` cold) | **`7.96×`** (`6.39×` vs pipelined) |
| Table fitting — IPF (`50` iters) | `1.129s` *(CPU NumPy)* | **`0.064s`** *(GPU `float64` tensors; proposal cached in `/mnt/cc/v2_real_validation/v26_cal/`)* | **`17.64×`** |

- **Parity Gate (`tests/test_fast_features.py`, 5 passed):** Verified **exact integer count equality** (`np.array_equal`, zero tolerance) between `compute_feature_counts_torch` (GPU) and `compute_feature_counts_np` (CPU) across `n_valid`, `end4`, `posbase`, `gc_hist`, `kmer4`, `end_dinuc`, `hp8`, `hp12`, and `dup32_unique` on **3 synthetic samples AND 3 real `CAL_30` BAMs**, bit-for-bit (`atol=1e-15`) equivalence between zero-disk CUDA `generate_fast_features` and CUDA `generate_fastq → extract_features_from_fastq`, and `1e-12` parity between GPU and CPU IPF.

---

## 3. M2.3a — Flank Model & Exact Precomputed Block-Max Proposal

### 3.1 Diagnosis on Untruncated `CAL_30` (`28,544,774` N-free `>= 65 bp` reads)
- **T-enrichment at offsets `7..10`** (real `CAL_30` vs M2 synthetic):
  - `pos 7`: `0.3561` vs `0.2942` (`+0.0619`, Glass `-10.39`)
  - `pos 8`: `0.3432` vs `0.2971` (`+0.0461`, Glass `-7.26`)
  - `pos 9`: `0.3125` vs `0.2931` (`+0.0194`, Glass `-4.09`)
  - `pos 10`: `0.3036` vs `0.2947` (`+0.0088`, Glass `-1.86`)
- **10.4 bp nucleosome rotational phasing:** FFT peak period across offsets `10..60` is **`10.45 bp`** on both GC and WW (`AA/AT/TA/TT`), matching classic 10.4 bp DNA helical pitch around the histone octamer (`+` vs `-` strand symmetry `max |diff| = 0.0050`).

### 3.2 Implementation & Acceptance Guard Trigger
- Added `flank_log_weights` (mononucleotide offsets `7..60`, `54 × 4`, sum-to-zero per offset) fitted jointly with `w_end7` and `w_comp` in `fit_joint_end7_comp_flank_table` (`flank_damping = 0.4`, `flank_l2 = 1e-4`, `n_iters = 80`, GPU `float64`; `ipf_posbase_max_abs_err = 3.62e-5`).
- **Acceptance guard triggered:** Even with an exact coupled backward DP (`compute_exact_combined_max`) over `(prev_base, gc_50, cpg_50)` instead of a naive product bound (`naive acc = 1.21%`), the combinatorial supremum `W_max_true_dp = 57.14` gave mixture acceptance **`1.56% < 2%`**.
- **Exact Precomputed Block-Max Proposal (`build_genome_block_max`):** Rather than tempering the model, we implemented an exact per-block maximum `M_b = max_{p in block b, strand in {+,-}} W_base(p, strand) * (1 + 1e-5)` over `B = 250 bp` blocks across GRCh38 (`12,353,080` blocks = `49.4 MB`, built on GPU in `19.4s` and SHA-256 cached; pure-GPU dosage density + `cumsum` in `< 2 ms`), plus exact per-row pool maxima (`build_pool_row_max`). This leaves the target distribution **mathematically identical** (verified by CPU + CUDA equivalence tests against `B = 0` DP) while raising exact genomic acceptance `8.4×` to **`13.13%`** (`w_max_genome = 32.62`) and keeping `0` unscored reads.
- **Result (1 attempt — mononucleotide only):** `posbase pos 7..49` dropped from `1.2424 → 0.0565` (latOFF, `posbase LR AUC = 0.5390`) and `1.2414 → 0.0753` (latON, `RF AUC = 0.5327`). Per plan, **no position-specific periodic dinucleotide flank terms were needed**.

---

## 4. M2.3b — T2T-CHM13 v2.0 Satellite Pool

### 4.1 Public Source & Licence
- **Assembly:** T2T-CHM13 v2.0 (`chm13v2.0.fa.gz`) — `https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/analysis_set/chm13v2.0.fa.gz`
- **Annotation:** T2T-CHM13 v2.0 CenSat v2.0 (`chm13v2.0_censat_v2.0.bed`) — `https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/annotation/chm13v2.0_censat_v2.0.bed`
- **Licence:** **CC0 1.0 Universal (Public Domain Dedication)**, NHGRI Telomere-to-Telomere Consortium (zero patient data; implemented in `cfdna_gen.build_chm13_satellite_pool`).

### 4.2 `CAL_30` Repeat Class Breakdown & GRCh38 Mapping Verification
A canonical 13-mer GPU lookup table (`67.1M` entries; `321,756` class-specific signature 13-mers; held-out CHM13 75-bp recall: `HSAT2 100.0%`, `HSAT3 99.79%`, `alpha 97.17%`, `beta 95.17%`, `other_sat 93.33%`) classified all 30 `CAL_30` BAMs' `MAPQ==0` and `unmapped` reads and verified GRCh38 `bwa-mem2` mapping behaviour (`12,000` CHM13 tiles tested per class; only `MAPQ==0`/unmapped-verified tiles retained for the pool):

| Repeat Class | `CAL_30` Within `MAPQ==0` | `CAL_30` Within `Unmapped` | **`CAL_30` Share of ALL Reads** | GRCh38 Baseline (`rep=0`) | CHM13 Tiles `MQ0`/`Unm` Rate | **M2.3b Probe 2 Share of ALL Reads** |
|---|---:|---:|---:|---:|---:|---:|
| **`HSAT2`** | `7.13% ± 1.29%` | `0.69% ± 0.35%` | **`0.7301% ± 0.1465%`** | `0.0444%` | `70.6%` (`8,475` kept) | **`0.6960%`** |
| **`HSAT3`** | `6.98% ± 0.85%` | `9.17% ± 3.72%` | **`0.7643% ± 0.1203%`** | `0.0676%` | `73.3%` (`8,796` kept) | **`0.7772%`** |
| **`alpha`** (`hor`/`mon`/`dhor`) | `28.10% ± 1.04%` | `1.39% ± 0.62%` | **`2.8610% ± 0.1336%`** | `3.5646%` | `85.0%` (`10,199` kept) | **`3.0602%`** |
| **`beta`** (`bsat`) | `1.47% ± 0.11%` | `2.21% ± 0.67%` | **`0.1628% ± 0.0142%`** | `0.1034%` | `58.6%` (`7,026` kept) | **`0.1402%`** |
| **`other_sat`** (`hsat1a/1b/gsat/rdna/censat`) | `5.45% ± 0.66%` | `7.72% ± 2.38%` | **`0.6012% ± 0.0812%`** | `0.2452%` | `65.7%` (`7,881` kept) | **`0.6024%`** |
| `other` (non-satellite) | `50.87% ± 1.57%` | `78.82% ± 7.16%` | `5.7222% ± 0.3220%` | `6.3616%` | — | `5.8734%` |

- Polished pool rates (`sat_div = 0.0` so exact `build_pool_row_max` applies with `0` unscored reads): `repeat_pool_rate = 2.2406%`, `low_mapq_rate = 3.3596%`, `unmapped_rate = 0.5808%`, yielding GRCh38 `bwa-mem2` **`hq_mapq20 = 85.86%`** (target `85.80%`), `mapq0 = 10.42%` (target `10.16%`), `unmapped = 0.73%` (target `0.69%`), and exact block-max acceptance **`13.36%`**.
- **Impact:** HSAT2/3 4-mer residuals collapsed from `[-6.0, -4.7]` to `[-1.33, -0.14]` (`TTCC -1.12`, `TGGA -0.71`, `CCAT -0.14`, `TCCA -1.33`, `ATTC -0.82` under `latOFF`), cutting `kmer4` median from `0.8720 → 0.6838` (OFF) / `0.8353 → 0.7248` (ON).

---

## 5. M2.3c — CpG, Open Chromatin & Interior Composition (2 Attempts, Stop Rule Applied)

### 5.1 Pre-Fix Diagnosis (Before Any M2.3c Change)
Direct measurement on `CAL_30` vs M2.3b isolated **three distinct physical causes** of the remaining `kmer4` residual (`0.6838` OFF, `max = 7.31`):
1. **Promoter / CpG-island NDR depletion (public UCSC hg38 `cpgIslandExt`, `27,949` merged canonical intervals = `21.79 Mb`):** Real `CAL_30` HQ reads overlap `cpgIslandExt` at **`0.4684% ± 0.0405%`** vs **`0.7058%`** in M2.3b (`Real / M2.3b = 0.6636`, ~34% nucleosome-depleted; ±1 kb shores `1.972%` vs `2.441%`, ratio `0.808`). Inside `cpgIslandExt`, mean CpG count is `4.53` vs `0.46` outside (`35.5%` of all genomic `CpG >= 4` reads lie inside CpG islands).
2. **`CpG[0..2]` clamp + post-acceptance `CG` creation:** In M2.3b (`cpg_max = 2`), `CpG = 0..3` were `0.985×, 1.029×, 1.052×, 1.046×` while the high-CpG tail `CpG = 5..9` dropped to `0.94×..0.56×`. Furthermore, an ablation turning off `err_scale_r1 = 2.86` and `germline_haploid_snp_rate = 0.000915` revealed that **post-acceptance uniform substitutions create `+2.78%` net extra `CG` dinucleotides** (`seq_err +1.80%`, `germline SNPs +0.97%`), directly inflating `ACGT` (`+1.26 → +2.89`), `TACG` (`+1.20 → +3.45`), and `CGTA` (`+1.10 → +3.05`) because human DNA is 4× CpG-depleted.
3. **Non-CpG interior nucleosome dinucleotide bending bias:** Even with zero errors and zero germline SNPs, `non-CG` 4-mers (`209 / 256`) had median Glass $|\Delta| = 0.7851$ (larger than the 47 `CG` 4-mers at `0.3533`!). Computing the 16-dinucleotide marginal showed excess `TA (+2.54%)`, `GT (+1.47%, Glass +2.62)`, `CC (+1.38%)`, `AT (+1.34%)` and deficit `TT (-1.58%)`, `AA (-1.35%)`, `TC (-0.88%, Glass -1.58)` — driving `TACC (+7.49)`, `TAGG (+4.28)`, `GTGT (+3.68)`, `TATA (+2.34)`, `TTTT (-2.22)`.

### 5.2 Fixes Chosen Across Two Honest Attempts
- **Attempt 1 (`cal_nextseq30_v26_m23c1`):** Applied the two cheapest CpG/chromatin fixes — public **UCSC `cpgIslandExt` NDR depletion (`cgi_depletion_weight = 0.6636`)** + extended **`GC[6..36] × CpG[0..4]`** tail bin (keeping `gc_max = 36` because `gc_max >= 38` collides with NextSeq dark-cycle optical poly-G `gc=49..50, cpg=0` and explodes `w_comp_max` from `1.74 → 9.94+`) + 1-step post-error 2D `comp` adjustment. *Result:* `CpG[0..4+]` matched `CAL_30` within `0.0008`, `kmer4` edged down from `0.6838 → 0.6452` (OFF) / `0.7248 → 0.6703` (ON), and noisy 2D tail ratios nudged `gc_hist` from `0.1632 → 0.2144` (OFF). Confirmed CpG/CGI fixes alone cannot move the 209 non-CpG 4-mers below `0.64`.
- **Attempt 2 — FINAL (`cal_nextseq30_v26_m23c2`):** Kept UCSC `cpgIslandExt` (`0.6636x`) + `GC[6..36] × CpG[0..4]` (dropping the noisy 155-cell 2D ratio), and added a **shared 15-DOF biophysical interior 16-dinucleotide potential** tiled across interior offsets `6..48` (`flank_dinuc_log_weights[6:49]`, fitted jointly inside `fit_joint_end7_comp_flank_table(..., real_interior_dinuc16=...)`, plus a clean 16-scalar post-error dinucleotide alignment). Exact under both coupled DP (`w_max_dp = 78.68`) and `B = 250` block-max (`acc = 13.20%`, zero acceptance loss, `0` unscored reads). *Result:* **`kmer4` dropped sharply to `0.3942` OFF (`max 2.485`, down `2.9×` from M2 `1.1354 / 8.31`) and `0.4770` ON (`max 3.273`)**, while `gc_hist` returned cleanly to **`0.1588` OFF / `0.1814` ON**, `posbase` reached **`0.0468` OFF / `0.0996` ON**, and **every single other exit bar passed on BOTH `latOFF` and `latON`**.
- **Stop Rule Respected & Residual Hypothesis:** Stopped M2.3c after Attempt 2 rather than adding higher-order 64-trinucleotide or 256-4-mer tables. Our diagnostic sweep (`task-2282`) showed even a 63-DOF trinucleotide potential only reaches `~0.27`, and the remaining top-10 `kmer4` residuals (`ACGT +2.48`, `ATGC +2.26`, `AAGG +2.20`, `GTAC -2.17`, `ACAG -2.04`, `CAGT -2.00`, `CAGA -1.75`, `CGTT +1.73`, `AGTG -1.70`, `TACG +1.69` under `latOFF`) point to two specific unmodelled mechanisms:
  1. **Context-blind post-acceptance mutations** (`err_scale_r1` and `germline_haploid_snp_rate`) still create excess `CG` in both `end4` (all 10 top `end4` residuals are `CG`-containing: `CCGT +0.94`, `ACGT +0.84`, `CCGA +0.83`, ...) and `kmer4` (`ACGT +2.48`, `CGTT +1.73`, `TACG +1.69`); replacing uniform germline SNPs with CpG-conserving human Ti/Tv deamination physics would remove this directly without adding parameters.
  2. **Higher-order chromatin & 3-mer/4-mer nucleosome rotational structure** beyond 16-dinucleotide composition and `cpgIslandExt` (e.g., ENCODE DNase/ATAC open-chromatin tracks + cell-free haematopoietic nucleosome occupancy maps, plus refitting `v2.5` `qc_latent_mean` in M3 so `latON` stops shifting `repeat_pool_rate` down toward `v2.5`'s `1.50%`, which is why `CCAT -3.27`, `TCCA -2.88`, `TTCC -2.60` reappear only when `latents = ON`).

---

## 6. Full Per-Config Scorecard (`100` Synth × `2M` Reads vs Untruncated `CAL_30`)

*All M2.3 runs verified `total_unscored_reads = 0` across all 100 samples (`50 F + 50 M`). `G_med` / `G_max` = Glass's $|\Delta|$ median / max; `|d|` = pooled Cohen's `|d|` median.*

### 6.1 Progression Across M2 → M2.3a → M2.3b → M2.3c1 → Final M2.3 (`M2.3c2`)

| Config (`100 × 2M`) | Latents | `end4` (`G_med/max`) | `end_dinuc` (`G_med/max`) | `kmer4` (`G_med/max`) | `gc_hist` (`G_med/max`) | `posbase` (`whole` / `0..6` / `7..49`) | `full862` (`G_med`, `LR`/`RF` AUC) | Exact Acc (`B=250`) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **M2 baseline** (`m2_plus_errors_pools`) | OFF | `0.0580 / 0.948` | `0.0535 / 0.817` | `1.1354 / 8.306` | `0.1432 / 4.306` | `1.0236` / `0.0443` / `1.2424` | `0.2222` (`1.000` / `1.000`) | `4.74%` *(DP)* |
| **M2 baseline** (`m2_full_latON`) | ON | `0.1616 / 0.902` | `0.0933 / 0.916` | `1.1221 / 8.373` | `0.1835 / 4.476` | `1.0238` / `0.1227` / `1.2414` | `0.3015` (`1.000` / `1.000`) | `4.74%` *(DP)* |
| **M2.3a** (`+ flank[7..60]`, `B=250`) | OFF | `0.0583 / 0.976` | `0.0514 / 0.808` | `0.8720 / 7.519` | `0.1668 / 4.414` | **`0.0519`** / `0.0367` / **`0.0565`** | `0.0995` (`1.000` / `1.000`) | `13.13%` |
| **M2.3a** (`+ flank[7..60]`, `B=250`) | ON | `0.1049 / 0.781` | `0.1133 / 0.671` | `0.8353 / 7.491` | `0.1180 / 4.476` | **`0.0775`** / `0.1084` / **`0.0753`** | `0.1401` (`1.000` / `1.000`) | `13.13%` |
| **M2.3b** (`+ T2T-CHM13 sat pool`) | OFF | `0.0587 / 0.952` | `0.0488 / 0.827` | `0.6838 / 7.307` | `0.1632 / 3.298` | **`0.0531`** / `0.0391` / **`0.0578`** | `0.0995` (`1.000` / `1.000`) | `13.36%` |
| **M2.3b** (`+ T2T-CHM13 sat pool`) | ON | `0.1139 / 1.254` | `0.1114 / 0.786` | `0.7248 / 7.386` | `0.2376 / 3.177` | **`0.1133`** / `0.0944` / **`0.1193`** | `0.1712` (`1.000` / `1.000`) | `13.36%` |
| **M2.3c Att. 1** (`+ CGI + CpG[0..4]`) | OFF | `0.0607 / 0.982` | `0.0503 / 0.812` | `0.6452 / 7.271` | `0.2144 / 4.404` | **`0.0610`** / `0.0286` / **`0.0679`** | `0.1029` (`1.000` / `1.000`) | `13.34%` |
| **M2.3c Att. 1** (`+ CGI + CpG[0..4]`) | ON | `0.1117 / 1.292` | `0.1744 / 1.033` | `0.6703 / 7.385` | `0.2491 / 3.906` | **`0.1321`** / `0.1003` / **`0.1387`** | `0.2051` (`1.000` / `1.000`) | `13.34%` |
| **Final M2.3** (`M2.3c2` locked) | **OFF** | **`0.0572 / 0.943`** | **`0.0471 / 0.837`** | **`0.3942 / 2.485`** | **`0.1588 / 2.892`** | **`0.0468`** / **`0.0341`** / **`0.0524`** | **`0.0848`** (`1.000` / `1.000`) | **`13.20%`** |
| **Final M2.3** (`M2.3c2` locked) | **ON** | **`0.1167 / 1.288`** | **`0.1188 / 0.788`** | **`0.4770 / 3.273`** | **`0.1814 / 2.846`** | **`0.0996`** / **`0.1026`** / **`0.0996`** | **`0.1551`** (`1.000` / `1.000`) | **`13.20%`** |

### 6.2 Locked Final M2.3 Detail (Glass's $|\Delta|$, Pooled `|d|`, LR/RF AUC, `sdR`)

| Block | Latents OFF (`G_med` / `G_max` / `\|d\|` / `LR` / `RF` / `sdR`) | Latents ON (`G_med` / `G_max` / `\|d\|` / `LR` / `RF` / `sdR`) |
|---|---|---|
| **`end4`** | `0.0572` / `0.9427` / `0.1113` / `0.7510` / `1.0000` / `0.2193` | `0.1167` / `1.2883` / `0.1198` / `0.9940` / `0.9390` / `0.9595` |
| **`end_dinuc`** | `0.0471` / `0.8373` / `0.0962` / `0.7803` / `1.0000` / `0.1723` | `0.1188` / `0.7885` / `0.1282` / `0.9927` / `0.7707` / `0.9171` |
| **`kmer4`** | `0.3942` / `2.4849` / `0.7741` / `1.0000` / `1.0000` / `0.2175` | `0.4770` / `3.2731` / `0.5719` / `1.0000` / `1.0000` / `0.7999` |
| **`gc_hist`** | `0.1588` / `2.8920` / `0.3124` / `1.0000` / `1.0000` / `0.2496` | `0.1814` / `2.8464` / `0.1905` / `1.0000` / `1.0000` / `0.8143` |
| **`posbase`** | `0.0468` / `0.2366` / `0.0865` / **`0.5433`** / `1.0000` / `0.2730` | `0.0996` / `0.3396` / `0.1131` / `0.9407` / **`0.6710`** / `0.8546` |
| **`full862`** | `0.0848` / `5.2223` / `0.1578` / `1.0000` / `1.0000` / `0.2330` | `0.1551` / `5.2639` / `0.1687` / `1.0000` / `1.0000` / `0.8641` |

### 6.3 Per-Position `end_dinuc` (`pos 0..5`, Median Glass's $|\Delta|$)

| Config | Latents | `pos0` | `pos1` | `pos2` | `pos3` | `pos4` | `pos5` | All 6 `<= 0.2`? |
|---|:---:|---:|---:|---:|---:|---:|---:|:---:|
| M2 baseline | OFF | `0.0288` | `0.0598` | `0.0573` | `0.0524` | `0.0735` | `0.0598` | PASS |
| M2 baseline | ON | `0.1519` | `0.0544` | `0.0818` | `0.1172` | `0.0997` | `0.0814` | PASS |
| M2.3a | OFF | `0.0324` | `0.0525` | `0.0694` | `0.0605` | `0.0479` | `0.0585` | PASS |
| M2.3a | ON | `0.0691` | `0.1445` | `0.1042` | `0.1767` | `0.1258` | `0.0784` | PASS |
| M2.3b | OFF | `0.0298` | `0.0546` | `0.0654` | `0.0769` | `0.0662` | `0.0358` | PASS |
| M2.3b | ON | `0.1008` | `0.0923` | `0.0670` | `0.1353` | `0.1394` | `0.1872` | PASS |
| M2.3c Att. 1 | OFF | `0.0371` | `0.0598` | `0.0534` | `0.0503` | `0.0574` | `0.0502` | PASS |
| M2.3c Att. 1 | ON | `0.0716` | `0.1663` | `0.2167` | `0.2614` | `0.1790` | `0.1653` | FAIL (`pos2,3`) |
| **Final M2.3 (`M2.3c2`)** | **OFF** | **`0.0322`** | **`0.0411`** | **`0.0589`** | **`0.0664`** | **`0.0625`** | **`0.0356`** | **PASS** |
| **Final M2.3 (`M2.3c2`)** | **ON** | **`0.0967`** | **`0.0960`** | **`0.1071`** | **`0.1139`** | **`0.1643`** | **`0.1814`** | **PASS** |

---

## 7. Top-10 Signed Residual Features Per Block (`(syn - real) / SD_real`, Final M2.3)

| Block | Latents OFF — Top 10 Signed Glass $\Delta$ | Latents ON (`v2.5`) — Top 10 Signed Glass $\Delta$ |
|---|---|---|
| **`end4`** | `CCGT (+0.94)`, `ACGT (+0.84)`, `CCGA (+0.83)`, `ACGA (+0.72)`, `ACGG (+0.68)`, `GCGA (+0.66)`, `CCGC (+0.66)`, `CCGG (+0.63)`, `AGCG (+0.62)`, `TCGC (+0.57)` | `AATG (-1.29)`, `ACGT (+0.92)`, `ACGA (+0.82)`, `CCGT (+0.77)`, `CCGA (+0.70)`, `GCGA (+0.68)`, `TCGC (+0.67)`, `AGCG (+0.62)`, `GCGT (+0.62)`, `TCGG (+0.60)` |
| **`end_dinuc`** | `pos1_CG (+0.84)`, `pos3_CG (+0.73)`, `pos4_CG (+0.58)`, `pos2_CG (+0.58)`, `pos5_CG (+0.54)`, `pos3_AC (+0.34)`, `pos3_CA (-0.31)`, `pos3_GT (+0.21)`, `pos2_GT (+0.20)`, `pos5_TG (-0.18)` | `pos1_CG (+0.79)`, `pos3_AC (+0.60)`, `pos2_AT (-0.53)`, `pos3_TG (-0.52)`, `pos2_CG (+0.45)`, `pos5_GA (-0.45)`, `pos3_CG (+0.37)`, `pos5_CT (+0.35)`, `pos0_TT (+0.34)`, `pos3_GT (+0.33)` |
| **`kmer4`** | `ACGT (+2.48)`, `ATGC (+2.26)`, `AAGG (+2.20)`, `GTAC (-2.17)`, `ACAG (-2.04)`, `CAGT (-2.00)`, `CAGA (-1.75)`, `CGTT (+1.73)`, `AGTG (-1.70)`, `TACG (+1.69)` | `CCAT (-3.27)`, `ACGT (+3.16)`, `TCCA (-2.88)`, `TTCC (-2.60)`, `ATGC (+2.48)`, `ATGG (-2.39)`, `TGGA (-2.36)`, `GTAC (-2.27)`, `AAGG (+2.26)`, `CATT (-2.25)` |
| **`gc_hist`** | `gc_00/50 (+2.89)`, `gc_48/50 (-2.63)`, `gc_47/50 (-2.62)`, `gc_46/50 (-2.55)`, `gc_49/50 (-1.90)`, `gc_45/50 (-1.67)`, `gc_01/50 (+1.49)`, `gc_50/50 (-1.21)`, `gc_03/50 (+1.12)`, `gc_02/50 (+1.12)` | `gc_00/50 (+2.85)`, `gc_46/50 (-2.77)`, `gc_47/50 (-2.67)`, `gc_48/50 (-2.64)`, `gc_01/50 (+1.93)`, `gc_49/50 (-1.90)`, `gc_45/50 (-1.86)`, `gc_50/50 (-1.21)`, `gc_02/50 (+1.02)`, `gc_06/50 (-0.92)` |
| **`posbase`** | `pos33_A (-0.24)`, `pos27_A (-0.19)`, `pos21_C (+0.18)`, `pos46_T (+0.18)`, `pos45_C (+0.16)`, `pos04_A (-0.16)`, `pos41_T (+0.15)`, `pos22_C (-0.15)`, `pos04_C (+0.14)`, `pos11_C (+0.14)` | `pos40_T (+0.34)`, `pos27_A (-0.34)`, `pos20_T (+0.31)`, `pos14_A (+0.31)`, `pos41_T (+0.30)`, `pos36_A (-0.29)`, `pos40_G (-0.28)`, `pos46_T (+0.28)`, `pos45_G (-0.27)`, `pos17_G (+0.26)` |

---

## 8. 5-Fold Sex-Stratified `CAL_30` Out-of-Fold Overfitting Check (Final Config Only)

Split: `CAL_30` partitioned into 5 sex-stratified folds (`seed = 2600`, each fold = `24 train [12 F + 12 M]` / `6 test [3 F + 3 M]`). On each fold, **all tables** (`w_end7`, `w_comp[GC 6..36 × CpG 0..4]`, `flank_log_weights[7..60]`, `interior_dinuc16[6..48]`, `repeat_pool` class fractions, and `cgi_depletion_weight`) were refit strictly on the 24 training samples, exact `B = 250` block-max was rebuilt on GPU (`13.05%–13.37%` acceptance; `cgi_w = 0.6629..0.6696`, `rep_rate = 2.207%..2.282%`), and `100 × 2M` synthetic samples were generated (`latOFF` & `latON`, `0` unscored reads).

*Statistical note on `n = 6` held-out folds:* Even an **exact oracle** ($\mu_{\text{syn}} = \mu_{\text{pop}}$) has a theoretical median $|\mu_{\text{pop}} - \bar{X}_6| / \sigma$ of $\text{med}(|N(0, 1/6)|) = \mathbf{0.2754}$ (`0.3016` with per-fold $s_6$ via $t_5$). We therefore report both the **aggregated 30-sample OOF (`OOF_agg_30`)** (same $1/\sqrt{30}$ scale as full-30 in-sample) AND the **paired `n = 6` held-out generalization gap** (`mean_per_fold_n6_oof - mean_per_fold_n6_insample` on the exact same 6 held-out samples, plus `fold_model_shift` = median $|\hat{\mu}_k - \hat{\mu}_{\text{full}}| / \text{SD}$), flagging any block where **either** gap exceeds `+0.1`.

| Block | Latents | `in_sample` (`n=30`) | `OOF_agg` (`n=30`) | `n=6` OOF (`SD_cal30`) | `n=6` In-Samp (`SD_cal30`) | Paired `n=6` Gap (`OOF - In`) | `n=6` OOF (`SD_test6`) | Fold Model Shift | Flag `> 0.1`? | OOF `<= 0.2`? |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`end4`** | OFF | `0.0572` | **`0.0554`** | `0.3807` | `0.3076` | `+0.0731` | `0.3937` | `0.0715` | No | **PASS** |
| **`end_dinuc`** | OFF | `0.0471` | **`0.0452`** | `0.3573` | `0.2929` | `+0.0644` | `0.3522` | `0.0648` | No | **PASS** *(all 6 pos `0.030..0.075`)* |
| **`kmer4`** | OFF | `0.3942` | `0.3873` | `0.4561` | `0.4298` | `+0.0263` | `0.5213` | `0.0592` | No | FAIL *(in-sample `0.394`)* |
| **`gc_hist`** | OFF | `0.1588` | **`0.1656`** | `0.3379` | `0.2984` | `+0.0395` | `0.4568` | `0.0639` | No | **PASS** |
| **`posbase`** | OFF | `0.0468` | **`0.0474`** | `0.2201` | `0.1818` | `+0.0383` | `0.2785` | `0.0509` | No | **PASS** |
| **`posbase_7_49`** | OFF | `0.0524` | **`0.0482`** | `0.2098` | `0.1744` | `+0.0354` | `0.2825` | `0.0500` | No | **PASS** |
| **`full862`** | OFF | `0.0848` | **`0.0867`** | `0.3334` | `0.2837` | `+0.0497` | `0.3630` | `0.0607` | No | — |
| **`end4`** | ON | `0.1167` | **`0.0960`** | `0.3718` | `0.3281` | `+0.0437` | `0.3929` | `0.0911` | No | **PASS** |
| **`end_dinuc`** | ON | `0.1188` | **`0.1352`** | `0.3337` | `0.2700` | `+0.0637` | `0.3430` | `0.0957` | No | **PASS** *(all 6 pos `0.076..0.171`)* |
| **`kmer4`** | ON | `0.4770` | `0.4666` | `0.5332` | `0.5159` | `+0.0173` | `0.6053` | `0.1045` | No | FAIL *(in-sample `0.477`)* |
| **`gc_hist`** | ON | `0.1814` | **`0.1357`** | `0.3732` | `0.2993` | `+0.0739` | `0.4917` | `0.1106` | No | **PASS** |
| **`posbase`** | ON | `0.0996` | **`0.0984`** | `0.2407` | `0.1905` | `+0.0502` | `0.3210` | `0.0980` | No | **PASS** |
| **`posbase_7_49`** | ON | `0.0996` | **`0.0997`** | `0.2350` | `0.1852` | `+0.0498` | `0.3172` | `0.0983` | No | **PASS** |
| **`full862`** | ON | `0.1551` | **`0.1404`** | `0.3515` | `0.3053` | `+0.0462` | `0.3856` | `0.0980` | No | — |

**Zero blocks flagged (`OOF - in_sample > 0.1`) across both latents OFF and ON**, including every individual `end_dinuc` position (`pos 0..5` max paired `n=6` gap `+0.0739` OFF / `+0.0767` ON; `OOF_agg_30` `0.0297..0.0752` OFF / `0.0756..0.1707` ON).

---

## 9. Throughput Before (M2) vs After (M2.3 Final) at `2M` Reads

*Uncompressed FASTQ to `/dev/shm` (`2,000,000` reads, warm block-max cache) on 1 CPU worker (Threadripper 7980X) and 1× NVIDIA GeForce RTX 5090 CUDA.*

| Configuration | Exact Accept Rate | CPU 1-Worker (`reads/s`) | CPU 1-Worker (`s`) | CUDA RTX 5090 FASTQ `latOFF` (`reads/s`) | CUDA RTX 5090 FASTQ `latON` (`reads/s`) | CUDA `fast_features` (`reads/s`) | Unscored |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BEFORE — M2 (`B=0` exact DP)** | `4.74%` | `89,823` | `22.27s` | `1,831,437` (`1.092s`) | `1,622,821` (`1.232s`) | `4,050,089` (`0.494s`) | `0` |
| **AFTER — M2.3 Final (`B=250` exact block-max)** | **`13.20%`** | **`19,641`** | **`101.83s`** | **`1,504,724`** (`1.329s`) | **`1,271,461`** (`1.573s`) | **`2,330,692`** (`0.858s`) | **`0`** |

- **RTX 5090 CUDA** stays comfortably above the `>= 1M reads/s` exit bar at `2M` reads (**`1.505M r/s` `latOFF`, `1.271M r/s` `latON`**; `0.82×` / `0.78×` M2 despite evaluating 54 flank positions + 43 interior dinucleotides + 27,949 CGI intervals + 12.35M-block exact sampling).
- **CPU 1-worker** drops `4.57×` (`89.8k → 19.6k r/s`) because per-proposal NumPy evaluation now scores `flank[7..60]`, `flank_dinuc[6..48]`, CGI binary search, and `B=250` block proposals on a single CPU thread (multi-worker CPU scaling remains linear across cores).

---

## 10. Tests & Commits on `feat/v26-calibration`

- **Full test suite (`pytest -q`):** **`147 passed, 0 failed`** in `75.29s` across CPU and CUDA (`NVIDIA GeForce RTX 5090`), including:
  - `tests/test_fast_features.py` (5 tests): exact integer CPU vs GPU parity on `3` synthetic samples and `3` real `CAL_30` BAMs, zero-disk CUDA `generate_fast_features` vs FASTQ parity, and GPU vs CPU IPF parity.
  - `tests/test_m23_interior.py` (8 tests across CPU & CUDA): coupled DP bound + `B=0` vs `B=64` exact block-max equivalence on flank + interior dinuc (`0` unscored reads), `fit_joint_end7_comp_flank_table(..., real_interior_dinuc16=...)` convergence, `classify_censat_bed_name` + `build_chm13_satellite_pool` + exact pool-row-max acceptance, `load_ucsc_cpg_islands` (UCSC & BED) + `0.50×` CGI NDR depletion under `B=0` and `B=64`, and `FragmentomicsProfile` M2.3 `.save()`/`.load()` round-trip.
- **M2.3 commits on `feat/v26-calibration`** (after M2 `0494e4a`):
  1. `26f18a4` — `feat(m2.3-speed): GPU exact integer feature counts, zero-disk CUDA fast features, GPU IPF & parity gate`
  2. `385140a` — `feat(m2.3a): mononucleotide flank factor, coupled DP, and exact precomputed block-max proposal`
  3. `2c02473` — `feat(m2.3bc): T2T-CHM13 satellite pool builder, UCSC CGI loader, 15-DOF interior dinuc IPF & CPU+CUDA tests`
  4. *(this commit)* — `docs(v2.6-m2.3): add M2.3 summary, CAL_30 exit evals, top-10 residuals, and 5-fold OOF check`

**Stopped at M2.3 per plan. M3 (latents / dispersion) has not been started and `DEV_V26`/`EVAL_V26` have not been touched.**

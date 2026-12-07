# `v2.6` Milestone M0 — Attribution Report (`CAL_30` Only)

> [!IMPORTANT]
> **Blinding & Governance**: All analyses below compare synthetic outputs strictly against **`CAL_30` (`n = 30`; `15 F + 15 M`)**. Zero reads, features, or metadata were read from `EVAL_V26`, `DEV_V26`, or spent `EVAL_97`/`EVAL_100`. Every AUC reported uses **`n = 100` synthetic samples** (`2M` reads each). `PRJNA400134` remains internal / research-only. Machine-readable data: `docs/v26/m0_attribution.json`.

---

## M0.1 — FASTQ-Level Fast Feature Path Validation vs BAM Extractor (`step6` L284–444)

Implemented in `cfdna_gen/fast_features.py` (`extract_features_from_fastq`, `extract_features_from_rendered`) plus `FastCfDNAEngine.generate_fast_features` (bit-for-bit verified against `generate_fastq` -> `extract_features_from_fastq` in `tests/test_fast_features.py`).

### Exactness Proof (`stride = 1`, `500,000` reads, zero tail truncation)
On a `bwa-mem2.avx2`-aligned synthetic sample where every primary read is included (`stride = 1`), FASTQ-level 862-feature extraction matches `step6`'s BAM extractor **bit-for-bit across all 7 blocks**:
- **`end4`, `end_dinuc`, `kmer4`, `gc_hist`, `posbase`, `misc`, `full862`**: **`Pearson r = 1.000000000000`**, **`max_abs_diff = 0.000e+00`**.

### 10-Sample Validation (`n = 10`, `2,000,000` reads/sample, `cal_nextseq30_v25`, `bwa-mem2.avx2`)
Comparing unsorted FASTQ striding (full-genome uniform coverage) vs verbatim `step6_promote_v25.py` L284–444 (`stride = total // 510_000`, stop at `500k` reads):

| Block (`d`) | Pooled Pearson `r` | Mean Per-Sample `r` | Panel-Mean `r` | Max Abs Diff (any sample/dim) | Max Panel-Mean Abs Diff |
|---|---:|---:|---:|---:|---:|
| `end4` (`256`) | `0.999312` | `0.999311` | `0.999758` | `0.001172` | `0.000599` |
| `end_dinuc` (`96`) | `0.999707` | `0.999710` | `0.999800` | `0.005642` | `0.003730` |
| `kmer4` (`256`) | `0.999867` | `0.999867` | `0.999892` | `0.000220` | `0.000107` |
| `gc_hist` (`51`) | `0.999796` | `0.999797` | `0.999847` | `0.002122` | `0.001220` |
| `posbase` (`200`) | `0.999773` | `0.999776` | `0.999865` | `0.006038` | `0.004578` |
| `misc` (`3`) | `0.993292` | `0.993805` | `0.994075` | `0.003226` | `0.002425` |
| **`full862` (`862`)** | **`0.999977`** | **`0.999977`** | **`0.999984`** | **`0.006038`** | **`0.004578`** |

> [!WARNING]
> **Extractor Bug Discovered (`step6` BAM tail truncation)**: Because `step6` L328 uses floor division `stride = total // 510_000` with a hard `500,000`-read stop on coordinate-sorted BAMs:
> - At `2M` reads (`stride = 3`), `step6` stops at read `1.5M / 2.0M`, dropping the last **25%** of the BAM (`chr15..22, X, Y, KI/GL, unmapped`), explaining 100% of the `0.001–0.006` residual above (`r = 1.000000000000` at `stride = 1`).
> - Even on `CAL_30`'s real BAMs (`8M–26M` reads), `step6` stopped at **`92.1%–98.0%`** (median **`95.4%`**; `26/30` stopped on `chrX`, `2/30` on `chrY`, `2/30` on `chr9`), systematically excluding `KI/GL` and `unmapped` reads! Re-extracting `CAL_30` with a non-truncating ceil stride (`ceil(total / 500_000)`) shifts `CAL_30` `kmer4` by `med |d| = 0.349` (`max |d| = 2.208`), `gc_hist` by `max |d| = 1.709`, and `end4` by `max |d| = 1.035`.
> - `cfdna_gen/fast_features.py` therefore uses **ceil stride** (`ceil(N / max_reads)`) for zero tail truncation, and M0.2 / M1 score against the untruncated full-BAM `CAL_30` feature matrix (`feat862_gw`) while also recording legacy `step6`-cache scores in `m0_attribution.json`.

---

## M0.2 — 5-Rung Ablation Ladder (`100` Synth × `2M` Reads per Rung vs `CAL_30`)

5-fold stratified CV (`LR C=1.0` with `StandardScaler`; `RF n_estimators=300, max_depth=6`, `seed=2600`), pooled Cohen's `|d|`, and `SD_synth / SD_CAL30` (`sdR`) against untruncated genome-wide `CAL_30` (`n = 30`):

### Attribution Table (Headline: vs Untruncated Full-BAM `CAL_30`)

| Rung | Block | LR AUC | RF AUC | Median `\|d\|` | Max `\|d\|` | Median `sdR` |
|---|---|---:|---:|---:|---:|---:|
| **Rung 1** — Dosage proposal only | `end4` | `1.0000` | `1.0000` | `6.2889` | `46.1884` | `0.2192` |
| *(no theta, errors, pools, latents)* | `end_dinuc` | `1.0000` | `1.0000` | `10.4906` | `43.5981` | `0.1682` |
| | `kmer4` | `1.0000` | `1.0000` | `3.8363` | `17.8147` | `0.1982` |
| | `gc_hist` | `1.0000` | `1.0000` | `2.2107` | `10.2937` | `0.2305` |
| | `posbase` | `1.0000` | `1.0000` | `2.4380` | `33.4803` | `0.2474` |
| | `full862` | `1.0000` | `1.0000` | `4.3211` | `46.1884` | `0.2177` |
| **Rung 2** — `+ v2.5 theta` | `end4` | `1.0000` | `1.0000` | `0.8669` | `5.9485` | `0.1938` |
| *(no errors, pools, latents)* | `end_dinuc` | `1.0000` | `1.0000` | `1.1273` | `5.8912` | `0.1630` |
| | `kmer4` | `1.0000` | `1.0000` | `1.8667` | `15.8528` | `0.1983` |
| | `gc_hist` | `1.0000` | `1.0000` | `2.2538` | `8.7302` | `0.2305` |
| | `posbase` | `1.0000` | `1.0000` | `1.5109` | `3.3431` | `0.2552` |
| | `full862` | `1.0000` | `1.0000` | `1.3511` | `15.8528` | `0.2083` |
| **Rung 3** — `+ errors` | `end4` | `1.0000` | `1.0000` | `0.7551` | `5.2031` | `0.1957` |
| *(SNPs, indels, soft-clip, Q-errors)* | `end_dinuc` | `0.9997` | `1.0000` | `1.0119` | `4.5622` | `0.1622` |
| | `kmer4` | `1.0000` | `1.0000` | `1.9559` | `12.3654` | `0.1987` |
| | `gc_hist` | `1.0000` | `1.0000` | `1.9340` | `8.1665` | `0.2223` |
| | `posbase` | `1.0000` | `1.0000` | `1.3379` | `2.9484` | `0.2569` |
| | `full862` | `1.0000` | `1.0000` | `1.1985` | `15.0328` | `0.2089` |
| **Rung 4** — `+ pools, unmapped, poly-G` | `end4` | `0.9967` | `1.0000` | `0.4341` | `2.1063` | `0.2128` |
| *(nominal v2.5, latents OFF)* | `end_dinuc` | `1.0000` | `1.0000` | `0.5472` | `1.9598` | `0.1722` |
| | `kmer4` | `1.0000` | `1.0000` | `1.2054` | `4.3383` | `0.2134` |
| | `gc_hist` | `1.0000` | `1.0000` | `1.2328` | `7.1609` | `0.2243` |
| | `posbase` | `1.0000` | `1.0000` | `1.1683` | `2.8576` | `0.2767` |
| | `full862` | `1.0000` | `1.0000` | `0.7850` | `7.1609` | `0.2242` |
| **Rung 5** — `+ latents (full v2.5)` | `end4` | `1.0000` | `0.9597` | `0.2788` | `1.4993` | `0.8012` |
| *(all v2.5 latents ON)* | `end_dinuc` | `1.0000` | `0.9117` | `0.3919` | `1.3926` | `0.8070` |
| | `kmer4` | `1.0000` | `0.9990` | `0.8303` | `3.5352` | `0.7883` |
| | `gc_hist` | `1.0000` | `1.0000` | `0.9091` | `5.2972` | `0.8256` |
| | `posbase` | `1.0000` | `0.9700` | `0.8457` | `2.1928` | `0.8164` |
| | `full862` | `1.0000` | `1.0000` | `0.5715` | `5.2972` | `0.8064` |

*(For completeness, against legacy truncated `step6` `CAL_30` cache at Rung 5: `end4` LR `0.995` / RF `0.971` / `med|d|=0.256`, `end_dinuc` LR `0.990` / RF `0.880` / `0.374`, `kmer4` LR `1.000` / RF `0.940` / `0.652`, `gc_hist` LR `1.000` / RF `1.000` / `0.752`, `posbase` LR `1.000` / RF `0.942` / `0.654`, `full862` LR `1.000` / RF `0.999` / `0.480`.)*

### Key Attribution Findings
1. **End bias (`end4`, `end_dinuc`)**: `v2.5` `theta` (fit on uniform windows with fixed `+166` offset and sampled under the `0.9995` quantile cap) still leaves `end4` `med |d| = 0.87` and `end_dinuc` `1.13` at Rung 2, and `0.43` / `0.55` at Rung 4 (`0.28` / `0.39` at Rung 5). Notably, `e2` on `cal_nextseq30_v25` has `q9995 = 2.58` vs true `max = 3.66` (`1.08` nats = `2.95×` tail clipping).
2. **Bulk composition (`kmer4`, `gc_hist`, `posbase`)**: Largest residual bias at full `v2.5` (`med |d| = 0.83–0.91`, `max |d| = 2.19–5.30`), driven by proposal-vs-generation base-measure mismatch, `v2.5` closed-loop compensation against `~6.5%` pools/unmapped reads (compare Rung 2 `kmer4 = 1.87` -> Rung 4 `1.21`), and `step6` tail truncation during `v2.5` fitting.
3. **Dispersion (`sdR`)**: Rungs 1–4 sit at pure 500k Monte Carlo noise (`sdR = 0.16–0.28`); Rung 5 latents lift `sdR` to `0.79–0.83` (~18–20% under-dispersed across all blocks), while LR stays `1.000` across every block due to persistent mean + covariance mismatch.

---

## M0.3 — Male `CAL_30` `chrY` Fetal-Read Yield (`15 M` vs `15 F` Controls)

| Filter (`CAL_30`, `15 M` vs `15 F`) | Male Median (Sum / 15) | Female Bg Median | Est. Fetal Purity | Net Fetal / Male Median (Pool 15) | Pooled Reads / 4-mer | Pooled Reads / 6-mer |
|---|---:|---:|---:|---:|---:|---:|
| `chrY` all primary | `31,312` (`500,944`) | `27,864` | `19.2%` | `6,108` (`97,011`) | `378.9` | `23.68` |
| Non-PAR `MAPQ ≥ 1` | `6,983` (`118,522`) | `5,913` | `29.8%` | `2,465` (`35,343`) | `138.1` | `8.63` |
| Non-PAR `MAPQ ≥ 20` | `3,446` (`54,087`) | `1,527` | `59.6%` | `2,206` (`32,258`) | `126.0` | `7.88` |
| Non-PAR `MAPQ ≥ 30` dedup | `2,683` (`39,550`) | `707` | `72.7%` | `1,964` (`28,749`) | `112.3` | `7.02` |
| Non-PAR `MAPQ ≥ 60` dedup | `1,938` (`27,963`) | `232` | `87.4%` | `1,698` (`24,437`) | `95.5` | `5.97` |
| Non-PAR `MAPQ ≥ 30` dedup + zero-F 10 kb mask (`5,122` bins) | `1,054` (`16,355`) | `4.0` *(split-half holdout)* | **`99.2%`** | `~1,050` (`16,355`) | `63.9` | `3.99` |
| Non-PAR `MAPQ ≥ 60` dedup + zero-F 10 kb mask (`5,294` bins) | `1,010` (`15,321`) | `4.0` *(split-half holdout)* | **`99.4%`** | `~1,006` (`15,321`) | `59.8` | `3.74` |

**Implication for a fetal end prior**: Across `15` male `CAL_30` samples, high-purity (`99.2%–99.4%`) female-masked MSY yields **`~1,010–1,054` fetal reads/sample (`~15.3k–16.4k` pooled)** — sufficient for a regularized 1st/2nd-order or shrinkage 4-mer fetal end shift (`~60–64` reads per 4-mer), **insufficient for an unregularized 4,096-entry 6-mer fetal end table (`~3.7–4.0` reads per 6-mer)**.

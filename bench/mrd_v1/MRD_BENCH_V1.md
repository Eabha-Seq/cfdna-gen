# MRD Bench v1 — Deterministic Synthetic Oncology ctDNA / MRD Duplex UMI Benchmark

**Benchmark Version:** `1.0.0` | **Schema:** `cfdna.bench.mrd.results.v1` | **Run Mode:** `smoke` | **Evaluated (UTC):** `2026-12-18T12:53:02Z`

> **Research Use Only — In-Silico Synthetic Benchmark:** All samples in MRD Bench v1 are synthetically generated in silico using `cfdna-gen` (`FastCfDNAEngine+OncologyDuplexMRD`) on commercially clean ClinVar / TCGA MC3 / SEQC2 panels (zero COSMIC data). This benchmark evaluates computational duplex MRD callers and is NOT a clinical diagnostic study.

> **Smoke / Pre-Generation Notice (`smoke`):** Smoke mode evaluates reduced molecule depth on a compact panel-aligned synthetic reference for fast deterministic local verification. Run `--mode full` against GRCh38 primary assembly for clinical-depth numbers.

## 1. Executive Summary

- **Samples & Arms:** 12 blinded samples (`MB1-0001`..`MB1-0012`) across 6 arms (`neg_clean`, `neg_chip_confounder`, `mrd_vaf_100` -> `mrd_vaf_001`).
- **Duplex UMI Architecture:** Inline paired duplex tags (`4M2S+T`, `fgbio GroupReadsByUmi --strategy=Paired` compatible) with pre-PCR 8-oxoG (`G>T`/`C>A`) & end-enriched cytosine deamination (`C>T`/`G>A`) damage floor.
- **Zero Label-Leakage Audit:** PASS (12/12 samples; blinded dir clean: `True`).
- **Dual SHA-256 Checksums:** PASS (60/60 dual SHA-256 digests).
- **Byte-Exact Determinism:** PASS (`byte_identical=True` on `MB1-0001`).

## 2. Methodology & Commercially Clean Panel Provenance

| Parameter | Locked Value |
|---|---|
| Engine | `FastCfDNAEngine+OncologyDuplexMRD` (`cfdna-gen` `2.7.0`) |
| Panel BED (50 genes) | `config/oncology/mrd_panel_50g_grch38.bed` (ClinVar / TCGA MC3 / SEQC2 — **zero COSMIC**) |
| Somatic Variant Catalog | `config/oncology/mrd_somatic_variants_grch38.tsv.gz` (SNVs + 1-30 bp indels) |
| CHIP Confounder Catalog | `config/oncology/chip_confounders_grch38.yaml` (DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2) |
| Sequencer / UMI Structure | `novaseq_pe150_duplex_umi` (150 bp PE, `4M2S+T`) |
| Molecules / Sample | 18,000 unique dsDNA molecules |
| Plan RNG Seed | `20261218` |

## 3. Caller Performance Across VAF Sweep (`1.0% -> 0.01%`)

### 3.1 `duplex_consensus_baseline` (`1.0.0`, status: `completed`)

- **Overall Sample Specificity:** 100.0% [39.8%, 100.0%] (`neg_clean`: 100.0% [15.8%, 100.0%])
- **Overall Sample Sensitivity:** 100.0% [63.1%, 100.0%]
- **Overall Variant Sensitivity (present molecules):** 84.8% [68.1%, 94.9%] (vs. all arm target loci: 43.8% [31.4%, 56.7%])
- **CHIP Confounder False-Positive Rate (`neg_chip_confounder`):** sample-level 0.0% [0.0%, 84.2%], variant-level 0.0% [0.0%, 26.5%] (rejected: 10 canonical CHIP gene + 2 hematopoietic-length TP53).

| Arm | Target VAF | N | Sample Accuracy (95% CI) | Variant Sens. (Present) | Variant Sens. (All Loci) | CHIP / Clean FP |
|---|---:|---:|---:|---:|---:|---:|
| `neg_clean` | 0.00% | 2 | 100.0% [15.8%, 100.0%] | N/A | N/A | FP=0 |
| `neg_chip_confounder` | 0.00% | 2 | 100.0% [15.8%, 100.0%] | N/A | N/A | 0/12 (0.0%) |
| `mrd_vaf_100` | 1.00% | 2 | 100.0% [15.8%, 100.0%] | 100.0% [79.4%, 100.0%] | 100.0% [79.4%, 100.0%] | N/A |
| `mrd_vaf_010` | 0.10% | 2 | 100.0% [15.8%, 100.0%] | 60.0% [26.2%, 87.8%] | 37.5% [15.2%, 64.6%] | N/A |
| `mrd_vaf_005` | 0.05% | 2 | 100.0% [15.8%, 100.0%] | 80.0% [28.4%, 99.5%] | 25.0% [7.3%, 52.4%] | N/A |
| `mrd_vaf_001` | 0.01% | 2 | 100.0% [15.8%, 100.0%] | 100.0% [15.8%, 100.0%] | 12.5% [1.6%, 38.3%] | N/A |

#### Background Error Floor (`duplex_consensus_baseline`: Raw vs. SSCS vs. DCS)

| Consensus Tier | Mismatches | Evaluated Bases | Error Rate | Suppression vs. Raw |
|---|---:|---:|---:|---:|
| Raw Reads (uncollapsed) | 27,420 | 20,217,084 | 1.36e-03 | 1.0x |
| SSCS (Single-Strand Consensus) | 18,021 | 56,502,307 | 3.19e-04 | 4.3x |
| DCS (True Duplex Consensus) | 83 | 20,302,067 | 4.09e-06 | 331.75x |

- **Pre-PCR 8-oxoG (`G>T`/`C>A`):** SSCS `3.66e-04` -> DCS `1.62e-06`
- **Pre-PCR End-Repair Deamination (`C>T`/`G>A`):** SSCS end (`<5 bp`) `1.53e-03` vs. SSCS interior `2.61e-04` (5.9x end enrichment) -> DCS end `5.74e-06`

### 3.2 `fgbio_mutect2` (`fgbio+mutect2`, status: `unavailable`)

- Missing container binaries: bwa, samtools, fgbio, gatk.
- No reference FASTA path provided for bwa/fgbio/Mutect2.

## 4. Fragment-Length Separation (Tumor ctDNA vs. CHIP vs. Normal)

| Contributor | Mean Fragment Length (bp) | Frac < 150 bp | Biophysical Role |
|---|---:|---:|---|
| `normal_hematopoietic` | 171.16 ± 0.17 | 15.5% | Wild-type mono-nucleosomal (~167 bp peak) |
| `tumor_ctdna` | 146.48 ± 7.85 | 62.5% | Shortened somatic ctDNA (~145 bp peak) |
| `chip_hematopoietic` | 170.30 ± 0.78 | 17.4% | Clonal hematopoiesis confounder (~167 bp, NOT shortened) |

- **Tumor vs. Normal Shortening:** `24.68 bp`
- **Tumor vs. CHIP Shortening:** `23.82 bp`
- **CHIP vs. Normal Delta:** `-0.86 bp` (confirms CHIP matches hematopoietic length)

## 5. Dual SHA-256 Artifact Checksums

| Sample ID | Arm | R1 .gz SHA-256 | R2 .gz SHA-256 | R1 Content SHA-256 | R2 Content SHA-256 |
|---|---|---|---|---|---|
| `MB1-0001` | `neg_clean` | `acde6e09a671a070…` | `09dfef9b5808b66e…` | `ab692a5a922cb8ed…` | `d34256cec2c4f340…` |
| `MB1-0002` | `mrd_vaf_001` | `8810f9322833c78f…` | `8b3325f80a79fd20…` | `d8560daa53a9729e…` | `6e32343f56f9236c…` |
| `MB1-0003` | `mrd_vaf_100` | `d80297e78aa4ea22…` | `db5831cb64a2344a…` | `2026fc4123283706…` | `657090cd63f27977…` |
| `MB1-0004` | `mrd_vaf_010` | `c5afa96f5d6ffc6c…` | `ee257351674dc87d…` | `10fddbbf12c75318…` | `5dafe59a76b06108…` |
| `MB1-0005` | `neg_chip_confounder` | `41830da29bde9f07…` | `8b8ce4f245752dc6…` | `9431c59dcc1ac4fb…` | `51a3f5e0f49c9bcc…` |
| `MB1-0006` | `neg_chip_confounder` | `072b15d477b38c12…` | `940cabe50bc81b4c…` | `362597e791b5e451…` | `51ee25cfc9acca63…` |
| `MB1-0007` | `mrd_vaf_001` | `e8e00b659546c5f8…` | `3d81c95551092962…` | `56789526239a0745…` | `f59e2af6f2ed4153…` |
| `MB1-0008` | `mrd_vaf_005` | `5e484ada87d7593f…` | `91525b6a0f4b33cb…` | `0b0edb0633988c29…` | `16aeb0d6d9dce864…` |
| `MB1-0009` | `mrd_vaf_100` | `75e15ffd77f46a3c…` | `fae780eb3cbd4883…` | `50ff1653c422e505…` | `871da9fca1bdee04…` |
| `MB1-0010` | `mrd_vaf_005` | `87d9a1c454f2c9e4…` | `e56e93e9d4f7ad5c…` | `358e2966a064b700…` | `73421f1990dddce3…` |
| `MB1-0011` | `neg_clean` | `e33ad097e9f4d6d8…` | `5e8a8d7e2a712f6b…` | `bbb39bdcbc492444…` | `2db63c08916ae037…` |
| `MB1-0012` | `mrd_vaf_010` | `1cda1bbe49e1964a…` | `43eab2fdcee44d53…` | `8cdd28452077cbd0…` | `144cde6828263f13…` |

## 6. Reproduction

```bash
python -m bench.mrd_v1.run_bench all --mode smoke --out-dir bench/mrd_v1/smoke_out --check-determinism
```

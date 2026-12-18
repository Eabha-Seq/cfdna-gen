# MRD Bench v1 — Deterministic Synthetic Oncology ctDNA / MRD Duplex UMI Benchmark

**Benchmark Version:** `1.0.0` | **Schema:** `cfdna.bench.mrd.results.v1` | **Run Mode:** `full` | **Evaluated (UTC):** `2026-12-18T16:27:08Z`

> **Research Use Only — In-Silico Synthetic Benchmark:** All samples in MRD Bench v1 are synthetically generated in silico using `cfdna-gen` (`FastCfDNAEngine+OncologyDuplexMRD`) on commercially clean ClinVar / TCGA MC3 / SEQC2 panels (zero COSMIC data). This benchmark evaluates computational duplex MRD callers and is NOT a clinical diagnostic study.

## 1. Executive Summary

- **Samples & Arms:** 30 blinded samples (`MB1-0001`..`MB1-0030`) across 6 arms (`neg_clean`, `neg_chip_confounder`, `mrd_vaf_100` -> `mrd_vaf_001`).
- **Duplex UMI Architecture:** Inline paired duplex tags (`4M2S+T`, `fgbio GroupReadsByUmi --strategy=Paired` compatible) with pre-PCR 8-oxoG (`G>T`/`C>A`) & end-enriched cytosine deamination (`C>T`/`G>A`) damage floor.
- **Zero Label-Leakage Audit:** PASS (30/30 samples; blinded dir clean: `True`).
- **Dual SHA-256 Checksums:** PASS (150/150 dual SHA-256 digests).
- **Byte-Exact Determinism:** PASS (`byte_identical=True` on `MB1-0001`).

## 2. Methodology & Commercially Clean Panel Provenance

| Parameter | Locked Value |
|---|---|
| Engine | `FastCfDNAEngine+OncologyDuplexMRD` (`cfdna-gen` `2.7.0`) |
| Panel BED (50 genes) | `config/oncology/mrd_panel_50g_grch38.bed` (ClinVar / TCGA MC3 / SEQC2 — **zero COSMIC**) |
| Somatic Variant Catalog | `config/oncology/mrd_somatic_variants_grch38.tsv.gz` (SNVs + 1-30 bp indels) |
| CHIP Confounder Catalog | `config/oncology/chip_confounders_grch38.yaml` (DNMT3A, TET2, ASXL1, PPM1D, TP53, JAK2) |
| Sequencer / UMI Structure | `novaseq_pe150_duplex_umi` (150 bp PE, `4M2S+T`) |
| Molecules / Sample | 250,000 unique dsDNA molecules |
| Plan RNG Seed | `20261218` |

## 3. Caller Performance Across VAF Sweep (`1.0% -> 0.01%`)

### 3.1 `duplex_consensus_baseline` (`1.0.0`, status: `completed`)

- **Overall Sample Specificity:** 100.0% [69.2%, 100.0%] (`neg_clean`: 100.0% [47.8%, 100.0%])
- **Overall Sample Sensitivity:** 100.0% [83.2%, 100.0%]
- **Overall Variant Sensitivity (present molecules):** 72.6% [67.6%, 77.2%] (vs. all arm target loci: 60.0% [55.1%, 64.7%])
- **CHIP Confounder False-Positive Rate (`neg_chip_confounder`):** sample-level 0.0% [0.0%, 52.2%], variant-level 0.0% [0.0%, 8.8%] (rejected: 35 canonical CHIP gene + 0 hematopoietic-length TP53).

| Arm | Target VAF | N | Sample Accuracy (95% CI) | Variant Sens. (Present) | Variant Sens. (All Loci) | CHIP / Clean FP |
|---|---:|---:|---:|---:|---:|---:|
| `neg_clean` | 0.00% | 5 | 100.0% [47.8%, 100.0%] | N/A | N/A | FP=0 |
| `neg_chip_confounder` | 0.00% | 5 | 100.0% [47.8%, 100.0%] | N/A | N/A | 0/40 (0.0%) |
| `mrd_vaf_100` | 1.00% | 5 | 100.0% [47.8%, 100.0%] | 90.5% [83.2%, 95.3%] | 90.5% [83.2%, 95.3%] | N/A |
| `mrd_vaf_010` | 0.10% | 5 | 100.0% [47.8%, 100.0%] | 77.1% [67.9%, 84.8%] | 77.1% [67.9%, 84.8%] | N/A |
| `mrd_vaf_005` | 0.05% | 5 | 100.0% [47.8%, 100.0%] | 55.8% [45.7%, 65.5%] | 55.2% [45.2%, 65.0%] | N/A |
| `mrd_vaf_001` | 0.01% | 5 | 100.0% [47.8%, 100.0%] | 54.5% [36.4%, 71.9%] | 17.1% [10.5%, 25.7%] | N/A |

#### Background Error Floor (`duplex_consensus_baseline`: Raw vs. SSCS vs. DCS)

| Consensus Tier | Mismatches | Evaluated Bases | Error Rate | Suppression vs. Raw |
|---|---:|---:|---:|---:|
| Raw Reads (uncollapsed) | 68,471 | 50,970,517 | 1.34e-03 | 1.0x |
| SSCS (Single-Strand Consensus) | 671,780 | 1,913,854,478 | 3.51e-04 | 3.8x |
| DCS (True Duplex Consensus) | 2,496 | 687,706,043 | 3.63e-06 | 370.12x |

- **Pre-PCR 8-oxoG (`G>T`/`C>A`):** SSCS `3.62e-04` -> DCS `1.15e-06`
- **Pre-PCR End-Repair Deamination (`C>T`/`G>A`):** SSCS end (`<5 bp`) `1.58e-03` vs. SSCS interior `2.75e-04` (5.8x end enrichment) -> DCS end `3.24e-06`

## 4. Fragment-Length Separation (Tumor ctDNA vs. CHIP vs. Normal)

| Contributor | Mean Fragment Length (bp) | Frac < 150 bp | Biophysical Role |
|---|---:|---:|---|
| `normal_hematopoietic` | 171.20 ± 0.05 | 15.5% | Wild-type mono-nucleosomal (~167 bp peak) |
| `tumor_ctdna` | 147.11 ± 2.59 | 59.7% | Shortened somatic ctDNA (~145 bp peak) |
| `chip_hematopoietic` | 171.28 ± 0.13 | 15.5% | Clonal hematopoiesis confounder (~167 bp, NOT shortened) |

- **Tumor vs. Normal Shortening:** `24.09 bp`
- **Tumor vs. CHIP Shortening:** `24.17 bp`
- **CHIP vs. Normal Delta:** `0.08 bp` (confirms CHIP matches hematopoietic length)

## 5. Dual SHA-256 Artifact Checksums

| Sample ID | Arm | R1 .gz SHA-256 | R2 .gz SHA-256 | R1 Content SHA-256 | R2 Content SHA-256 |
|---|---|---|---|---|---|
| `MB1-0001` | `mrd_vaf_100` | `fdbe96f2246d1bfc…` | `10e97c141592f0e8…` | `947d6d33eeaaa8ec…` | `5aca39795316caaa…` |
| `MB1-0002` | `mrd_vaf_005` | `acfe1f75d5d966e1…` | `5218a7e5494d7b2f…` | `ed055a009d1230a3…` | `fcdadb2a4f1aa625…` |
| `MB1-0003` | `mrd_vaf_005` | `a24dba3827339796…` | `1bda498deee8f993…` | `40dbce8fc2a65b62…` | `1c46e1e444f862d3…` |
| `MB1-0004` | `neg_chip_confounder` | `442cfcd8c7e03665…` | `5ea3d40bcc884902…` | `7c8ea0c8c1c8ac62…` | `f7cfef1e5c7f5ae6…` |
| `MB1-0005` | `neg_chip_confounder` | `31524b95316e52b4…` | `69dd9ea2bcf99545…` | `855329ef44d9def7…` | `317c5816724f6901…` |
| `MB1-0006` | `mrd_vaf_010` | `d93851ab1b0c0aed…` | `cf2251d747ffa047…` | `18e9e8c9a1b1faf2…` | `58b2f7c9ad6ddaa4…` |
| `MB1-0007` | `neg_chip_confounder` | `08868abf92906390…` | `8973eafd72a4a038…` | `9984a9ce1290b987…` | `f6014a7e897d4998…` |
| `MB1-0008` | `mrd_vaf_100` | `f85fcb54f922da85…` | `7fb75bd08edf268f…` | `1f005fa329856317…` | `d3192357cd673f1b…` |
| `MB1-0009` | `mrd_vaf_005` | `fcf843087cff8f04…` | `299c170283263bfa…` | `52c9adad777c614e…` | `30e5b1493467e2b6…` |
| `MB1-0010` | `mrd_vaf_010` | `9b12f9bfcd5cf9aa…` | `4736fdcc0efc686b…` | `1d0bbd4d6640857d…` | `701aa3c2b83469f1…` |
| `MB1-0011` | `neg_clean` | `4591dc8cf61e8afd…` | `a1c415277bce0356…` | `aa0143855ce67d6e…` | `ed2c52fe7279771f…` |
| `MB1-0012` | `mrd_vaf_001` | `65dad3337246deb8…` | `6e3e0af70152a1de…` | `dc664fd65686107f…` | `d09563c843a96c63…` |
| `MB1-0013` | `mrd_vaf_001` | `8b777bf2e5a0d3a8…` | `34c567acfd1958ea…` | `e53a386a938a3b39…` | `ef5c6326aae6b048…` |
| `MB1-0014` | `neg_clean` | `6558f34294b5967c…` | `22ba8e37869f187a…` | `208c53e19655f2cd…` | `92a6b6bef9475bb0…` |
| `MB1-0015` | `mrd_vaf_010` | `2afdf1c6c9b6b89b…` | `23cb08159ae91cef…` | `6b81bbc3ffcd25bd…` | `572b08a5d0e52563…` |
| `MB1-0016` | `mrd_vaf_100` | `d1b63612f81d8c75…` | `bf42d8bb069682ef…` | `7d899ccb49188bc2…` | `1c93084e9ed84e11…` |
| `MB1-0017` | `mrd_vaf_010` | `c857546560f2964b…` | `3c530984a0bb4bef…` | `6ca1006a1c879f62…` | `b4cd202bd8fc590a…` |
| `MB1-0018` | `mrd_vaf_001` | `a6bdf3140cc20bb3…` | `0b131fbaa06af84c…` | `1886f7b2d5d8ae74…` | `98f8d5a43c579802…` |
| `MB1-0019` | `mrd_vaf_005` | `3f2cc4c3de4bfa9b…` | `99748670355a20b5…` | `3ce895030a93e7cd…` | `4d50b9beb62f36c3…` |
| `MB1-0020` | `neg_clean` | `5062178afce70144…` | `9316722f845d8018…` | `50f608d7b614dee5…` | `8d7c1e0278734811…` |
| `MB1-0021` | `mrd_vaf_005` | `36b23f0d171f4bd5…` | `1d9ff1483361d7a9…` | `b5e0eeb45d46588b…` | `6a794b89c32847e3…` |
| `MB1-0022` | `mrd_vaf_100` | `2ea5a2c9d39906d9…` | `60c9a3c702d422c8…` | `32972eec2b168e78…` | `918466d7f348b756…` |
| `MB1-0023` | `neg_chip_confounder` | `068b4f3e0eb2fefd…` | `8d004ce4a0bfae13…` | `b4a924b4a3599cc8…` | `3285db948fd2ab97…` |
| `MB1-0024` | `neg_clean` | `bc0c3a79641a4ed1…` | `2c92ca2f58bf6b7c…` | `524e66f91af8c881…` | `10c868566afb4524…` |
| `MB1-0025` | `mrd_vaf_001` | `65ee26c8d2a7f78e…` | `ce4e724b43e00c51…` | `b273af50d374684b…` | `b20f6311616ccaef…` |
| `MB1-0026` | `neg_chip_confounder` | `bc28f64a770e6b05…` | `59c82a9cd6268053…` | `d9fcb77f867ba2ee…` | `483f3d987d18f68a…` |
| `MB1-0027` | `mrd_vaf_010` | `3b3ab4b421e2d639…` | `db2b91c1898307a8…` | `ca4cc4dbfe8b0543…` | `75fa6c1e84a5f524…` |
| `MB1-0028` | `mrd_vaf_001` | `9441b74186f50ed3…` | `b78b5fd6b942eb5e…` | `a51571e96794e766…` | `91be9656faed0a00…` |
| `MB1-0029` | `neg_clean` | `5452c70f48e79a50…` | `69d115bcaa5a8d5c…` | `08a59ee96099da2c…` | `75ffa5690cf37f82…` |
| `MB1-0030` | `mrd_vaf_100` | `ea12afe13adeb584…` | `fa704df9926ed80d…` | `2766f49dd81196fd…` | `e967b59255181306…` |

## 6. Reproduction

```bash
python -m bench.mrd_v1.run_bench all --mode full --out-dir bench/mrd_v1/full_run --publish-dir bench/mrd_v1 --backend cuda --callers duplex_consensus_baseline --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa --check-determinism
```

# `cfdna-gen` `v2.6` Pre-Registration Stub — Held-Out Split Lock

> [!IMPORTANT]
> **Pre-Development Git Lock (`2026-12-07T05:59:50Z`)**: Committed to `cfdna-gen` branch `feat/v26-split-lock` **before** any `DEV_V26` downloads, `v2.6` engine changes, calibrations, or analyses begin.
>
> **Strict `EVAL_V26` Seal (Metadata Only)**: **`EVAL_V26` (`n = 100`) is LOCKED and SEALED.** Zero FASTQ downloads, zero alignments, zero feature extraction, and zero data inspection of `EVAL_V26` are permitted until a complete `PREREGISTRATION_V26` (specifying all model changes, pass/fail bars, and comparators) is reviewed, approved, and locked in git. Once unsealed, **`EVAL_V26` allows at most ONE (1) pre-registered promotion attempt**; any subsequent run must be labelled `POST_HOC` and cannot count as a pass.

---

## 1. Locked Split Manifest & Integrity Hash

| Field | Value |
|---|---|
| **Lock Timestamp (UTC)** | `2026-12-07T05:59:50Z` |
| **Manifest File** | `docs/v26/v26_split_manifest.json` |
| **Manifest `sha256`** | `e82ce2e8bcbf5946bcffb852577a1a70b4202a6dbf757963a16ebb1786d949c0` |
| **Source Cohort** | `PRJNA400134` (Illumina NextSeq 500, `SINGLE`, `75 bp`, `≥ 8,000,000` ENA reads) |
| **Excluded Prior Set** | All `170` runs/donors in `docs/v25/selected_170.json` (`sha256`: verified in manifest) |
| **Split Seed & Algorithm** | `seed = 2600` — `numpy.random.default_rng(2600).permutation(185)` over canonically sorted (`run_accession`) remaining eligible runs |
| **`EVAL_V26` (SEALED)** | **`100`** runs — metadata ONLY (no downloads, no features, no inspection) |
| **`DEV_V26` (Active Dev)** | **`60`** runs — the ONLY `v2.6` split permitted to be downloaded and analysed during development |
| **`unused_reserve`** | **`25`** runs — held unassigned / untouched |
| **Total Eligible Pool (`≥ 8M` NextSeq)** | `355` (`170` prior `v2.5` + `100 EVAL_V26` + `60 DEV_V26` + `25 unused_reserve`; `0` overlap on all keys) |

---

## 2. Selection Criteria & `v2.5`-Matched QC Screen Specification

1. **Metadata Selection (Applied to All `3,405` `PRJNA400134` Runs)**:
   - `instrument_model == "NextSeq 500"`, `library_layout == "SINGLE"`, `read_length == 75 bp` (`base_count / read_count == 75.0`), `read_count ≥ 8,000,000`, single valid `.fastq.gz` URL (`355 / 3,405` pass).
   - Strictly disjoint from all `170` runs in `docs/v25/selected_170.json` (`185` remain), verified pairwise via `cfdna_gen.sample_ids.assert_manifest_disjoint` and explicit set checks across `run_accession`, `sample_accession` (`SAMN`), `secondary_sample_accession` (`SRS`), `sample_alias`, and BioSample `individual ID`.
2. **QC & Blind Non-WisecondorX Screen (Same Protocol as `v2.5`)**:
   - **Technical WGS QC**: `bwa-mem2.avx2` against GRCh38 primary assembly, `WisecondorX convert --binsize 5000`, `read_len = 75 bp`, BAM `> 100 MB`, `wx_auto ≥ 4,000,000`.
   - **Independent Non-WisecondorX Aneuploidy Screen**: `100 kb` GRCh38 bins (`MAPQ ≥ 20` primary start-deduplicated counts; callable bins `non_n ≥ 0.90`, `0.30 ≤ GC ≤ 0.62`, median `≥ 50`), degree-3 polynomial GC fit on autosomes excluding `chr13/18/21`, robust MAD Z-scores on `{chr13, chr18, chr21, chrX}` (`chrX` stratified by inferred fetal sex at `y_frac < 0.000509`), primary cutoff `|Z_rob| ≥ 4.0` (with `|Z_rob| ≥ 3.5` sensitivity check).
   - **Application boundary**: Applied **now to `DEV_V26` (`n = 60`) only**. Deferred for **`EVAL_V26` (`n = 100`)** until `EVAL_V26` is unsealed under an approved full `PREREGISTRATION_V26`.

---

## 3. Donor Uniqueness Audit (Metadata Level)

- Across all `3,405` BioProject runs and all `355` eligible `≥ 8M` runs (`170` `v2.5` + `185` `v2.6` pool), ENA Portal metadata and NCBI BioSample XML (`355 / 355` fetched) confirm **1:1:1:1:1 uniqueness** on `run_accession` (`SRR`), BioSample `sample_accession` (`SAMN`), secondary sample (`SRS`), `sample_alias` (`nipt_scisoon_XXXX`), and the Human.1.0 BioSample attribute **`individual ID`** (`ID_X`, `0` missing, `0` duplicates, `0` mismatches against `sample_alias`, `0` overlap with `selected_170.json`).
- **Explicit caveat**: `individual ID` is a 1:1 sequential submission index (`ID_1`..`ID_3405`), `PRJNA400134` has no linked PubMed ID or external subject registry, and SNP/kinship deduplication against `EVAL_V26` is intentionally omitted to preserve the metadata-only seal. Rare unannotated repeat blood draws assigned new sequential IDs at submission time cannot be ruled out purely from SRA metadata.

---

## 4. Prior Cohort Status & Licensing Guardrails

- **`v2.5` `EVAL_97` / `EVAL_100` is SPENT**: Closed after `PREREGISTERED_PROMOTION_ATTEMPT_1` (`0/8` bars, `2026-12-06T22:56Z`; see `docs/v25/V25_STATUS_LOG.md`). Any future run on `v2.5` `EVAL_97`/`EVAL_100` must be labelled `POST_HOC` and used only as a dev reference. No pre-registered `v2.5` thresholds may be altered.
- **Tartu EGA (`85 bp ~0.32×`)**: Remains completely untouched as the final external test cohort.
- **`PRJNA400134` licensing**: Internal / research-only pending commercial license review; not cleared for commercial training or public claims.
- **Branch policy**: Draft and branch only (`feat/v26-split-lock`); do not merge and do not open a PR to `main`.

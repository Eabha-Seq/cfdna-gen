# Transplant Bench v1 — Deterministic Synthetic dd-cfDNA Benchmark

**Benchmark Version:** `1.0.0` | **Schema:** `eabhaseq.transplant_bench.results.v1` | **Run Mode:** `full` | **Evaluated (UTC):** `2026-12-18T14:56:45Z`

> **Research Use Only — In-Silico Synthetic Benchmark:** All samples in Transplant Bench v1 are synthetically generated in silico using `cfdna-gen` (`FastCfDNAEngine`) across a curated 1,000-SNP autosomal panel. This benchmark evaluates donor-free dd-cfDNA estimators and is NOT a clinical diagnostic study or a substitute for clinical validation.

## 1. Executive Summary

- **Cohort:** **60 samples** across 6 clinical dd-cfDNA arms (**50** unrelated-donor sweep `0.00%–3.00%` + **10** `full_sibling` IBD stress-test at `1.00%`).
- **Zero Label-Leakage Audit:** PASS (60/60 passed; blinded directory clean: `True`).
- **Dual SHA-256 Verification:** PASS (300/300 SHA-256 digests matched).
- **Byte-Exact Determinism:** `byte_identical=True` (sample `TB1-0001`, seed `1528188533`).

| Caller | MAE (Unrel) | RMSE (Unrel) | R² (Unrel) | Bias (Unrel) | Sens @0.5% | Spec @0.5% | Sens @1.0% | Spec @1.0% | IBD Rel Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `em_ddcfdna_baseline` | 0.025% | 0.033% | 0.9991 | 0.014% | 93.3% | 100.0% | 80.0% | 100.0% | -24.0% |

## 2. Biological & Capture QC

### 2.1 Recipient vs. Donor Fragmentomics

| Stratum | Samples | Mean (bp) | Median (bp) | Mode Peak (bp) | <150 bp Fraction |
|---|---:|---:|---:|---:|---:|
| Overall | 60 | 170.96 | 169.0 | 168.0 | 15.9% |
| Recipient | 60 | 171.22 | 169.0 | 168.0 | 15.5% |
| Donor (dd-cfDNA) | 50 | 144.07 | 143.0 | 143.0 | 65.3% |

- **Donor Fragment Shortening (Recipient − Donor):** mean = `27.14 bp`, median mode shift = `25.0 bp` (`recipient_peak_in_expected_range=True`, `donor_shorter_than_recipient=True`).
- **Realized vs. Target dd-cfDNA Error:** mean |Δdd| = `0.0000%`, max |Δdd| = `0.0000%`.

### 2.2 Targeted Bait Capture, IBD Genotypes & Technical FASTQ Checks

- **On-Target Capture Rate:** 80.84% (SD 0.05%, range 80.71%–80.95%); SNP-covering rate = 80.84%.
- **Per-Target Depth Uniformity (1,000 SNPs):** mean = `808.4x`, median = `785.1x`, CV = `0.277`, Fold-80 base penalty = `1.310`.
- **Full-Sibling Mendelian IBD Check (`n=10`):** IBD=0 `25.4%` (theory 25.0%), IBD=1 `49.8%` (theory 50.0%), IBD=2 `24.8%` (theory 25.0%).
- **FASTQ Technical Integrity:** read lengths R1 `[150]` / R2 `[150]` (`all_match=True`), mean GC = `43.18%`, mean Phred Q (R1/R2) = `34.24` / `32.37`.

## 3. Caller Performance

### 3.1 `em_ddcfdna_baseline` (`v1.0.0`)

- **Input Source:** `fastq_flanking_21mer_consensus` | **Donor-Free:** `True` | **Evaluated Samples:** `60`
- **Unrelated Calibration (`n=50`):** MAE = `0.025%`, RMSE = `0.033%`, R² = `0.9991`, Bias = `0.014%`.
- **All-Arm Calibration (`n=60`, incl. IBD):** MAE = `0.061%`, RMSE = `0.106%`, R² = `0.9887`, Bias = `-0.029%`.
- **0.50% Clinical Boundary (`>= 0.50%`):** Sensitivity = 93.3% [77.9%, 99.2%], Specificity = 100.0% [83.2%, 100.0%], 0.0% Ctrl Specificity = 100.0% [69.2%, 100.0%].
- **1.00% Rejection Threshold (`>= 1.00%`):** Sensitivity = 80.0% [56.3%, 94.3%], Specificity = 100.0% [88.4%, 100.0%], 0.0% Ctrl Specificity = 100.0% [69.2%, 100.0%].
- **Ultra-Low 0.15% LoD (Profile LRT >= 6.63):** 0.15% Detection = 100.0% [69.2%, 100.0%], 0.00% Control Specificity = 20.0% [2.5%, 55.6%].
- **IBD-Relatedness Bias (`related_ibd_100` full-sibling vs. `rejection_100` unrelated at 1.00%):** Full-Sibling Est = `0.760%` vs. Unrelated Est = `1.010%` (ratio = `0.752`, abs bias = `-0.240%`, rel bias = `-24.0%`, @1.0% sens = `0.0%`).

| Arm ID | Relatedness | Target dd-cfDNA | N | Realized | Estimated (Mean ± SD) | Bias | Mean LRT | Pos @0.5% | Pos @1.0% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `healthy_000` | `unrelated` | 0.00% | 10 | 0.000% | 0.030 ± 0.020% | 0.027% | 54.5 | 0/10 | 0/10 |
| `subclinical_015` | `unrelated` | 0.15% | 10 | 0.150% | 0.170 ± 0.020% | 0.021% | 633.6 | 0/10 | 0/10 |
| `borderline_050` | `unrelated` | 0.50% | 10 | 0.500% | 0.520 ± 0.020% | 0.018% | 2652.8 | 8/10 | 0/10 |
| `rejection_100` | `unrelated` | 1.00% | 10 | 1.000% | 1.010 ± 0.030% | 0.008% | 5913.3 | 10/10 | 6/10 |
| `rejection_300` | `unrelated` | 3.00% | 10 | 3.000% | 2.990 ± 0.050% | -0.006% | 20762.9 | 10/10 | 10/10 |
| `related_ibd_100` | `full_sibling` | 1.00% | 10 | 1.000% | 0.760 ± 0.050% | -0.244% | 3202.9 | 10/10 | 0/10 |

## 4. Reproducibility & Dual SHA-256 Manifest

```bash
python -m bench.transplant_v1.run_bench all --mode full --out-dir bench/transplant_v1/full_run --publish-dir bench/transplant_v1 --backend cuda --reference data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa --check-determinism
```

<details>
<summary>All 60 deterministic sample slots (PLAN_RNG_SEED=20261218)</summary>

| Sample ID | Arm ID | Relatedness | dd-cfDNA | Seed | R1 File SHA-256 | R2 File SHA-256 | R1 Content SHA-256 | R2 Content SHA-256 |
|---|---|---|---:|---:|---|---|---|---|
| `TB1-0001` | `rejection_100` | `unrelated` | 1.00% | `1528188533` | `70e61051417d...` | `a7158bc9db58...` | `ea15fa196407...` | `86ca44386782...` |
| `TB1-0002` | `subclinical_015` | `unrelated` | 0.15% | `602838945` | `5c26ae96fded...` | `e0779c80309c...` | `35dd8621e7d0...` | `647d6504c0e7...` |
| `TB1-0003` | `rejection_100` | `unrelated` | 1.00% | `1094231297` | `79c2bb829b7a...` | `ba25be22fb9e...` | `1c7ae39e476c...` | `4b96cecba1b3...` |
| `TB1-0004` | `subclinical_015` | `unrelated` | 0.15% | `1275094473` | `a2dbe3e18574...` | `67903425d0f5...` | `8cb90647f1f8...` | `3e05de3d8cb5...` |
| `TB1-0005` | `healthy_000` | `unrelated` | 0.00% | `1322064196` | `b6f68c7ef407...` | `8171842239be...` | `a4e395f155c1...` | `1f9a75a24e76...` |
| `TB1-0006` | `subclinical_015` | `unrelated` | 0.15% | `1936360044` | `c9ad2640cdd5...` | `26d7fb3bf955...` | `9467a97d0742...` | `0f0c782fcc0b...` |
| `TB1-0007` | `borderline_050` | `unrelated` | 0.50% | `222487005` | `95166e41ac45...` | `9ee6c17e9100...` | `41a426b1c84e...` | `8d1a571d74d4...` |
| `TB1-0008` | `borderline_050` | `unrelated` | 0.50% | `1739117484` | `a83155ccd6d1...` | `3ff3db7c9c27...` | `16e16e9955e0...` | `95d822e486f2...` |
| `TB1-0009` | `related_ibd_100` | `full_sibling` | 1.00% | `1612594709` | `3af42489cd21...` | `c433bf9693e9...` | `5635f9c5bd9d...` | `52b90cfea4d7...` |
| `TB1-0010` | `healthy_000` | `unrelated` | 0.00% | `1488726273` | `6b1072521425...` | `73d3bc238987...` | `617a81ae4b79...` | `715859623b78...` |
| `TB1-0011` | `related_ibd_100` | `full_sibling` | 1.00% | `1968926176` | `c5b6e9f8bdf0...` | `4d7bc75f45f3...` | `993f8b24c752...` | `e27665570751...` |
| `TB1-0012` | `rejection_300` | `unrelated` | 3.00% | `366387407` | `0e512cb02fda...` | `5d8fef7b83c9...` | `8810e53fa8b1...` | `f6cc1a39ccf6...` |
| `TB1-0013` | `related_ibd_100` | `full_sibling` | 1.00% | `1351211586` | `3224797de80c...` | `325ec20edca4...` | `1a9764fc0eaf...` | `3c72f52d6394...` |
| `TB1-0014` | `healthy_000` | `unrelated` | 0.00% | `2014356636` | `2a9315ac2999...` | `162cab8e5366...` | `3a1e6b12a873...` | `779d1d133852...` |
| `TB1-0015` | `rejection_300` | `unrelated` | 3.00% | `1268678491` | `fb77ec53faa2...` | `8effc0634b57...` | `3608d8b04137...` | `9aa182775a71...` |
| `TB1-0016` | `borderline_050` | `unrelated` | 0.50% | `1577057059` | `08938de92fef...` | `74b65d687c49...` | `50623e902034...` | `a2cfd46e9b44...` |
| `TB1-0017` | `rejection_100` | `unrelated` | 1.00% | `558803925` | `bb2c55cebcb3...` | `caf26a97f375...` | `f43a028c402f...` | `70be7f695ac6...` |
| `TB1-0018` | `borderline_050` | `unrelated` | 0.50% | `1390757858` | `fed88e7d82b8...` | `9077ac6d2d80...` | `9cc4e3669a1b...` | `602a453456b2...` |
| `TB1-0019` | `related_ibd_100` | `full_sibling` | 1.00% | `1548883548` | `1f6de33fa6c3...` | `875e5d4be577...` | `160312fb461d...` | `cc59ba7a45ea...` |
| `TB1-0020` | `borderline_050` | `unrelated` | 0.50% | `1025719485` | `565b722ced29...` | `cc749e169ba0...` | `d2019770c02b...` | `d266552125ac...` |
| `TB1-0021` | `rejection_300` | `unrelated` | 3.00% | `155588898` | `dd24605c1957...` | `97c9c92cc2f0...` | `9890faf591df...` | `a0a01f079f32...` |
| `TB1-0022` | `rejection_100` | `unrelated` | 1.00% | `1814822309` | `419789a0cd63...` | `bf19e62e9026...` | `a503bc1a903d...` | `9d9bef672134...` |
| `TB1-0023` | `rejection_300` | `unrelated` | 3.00% | `1679359533` | `ce4b5f518691...` | `9176bf3711be...` | `75e6c052aff4...` | `095bf78ec71a...` |
| `TB1-0024` | `rejection_300` | `unrelated` | 3.00% | `539757700` | `fe1e63ff8a1f...` | `10ff91280ead...` | `bcd999ae981e...` | `b7be1929d2c8...` |
| `TB1-0025` | `rejection_100` | `unrelated` | 1.00% | `20236779` | `0092f0df33c7...` | `8e07358712f2...` | `22b6c0ebef9f...` | `9e0403f6229a...` |
| `TB1-0026` | `healthy_000` | `unrelated` | 0.00% | `2045387138` | `2eda567dc3a4...` | `a7b67249e48e...` | `1553402ab18c...` | `566163186b78...` |
| `TB1-0027` | `healthy_000` | `unrelated` | 0.00% | `297224290` | `6a6fd96db4fa...` | `afc8b5d2df39...` | `1524fc239391...` | `138a8a171805...` |
| `TB1-0028` | `subclinical_015` | `unrelated` | 0.15% | `803946019` | `d69407f03ee3...` | `5e1bf36656aa...` | `7d335ec292e8...` | `4f2159c40d70...` |
| `TB1-0029` | `rejection_100` | `unrelated` | 1.00% | `1465698106` | `30ad6f7ac938...` | `7ea4cf85fc3c...` | `f461ac6238cc...` | `42d13bd25963...` |
| `TB1-0030` | `rejection_100` | `unrelated` | 1.00% | `1313453627` | `39311f788b61...` | `fb4d1790e79a...` | `f834e3323946...` | `efbd2ed6da3a...` |
| `TB1-0031` | `rejection_300` | `unrelated` | 3.00% | `1227992554` | `69ef4c173589...` | `22ae6a3ccb19...` | `d63776ecb209...` | `964e9e757de9...` |
| `TB1-0032` | `rejection_300` | `unrelated` | 3.00% | `125979759` | `c7a654312149...` | `3759e047630a...` | `63676819dc67...` | `6fc82d03d3e7...` |
| `TB1-0033` | `rejection_300` | `unrelated` | 3.00% | `1688632268` | `b3de4d13ffab...` | `c8a8f2e55443...` | `204e02622b33...` | `fda4c1422fec...` |
| `TB1-0034` | `borderline_050` | `unrelated` | 0.50% | `2012015878` | `7b9d582a67e7...` | `9fc4444cc7fb...` | `eff09d8b834d...` | `ddbe9afdfe44...` |
| `TB1-0035` | `related_ibd_100` | `full_sibling` | 1.00% | `1005442219` | `a75f49a5693c...` | `ed1c8570c3f5...` | `010a774febcc...` | `7809df7bf412...` |
| `TB1-0036` | `subclinical_015` | `unrelated` | 0.15% | `2036955705` | `2e2026fde6fb...` | `b653ba9aae10...` | `754f8a9c982f...` | `96a63f6b4af0...` |
| `TB1-0037` | `subclinical_015` | `unrelated` | 0.15% | `1905806568` | `b20b68922ad4...` | `32916a871c64...` | `220c872db816...` | `788ff0fe44d2...` |
| `TB1-0038` | `related_ibd_100` | `full_sibling` | 1.00% | `1529532587` | `0462884a94f0...` | `459bd5f3e969...` | `2880cb373343...` | `4921a46c4186...` |
| `TB1-0039` | `healthy_000` | `unrelated` | 0.00% | `712126274` | `2f40606e9714...` | `802a48323e1b...` | `b13e1a9a5727...` | `57364d7c9ec2...` |
| `TB1-0040` | `healthy_000` | `unrelated` | 0.00% | `1390641959` | `9819c1dec806...` | `9555d76e66f4...` | `e5ffc3152dc5...` | `7a02b336d9e1...` |
| `TB1-0041` | `rejection_100` | `unrelated` | 1.00% | `547466005` | `baf1e4520444...` | `9fe301c55eca...` | `34e202fa4cd6...` | `130540f9eb42...` |
| `TB1-0042` | `subclinical_015` | `unrelated` | 0.15% | `1503913796` | `2648a57060c4...` | `891d81db0629...` | `ed9b4a524797...` | `e633c88dd049...` |
| `TB1-0043` | `borderline_050` | `unrelated` | 0.50% | `963610895` | `93a064f04d76...` | `998ff2a66556...` | `538595dd8356...` | `16cddaf31afb...` |
| `TB1-0044` | `rejection_100` | `unrelated` | 1.00% | `737388356` | `43c841903779...` | `581d9390a89d...` | `424064a6eb81...` | `1f8e6b8fb698...` |
| `TB1-0045` | `related_ibd_100` | `full_sibling` | 1.00% | `1950652609` | `f7b7e89b4bf2...` | `6387dad7e666...` | `b916f15ace27...` | `e4444088d8c5...` |
| `TB1-0046` | `subclinical_015` | `unrelated` | 0.15% | `531070342` | `54ae8a0cdb34...` | `8071858ac1d8...` | `0c858926136d...` | `0bf2f8b438c0...` |
| `TB1-0047` | `healthy_000` | `unrelated` | 0.00% | `1344914003` | `7aa5e1e67318...` | `8bbe8e6b3326...` | `6fb664d64cc8...` | `a72ce2af357b...` |
| `TB1-0048` | `rejection_300` | `unrelated` | 3.00% | `996816170` | `1a761997ec07...` | `b497aac30bce...` | `3b1c456f0183...` | `3cf9fd67a50a...` |
| `TB1-0049` | `borderline_050` | `unrelated` | 0.50% | `5846472` | `d1abf2858f3f...` | `be80aaeeab22...` | `9386f491a6aa...` | `a4f09e6246e6...` |
| `TB1-0050` | `rejection_300` | `unrelated` | 3.00% | `1298554645` | `e6e0a463a416...` | `dbe6d579ba20...` | `9b74c5629ee7...` | `bff89726c1c5...` |
| `TB1-0051` | `borderline_050` | `unrelated` | 0.50% | `1779659145` | `a63cd10bc1a6...` | `1a9ea54daa9b...` | `52abe4901bd9...` | `39074b9d85e1...` |
| `TB1-0052` | `subclinical_015` | `unrelated` | 0.15% | `2055953632` | `f6f2baa2f80d...` | `2a7b24b80daa...` | `8f4499884767...` | `583c0b005201...` |
| `TB1-0053` | `related_ibd_100` | `full_sibling` | 1.00% | `1665062294` | `b696721faa0f...` | `4d2dbd53d35c...` | `20bb9c0fa790...` | `263d8f068d39...` |
| `TB1-0054` | `healthy_000` | `unrelated` | 0.00% | `1496725755` | `1513c444dfb3...` | `e5d5e18987bf...` | `6f460cb9b5c0...` | `9a614015da67...` |
| `TB1-0055` | `related_ibd_100` | `full_sibling` | 1.00% | `1759191592` | `121d8d3eb41e...` | `16843ba51c1a...` | `5a6ea4c5382d...` | `af322d3a6430...` |
| `TB1-0056` | `subclinical_015` | `unrelated` | 0.15% | `1112461202` | `87b4b3682db4...` | `44cb12088949...` | `a73b8bb1f64e...` | `cca4b525798c...` |
| `TB1-0057` | `rejection_100` | `unrelated` | 1.00% | `745122172` | `4dbc1be04166...` | `28d970b7e292...` | `5024750a5598...` | `e9defd857f1b...` |
| `TB1-0058` | `related_ibd_100` | `full_sibling` | 1.00% | `945159418` | `f82434acecac...` | `68a733fc7eb4...` | `22011e112f75...` | `52190ef59a45...` |
| `TB1-0059` | `healthy_000` | `unrelated` | 0.00% | `84308207` | `80cf7136c052...` | `19b2a0ecba90...` | `f23f95397fdf...` | `b0b9ea93cf13...` |
| `TB1-0060` | `borderline_050` | `unrelated` | 0.50% | `2008071976` | `63a47fdd3b2e...` | `ebd54a8742c8...` | `90176cd16f82...` | `4c6374808040...` |

</details>

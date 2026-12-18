# NIPT Bench v1

Open, deterministic, strictly label-blind synthetic cfDNA aneuploidy benchmark built on **cfdna-gen (`FastCfDNAEngine`)** via `cfdna_gen.domains.nipt.make_v26_generator` and the `novaseq_pe150` biophysical preset (`PLAN_RNG_SEED = 20261217`), powered by the shared `bench.core` infrastructure.

The canonical full benchmark evaluates **100 samples × 4,000,000 paired-end 150 bp fragments** against GRCh38 (`Homo_sapiens.GRCh38.dna.primary_assembly.fa`, SHA-256 `1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b`):

- **60** euploid reference panel samples (8% FF; `role=reference_panel`)
- **10** euploid negative controls (8% FF; `role=test`)
- **20** Trisomy 21 test samples across 4 fetal fractions: **5** @ 10% FF, **5** @ 8% FF, **5** @ 4% FF, **5** @ 2% FF
- **5** Trisomy 18 test samples (8% FF)
- **5** Trisomy 13 test samples (8% FF)

---

## Directory Layout

```text
bench/nipt_v1/
├── __init__.py               # Pinned constants (seed, cfdna-gen version/commit, GRCh38 SHA-256, WisecondorX v1.2.9)
├── schema.py                 # Manifest, SampleEntry, CallerRunOutput (reusing bench.core.plan & bench.core.checksums)
├── plan.py                   # Deterministic 100-sample matrix delegating to bench.core.plan.expand_and_shuffle_arms
├── generate.py               # Dataset materialization into isolated blinded/ and truth/ trees (CUDA spawn hygiene)
├── qc.py                     # Per-sample biological & fragmentomics QC checks
├── leak_check.py             # Re-exports bench.core.audit header grammar & forbidden token/file label-leak checks
├── call_rule.py              # Pre-registered label-blind call rule (EUPLOID_Z_MAX = 3.0, rank-1)
├── callers/                  # Strictly label-blind caller adapters (zscore_baseline, wisecondorx)
├── evaluate.py               # Ground-truth scoring & stratification -> results.json (via bench.core.stats)
├── report.py                 # Publication report renderer -> NIPT_BENCH_V1.md (via bench.core.report)
├── run_bench.py              # CLI entrypoint (plan, generate, call, evaluate, report, all, verify-*)
├── docker/
│   ├── Dockerfile            # Reproducible Linux container (bwa, samtools, WisecondorX v1.2.9, cfdna-gen)
│   └── run_full_runpod.sh    # Single-command full 100x4M GRCh38 runner for RunPod / Linux
├── manifest.json             # Published 100-sample N=60 benchmark manifest
├── results.json              # Published 100-sample N=60 evaluation results
├── NIPT_BENCH_V1.md          # Published 100-sample N=60 technical report
└── README.md
```

At runtime, `--out-dir` strictly isolates caller-visible inputs from ground truth:

- `<out_dir>/blinded/<sample_id>/` — **only** `{sample_id}_R1.fastq.gz` and `{sample_id}_R2.fastq.gz`
- `<out_dir>/truth/<sample_id>/` — isolated `{sample_id}.truth.tsv.gz` and `{sample_id}.metadata.json` (used only for QC & evaluation)

---

## Quick Local Smoke Run

For fast local verification without downloading GRCh38 or installing `bwa` / `samtools` / `WisecondorX`:

```bash
python -m bench.nipt_v1.run_bench all \
  --mode smoke \
  --out-dir bench/nipt_v1/smoke_out \
  --publish-dir bench/nipt_v1
```

Smoke mode uses `--synthetic` (`100,000` paired fragments per sample across 25 samples covering all 8 arms), runs the blinded callers (`zscore_baseline` via pure-Python blind 21-mer mapping when alignment tools are absent, and records `wisecondorx` status cleanly), verifies zero label leaks on every record, and writes `smoke_manifest.json`, `results.json`, and `NIPT_BENCH_V1.md`.

To also test byte-exact sample reproducibility on the first test sample:

```bash
python -m bench.nipt_v1.run_bench all \
  --mode smoke \
  --out-dir bench/nipt_v1/smoke_out \
  --check-determinism
```

---

## Full 100×4M GRCh38 Run (RunPod / Docker / Linux)

GRCh38 is **not** baked into the Docker image. Either mount `/ref` and `/data` from the host, or let the runner download and SHA-256 verify GRCh38 at runtime.

### Option A: Single-Command Script on RunPod or Linux Host

Ensure `bwa`, `samtools`, `WisecondorX` (`v1.2.9`), and `cfdna-gen` are installed, then run from the repository root:

```bash
bash bench/nipt_v1/docker/run_full_runpod.sh
```

Configurable environment variables (with defaults):

| Variable | Default | Notes |
|---|---|---|
| `WORK_DIR` | `/workspace/nipt_bench_v1_run` | Output root for `blinded/`, `truth/`, `callers/`, and intermediates |
| `REF_FASTA` | `/workspace/data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa` | Verified against published SHA-256 |
| `THREADS` | `$(nproc)` | Thread count for `bwa mem` / `samtools` / `WisecondorX` |
| `BACKEND` | `cpu` | `cpu` ensures byte-exact cross-host determinism; `cuda` accelerates generation on GPU |
| `CALLERS` | `zscore_baseline,wisecondorx` | Comma-separated blinded callers |

### Option B: Docker Build & Run

Build the CPU image from the repository root:

```bash
docker build -f bench/nipt_v1/docker/Dockerfile -t nipt-bench:v1 .
```

To build with a CUDA-enabled PyTorch wheel (e.g., for `--backend cuda` on RunPod):

```bash
docker build -f bench/nipt_v1/docker/Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
  -t nipt-bench:v1-cuda .
```

Run the full script inside the container with mounted `/ref` and `/data` volumes:

```bash
docker run --rm \
  -v /host/ref:/ref \
  -v /host/data:/data \
  -v "$(pwd)/bench/nipt_v1:/workspace/bench/nipt_v1" \
  -e REF_FASTA=/ref/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
  -e WORK_DIR=/data/nipt_bench_v1_run \
  -e BACKEND=cpu \
  --entrypoint bash \
  nipt-bench:v1 \
  /workspace/bench/nipt_v1/docker/run_full_runpod.sh
```

Or invoke `bench.nipt_v1.run_bench` subcommands directly (the image default entrypoint is `python -m bench.nipt_v1.run_bench`):

```bash
docker run --rm -v /host/data:/data -v /host/ref:/ref nipt-bench:v1 --help
```

---

## Checksum Verification & Label-Leak Regression Checks

### Artifact SHA-256 Verification

Every generated FASTQ pair (both compressed `.fastq.gz` file digest and uncompressed FASTQ payload digest) and truth file is recorded in `manifest.json`. Re-verify at any time:

```bash
python -m bench.nipt_v1.run_bench verify-checksums \
  --manifest bench/nipt_v1/manifest.json \
  --work-root /workspace/nipt_bench_v1_run
```

Verify single-sample byte-exact determinism across two independent runs:

```bash
python -m bench.nipt_v1.run_bench verify-determinism \
  --manifest bench/nipt_v1/manifest.json \
  --work-dir /tmp/nipt_det_check \
  --backend cpu
```

### Label-Leak Regression Checks

During `generate` (and `all`), `bench/nipt_v1/leak_check.py` (backed by `bench.core.audit`) automatically verifies every blinded sample directory and FASTQ pair:

- **Directory hygiene**: `blinded/<sample_id>/` must contain only `{sample_id}_R1.fastq.gz` and `{sample_id}_R2.fastq.gz` (no `.truth.tsv*`, `.metadata.json`, `manifest.json`, or unexpected files).
- **Read-ID grammar**: Every read header must match the opaque Illumina-like pattern `@[A-Za-z]{1,4}[0-9]{1,6}(:[0-9]+)+(/[12])?`.
- **Forbidden tokens**: File paths and read headers are scanned against `GENERIC_LABEL_TOKENS` (e.g., `trisomy`, `euploid`, `fetal`, `maternal`, `t21`, `t18`, `t13`, `ff02`, `reference_panel`).

Run the benchmark unit & leak-check tests with pytest:

```bash
pytest tests/test_bench_core.py tests/test_nipt_bench_v1.py -v
```

---

## Hardware & Runtime Expectations

- **Local Windows or Linux workstation (measured on 64-thread CPU + 2× RTX 5090, 128 GB RAM):**
  - Full 100 × 4M-pair GRCh38 generation (`--backend cuda --gen-workers 6`): **~21 min** (~115 GB disk for `blinded/` + `truth/`; resumable across runs via `--resume`).
  - Full 100 × 4M-pair `bwa mem` streaming + `WisecondorX v1.2.9` (`newref --nipt --yfrac 0.01` + `predict`) + `zscore_baseline` (`--threads 64 --align-workers 4`): **~60 min** (~30 MB for 100 `.npz` bin caches; runs natively on both Windows via `bwa.exe` + Python WisecondorX API and Linux via `bwa`/`samtools`/`wisecondorx` CLI).
- **RunPod Linux CPU vs. GPU:**
  - **Storage**: Reserve ~3.2 GB for the GRCh38 primary assembly FASTA, ~5.5 GB for BWA index files alongside it, and ~125 GB working disk under `WORK_DIR` for 100 × 4M-pair FASTQ.gz files and WisecondorX `.npz` bins.
  - **CPU (`BACKEND=cpu`)**: Guarantees byte-exact cross-host reproducibility of generated FASTQ digests across x86_64 Linux environments; `THREADS=$(nproc)` scales `bwa mem`, `samtools`, and WisecondorX across all vCPUs.
  - **GPU (`BACKEND=cuda`)**: Substantially accelerates fragment generation across the 100 × 4M-pair cohort (e.g., RTX 4090 / 5090 / A100) while preserving byte-exact per-sample determinism on the same GPU family; alignment (`bwa mem`) and WisecondorX remain CPU-bound via `THREADS`.

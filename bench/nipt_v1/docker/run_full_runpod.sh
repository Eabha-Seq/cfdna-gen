#!/usr/bin/env bash
# Single-command execution script for the full 100-sample x 4M-pair GRCh38
# NIPT Bench v1 run on RunPod (or any Linux host with bwa, samtools,
# WisecondorX, and Python).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

WORK_DIR="${WORK_DIR:-/workspace/nipt_bench_v1_run}"
REF_FASTA="${REF_FASTA:-/workspace/data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa}"
THREADS="${THREADS:-$(nproc)}"
# Note: 'cpu' gives byte-exact cross-host determinism; 'cuda' accelerates 100x4M generation on GPU.
BACKEND="${BACKEND:-cpu}"
CALLERS="${CALLERS:-zscore_baseline,wisecondorx}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    PYTHON_BIN="python3"
  fi
fi

export EABHASEQ_REFERENCE_SHA256="${EABHASEQ_REFERENCE_SHA256:-1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b}"
REF_URL="${REF_URL:-https://eabhaseq.lon1.digitaloceanspaces.com/assets/Homo_sapiens.GRCh38.dna.primary_assembly.fa}"

echo "=== NIPT Bench v1: Full 100x4M GRCh38 Run ==="
echo "REPO_ROOT=${REPO_ROOT}"
echo "WORK_DIR=${WORK_DIR}"
echo "REF_FASTA=${REF_FASTA}"
echo "THREADS=${THREADS}"
echo "BACKEND=${BACKEND}"
echo "CALLERS=${CALLERS}"

echo "[1/4] Verifying or downloading GRCh38 primary assembly..."
if [[ -f "${REPO_ROOT}/scripts/cloud/ensure_grch38.sh" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/scripts/cloud/ensure_grch38.sh"
  ensure_grch38 "${REF_FASTA}"
else
  mkdir -p "$(dirname "${REF_FASTA}")"
  if [[ ! -f "${REF_FASTA}" ]]; then
    curl -fsSL -o "${REF_FASTA}" "${REF_URL}"
  fi
  echo "${EABHASEQ_REFERENCE_SHA256}  ${REF_FASTA}" | sha256sum -c -
fi

echo "[2/4] Checking BWA and samtools FASTA indices..."
if [[ ! -f "${REF_FASTA}.bwt" ]]; then
  echo "Building BWA index for ${REF_FASTA}..."
  bwa index "${REF_FASTA}"
else
  echo "BWA index present: ${REF_FASTA}.bwt"
fi

if [[ ! -f "${REF_FASTA}.fai" ]]; then
  echo "Building samtools faidx for ${REF_FASTA}..."
  samtools faidx "${REF_FASTA}"
else
  echo "FASTA index present: ${REF_FASTA}.fai"
fi

echo "[3/4] Running NIPT Bench v1 (plan -> generate -> call -> evaluate -> report)..."
"${PYTHON_BIN}" -m bench.nipt_v1.run_bench all \
  --mode full \
  --reference "${REF_FASTA}" \
  --out-dir "${WORK_DIR}" \
  --backend "${BACKEND}" \
  --callers "${CALLERS}" \
  --threads "${THREADS}" \
  --publish-dir bench/nipt_v1

echo "[4/4] Verifying SHA-256 checksums against published manifest..."
"${PYTHON_BIN}" -m bench.nipt_v1.run_bench verify-checksums \
  --manifest bench/nipt_v1/manifest.json \
  --work-root "${WORK_DIR}"

echo ""
echo "=== NIPT Bench v1 Complete ==="
echo "Published artifacts:"
echo "  Manifest: ${REPO_ROOT}/bench/nipt_v1/manifest.json"
echo "  Results:  ${REPO_ROOT}/bench/nipt_v1/results.json"
echo "  Report:   ${REPO_ROOT}/bench/nipt_v1/NIPT_BENCH_V1.md"
echo "  Work dir: ${WORK_DIR}"

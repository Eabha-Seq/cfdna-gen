# syntax=docker/dockerfile:1
# NIPT Bench v1 reproducible Linux / RunPod container.
#
# NOTE: GRCh38 (Homo_sapiens.GRCh38.dna.primary_assembly.fa) is NOT baked into
# this image. Mount /data and /ref at runtime, e.g.:
#   docker run --rm -v /host/data:/data -v /host/ref:/ref <image> ...

FROM python:3.12-slim-bookworm

ARG WISECONDORX_REF=v1.2.9
# Commit for v1.2.9: 8d4ce38254519dadbe059c235d4cd31698ccdf0c
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/workspace/src:/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    bwa \
    samtools \
    curl \
    ca-certificates \
    git \
    gcc \
    g++ \
    make \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    libcurl4-openssl-dev \
    && python -m pip install --upgrade pip \
    && python -m pip install --index-url "${TORCH_INDEX_URL}" torch \
    && python -m pip install \
        numpy \
        scipy \
        scikit-learn \
        pydantic \
        pyyaml \
        loguru \
        typer \
        rich \
        jsonschema \
        biopython \
        pysam \
        pandas \
        h5py \
        "WisecondorX @ git+https://github.com/CenterForMedicalGeneticsGhent/WisecondorX.git@${WISECONDORX_REF}" \
    && apt-get purge -y --auto-remove \
        gcc \
        g++ \
        make \
        zlib1g-dev \
        libbz2-dev \
        liblzma-dev \
        libcurl4-openssl-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY src ./src
COPY bench ./bench
COPY config ./config

RUN python -m pip install --no-deps -e . \
    && chmod +x /workspace/bench/nipt_v1/docker/run_full_runpod.sh

ENTRYPOINT ["python", "-m", "bench.nipt_v1.run_bench"]
CMD ["--help"]

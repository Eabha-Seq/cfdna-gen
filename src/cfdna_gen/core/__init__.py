"""
Shared core simulation engine, contributor mixture contracts, deterministic
FASTQ.GZ writer, and CUDA hygiene utilities for cfdna-gen v2.7.0+.
"""

from __future__ import annotations

from .contributors import (
    ContributorOverlayHook,
    ContributorSpec,
    make_nipt_contributors,
    validate_contributors,
)
from .cuda_hygiene import (
    available_cuda_devices,
    pin_worker_cuda_device,
    release_cuda_cache,
    spawn_context,
)
from .engine import FastCfDNAEngine, GenerationResult
from .fastq_writer import DeterministicGzipStreamWriter, compress_gzip_member
from .genome import PackedGenome
from .hooks import ConditionHooks
from .profile import FragmentomicsProfile

__all__ = [
    "FastCfDNAEngine",
    "GenerationResult",
    "PackedGenome",
    "FragmentomicsProfile",
    "ConditionHooks",
    "ContributorSpec",
    "ContributorOverlayHook",
    "validate_contributors",
    "make_nipt_contributors",
    "compress_gzip_member",
    "DeterministicGzipStreamWriter",
    "spawn_context",
    "available_cuda_devices",
    "pin_worker_cuda_device",
    "release_cuda_cache",
]

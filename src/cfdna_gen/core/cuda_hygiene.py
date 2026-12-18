"""
CUDA multiprocessing spawn context and VRAM hygiene helpers for cfdna-gen v2.7.0+.
"""

from __future__ import annotations

import gc
import multiprocessing
from typing import List, Optional

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False


def spawn_context() -> multiprocessing.context.SpawnContext:
    """Return a clean `'spawn'` multiprocessing context (safe for CUDA workers)."""
    return multiprocessing.get_context("spawn")


def available_cuda_devices() -> List[str]:
    """Return `['cuda:0', ...]` when PyTorch CUDA is available, else `[]`."""
    if not _HAS_TORCH or torch is None:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
    except RuntimeError:
        return []
    return [f"cuda:{idx}" for idx in range(count)]


def pin_worker_cuda_device(device_spec: Optional[str]) -> Optional[str]:
    """Pin the active CUDA device inside a spawned worker before tensor allocation."""
    if device_spec is None or device_spec == "" or device_spec == "cpu":
        return device_spec
    if not _HAS_TORCH or torch is None or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device_spec!r} requested but PyTorch CUDA is unavailable")
    dev = torch.device(device_spec)
    if dev.type != "cuda":
        return str(dev)
    idx = 0 if dev.index is None else int(dev.index)
    torch.cuda.set_device(idx)
    return f"cuda:{idx}"


def release_cuda_cache(device: Optional[str] = None) -> None:
    """Run Python GC and synchronize/empty PyTorch CUDA cache if CUDA is active."""
    gc.collect()
    if not _HAS_TORCH or torch is None:
        return
    if device == "cpu":
        return
    try:
        if not torch.cuda.is_available():
            return
        is_init = getattr(torch.cuda, "is_initialized", None)
        if callable(is_init) and not is_init():
            return
        if device is not None and str(device).startswith("cuda"):
            with torch.cuda.device(device):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        else:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except RuntimeError:
        return


__all__ = [
    "spawn_context",
    "available_cuda_devices",
    "pin_worker_cuda_device",
    "release_cuda_cache",
]

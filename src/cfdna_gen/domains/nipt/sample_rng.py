"""Per-sample RNG streams for cfDNA generation.

Every generated library must have its own SeedSequence. Passing the same
integer (historically 42) to every sample makes maternal/fetal locus draws
identical, which collapses WisecondorX reference variance.

Identity inputs (order, line item, sample index, condition, sample id) are
hashed into a spawn key so:

* the same order + sample re-run reproduces
* no two samples in an order share a stream
* different conditions are independent base draws, not one euploid plan
  with a modifier painted on top
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

DEFAULT_BASE_SEED = 42

# Append-only. Spawned child streams are a replay contract: adding a name
# at the end is OK, reordering or renaming is not.
COMPONENT_NAMES: tuple[str, ...] = (
    "position",
    "coverage",
    "length",
    "sequence",
    "inject",
    "writer",
    "quality",
    "motif",
)


def _u32(value: Any) -> int:
    """Stable 32-bit integer for SeedSequence entropy / spawn keys."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value) % (2**32)
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def make_generator(seed: int) -> np.random.Generator:
    """Explicit numpy Generator for one stream. Never use global np.random."""
    return np.random.default_rng(np.random.SeedSequence(int(seed) % (2**32)))


def make_random_state(seed: int) -> np.random.RandomState:
    """RandomState seeded from a derived integer (legacy component APIs)."""
    return np.random.RandomState(int(seed) % (2**32))


def seed_torch(seed: int) -> None:
    """Seed torch (CPU + all CUDA devices) for AR multinomial sampling."""
    try:
        import torch
    except ImportError:
        return
    clipped = int(seed) % (2**32)
    torch.manual_seed(clipped)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(clipped)


def _generator_git_sha() -> Optional[str]:
    """Best-effort git sha of the generator checkout (not a build id)."""
    for key in ("EABHASEQ_GIT_SHA", "GITHUB_SHA", "GIT_COMMIT"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    root = Path(__file__).resolve().parents[4]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


def generation_provenance() -> dict[str, Any]:
    """Runtime stack next to seed_derivation. GPU AR replay is not bit-identical."""
    torch_version = None
    cuda_version = None
    gpu = "cpu"
    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_version = str(torch.version.cuda) if torch.version.cuda else None
        if torch.cuda.is_available():
            gpu = str(torch.cuda.get_device_name(0))
    except ImportError:
        pass
    return {
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "gpu": gpu,
        "generator_git_sha": _generator_git_sha(),
    }


def _component_seeds(parent: np.random.SeedSequence) -> dict[str, int]:
    children = parent.spawn(len(COMPONENT_NAMES))
    return {
        name: int(child.generate_state(1, dtype=np.uint32)[0])
        for name, child in zip(COMPONENT_NAMES, children)
    }


def _present(value: Any) -> bool:
    """True when an identity field was actually supplied."""
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def fresh_entropy() -> list[int]:
    """OS entropy from ``numpy.random.SeedSequence().entropy`` as JSON ints."""
    raw = np.random.SeedSequence().entropy
    return _normalize_entropy(raw)


def _normalize_entropy(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    return [int(x) for x in value]


@dataclass(frozen=True)
class SampleSeed:
    """Derived per-sample seed plus the inputs that produced it."""

    derived_seed: int
    base_seed: int = DEFAULT_BASE_SEED
    order_id: Optional[str] = None
    line_item: Optional[str] = None
    sample_index: Optional[int] = None
    condition: Optional[str] = None
    sample_id: Optional[str] = None
    fallback_id: Optional[str] = None
    entropy: Optional[list[int]] = None
    component_seeds: dict[str, int] = field(default_factory=dict)
    method: str = "numpy.SeedSequence"

    def as_metadata(self) -> dict[str, Any]:
        """JSON-ready seed block for sample metadata.json.

        Seeds and spawned numpy streams replay exactly. The AR path is
        bf16 ``torch.multinomial`` on CUDA without deterministic
        algorithms, so bit-identical GPU replay needs the same torch,
        CUDA, GPU, and generator git sha recorded here.
        """
        derivation = {
            "method": self.method,
            "base_seed": int(self.base_seed),
            "order_id": self.order_id,
            "line_item": self.line_item,
            "sample_index": self.sample_index,
            "condition": self.condition,
            "sample_id": self.sample_id,
            "fallback_id": self.fallback_id,
            "entropy": list(self.entropy) if self.entropy is not None else None,
            "component_seeds": {k: int(v) for k, v in self.component_seeds.items()},
        }
        derivation.update(generation_provenance())
        return {
            "seed": int(self.derived_seed),
            "base_seed": int(self.base_seed),
            "seed_derivation": derivation,
        }

    @classmethod
    def from_integer(cls, seed: int, **identity: Any) -> "SampleSeed":
        """Treat ``seed`` as an already-unique sample stream (bench plan slots)."""
        clipped = int(seed) % (2**32)
        return cls(
            derived_seed=clipped,
            base_seed=clipped,
            component_seeds=_component_seeds(np.random.SeedSequence(clipped)),
            method="numpy.SeedSequence.from_integer",
            order_id=identity.get("order_id"),
            line_item=_as_optional_str(identity.get("line_item")),
            sample_index=_as_optional_int(identity.get("sample_index")),
            condition=identity.get("condition"),
            sample_id=identity.get("sample_id"),
            fallback_id=identity.get("fallback_id"),
            entropy=_normalize_entropy(identity["entropy"]) if identity.get("entropy") is not None else None,
        )


def _as_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(value)


def _as_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def derive_sample_seed(
    *,
    base_seed: int = DEFAULT_BASE_SEED,
    order_id: Any = None,
    line_item: Any = None,
    sample_index: Any = None,
    condition: Any = None,
    sample_id: Any = None,
    fallback_id: Any = None,
    entropy: Any = None,
    pin: bool = False,
) -> SampleSeed:
    """Deterministic unique seed for one sample.

    ``base_seed`` may be 42 for a whole order. Identity fields make each
    sample's stream distinct. If nothing distinguishes the sample
    (no order, line item, sample index, sample id, or job id) and the
    base seed is the default, mix fresh ``SeedSequence().entropy`` so
    two default CLI/cloud calls cannot clone. Record that entropy in
    metadata so the sample still reproduces. An explicit non-default
    ``--seed`` (``pin=True`` or ``base_seed != 42``) still pins.
    """
    order_id = order_id if _present(order_id) else None
    line_item = line_item if _present(line_item) else None
    sample_id = sample_id if _present(sample_id) else None
    fallback_id = fallback_id if _present(fallback_id) else None

    has_identity = any(
        _present(value)
        for value in (order_id, line_item, sample_index, sample_id, fallback_id)
    )
    pinned = bool(pin) or int(base_seed) != DEFAULT_BASE_SEED
    recorded_entropy: Optional[list[int]] = (
        _normalize_entropy(entropy) if entropy is not None else None
    )
    if recorded_entropy == []:
        recorded_entropy = None
    if not has_identity and not pinned and recorded_entropy is None:
        recorded_entropy = fresh_entropy()

    effective_sample_id = sample_id
    if not any(_present(v) for v in (order_id, line_item, sample_index, sample_id)):
        if fallback_id is not None:
            effective_sample_id = fallback_id

    spawn_key = (
        _u32(order_id),
        _u32(line_item),
        _u32(0 if sample_index is None else sample_index),
        _u32(condition),
        _u32(effective_sample_id),
    )
    entropy_pool = [_u32(base_seed)]
    if recorded_entropy is not None:
        entropy_pool.extend(int(x) for x in recorded_entropy)
    ss = np.random.SeedSequence(entropy=entropy_pool, spawn_key=spawn_key)
    derived = int(ss.generate_state(1, dtype=np.uint32)[0])
    return SampleSeed(
        derived_seed=derived,
        base_seed=int(base_seed),
        order_id=_as_optional_str(order_id),
        line_item=_as_optional_str(line_item),
        sample_index=_as_optional_int(sample_index),
        condition=_as_optional_str(condition),
        sample_id=_as_optional_str(sample_id),
        fallback_id=_as_optional_str(fallback_id),
        entropy=recorded_entropy,
        component_seeds=_component_seeds(ss),
    )


def derive_cli_generate_seed(
    *,
    seed: Optional[int],
    condition: str,
    sample_id: Optional[str] = None,
    sample_index: Optional[int] = None,
    pack_name: Optional[str] = None,
    entropy: Any = None,
) -> SampleSeed:
    """Seed for ``eabhaseq generate``.

    Default ``sample_id`` is ``{condition}_FF{ff}`` — condition-derived,
    so it is not identity. Only a user-supplied ``--sample-id`` counts.
    Default ``sample_index=1`` is ignored unless this is a pack member.
    """
    pin = seed is not None and int(seed) != DEFAULT_BASE_SEED
    return derive_sample_seed(
        base_seed=int(seed) if seed is not None else DEFAULT_BASE_SEED,
        condition=condition,
        sample_id=sample_id,
        sample_index=sample_index if pack_name else None,
        order_id=pack_name,
        entropy=entropy,
        pin=pin,
    )


def derive_sample_seed_for_spec(job: Any) -> SampleSeed:
    """Resolve a cloud / CLI job spec to a per-sample seed.

    Order identity always derives so a retry with a new job_id reproduces.
    Legacy specs that only carry ``seed=42`` mix ``job_id`` / ``sample_id``.
    An explicit unique seed (bench plan slot, not 42) is used as-is.
    No identity (no order, sample id, or job id) mixes fresh entropy
    unless an explicit non-default seed pins the stream.
    """
    order_id = getattr(job, "order_id", None)
    line_item = getattr(job, "line_item_id", None)
    sample_index = getattr(job, "sample_index", None)
    sample_id = getattr(job, "sample_id", None)
    condition = getattr(job, "condition", None)
    job_id = getattr(job, "job_id", None)
    entropy = getattr(job, "seed_entropy", None)
    base = getattr(job, "base_seed", None)
    raw_seed = getattr(job, "seed", DEFAULT_BASE_SEED)

    has_order = any(_present(value) for value in (order_id, line_item, sample_index))
    if not has_order and base is None and int(raw_seed) != DEFAULT_BASE_SEED:
        return SampleSeed.from_integer(
            int(raw_seed),
            condition=condition,
            sample_id=sample_id,
            fallback_id=job_id,
            entropy=entropy,
        )

    pin = False
    if base is not None and int(base) != DEFAULT_BASE_SEED:
        pin = True

    has_entropy = entropy is not None and _normalize_entropy(entropy)
    fallback = None
    if has_order or _present(sample_id):
        fallback = job_id if _present(job_id) else None
    elif has_entropy or pin:
        fallback = None
    elif _present(job_id):
        fallback = job_id

    return derive_sample_seed(
        base_seed=int(base if base is not None else DEFAULT_BASE_SEED),
        order_id=order_id,
        line_item=line_item,
        sample_index=sample_index,
        condition=condition,
        sample_id=sample_id,
        fallback_id=fallback,
        entropy=entropy,
        pin=pin,
    )



def resolve_sample_seed(seed: Any) -> SampleSeed:
    """Accept a SampleSeed, an int, or a mapping from metadata."""
    if isinstance(seed, SampleSeed):
        return seed
    if isinstance(seed, Mapping):
        derived = seed.get("derived_seed", seed.get("seed"))
        if derived is None:
            raise ValueError("seed mapping must include derived_seed or seed")
        components = seed.get("component_seeds") or seed.get("seed_derivation", {}).get(
            "component_seeds"
        )
        derivation = seed.get("seed_derivation") or {}
        entropy = seed.get("entropy", derivation.get("entropy"))
        if components:
            return SampleSeed(
                derived_seed=int(derived),
                base_seed=int(seed.get("base_seed", derived)),
                order_id=seed.get("order_id"),
                line_item=_as_optional_str(seed.get("line_item")),
                sample_index=_as_optional_int(seed.get("sample_index")),
                condition=seed.get("condition"),
                sample_id=seed.get("sample_id"),
                fallback_id=seed.get("fallback_id"),
                entropy=_normalize_entropy(entropy) if entropy is not None else None,
                component_seeds={str(k): int(v) for k, v in components.items()},
                method=str(seed.get("method", "numpy.SeedSequence")),
            )
        return SampleSeed.from_integer(int(derived))
    return SampleSeed.from_integer(int(seed))


def locus_overlap_fraction(
    left: Sequence[tuple[Any, ...]],
    right: Sequence[tuple[Any, ...]],
) -> float:
    """Fraction of left (chr, pos, strand) keys also present in right."""
    a = set(left)
    if not a:
        return 0.0
    return len(a & set(right)) / len(a)


def binned_dispersion_ratio(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    """sum((x-y)^2) / sum(x+y). Independent Poisson samples are near 1."""
    x = np.asarray(counts_a, dtype=np.float64).ravel()
    y = np.asarray(counts_b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError("count vectors must have the same shape")
    denom = float(np.sum(x + y))
    if denom <= 0:
        return 0.0
    return float(np.sum((x - y) ** 2) / denom)

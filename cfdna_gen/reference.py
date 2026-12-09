"""Default GRCh38 reference for the v2.6 engine.

The default generator samples chromosomes 1 to 22, X, and Y from the Ensembl
GRCh38 primary assembly. The synthetic genome is only used when the caller
passes the explicit sentinel ``synthetic``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from .genome import _ASCII_TO_CODE, GRCH38_CONTIG_LENGTHS, PackedGenome, normalize_contig_name

# Ensembl release 116 is the current release recorded for this pin (REST
# /info/data releases: [116]). The bytes are the primary assembly FASTA.
GRCH38_PRIMARY_FILENAME = "Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz"
GRCH38_PRIMARY_URL = (
    "https://ftp.ensembl.org/pub/release-116/fasta/homo_sapiens/dna/"
    + GRCH38_PRIMARY_FILENAME
)
# sha256 of the release-116 primary assembly gzip (881,964,081 bytes,
# Last-Modified Mon, 23 Mar 2026 13:53:05 GMT). current_fasta at release 116
# has the same length and Last-Modified.
GRCH38_PRIMARY_SHA256 = "d8c3af0094a7bba6125763bad779ec18a81483c739c6ed122094bdf86c187b92"

SYNTHETIC_REFERENCE = "synthetic"
_CACHE_NPY_SUFFIX = ".canonical.cfdna.npy"


class ReferenceUnavailableError(RuntimeError):
    """The default GRCh38 reference could not be loaded."""


def config_file() -> Path:
    override = os.environ.get("CFDNA_GEN_CONFIG")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "cfdna-gen" / "config.json"


def default_cache_dir() -> Path:
    override = os.environ.get("CFDNA_REFERENCE_CACHE")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "cfdna-gen" / "grch38"


def _instructions(detail: str) -> str:
    return (
        "GRCh38 primary assembly is not available, so the default generator cannot start.\n"
        f"{detail}\n"
        "The default path samples chromosomes 1 to 22, X, and Y from the Ensembl\n"
        "GRCh38 primary assembly (release 116). It does not fall back to the\n"
        "built-in synthetic genome.\n"
        f"Pinned file: {GRCH38_PRIMARY_FILENAME}\n"
        f"URL: {GRCH38_PRIMARY_URL}\n"
        f"sha256: {GRCH38_PRIMARY_SHA256}\n"
        "Set CFDNA_REFERENCE to a local FASTA or packed .npy, or set \"reference\"\n"
        f"in {config_file()} (override that path with CFDNA_GEN_CONFIG).\n"
        "Downloaded files are cached under ~/.cache/cfdna-gen/grch38/\n"
        "(override with CFDNA_REFERENCE_CACHE).\n"
        "For an offline smoke run that is not human reference sequence, pass\n"
        "--reference synthetic."
    )


def _configured_reference() -> str | None:
    env = os.environ.get("CFDNA_REFERENCE")
    if env:
        return env
    path = config_file()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReferenceUnavailableError(
            _instructions(f"Could not parse {path}: {exc}")
        ) from exc
    if not isinstance(data, dict):
        raise ReferenceUnavailableError(_instructions(f"{path} must be a JSON object."))
    ref = data.get("reference")
    if ref is None or ref == "":
        return None
    return str(ref)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "cfdna-gen/2.6.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            total = 0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                total += len(block)
                if total % (32 << 20) < (1 << 20):
                    print(f"Downloading GRCh38 primary assembly: {total // (1 << 20)} MiB", flush=True)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise ReferenceUnavailableError(
            _instructions(f"Download failed ({exc}).")
        ) from exc
    os.replace(partial, dest)


def _cache_paths(cache_dir: Path) -> tuple[Path, Path, Path]:
    fasta = cache_dir / GRCH38_PRIMARY_FILENAME
    stem = fasta.name
    for ext in (".fasta.gz", ".fa.gz", ".fasta", ".fa"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    npy = cache_dir / f"{stem}{_CACHE_NPY_SUFFIX}"
    meta = npy.with_suffix(".json")
    return fasta, npy, meta


def _open_verified_cache(npy: Path, meta_path: Path) -> PackedGenome | None:
    if not npy.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("fasta_sha256") != GRCH38_PRIMARY_SHA256:
        return None
    genome = PackedGenome.open(npy, mmap=True)
    _assert_grch38_chromosomes(genome)
    genome.source = _source_label()
    return genome


def _source_label() -> str:
    return f"GRCh38 primary assembly (Ensembl 116, {GRCH38_PRIMARY_FILENAME})"


def _assert_grch38_chromosomes(genome: PackedGenome) -> None:
    missing: list[str] = []
    mismatch: list[str] = []
    for name, expected in GRCH38_CONTIG_LENGTHS.items():
        try:
            idx = genome.contig_index(name)
        except KeyError:
            missing.append(name)
            continue
        got = int(genome.lengths[idx])
        if got != int(expected):
            mismatch.append(f"{name} is {got} bp, GRCh38 primary assembly chromosome is {expected} bp")
    if not missing and not mismatch:
        return
    detail = "Packed reference does not match GRCh38 primary assembly chromosome lengths."
    if missing:
        detail += " Missing: " + ", ".join(missing) + "."
    if mismatch:
        detail += " " + "; ".join(mismatch) + "."
    raise ReferenceUnavailableError(_instructions(detail))


def _release_written_pages(memmap) -> None:
    """Flush a packed slice and drop it from the page cache so packing stays streaming."""
    memmap.flush()
    filename = getattr(memmap, "filename", None)
    if not filename or not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(filename, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _pack_fasta(
    fasta: Path,
    npy: Path,
    meta_path: Path,
    allow: dict[str, int],
    source: str,
    fasta_sha256: str,
) -> PackedGenome:
    """Pack selected contigs from a FASTA into a mmap-friendly .npy without holding the whole genome."""
    names: list[str] = []
    lengths: list[int] = []
    offsets: list[int] = []
    total = sum(int(v) for v in allow.values())
    npy.parent.mkdir(parents=True, exist_ok=True)
    # Held in a dict so the nested writer can see it. `del` later closes the memmap.
    held = {"memmap": np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(total,))}
    hasher = hashlib.sha256()
    seen: dict[str, int] = {}
    try:
        opener = gzip.open if fasta.name.endswith(".gz") else open
        name: str | None = None
        keep = False
        chunks: list[bytes] = []

        def flush() -> None:
            nonlocal chunks
            if name is None or not keep:
                chunks = []
                return
            key = normalize_contig_name(name)
            raw = b"".join(chunks)
            chunks = []
            expected = int(allow[key])
            if len(raw) != expected:
                raise ReferenceUnavailableError(
                    _instructions(
                        f"Contig {key} in {fasta.name} is {len(raw)} bp, expected {expected} bp."
                    )
                )
            codes = _ASCII_TO_CODE[np.frombuffer(raw, dtype=np.uint8)]
            start = sum(lengths)
            held["memmap"][start : start + len(codes)] = codes
            hasher.update(np.ascontiguousarray(codes).tobytes())
            names.append(key)
            lengths.append(len(codes))
            offsets.append(start)
            seen[key] = len(codes)
            _release_written_pages(held["memmap"])

        with opener(fasta, "rb") as handle:
            for line in handle:
                if not line:
                    continue
                if line[0] == 62:  # '>'
                    flush()
                    name = line[1:].split()[0].decode("ascii")
                    keep = normalize_contig_name(name) in allow
                    chunks = []
                elif keep:
                    chunks.append(line.strip())
            flush()
    except Exception:
        held.pop("memmap").flush()
        npy.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        raise
    missing = [key for key in allow if key not in seen]
    if missing:
        held.pop("memmap").flush()
        npy.unlink(missing_ok=True)
        raise ReferenceUnavailableError(
            _instructions("FASTA is missing chromosomes: " + ", ".join(missing) + ".")
        )
    held.pop("memmap").flush()
    meta = {
        "names": names,
        "lengths": lengths,
        "offsets": offsets,
        "source": source,
        "sha256": hasher.hexdigest(),
        "fasta_sha256": fasta_sha256,
        "encoding": "A0 C1 G2 T3 N4",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    genome = PackedGenome.open(npy, mmap=True)
    genome.source = source
    return genome


def ensure_grch38_primary(cache_dir: Path | None = None) -> PackedGenome:
    """Return the cached GRCh38 primary chromosomes, downloading the pinned FASTA if needed."""
    if len(GRCH38_PRIMARY_SHA256) != 64:
        raise ReferenceUnavailableError(
            _instructions("The pinned sha256 is not configured in this build.")
        )
    cache = cache_dir if cache_dir is not None else default_cache_dir()
    fasta, npy, meta_path = _cache_paths(cache)
    cached = _open_verified_cache(npy, meta_path)
    if cached is not None:
        return cached
    if not fasta.is_file():
        print(f"GRCh38 primary assembly is not cached. Downloading {GRCH38_PRIMARY_URL}", flush=True)
        _download(GRCH38_PRIMARY_URL, fasta)
    digest = _sha256_file(fasta)
    if digest != GRCH38_PRIMARY_SHA256:
        fasta.unlink(missing_ok=True)
        raise ReferenceUnavailableError(
            _instructions(f"sha256 mismatch for {fasta.name}: got {digest}. The file was deleted.")
        )
    genome = _pack_fasta(fasta, npy, meta_path, dict(GRCH38_CONTIG_LENGTHS), _source_label(), digest)
    _assert_grch38_chromosomes(genome)
    return genome


def resolve_reference(spec: str | Path | None = None) -> PackedGenome:
    """Resolve the reference a default generator should sample.

    ``None`` uses ``CFDNA_REFERENCE``, then the config file, then the pinned
    GRCh38 download. ``synthetic`` is the explicit non-human smoke genome.
    Any other value is a filesystem path and is not checksum-verified.
    """
    if spec is None:
        spec = _configured_reference()
    if spec is None or spec == "":
        return ensure_grch38_primary()
    text = str(spec)
    if text == SYNTHETIC_REFERENCE:
        return PackedGenome.synthetic_human()
    path = Path(text)
    if not path.exists():
        raise ReferenceUnavailableError(
            _instructions(f"Reference path does not exist: {path}")
        )
    return PackedGenome.open(path)

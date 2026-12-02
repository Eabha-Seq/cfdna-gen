"""
Packed human genome representation for ultra-fast cfDNA fragmentomics generation.

Encoding: A=0, C=1, G=2, T=3, N/IUPAC=4 (flat memory-mapped uint8 array).
Also supports 2-bit GPU VRAM packing (3.1 Gb GRCh38 -> ~775 MB + compact N mask)
and synthetic human-composition test genomes for zero-download testing/CI.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Standard GRCh38 primary assembly contig sizes (Ensembl naming, no "chr" prefix)
GRCH38_CONTIG_LENGTHS: Dict[str, int] = {
    "1": 248_956_422,
    "2": 242_193_529,
    "3": 198_295_559,
    "4": 190_214_555,
    "5": 181_538_259,
    "6": 170_805_979,
    "7": 159_345_973,
    "8": 145_138_636,
    "9": 138_394_717,
    "10": 133_797_422,
    "11": 135_086_622,
    "12": 133_275_309,
    "13": 114_364_328,
    "14": 107_043_718,
    "15": 101_991_189,
    "16": 90_338_345,
    "17": 83_257_441,
    "18": 80_373_285,
    "19": 58_617_616,
    "20": 64_444_167,
    "21": 46_709_983,
    "22": 50_818_468,
    "X": 156_040_895,
    "Y": 57_227_415,
}

# GRCh38 pseudoautosomal regions on chrX and chrY (0-based half-open)
GRCH38_PAR_REGIONS = {
    "X": [(10_000, 2_781_479), (155_701_382, 156_030_895)],
    "Y": [(10_000, 2_781_479), (56_887_902, 57_217_415)],
}

# ASCII -> uint8 lookup table (A=0, C=1, G=2, T=3, everything else=4)
_ASCII_TO_CODE = np.full(256, 4, dtype=np.uint8)
for _ch, _code in ((b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)):
    _ASCII_TO_CODE[_ch[0]] = _code

CODE_TO_ASCII = np.array([65, 67, 71, 84, 78], dtype=np.uint8)  # A, C, G, T, N
COMPLEMENT_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def normalize_contig_name(name: str) -> str:
    """Normalize contig names ('chr21' -> '21', 'chrX' -> 'X', 'chrM' -> 'MT')."""
    s = name.strip()
    if s.startswith(("chr", "CHR")):
        s = s[3:]
    if s == "M":
        s = "MT"
    return s


@dataclass(frozen=True)
class ContigMeta:
    name: str
    length: int
    offset: int


class PackedGenome:
    """
    Flat, memory-mapped uint8 reference genome with fast O(1) contig lookup
    and seamless CPU NumPy / PyTorch CUDA transfer.

    Compatible with both `.cfdna.npy/.json` and eabhaseq-synthetic `.fragsim.npy/.json`.
    """

    def __init__(
        self,
        codes: np.ndarray,
        names: Sequence[str],
        lengths: Sequence[int],
        offsets: Sequence[int],
        source: str = "memory",
        sha256: str = "",
        npy_path: Optional[Path] = None,
    ):
        self.codes = codes
        self.names = [normalize_contig_name(n) for n in names]
        self.raw_names = list(names)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.ends = self.offsets + self.lengths
        self.total_length = int(codes.shape[0])
        self.source = source
        self.sha256 = sha256
        self.npy_path = Path(npy_path) if npy_path is not None else None

        self._name_to_idx: Dict[str, int] = {}
        for i, (norm, raw) in enumerate(zip(self.names, self.raw_names)):
            self._name_to_idx[norm] = i
            self._name_to_idx[raw] = i
            self._name_to_idx[f"chr{norm}"] = i

    @property
    def n_contigs(self) -> int:
        return len(self.names)

    def contig_index(self, chrom: str) -> int:
        if chrom in self._name_to_idx:
            return self._name_to_idx[chrom]
        norm = normalize_contig_name(chrom)
        if norm in self._name_to_idx:
            return self._name_to_idx[norm]
        raise KeyError(f"Contig {chrom!r} not found in reference ({self.names[:6]}...)")

    def has_contig(self, chrom: str) -> bool:
        return chrom in self._name_to_idx or normalize_contig_name(chrom) in self._name_to_idx

    def contig_offset(self, chrom: str) -> int:
        return int(self.offsets[self.contig_index(chrom)])

    def contig_length(self, chrom: str) -> int:
        return int(self.lengths[self.contig_index(chrom)])

    def locate(self, gpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map 1D global positions -> (contig_indices, 0-based local coordinates)."""
        gpos = np.asarray(gpos, dtype=np.int64)
        cidx = np.searchsorted(self.ends, gpos, side="right")
        cidx = np.clip(cidx, 0, self.n_contigs - 1)
        local = gpos - self.offsets[cidx]
        return cidx, local

    def global_pos(self, chrom: str, pos0: int) -> int:
        """Map (contig, 0-based coordinate) -> global flat array offset."""
        idx = self.contig_index(chrom)
        if pos0 < 0 or pos0 >= int(self.lengths[idx]):
            raise IndexError(f"Position {pos0} out of bounds for {chrom} (len={self.lengths[idx]})")
        return int(self.offsets[idx]) + int(pos0)

    def save(self, prefix: Union[str, Path]) -> Tuple[Path, Path]:
        """Save flat uint8 genome as `<prefix>.npy` + `<prefix>.json`."""
        prefix_p = Path(prefix)
        npy_path = prefix_p if prefix_p.suffix == ".npy" else Path(f"{prefix_p}.npy")
        json_path = npy_path.with_suffix(".json")
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, self.codes)
        meta = {
            "names": self.names,
            "lengths": [int(x) for x in self.lengths],
            "offsets": [int(x) for x in self.offsets],
            "source": self.source,
            "sha256": self.sha256,
            "encoding": "A0 C1 G2 T3 N4",
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.npy_path = npy_path
        return npy_path, json_path

    @classmethod
    def open(
        cls,
        path: Union[str, Path],
        mmap: bool = True,
        canonical_only: bool = False,
    ) -> "PackedGenome":
        """
        Open a packed genome from:
          - `<prefix>.npy` + `<prefix>.json` (including `.fragsim.npy` or `.cfdna.npy`)
          - FASTA (`.fa`, `.fasta`, `.fa.gz`, `.fasta.gz`) — automatically caches `<stem>.cfdna.npy`
        """
        p = Path(path)
        if p.suffix == ".json" and p.with_suffix(".npy").exists():
            p = p.with_suffix(".npy")
        if p.suffix == ".npy":
            meta_p = p.with_suffix(".json")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            codes = np.load(p, mmap_mode="r" if mmap else None)
            return cls(
                codes=codes,
                names=meta["names"],
                lengths=meta["lengths"],
                offsets=meta["offsets"],
                source=meta.get("source", p.name),
                sha256=meta.get("sha256", ""),
                npy_path=p,
            )

        # Check for existing cached `.cfdna.npy` or `.fragsim.npy` alongside FASTA
        stem = p.name
        for ext in (".fasta.gz", ".fa.gz", ".fasta", ".fa"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        suffixes = (".canonical.cfdna", ".cfdna", ".fragsim") if canonical_only else (".cfdna", ".fragsim")
        for cache_suffix in suffixes:
            cand_npy = p.parent / f"{stem}{cache_suffix}.npy"
            cand_json = p.parent / f"{stem}{cache_suffix}.json"
            if cand_npy.exists() and cand_json.exists():
                return cls.open(cand_npy, mmap=mmap)

        # Index FASTA once
        contigs = list(GRCH38_CONTIG_LENGTHS.keys()) if canonical_only else None
        genome = cls.from_fasta(p, contigs=contigs)
        cache_prefix = p.parent / (f"{stem}.canonical.cfdna" if canonical_only else f"{stem}.cfdna")
        try:
            genome.save(cache_prefix)
        except OSError:
            pass
        return genome

    @classmethod
    def from_fasta(
        cls,
        fasta_path: Union[str, Path],
        contigs: Optional[Iterable[str]] = None,
        canonical_only: bool = False,
    ) -> "PackedGenome":
        """Parse a plain or gzipped FASTA into a PackedGenome."""
        p = Path(fasta_path)
        if contigs is None and canonical_only:
            contigs = list(GRCH38_CONTIG_LENGTHS.keys())
        allow = {normalize_contig_name(c) for c in contigs} if contigs is not None else None
        opener = gzip.open if p.suffix == ".gz" else open

        names: List[str] = []
        chunks: List[np.ndarray] = []
        cur_name: Optional[str] = None
        cur_buf: List[bytes] = []
        hasher = hashlib.sha256()

        def flush():
            if cur_name is None:
                return
            if allow is not None and normalize_contig_name(cur_name) not in allow:
                return
            raw = b"".join(cur_buf)
            arr = _ASCII_TO_CODE[np.frombuffer(raw, dtype=np.uint8)]
            hasher.update(arr.tobytes())
            names.append(cur_name)
            chunks.append(arr)

        with opener(p, "rb") as fh:
            for line in fh:
                if not line:
                    continue
                if line[0] == 62:  # '>'
                    flush()
                    cur_name = line[1:].split()[0].decode("ascii")
                    cur_buf = []
                else:
                    cur_buf.append(line.strip())
        flush()

        lengths = [len(c) for c in chunks]
        offsets: List[int] = []
        off = 0
        for l in lengths:
            offsets.append(off)
            off += l
        codes = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
        return cls(
            codes=codes,
            names=names,
            lengths=lengths,
            offsets=offsets,
            source=p.name,
            sha256=hasher.hexdigest(),
        )

    @classmethod
    def synthetic_human(
        cls,
        contig_lengths: Optional[Dict[str, int]] = None,
        total_bp: int = 8_000_000,
        seed: int = 12345,
        kmer4_prior: Optional[np.ndarray] = None,
    ) -> "PackedGenome":
        """
        Synthesize a realistic multi-chromosome human-composition genome (CpG-depleted
        3rd-order Markov + 64 kb GC isochores + Alu/LINE poly-A/T homopolymers)
        for zero-download standalone euploid generation, testing, and benchmarking.
        """
        if contig_lengths is None:
            # Scale GRCh38 proportions to total_bp across 1..22, X, Y
            ref_tot = sum(GRCH38_CONTIG_LENGTHS.values())
            contig_lengths = {
                c: max(131_072, int(round(l / ref_tot * total_bp)))
                for c, l in GRCH38_CONTIG_LENGTHS.items()
            }

        rng = np.random.default_rng(seed)
        # Human CpG-depleted 3rd-order Markov transition matrix (64 -> 4)
        if kmer4_prior is not None:
            trans = np.asarray(kmer4_prior, dtype=np.float64).reshape(64, 4) + 1e-7
        else:
            # Biophysical human genome background: ~41% GC, 0.22x CpG depletion, mild A/T runs
            trans = np.zeros((64, 4), dtype=np.float64)
            base_p = np.array([0.270, 0.230, 0.230, 0.270], dtype=np.float64)
            for st in range(64):
                prev = st & 3
                p = base_p.copy()
                if prev == 1:  # C -> G (CpG depletion in human genome!)
                    p[2] *= 0.22
                elif prev == 0:  # A -> A mild homopolymer enrichment
                    p[0] *= 1.08
                elif prev == 3:  # T -> T mild homopolymer enrichment
                    p[3] *= 1.08
                trans[st] = p
        trans /= trans.sum(axis=1, keepdims=True)

        names = list(contig_lengths.keys())
        lengths = [int(contig_lengths[n]) for n in names]
        tot = sum(lengths)
        chunk = 65_536
        n_chunks = (tot + chunk - 1) // chunk

        gc_shifts = rng.normal(0.0, 0.055, size=n_chunks)
        g = np.empty((n_chunks, chunk), dtype=np.uint8)
        g[:, :3] = rng.integers(0, 4, size=(n_chunks, 3), dtype=np.uint8)
        gc_mult = np.exp(gc_shifts[:, None, None] * np.array([-3.0, 3.0, 3.0, -3.0])[None, None, :])
        t_chunk = trans[None, :, :] * gc_mult
        t_chunk /= t_chunk.sum(axis=2, keepdims=True)
        c_chunk = np.cumsum(t_chunk, axis=2)
        c_chunk[:, :, -1] = 1.0

        idx_c = np.arange(n_chunks)
        state = (g[:, 0].astype(np.int32) << 4) | (g[:, 1].astype(np.int32) << 2) | g[:, 2].astype(np.int32)
        block = 4096
        for start in range(3, chunk, block):
            end = min(chunk, start + block)
            u_blk = rng.random((n_chunks, end - start), dtype=np.float32)
            for j, pos in enumerate(range(start, end)):
                u = u_blk[:, j]
                b = (
                    (u >= c_chunk[idx_c, state, 0]).astype(np.uint8)
                    + (u >= c_chunk[idx_c, state, 1]).astype(np.uint8)
                    + (u >= c_chunk[idx_c, state, 2]).astype(np.uint8)
                )
                g[:, pos] = b
                state = ((state & 15) << 2) | b.astype(np.int32)

        flat = g.reshape(-1)[:tot].copy()
        # Inject realistic Alu/LINE poly-A/T tails (~1 per 1.6kb, length 8..20)
        n_poly = max(1, tot // 1600)
        poly_pos = rng.integers(0, max(1, tot - 30), size=n_poly)
        poly_len = rng.integers(8, 21, size=n_poly)
        poly_base = rng.choice(np.array([0, 3], dtype=np.uint8), size=n_poly)
        for p_i, l_i, b_i in zip(poly_pos, poly_len, poly_base):
            flat[p_i : p_i + l_i] = b_i

        offsets: List[int] = []
        off = 0
        for l in lengths:
            offsets.append(off)
            off += l
        return cls(
            codes=flat,
            names=names,
            lengths=lengths,
            offsets=offsets,
            source=f"synthetic_human(seed={seed},bp={tot})",
            sha256=hashlib.sha256(flat[: min(tot, 1_000_000)].tobytes()).hexdigest(),
        )

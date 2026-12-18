"""
Deterministic RFC 1952 streaming gzip writer for cfDNA FASTQ.GZ outputs.

Produces byte-identical compressed output across platforms and runs by fixing
MTIME=0 and OS=255 in every RFC 1952 gzip member header.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path
from typing import BinaryIO, Optional, Union

# RFC 1952 header: ID1=0x1f, ID2=0x8b, CM=8 (deflate), FLG=0, MTIME=0, XFL=0, OS=255 (unknown)
_RFC1952_DETERMINISTIC_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"


def compress_gzip_member(data: bytes, *, level: int = 1) -> bytes:
    """Build a single deterministic RFC 1952 gzip member in memory."""
    raw = bytes(data) if not isinstance(data, bytes) else data
    comp = zlib.compressobj(level=int(level), method=zlib.DEFLATED, wbits=-15)
    deflated = comp.compress(raw) + comp.flush()
    trailer = struct.pack("<II", zlib.crc32(raw) & 0xFFFFFFFF, len(raw) & 0xFFFFFFFF)
    return _RFC1952_DETERMINISTIC_HEADER + deflated + trailer


class DeterministicGzipStreamWriter:
    """
    Context manager streaming deterministic RFC 1952 gzip members directly to disk
    without staging uncompressed files, tracking compressed & uncompressed sizes and SHA-256.
    """

    def __init__(self, path: Union[str, Path], *, level: int = 1) -> None:
        self.path = Path(path)
        self.level = int(level)
        self._fh: Optional[BinaryIO] = None
        self._members_written = 0
        self.compressed_bytes = 0
        self.uncompressed_bytes = 0
        self._compressed_hash = hashlib.sha256()
        self._uncompressed_hash = hashlib.sha256()

    @property
    def compressed_sha256(self) -> str:
        """Hex SHA-256 digest of the compressed bytes written to disk."""
        return self._compressed_hash.hexdigest()

    @property
    def uncompressed_sha256(self) -> str:
        """Hex SHA-256 digest of the uncompressed payload bytes."""
        return self._uncompressed_hash.hexdigest()

    def __enter__(self) -> "DeterministicGzipStreamWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")
        return self

    def write(self, data: Union[bytes, bytearray, memoryview]) -> int:
        """Compress `data` into a deterministic gzip member and write it to the stream."""
        if self._fh is None:
            raise RuntimeError("DeterministicGzipStreamWriter must be used as a context manager")
        raw = bytes(data) if not isinstance(data, bytes) else data
        member = compress_gzip_member(raw, level=self.level)
        self._fh.write(member)
        self._members_written += 1
        self.uncompressed_bytes += len(raw)
        self.compressed_bytes += len(member)
        self._uncompressed_hash.update(raw)
        self._compressed_hash.update(member)
        return len(member)

    def close(self) -> None:
        """Finalize and close the underlying file handle."""
        if self._fh is not None:
            try:
                if self._members_written == 0:
                    empty_member = compress_gzip_member(b"", level=self.level)
                    self._fh.write(empty_member)
                    self._members_written = 1
                    self.compressed_bytes += len(empty_member)
                    self._compressed_hash.update(empty_member)
                self._fh.flush()
            finally:
                self._fh.close()
                self._fh = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "compress_gzip_member",
    "DeterministicGzipStreamWriter",
]

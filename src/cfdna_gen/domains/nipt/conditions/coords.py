"""Catalog / YAML SNV coordinates are 1-based (ClinVar / VCF).

Fragment starts, ``fasta.fetch``, and pysam pileup are 0-based. Treating the
YAML integer as 0-based writes ALT one base downstream; after BWA the
mismatch lands at YAML+1 (production orders ``d41219ba`` / ``22251bd4``).

Use :func:`catalog_pos0` at every sequence-index and pysam site. Keep the
YAML integer as the catalog / samtools / bcftools coordinate.
"""

from __future__ import annotations


def catalog_pos0(position: int) -> int:
    """Convert a 1-based catalog/YAML SNV position to 0-based for fasta/pysam.

    ``position <= 0`` is already an index and is returned unchanged so a
    double convert cannot go negative.
    """
    pos = int(position)
    if pos <= 0:
        return pos
    return pos - 1


def catalog_sam_position(frag_start_0based: int, offset: int) -> int:
    """1-based SAM/pileup coordinate of ``sequence[offset]`` on a plus-sense read."""
    return int(frag_start_0based) + 1 + int(offset)


def pin_catalog_ref_base(seq: str, offset: int, ref: str) -> str:
    """Force the catalog REF base at ``offset`` on a plus-sense fragment.

    Only that catalog site is rewritten — not the rest of the fragment.

    Labelled monogenic spike-in packs sell mixed VAF = ``0.5 × FF``.
    Fetal het carriers get ALT; non-carriers that overlap the site must
    carry catalog REF. Leaving AR substitutions (e.g. Pfeiffer G>A
    background) at the site inflates pileup VAF above the contract.
    """
    if not seq or not ref or offset < 0 or offset >= len(seq):
        return seq
    base = ref[0].upper()
    if seq[offset] == base:
        return seq
    return seq[:offset] + base + seq[offset + 1 :]

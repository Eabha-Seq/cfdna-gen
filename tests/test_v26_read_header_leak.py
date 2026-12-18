"""Read headers on the NIPT v2.7 path carry no ground-truth labels.

The NIPT path is ``make_v26_generator`` / ``make_nipt_generator``
(``FastCfDNAEngine``). These tests generate paired FASTQ on the explicit
synthetic genome (``synthetic=True``) and inspect every header line in R1 and R2.

Two kinds of check, so an opaque id cannot false-positive on a label token:

1. Structure. Every header must match a fixed grammar: ``@`` + one short
   instrument token (letters then digits) + colon-separated integers, with
   an optional ``/1`` or ``/2``. No spaces, so no comment field. The ``+``
   line is bare. R1 and R2 carry the same ids in the same order, ids are
   unique, and the last integer field is the read index and nothing else.
   The header list for every condition is identical to the euploid
   control's header list, so headers cannot depend on condition, fetal
   fraction or ``sample_id``.
2. Tokens. Inside that grammar the only letters are the instrument token,
   so a case-insensitive substring search for label words (condition names,
   T21/T18/T13, fetal, maternal, var/ref, FF codes, gene names, words from
   the caller's ``sample_id``) cannot hit an opaque digit run by chance.
   Pure-digit tokens are never searched.

Labels belong in the metadata JSON and the truth sidecar, not in reads.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Iterable, Iterator

import pytest

from cfdna_gen.domains.nipt import make_nipt_generator, make_v26_generator

N_FRAGMENTS = 2_000
FETAL_FRACTION = 0.10
SEED = 11

# (condition passed to the generator, label-bearing sample_id the caller supplies)
CASES = (
    ("Trisomy 21", "TEST_T21_FF10_00"),
    ("Trisomy 18", "TEST_T18_FF10_trisomy18_fetal_01"),
    ("Trisomy 13", "patau_T13_FF10_maternal_var_02"),
    ("euploid", "TEST_EUPLOID_normal_control_FF10_03"),
    ("Sickle Cell Anemia", "TEST_SickleCellAnemia_HBB_monogenic_FF10_ref_04"),
)

# Neutral id for the euploid reference run that every case is compared with.
CONTROL_SAMPLE_ID = "s0"

HEADER_RE = re.compile(
    r"^@(?P<instrument>[A-Za-z]{1,4}[0-9]{1,6})(?P<fields>(?::[0-9]+)+)(?P<mate>/[12])?$"
)

GENERIC_LABEL_TOKENS = (
    "fetal",
    "maternal",
    "euploid",
    "normal",
    "control",
    "trisomy",
    "monosomy",
    "triploid",
    "aneuploid",
    "monogenic",
    "syndrome",
    "condition",
    "variant",
    "mutant",
    "carrier",
    "spikein",
    "spike_in",
    "truth",
    "var",
    "ref",
    "alt",
    "chr",
    "t21",
    "t18",
    "t13",
    "down",
    "edwards",
    "patau",
    "ff",
)


def _fastq_records(path: Path) -> Iterator[tuple[str, str, str, str]]:
    with gzip.open(path, "rt", encoding="ascii", newline="\n") as handle:
        while True:
            header = handle.readline()
            if not header:
                return
            seq = handle.readline()
            plus = handle.readline()
            qual = handle.readline()
            assert qual, f"truncated FASTQ record in {path}"
            yield header.rstrip("\n"), seq.rstrip("\n"), plus.rstrip("\n"), qual.rstrip("\n")


def _words(text: str) -> list[str]:
    """Lower-case alphanumeric runs that contain at least one letter."""
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w and re.search(r"[a-z]", w)]


def _label_tokens(condition: str, sample_id: str, fetal_fraction: float) -> list[str]:
    """Every label string that must not appear in a header for this sample."""
    tokens: set[str] = set(GENERIC_LABEL_TOKENS)
    name = condition.lower()
    tokens.update({name, name.replace(" ", "_"), name.replace(" ", "")})
    tokens.update(w for w in _words(name) if len(w) >= 3)
    sid = sample_id.lower()
    tokens.update({sid, re.sub(r"[^a-z0-9]", "", sid)})
    tokens.update(w for w in _words(sid) if len(w) >= 2)
    pct = int(round(fetal_fraction * 100))
    tokens.update({f"ff{pct}", f"ff_{pct}", f"ff{pct:02d}", f"{fetal_fraction:.2f}", f"{fetal_fraction:g}"})
    if condition == "Sickle Cell Anemia":
        tokens.update({"hbb", "glu6val", "p.glu6val", "c.20a>t", "sickle", "anemia", "603903"})
    return sorted(tokens)


def _header_label_hits(header: str, tokens: Iterable[str]) -> list[str]:
    low = header.lower()
    return [token for token in tokens if token in low]


def _check_header_structure(header: str) -> re.Match:
    assert not any(ch.isspace() for ch in header), f"header has whitespace / comment field: {header!r}"
    match = HEADER_RE.match(header)
    assert match is not None, f"header outside the opaque grammar: {header!r}"
    return match


def _read_headers(path: Path) -> list[str]:
    headers: list[str] = []
    for header, seq, plus, qual in _fastq_records(path):
        assert plus == "+", f"'+' line repeats data: {plus!r} in {path.name}"
        assert len(seq) == len(qual)
        headers.append(header)
    return headers


def _strip_mate(header: str) -> str:
    return header[:-2] if header.endswith(("/1", "/2")) else header


def assert_headers_label_free(
    r1: Path,
    r2: Path,
    condition: str,
    sample_id: str,
    fetal_fraction: float,
) -> list[str]:
    """Structural and token checks on R1 and R2. Returns the R1 ids (mate stripped)."""
    tokens = _label_tokens(condition, sample_id, fetal_fraction)
    ids_by_mate = []
    for path in (r1, r2):
        headers = _read_headers(path)
        assert headers, f"{path.name} has no reads"
        ids: list[str] = []
        indices: list[int] = []
        for header in headers:
            match = _check_header_structure(header)
            hits = _header_label_hits(header, tokens)
            assert not hits, f"label tokens {hits} in {path.name} header {header!r}"
            ids.append(_strip_mate(header))
            indices.append(int(match.group("fields").rsplit(":", 1)[-1]))
        assert len(set(ids)) == len(ids), f"duplicate read ids in {path.name}"
        start = indices[0]
        assert indices == list(range(start, start + len(indices))), (
            f"last id field in {path.name} is not the plain read index"
        )
        ids_by_mate.append(ids)
    assert ids_by_mate[0] == ids_by_mate[1], "R1 and R2 ids differ"
    return ids_by_mate[0]


@pytest.fixture(scope="module")
def v26_gen():
    gen = make_v26_generator(synthetic=True, backend="cpu", seed=SEED)
    try:
        yield gen
    finally:
        gen.close()


def _generate(gen, condition: str, sample_id: str, out: Path, fetal_fraction: float = FETAL_FRACTION):
    stats = gen.generate_fastq(
        condition_name=condition,
        output_dir=out,
        sample_id=sample_id,
        fetal_fraction=fetal_fraction,
        n_fragments=N_FRAGMENTS,
        seed=SEED,
        chunk_size=N_FRAGMENTS,
    )
    r1 = Path(stats["r1_path"])
    assert stats["r2_path"], "paired output expected"
    r2 = Path(stats["r2_path"])
    assert r1.is_file() and r2.is_file()
    return stats, r1, r2


@pytest.fixture(scope="module")
def control_run(v26_gen, tmp_path_factory):
    out = tmp_path_factory.mktemp("v26_control")
    _, r1, r2 = _generate(v26_gen, "euploid", CONTROL_SAMPLE_ID, out)
    return r1, r2


@pytest.fixture(scope="module")
def control_ids(control_run):
    """R1 ids of the neutral euploid run. Collected only; checked in its own test."""
    r1, _ = control_run
    return [_strip_mate(header) for header in _read_headers(r1)]


class TestV26ReadHeadersCarryNoLabels:
    def test_control_headers_label_free(self, control_run):
        r1, r2 = control_run
        ids = assert_headers_label_free(r1, r2, "euploid", CONTROL_SAMPLE_ID, FETAL_FRACTION)
        assert len(ids) == N_FRAGMENTS

    @pytest.mark.parametrize("condition,sample_id", CASES, ids=[c for c, _ in CASES])
    def test_generate_fastq_headers_label_free(self, v26_gen, control_ids, tmp_path, condition, sample_id):
        stats, r1, r2 = _generate(v26_gen, condition, sample_id, tmp_path)
        assert stats["num_fragments"] == N_FRAGMENTS
        ids = assert_headers_label_free(r1, r2, condition, sample_id, FETAL_FRACTION)
        assert len(ids) == N_FRAGMENTS
        # Same ids as the neutral euploid control: nothing condition- or id-specific.
        assert ids == control_ids
        # The labels are still recorded, in the metadata stats.
        assert stats["sample_id"] == sample_id
        assert stats["fetal_fraction"] == pytest.approx(FETAL_FRACTION)

    def test_headers_do_not_depend_on_fetal_fraction(self, v26_gen, control_ids, tmp_path):
        _, r1, r2 = _generate(v26_gen, "Trisomy 21", "TEST_T21_FF20_05", tmp_path, fetal_fraction=0.20)
        ids = assert_headers_label_free(r1, r2, "Trisomy 21", "TEST_T21_FF20_05", 0.20)
        assert ids == control_ids

    def test_make_nipt_generator_alias_headers_label_free(self, control_ids, tmp_path):
        """``make_nipt_generator`` produces identical label-free opaque headers."""
        assert make_nipt_generator is make_v26_generator
        gen = make_nipt_generator(synthetic=True, backend="cpu", seed=SEED)
        try:
            for tag, condition, sample_id in (
                ("t21", "Trisomy 21", "TEST_T21_FF10_fetal_06"),
                ("t13", "Trisomy 13", "TEST_T13_FF10_fetal_07"),
            ):
                out = tmp_path / tag
                stats, r1, r2 = _generate(gen, condition, sample_id, out)
                assert stats["num_fragments"] == N_FRAGMENTS
                ids = assert_headers_label_free(r1, r2, condition, sample_id, FETAL_FRACTION)
                assert ids == control_ids
        finally:
            gen.close()


class TestHeaderCheckBites:
    """The checker itself must reject headers that carry labels."""

    @pytest.mark.parametrize(
        "header",
        [
            "@TEST_T21_FF10_00:1:1101:000000001",
            "@LH001:1:1101:000000001 fetal",
            "@LH001:1:1101:000000001 TEST_T21_FF10_00",
            "@chr21_5000_+_fetal",
            "@spikein_3_21_5000_+_maternal_var",
            "@T21:1:1101:000000001",
            "@LH001:1:1101:000000001/1 BC:Trisomy21",
        ],
    )
    def test_rejects_label_bearing_headers(self, header):
        tokens = _label_tokens("Trisomy 21", "TEST_T21_FF10_00", FETAL_FRACTION)
        structural_ok = HEADER_RE.match(header) is not None and not any(c.isspace() for c in header)
        assert not structural_ok or _header_label_hits(header, tokens)

    def test_accepts_engine_style_and_opaque_ids(self):
        tokens = _label_tokens("Trisomy 21", "TEST_T21_FF10_00", FETAL_FRACTION)
        for header in (
            "@LH001:1:1101:000000000",
            "@LH001:1:1101:999999999",
            "@ES001:1:1:1:1101:1000:1000/1",
        ):
            _check_header_structure(header)
            assert not _header_label_hits(header, tokens)

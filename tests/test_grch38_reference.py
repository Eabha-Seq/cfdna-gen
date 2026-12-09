"""Default reference resolution. These tests do not download GRCh38."""

import json
from pathlib import Path

import pytest

from cfdna_gen.cli import main
from cfdna_gen.genome import PackedGenome
from cfdna_gen.reference import (
    ReferenceUnavailableError,
    _pack_fasta,
    ensure_grch38_primary,
    resolve_reference,
)


def test_synthetic_sentinel_does_not_download(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("download attempted")

    monkeypatch.setattr("cfdna_gen.reference._download", _boom)
    genome = resolve_reference("synthetic")
    assert genome.source.startswith("synthetic_human")


def test_env_and_config_are_explicit(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("CFDNA_REFERENCE", "synthetic")
    genome = resolve_reference(None)
    assert genome.source.startswith("synthetic_human")

    monkeypatch.delenv("CFDNA_REFERENCE")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"reference": "synthetic"}), encoding="utf-8")
    monkeypatch.setenv("CFDNA_GEN_CONFIG", str(config))
    genome = resolve_reference(None)
    assert genome.source.startswith("synthetic_human")


def test_explicit_path_opens_local_fasta(tmp_path: Path):
    fasta = tmp_path / "tiny.fa"
    fasta.write_text(">1\nACGT\n>2\nTT\n", encoding="ascii")
    genome = resolve_reference(fasta)
    assert genome.total_length == 6
    assert genome.names == ["1", "2"]


def test_missing_path_explains_how_to_continue(tmp_path: Path):
    with pytest.raises(ReferenceUnavailableError, match="--reference synthetic"):
        resolve_reference(tmp_path / "missing.fa")


def test_checksum_mismatch_deletes_the_download(tmp_path: Path, monkeypatch):
    fasta = tmp_path / "Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz"
    fasta.write_bytes(b"not a genome")
    monkeypatch.setattr("cfdna_gen.reference.GRCH38_PRIMARY_SHA256", "a" * 64)
    with pytest.raises(ReferenceUnavailableError, match="sha256 mismatch"):
        ensure_grch38_primary(tmp_path)
    assert not fasta.exists()


def test_download_failure_names_the_pinned_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("cfdna_gen.reference.GRCH38_PRIMARY_SHA256", "b" * 64)

    def _boom(_url, _dest):
        raise ReferenceUnavailableError("network down")

    monkeypatch.setattr("cfdna_gen.reference._download", _boom)
    with pytest.raises(ReferenceUnavailableError, match="network down"):
        ensure_grch38_primary(tmp_path)


def test_pack_fasta_keeps_requested_contigs_only(tmp_path: Path):
    fasta = tmp_path / "tiny.fa"
    fasta.write_text(">1\nACGTACGT\n>MT\nAAAA\n>2\nTTTT\n", encoding="ascii")
    npy = tmp_path / "tiny.canonical.cfdna.npy"
    genome = _pack_fasta(fasta, npy, npy.with_suffix(".json"), {"1": 8, "2": 4}, "tiny", "abc")
    assert genome.names == ["1", "2"]
    assert genome.total_length == 12
    assert bytes(genome.codes[:8]).decode() != ""  # codes are numeric
    assert int(genome.codes[0]) == 0  # A


def test_pack_fasta_rejects_wrong_length(tmp_path: Path):
    fasta = tmp_path / "tiny.fa"
    fasta.write_text(">1\nAC\n", encoding="ascii")
    npy = tmp_path / "tiny.canonical.cfdna.npy"
    with pytest.raises(ReferenceUnavailableError, match="2 bp"):
        _pack_fasta(fasta, npy, npy.with_suffix(".json"), {"1": 4}, "tiny", "abc")
    assert not npy.exists()


def test_synthetic_genome_is_not_grch38():
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=9)
    from cfdna_gen.reference import _assert_grch38_chromosomes

    with pytest.raises(ReferenceUnavailableError, match="GRCh38 primary assembly chromosome"):
        _assert_grch38_chromosomes(genome)


def test_cli_default_asks_for_grch38(monkeypatch, tmp_path: Path, capsys):
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=11)
    calls = []

    def fake(spec=None):
        calls.append(spec)
        return genome

    monkeypatch.setattr("cfdna_gen.cli.resolve_reference", fake)
    code = main(
        ["generate", "-n", "4", "-o", str(tmp_path), "--sample-id", "demo", "--backend", "cpu"]
    )
    assert code == 0
    assert calls == [None]
    payload = json.loads(capsys.readouterr().out)
    assert payload["uses_transformer"] is False
    assert "synthetic_human" in payload["genome_source"]

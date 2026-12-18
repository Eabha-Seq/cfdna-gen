"""Default CLI and API path is the v2.6 engine. Legacy routes warn."""

import importlib.metadata
import json
import subprocess
import sys
import warnings
from pathlib import Path

from cfdna_gen import FastCfDNAEngine, __version__
from cfdna_gen.calibrate import V26_M34_FROZEN_BASE_CONFIG
from cfdna_gen.cli import main
from cfdna_gen.generate import CfDNAGenerator
from cfdna_gen.genome import PackedGenome
from cfdna_gen.model import CfDNACausalLM, CfDNAConfig
from cfdna_gen.profile import FragmentomicsProfile


def test_package_version_is_2_7_0():
    import cfdna_gen

    assert __version__ == "2.7.0"
    dist_loc = Path(str(importlib.metadata.distribution("cfdna-gen").locate_file("cfdna_gen"))).resolve()
    mod_loc = Path(cfdna_gen.__file__).resolve().parent
    if dist_loc == mod_loc:
        assert importlib.metadata.version("cfdna-gen") == "2.7.0"
    proc = subprocess.run(
        [sys.executable, "-m", "cfdna_gen.cli", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "cfdna-gen 2.7.0"


def test_default_engine_profile_matches_frozen_structural_preset(monkeypatch):
    import cfdna_gen.model as model_mod

    def _boom(*_args, **_kwargs):
        raise AssertionError("autoregressive transformer was called")

    monkeypatch.setattr(model_mod.CfDNACausalLM, "from_pretrained", _boom)
    monkeypatch.setattr(model_mod.CfDNACausalLM, "forward", _boom)

    engine = FastCfDNAEngine(
        genome=PackedGenome.synthetic_human(total_bp=300_000, seed=3),
        backend="cpu",
    )
    cfg = V26_M34_FROZEN_BASE_CONFIG
    assert engine.profile.name == "v26_default"
    assert engine.profile.platform == "nextseq_se75"
    assert engine.profile.paired is False
    assert engine.profile.read_length == 75
    assert engine.profile.comp_gc_min == int(cfg["comp_gc_min"])
    assert engine.profile.comp_gc_max == int(cfg["comp_gc_max"])
    assert engine.profile.comp_cpg_max == int(cfg["comp_cpg_max"])
    assert engine.profile.polyg_mode == cfg["polyg_mode"]
    assert engine.profile.polyg_early_mode == cfg["polyg_early_mode"]
    assert engine.profile.proposal_block_size == int(cfg["proposal_block_size"])

    sequences = engine.generate_sequences(n_sequences=4, fragment_lengths=90, target_ff=0.1)
    assert len(sequences) == 4
    assert all(len(seq) == 90 and set(seq) <= set("ACGT") for seq in sequences)


def test_generator_without_arguments_uses_v26_engine(monkeypatch):
    genome = PackedGenome.synthetic_human(total_bp=200_000, seed=4)
    calls = []

    def fake(spec=None):
        calls.append(spec)
        return genome

    monkeypatch.setattr("cfdna_gen.reference.resolve_reference", fake)
    generator = CfDNAGenerator()
    assert calls == [None]
    assert generator.engine.genome is genome
    assert generator.model is None
    assert generator.engine is not None
    assert generator.engine.profile.name == "v26_default"


def test_cli_generate_uses_v26_and_does_not_warn(tmp_path: Path, capsys):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = main(
            [
                "generate",
                "-n",
                "12",
                "-o",
                str(tmp_path),
                "--sample-id",
                "demo",
                "--backend",
                "cpu",
                "--reference",
                "synthetic",
            ]
        )
    assert code == 0
    assert not [item for item in caught if issubclass(item.category, DeprecationWarning)]
    payload = json.loads(capsys.readouterr().out)
    assert payload["engine"] == "FastCfDNAEngine"
    assert payload["profile_name"] == "v26_default"
    assert payload["uses_transformer"] is False
    assert payload["n_fragments"] == 12
    assert "synthetic_human" in payload["genome_source"]
    assert (tmp_path / "demo_R1.fastq.gz").is_file()
    assert not (tmp_path / "demo_R2.fastq.gz").exists()


def test_cli_platform_flag_warns(tmp_path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = main(
            [
                "generate",
                "-n",
                "4",
                "-o",
                str(tmp_path),
                "--sample-id",
                "legacy",
                "--backend",
                "cpu",
                "--platform",
                "hiseq_se50",
                "--reference",
                "synthetic",
            ]
        )
    assert code == 0
    messages = [str(item.message) for item in caught if issubclass(item.category, DeprecationWarning)]
    assert any("--platform" in message and "v26_default" in message for message in messages)


def test_legacy_python_routes_warn(tmp_path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preset = FragmentomicsProfile.default_biophysical("hiseq_se50")
    assert preset.name.startswith("biophysical_")
    assert any("v26_default" in str(item.message) for item in caught if issubclass(item.category, DeprecationWarning))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CfDNAGenerator.fast(backend="cpu", platform="novaseq_pe150", reference="synthetic")
    assert any("platform" in str(item.message) for item in caught if issubclass(item.category, DeprecationWarning))

    config = CfDNAConfig(
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        max_seq_len=32,
        dropout=0.0,
    )
    model = CfDNACausalLM(config)
    model.save_pretrained(tmp_path / "tiny")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generator = CfDNAGenerator.from_pretrained(tmp_path / "tiny", device="cpu")
    assert generator.model is not None
    assert generator.engine is None
    assert any("FastCfDNAEngine" in str(item.message) for item in caught if issubclass(item.category, DeprecationWarning))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CfDNACausalLM.from_pretrained(tmp_path / "tiny", device="cpu")
    assert any(
        "CfDNACausalLM.from_pretrained" in str(item.message)
        for item in caught
        if issubclass(item.category, DeprecationWarning)
    )

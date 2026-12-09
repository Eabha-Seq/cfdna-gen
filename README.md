# cfDNA-Gen

Synthetic cell-free DNA (cfDNA) fragments for research.

The default path is the v2.6 engine, `FastCfDNAEngine`, with the shipped profile `FragmentomicsProfile.v26_default()`. Condition hooks carry 107 configured conditions.

## What the default path does

`FastCfDNAEngine` does not call the autoregressive transformer (`CfDNACausalLM`). It draws fragment start sites from a packed reference genome and keeps or rejects each proposal against the fragmentomics profile weights (end motif, composition, flank, and the other tables stored on the profile).

By default the reference is GRCh38. The first run downloads the Ensembl release 116 primary assembly FASTA, checks its sha256, and packs chromosomes 1 to 22, X, and Y into `~/.cache/cfdna-gen/grch38/`. Later runs reuse that cache. Mitochondrial and unplaced sequences in the same FASTA are not packed. The download does not fall back to a synthetic genome. If it cannot be fetched or the checksum does not match, the command stops and prints the URL, the sha256, and how to point at a local file.

Set `CFDNA_REFERENCE` to a local FASTA or packed `.npy`, or set `"reference"` in `~/.config/cfdna-gen/config.json` (`CFDNA_GEN_CONFIG` overrides that path). `CFDNA_REFERENCE_CACHE` overrides the cache directory. `--reference synthetic` is an explicit offline smoke genome. It is not human reference sequence and it is not the default.

The shipped profile is the NextSeq 75 single-end biophysical parameter set plus the frozen v2.6 structural settings (composition window, poly-G mode, proposal block size). It does not include the cohort-fitted weight file from the internal research run. That fit used public SRA project PRJNA400134, which is research-only while its licence for commercial use is reviewed, and the weight file is not part of this package. Pass `--profile` to load your own `.npz` profile. Sampling still accepts or rejects proposals against the weights on the profile you pass.

`generate_sequences(..., target_gc=...)` accepts `target_gc` so older call sites still run. That method does not apply it. Fetal fraction is the mixture weight on the condition hooks.

## Install

From a checkout:

```bash
pip install -e ".[dev]"
```

The `hub` extra is only for the deprecated transformer checkpoint download.

## Quick start

```bash
cfdna-gen generate -n 1000 -o ./quickstart_out --sample-id demo
```

The first command downloads GRCh38 if it is not cached. The printed JSON sets `engine` to `FastCfDNAEngine`, `profile_name` to `v26_default`, and `uses_transformer` to false. `genome_source` names the GRCh38 primary assembly.

Offline smoke run, not human reference sequence:

```bash
cfdna-gen generate -n 1000 -o ./quickstart_out --sample-id demo --reference synthetic
```

`cfdna-gen --version` prints `cfdna-gen 2.6.0`.

```python
from cfdna_gen import FastCfDNAEngine

engine = FastCfDNAEngine(backend="cpu")  # loads cached GRCh38 primary assembly
sequences = engine.generate_sequences(
    n_sequences=8,
    fragment_lengths=120,
    target_ff=0.10,
)
print(engine.profile.name)
for seq in sequences:
    print(len(seq), seq[:40])
```

See [examples/README.md](examples/README.md) for the same path in small scripts.

## Research records

Files under `docs/` from v2.3 onwards are internal research records, not product or clinical claims. See [docs/RESEARCH_RESULTS_NOTICE.md](docs/RESEARCH_RESULTS_NOTICE.md). The v2.6 baseline of record is [docs/v26/EVAL_V26_BASELINE.md](docs/v26/EVAL_V26_BASELINE.md). Its preregistered verdict is FAIL. Do not cite that file as a performance claim.

PRJNA400134 has no clinical outcome labels, no measured fetal fraction, and no clinical fetal sex labels.

The model card for this package is [MODEL_CARD.md](MODEL_CARD.md).

## Legacy (deprecated)

These routes still run. Each emits `DeprecationWarning` and names `FastCfDNAEngine` with `FragmentomicsProfile.v26_default()` as the replacement.

- `CfDNAGenerator.from_pretrained(...)` and `CfDNACausalLM.from_pretrained(...)` load the old autoregressive transformer.
- `CfDNAGenerator(model=...)` uses that transformer when you already hold a `CfDNACausalLM`.
- `CfDNAGenerator.fast(platform=...)`, `FragmentomicsProfile.default_biophysical(...)`, and CLI `--platform` select the older uncalibrated platform preset. Omit `--platform` for the v2.6 profile.

```python
from cfdna_gen import CfDNAGenerator

generator = CfDNAGenerator.from_pretrained("EabhaSeq/cfdna-gen")
```

## Requirements

- Python 3.10 or later
- PyTorch, NumPy, SciPy, and scikit-learn (installed with the package)
- Optional: `huggingface-hub` and `safetensors`, for the deprecated transformer only

## Citation

```bibtex
@software{cfdna_gen,
  title={cfDNA-Gen: cell-free DNA fragmentomics generator},
  author={Redelinghuys, Kyle},
  year={2026},
  url={https://github.com/Eabha-Seq/cfdna-gen}
}
```

## Licence

This software is dual-licensed:

- Free for academic, research, educational, and personal non-commercial use under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).
- Commercial use requires a separate paid licence. Contact [kyle@eabhaseq.com](mailto:kyle@eabhaseq.com).

See [LICENSE](LICENSE) for the full terms.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

# cfDNA-Gen examples

These scripts use the default v2.6 engine (`FastCfDNAEngine` and `FragmentomicsProfile.v26_default()`). The first run downloads the GRCh38 primary assembly into the local cache. They do not call `CfDNACausalLM`. Pass a synthetic genome only when you explicitly want an offline smoke run.

## Examples

### basic_generation.py

Generate a few fragments with a fixed insert length.

```bash
python basic_generation.py
```

### variable_lengths.py

Draw insert lengths from the profile length ladder at a chosen fetal fraction.

```bash
python variable_lengths.py
```

### batch_generation.py

Write a small FASTQ with `generate_fastq` and print the wall time of that run.

```bash
python batch_generation.py
```

## Running examples

From the repository root, after `pip install -e .`:

```bash
cd examples
python basic_generation.py
```

## Legacy (deprecated)

The old examples called `CfDNAGenerator.from_pretrained("EabhaSeq/cfdna-gen")`, which loads the autoregressive transformer and emits `DeprecationWarning`. That call is documented in the README legacy section. It is not what these scripts run.

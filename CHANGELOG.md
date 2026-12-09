# Changelog

All notable changes to cfDNA-Gen will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.6.0] - 2026-12-09

### Changed

- Default CLI commands `cfdna-gen generate` and `cfdna-gen benchmark`, and default Python constructors `FastCfDNAEngine()`, `CfDNAGenerator()`, and `CfDNAGenerator.fast()`, use `FastCfDNAEngine` with `FragmentomicsProfile.v26_default()`.
- That default path samples chromosomes 1 to 22, X, and Y from the Ensembl release 116 GRCh38 primary assembly (downloaded once, sha256 checked, then cached). `--reference synthetic` is an explicit offline smoke genome.
- That default path does not call the autoregressive transformer. It draws fragments from the packed reference and accepts or rejects them against the profile weights.
- `cfdna-gen --version` reports 2.6.0, matching `cfdna_gen.__version__`.
- README, `MODEL_CARD.md`, and the package description no longer state similarity or fidelity figures. The 1.0.0 similarity figure is withdrawn.

### Deprecated

- `CfDNAGenerator.from_pretrained`, `CfDNACausalLM.from_pretrained`, and `CfDNAGenerator(model=...)` (legacy transformer).
- `FragmentomicsProfile.default_biophysical`, `CfDNAGenerator.fast(platform=...)`, and CLI `--platform` (legacy uncalibrated platform preset).

The replacement named by each warning is `FastCfDNAEngine` with `FragmentomicsProfile.v26_default()`.

## [1.0.0] - 2025-01-01

### Added

- Initial public release
- CfDNAGenerator high-level API for sequence generation
- CfDNACausalLM transformer model
- Support for conditioning on fragment length, GC content, and fetal fraction
- Hugging Face Hub integration for model loading
- FASTQ output support
- Documentation and examples

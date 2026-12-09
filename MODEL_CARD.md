---
language:
  - en
license: other
license_name: polyform-noncommercial-1.0.0
tags:
  - genomics
  - dna
  - bioinformatics
library_name: cfdna-gen
---

# cfDNA-Gen model card

This card describes the package people install from this repository. It is not a clinical validation report.

## Default path

The default generator is `FastCfDNAEngine` with `FragmentomicsProfile.v26_default()`.

That engine does not call the autoregressive transformer. It draws fragment proposals from a packed reference genome and keeps or rejects them against the fragmentomics profile weights.

With no reference argument, the engine loads the Ensembl release 116 GRCh38 primary assembly (chromosomes 1 to 22, X, and Y), downloading it once into a local cache and checking sha256. `--reference synthetic` is an explicit offline smoke genome and is not human reference sequence. This package does not ship the cohort-fitted weight file from the internal research runs.

The shipped v2.6 profile is the NextSeq 75 single-end biophysical parameter set plus the frozen v2.6 structural settings. The cohort fit used PRJNA400134, which is research-only while its licence for commercial use is reviewed. Pass your own `.npz` profile if you have one. Sampling still uses the weights on the active profile.

Condition hooks carry 107 configured conditions.

## What this card does not claim

There is no supported figure for similarity to real sequencing data, and no supported fidelity, sensitivity, or clinical claim. Earlier public text that quoted those figures is withdrawn.

Internal research records live under `docs/`, including `docs/v26/EVAL_V26_BASELINE.md`. They are not product claims. The preregistered v2.6 verdict in that baseline is FAIL. See `docs/RESEARCH_RESULTS_NOTICE.md`.

PRJNA400134 has no clinical outcome labels, no measured fetal fraction, and no clinical fetal sex labels.

## Legacy transformer

`CfDNACausalLM` and `CfDNAGenerator.from_pretrained` still load the older autoregressive checkpoint, including from the Hugging Face Hub repo `EabhaSeq/cfdna-gen` when the `hub` extra is installed. That route is deprecated and emits `DeprecationWarning`. It is not the default path.

## Intended use

Research generation of synthetic cfDNA fragments. Not a diagnostic device and not a clinical test.

## Licence

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) for non-commercial use. Commercial use needs a separate licence: kyle@eabhaseq.com.

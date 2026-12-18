"""
cfDNA-Gen: cell-free DNA fragmentomics generator (v2.7.0+).

The default path is `FastCfDNAEngine` with `FragmentomicsProfile.v26_default()`
and the Ensembl GRCh38 primary assembly (chromosomes 1 to 22, X, and Y).
That engine draws fragment proposals from that reference and keeps or rejects
them against the profile weights. It does not call the autoregressive
transformer. `--reference synthetic` is an explicit offline smoke genome.

Also provides:
  - `PackedGenome`: flat mmap uint8 genome loader and synthetic human genome builder.
  - `FragmentomicsProfile`: v2.6 default profile, legacy platform presets, and `.npz` I/O.
  - `ConditionHooks` & `ContributorSpec`: generalized multi-contributor dosage, mixture,
    variant, and epigenetic hooks. 107 configured NIPT conditions in `cfdna_gen.domains.nipt`.
  - `ProfileCalibrator`: fragmentomics evaluation and cohort calibration utilities.
  - Legacy `CfDNAGenerator.from_pretrained`, `CfDNACausalLM`, and `CfDNAConfig`
    (deprecated; they emit DeprecationWarning).

Top-level torch-dependent exports are loaded lazily via PEP 562 `__getattr__`
so lightweight metadata/condition/seed imports (e.g. `cfdna_gen.domains.nipt.conditions`
and `cfdna_gen.domains.nipt.sample_rng`) never force a PyTorch import.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

from ._version import __version__

__author__ = "Kyle Redelinghuys"
__email__ = "kyle@eabhaseq.com"

_LAZY_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    ".core.calibrate": (
        "CHM13_SATELLITE_CLASSES",
        "V26_M34_FROZEN_BASE_CONFIG",
        "V26_M34_FROZEN_CANDIDATE_ID",
        "V26_M34_FROZEN_LATENT_KWARGS",
        "V26_M34_FROZEN_SOURCE_COMMIT",
        "ProfileCalibrator",
        "assert_zero_leakage",
        "build_biophysical_cov_basis",
        "build_chm13_satellite_pool",
        "build_grch38_low_mapq_pool",
        "build_repeat_pool_from_fasta",
        "calibrate_aligner_survival",
        "calibrate_post_alignment_theta",
        "classify_censat_bed_name",
        "compute_feature_vector",
        "evaluate_realism",
        "fit_bin_coverage",
        "fit_clinical_bin_coverage",
        "fit_closed_loop_pipeline_theta",
        "fit_context_error_model",
        "fit_physical_latent_model",
        "fit_pileup_hotspots",
        "fit_qc_latents",
        "get_v26_m34_frozen_config",
        "load_ucsc_cpg_islands",
        "log_calibration_inputs",
        "recenter_physical_latents_full_engine",
        "select_physical_latent_hyperparams_cv",
        "select_post_pca_rank_cv",
    ),
    ".core.end_model": (
        "N_END6",
        "N_END7",
        "build_genome_block_max",
        "build_pool_end7_comp_joint",
        "build_pool_row_max",
        "build_proposal_end6_counts",
        "build_proposal_end7_comp_joint",
        "build_proposal_end7_counts",
        "compute_comp_bin_index",
        "compute_exact_combined_max",
        "encode_end6",
        "encode_end7",
        "eval_cgi_mult_np",
        "eval_cgi_mult_torch",
        "eval_flank_logw_np",
        "eval_flank_logw_torch",
        "extract_bam_end6_counts",
        "extract_bam_end7_counts",
        "extract_sequences_end6_counts",
        "extract_sequences_end7_comp_joint",
        "extract_sequences_end7_counts",
        "fit_end6_table",
        "fit_end7_table",
        "fit_joint_end7_comp_flank_table",
        "fit_joint_end7_comp_table",
    ),
    ".core.engine": (
        "FastCfDNAEngine",
        "GenerationResult",
    ),
    ".core.fast_features": (
        "FEATURE_BLOCK_SLICES",
        "compute_feature_counts_np",
        "compute_feature_counts_torch",
        "compute_feature_vector_torch",
        "extract_features_from_fastq",
        "extract_features_from_rendered",
        "feature_vector_from_counts",
    ),
    ".generate": ("CfDNAGenerator",),
    ".core.genome": (
        "GRCH38_CONTIG_LENGTHS",
        "GRCH38_PAR_REGIONS",
        "PackedGenome",
    ),
    ".core.hooks": (
        "ConditionHooks",
        "ContributorSpec",
        "EpigeneticShift",
        "FocusRegion",
        "InversionSpec",
        "PointMutation",
        "RegionalDosage",
        "RepeatExpansionSpec",
        "UPDInterval",
    ),
    ".model": (
        "CfDNACausalLM",
        "CfDNAConfig",
    ),
    ".core.profile": (
        "FEATURE_DIM",
        "FragmentomicsProfile",
    ),
    ".tokens": (
        "TOKEN_A",
        "TOKEN_BOS",
        "TOKEN_C",
        "TOKEN_EOS",
        "TOKEN_G",
        "TOKEN_PAD",
        "TOKEN_T",
        "VOCAB_SIZE",
        "get_ff_bin_token",
        "get_gc_bin_token",
        "get_len_bin_token",
        "sequence_to_tokens",
        "tokens_to_sequence",
    ),
}

_LAZY_NAME_TO_MODULE: dict[str, str] = {
    name: mod for mod, names in _LAZY_SUBMODULE_EXPORTS.items() for name in names
}

__all__ = [
    # v2 Ultra-Fast Physics Engine
    "FastCfDNAEngine",
    "GenerationResult",
    "N_END6",
    "N_END7",
    "encode_end6",
    "encode_end7",
    "compute_comp_bin_index",
    "compute_exact_combined_max",
    "extract_sequences_end6_counts",
    "extract_sequences_end7_counts",
    "extract_sequences_end7_comp_joint",
    "extract_bam_end6_counts",
    "extract_bam_end7_counts",
    "build_proposal_end6_counts",
    "build_proposal_end7_counts",
    "build_proposal_end7_comp_joint",
    "build_pool_end7_comp_joint",
    "build_genome_block_max",
    "build_pool_row_max",
    "eval_flank_logw_np",
    "eval_flank_logw_torch",
    "eval_cgi_mult_np",
    "eval_cgi_mult_torch",
    "fit_end6_table",
    "fit_end7_table",
    "fit_joint_end7_comp_table",
    "fit_joint_end7_comp_flank_table",
    "FEATURE_BLOCK_SLICES",
    "compute_feature_counts_np",
    "compute_feature_counts_torch",
    "compute_feature_vector_torch",
    "feature_vector_from_counts",
    "extract_features_from_fastq",
    "extract_features_from_rendered",
    "PackedGenome",
    "GRCH38_CONTIG_LENGTHS",
    "GRCH38_PAR_REGIONS",
    "FragmentomicsProfile",
    "FEATURE_DIM",
    "ConditionHooks",
    "ContributorSpec",
    "RegionalDosage",
    "PointMutation",
    "RepeatExpansionSpec",
    "InversionSpec",
    "UPDInterval",
    "EpigeneticShift",
    "FocusRegion",
    "ProfileCalibrator",
    "compute_feature_vector",
    "evaluate_realism",
    "calibrate_aligner_survival",
    "fit_bin_coverage",
    "build_biophysical_cov_basis",
    "fit_clinical_bin_coverage",
    "select_post_pca_rank_cv",
    "fit_qc_latents",
    "fit_closed_loop_pipeline_theta",
    "fit_context_error_model",
    "fit_physical_latent_model",
    "select_physical_latent_hyperparams_cv",
    "CHM13_SATELLITE_CLASSES",
    "classify_censat_bed_name",
    "build_chm13_satellite_pool",
    "load_ucsc_cpg_islands",
    "build_repeat_pool_from_fasta",
    "build_grch38_low_mapq_pool",
    "fit_pileup_hotspots",
    "calibrate_post_alignment_theta",
    "log_calibration_inputs",
    "assert_zero_leakage",
    "V26_M34_FROZEN_CANDIDATE_ID",
    "V26_M34_FROZEN_SOURCE_COMMIT",
    "V26_M34_FROZEN_BASE_CONFIG",
    "V26_M34_FROZEN_LATENT_KWARGS",
    "get_v26_m34_frozen_config",
    # Main API & Legacy AR Compatibility
    "CfDNAGenerator",
    "CfDNACausalLM",
    "CfDNAConfig",
    # Tokens
    "TOKEN_A",
    "TOKEN_C",
    "TOKEN_G",
    "TOKEN_T",
    "TOKEN_BOS",
    "TOKEN_EOS",
    "TOKEN_PAD",
    "VOCAB_SIZE",
    # Token utilities
    "tokens_to_sequence",
    "sequence_to_tokens",
    "get_ff_bin_token",
    "get_len_bin_token",
    "get_gc_bin_token",
    # Version
    "__version__",
]


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_NAME_TO_MODULE.get(name)
    if mod_rel is not None:
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


warnings.filterwarnings("default", category=DeprecationWarning, module=r"cfdna_gen")

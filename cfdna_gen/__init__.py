"""
cfDNA-Gen v2: Ultra-Fast, 99%+ Faithful Cell-Free DNA Fragmentomics Generator.

Provides:
  - `FastCfDNAEngine`: 100x-576x faster 2-stage cascaded nucleosome & cleavage
    physics engine (CUDA GPU & Multi-Core CPU), procedural zero-patient-data
    diploid/triploid/UPD haplotypes, and coupled sequencer Q/error physics.
  - `PackedGenome`: Flat mmap uint8 human genome loader & synthetic human genome builder.
  - `FragmentomicsProfile`: Commercially clean biophysical default profile + compact `.npz/.json` I/O.
  - `ConditionHooks`: Exact base-pair dosage, multi-contributor plasma mixing, SNV/indel,
    repeat expansion, inversion, UPD, and epigenetic hook protocol for downstream tools.
  - `ProfileCalibrator` & `evaluate_realism`: 862-feature fragmentomics evaluation +
    Exact Newton-Raphson & Fisher-Rao cohort calibration.
  - Backward-compatible `CfDNAGenerator` (with `CfDNAGenerator.fast()`), `CfDNACausalLM`,
    `CfDNAConfig`, and token utilities.
"""

from ._version import __version__
from .calibrate import (
    CHM13_SATELLITE_CLASSES,
    ProfileCalibrator,
    assert_zero_leakage,
    build_biophysical_cov_basis,
    build_chm13_satellite_pool,
    build_grch38_low_mapq_pool,
    build_repeat_pool_from_fasta,
    calibrate_aligner_survival,
    calibrate_post_alignment_theta,
    classify_censat_bed_name,
    compute_feature_vector,
    evaluate_realism,
    fit_bin_coverage,
    fit_clinical_bin_coverage,
    fit_closed_loop_pipeline_theta,
    fit_context_error_model,
    fit_physical_latent_model,
    fit_pileup_hotspots,
    fit_qc_latents,
    load_ucsc_cpg_islands,
    log_calibration_inputs,
    select_physical_latent_hyperparams_cv,
    select_post_pca_rank_cv,
)
from .end_model import (
    N_END6,
    N_END7,
    build_genome_block_max,
    build_pool_end7_comp_joint,
    build_pool_row_max,
    build_proposal_end6_counts,
    build_proposal_end7_comp_joint,
    build_proposal_end7_counts,
    compute_comp_bin_index,
    compute_exact_combined_max,
    encode_end6,
    encode_end7,
    eval_cgi_mult_np,
    eval_cgi_mult_torch,
    eval_flank_logw_np,
    eval_flank_logw_torch,
    extract_bam_end6_counts,
    extract_bam_end7_counts,
    extract_sequences_end6_counts,
    extract_sequences_end7_comp_joint,
    extract_sequences_end7_counts,
    fit_end6_table,
    fit_end7_table,
    fit_joint_end7_comp_flank_table,
    fit_joint_end7_comp_table,
)
from .engine import FastCfDNAEngine, GenerationResult
from .fast_features import (
    FEATURE_BLOCK_SLICES,
    compute_feature_counts_np,
    compute_feature_counts_torch,
    compute_feature_vector_torch,
    extract_features_from_fastq,
    extract_features_from_rendered,
    feature_vector_from_counts,
)
from .generate import CfDNAGenerator
from .genome import GRCH38_CONTIG_LENGTHS, GRCH38_PAR_REGIONS, PackedGenome
from .hooks import (
    ConditionHooks,
    ContributorSpec,
    EpigeneticShift,
    FocusRegion,
    InversionSpec,
    PointMutation,
    RegionalDosage,
    RepeatExpansionSpec,
    UPDInterval,
)
from .model import CfDNACausalLM, CfDNAConfig
from .profile import FEATURE_DIM, FragmentomicsProfile
from .tokens import (
    TOKEN_A,
    TOKEN_BOS,
    TOKEN_C,
    TOKEN_EOS,
    TOKEN_G,
    TOKEN_PAD,
    TOKEN_T,
    VOCAB_SIZE,
    get_ff_bin_token,
    get_gc_bin_token,
    get_len_bin_token,
    sequence_to_tokens,
    tokens_to_sequence,
)

__author__ = "Kyle Redelinghuys"
__email__ = "kyle@eabhaseq.com"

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

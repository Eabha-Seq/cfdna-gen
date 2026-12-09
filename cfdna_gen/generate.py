"""
High-level API for cfDNA sequence generation.

The default object is a thin wrapper around ``FastCfDNAEngine`` and
``FragmentomicsProfile.v26_default()``. That path does not call the
autoregressive transformer.

``CfDNAGenerator.from_pretrained`` and ``CfDNAGenerator(model=...)`` remain
callable. They load the legacy transformer and emit ``DeprecationWarning``.

Example:
    >>> from cfdna_gen import FastCfDNAEngine
    >>> engine = FastCfDNAEngine(backend="cpu")
    >>> sequences = engine.generate_sequences(n_sequences=8, fragment_lengths=120, target_ff=0.10)
"""

import warnings
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch

from .model import CfDNACausalLM
from .tokens import (
    TOKEN_EOS,
    TOKEN_PAD,
    get_ff_bin_token,
    get_gc_bin_token,
    get_len_bin_token,
    tokens_to_sequence,
)

__all__ = ["CfDNAGenerator"]


_LEGACY_TRANSFORMER_WARNING = (
    "This entry point uses the legacy autoregressive transformer (CfDNACausalLM). "
    "It is deprecated. Use FastCfDNAEngine with FragmentomicsProfile.v26_default(). "
    "That path samples fragments from the packed reference and accepts or rejects "
    "them against the profile weights. It does not call the transformer."
)


class CfDNAGenerator:
    """
    High-level API for generating synthetic cfDNA sequences.

    With no model argument this wraps ``FastCfDNAEngine`` and the v2.6 profile.
    Passing a ``CfDNACausalLM`` keeps the legacy transformer path and warns.

    Attributes:
        model: Legacy CfDNACausalLM, or None on the default engine path
        device: Device generation runs on
        engine: FastCfDNAEngine on the default path, else None
    """

    def __init__(
        self,
        model: Optional[CfDNACausalLM] = None,
        device: Optional[str] = None,
        engine=None,
        *,
        _legacy_warned: bool = False,
    ):
        """
        Initialize the generator.

        Args:
            model: Legacy CfDNACausalLM. Deprecated.
            device: Device to run generation on ('cpu', 'cuda', 'auto')
            engine: FastCfDNAEngine. Created with the v2.6 profile when both
                model and engine are omitted.
            _legacy_warned: Internal. Skip a second warning when the caller
                already warned.
        """
        if model is not None and not _legacy_warned:
            warnings.warn(_LEGACY_TRANSFORMER_WARNING, DeprecationWarning, stacklevel=2)
        self.engine = engine
        self.model = model

        if self.engine is None and self.model is None:
            from .engine import FastCfDNAEngine

            self.engine = FastCfDNAEngine(backend="auto" if device in (None, "auto") else ("cuda" if "cuda" in str(device) else "cpu"), device=device if device not in (None, "auto") else None)

        if self.engine is not None:
            self.device = str(self.engine.device) if self.engine.device is not None else "cpu"
        else:
            if device is None or device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            self.model = self.model.to(self.device)
            self.model.eval()

    @classmethod
    def fast(
        cls,
        reference: Optional[Union[str, Path]] = None,
        profile: Optional[Union[str, Path]] = None,
        platform: Optional[str] = None,
        backend: str = "auto",
        device: Optional[str] = None,
    ) -> "CfDNAGenerator":
        """
        Build a generator on ``FastCfDNAEngine``.

        The default profile is ``FragmentomicsProfile.v26_default()``.
        The default reference is the GRCh38 primary assembly.
        ``reference='synthetic'`` is the explicit offline smoke genome.
        ``platform`` selects the legacy uncalibrated preset and warns.
        """
        from .engine import FastCfDNAEngine
        from .profile import FragmentomicsProfile
        from .reference import resolve_reference

        genome = resolve_reference(reference)
        if isinstance(profile, FragmentomicsProfile):
            prof = profile
        elif profile is not None:
            prof = FragmentomicsProfile.load(profile)
        elif platform is not None:
            warnings.warn(
                "CfDNAGenerator.fast(platform=...) selects the legacy uncalibrated preset. "
                "It is deprecated. Omit platform to use FragmentomicsProfile.v26_default() "
                "with FastCfDNAEngine.",
                DeprecationWarning,
                stacklevel=2,
            )
            prof = FragmentomicsProfile.default_biophysical(platform=platform, warn=False)
        else:
            prof = FragmentomicsProfile.v26_default()
        eng = FastCfDNAEngine(genome=genome, profile=prof, backend=backend, device=device)
        return cls(model=None, device=device, engine=eng)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: Union[str, Path],
        device: Optional[str] = None,
    ) -> "CfDNAGenerator":
        """
        Load the legacy autoregressive transformer.

        Deprecated. Use ``FastCfDNAEngine`` with ``FragmentomicsProfile.v26_default()``.

        Args:
            path_or_repo: Local path to a model directory, or a Hugging Face repo id
            device: Device to run generation on ('cpu', 'cuda', 'auto')

        Returns:
            CfDNAGenerator bound to the legacy transformer
        """
        warnings.warn(_LEGACY_TRANSFORMER_WARNING, DeprecationWarning, stacklevel=2)
        model = CfDNACausalLM.from_pretrained(path_or_repo, device=device, warn=False)
        return cls(model, device=device, _legacy_warned=True)

    def generate(
        self,
        n_sequences: int,
        fragment_lengths: Union[int, List[int], np.ndarray],
        target_gc: Optional[float] = 0.42,
        target_ff: Optional[float] = 0.10,
        temperature: float = 0.95,
        top_p: float = 0.96,
        batch_size: int = 128,
        show_progress: bool = False,
    ) -> List[str]:
        """
        Generate synthetic cfDNA sequences.

        Args:
            n_sequences: Number of sequences to generate
            fragment_lengths: Target fragment length(s) in base pairs.
                Can be a single int (same for all), list, or numpy array.
            target_gc: GC value. The legacy transformer conditions on it.
                The v2.6 engine path accepts the argument and does not apply it.
            target_ff: Fetal fraction mixture weight (0.0-0.5). Default is 0.10.
            temperature: Sampling temperature. Higher = more random. Default 0.95.
            top_p: Nucleus sampling threshold. Default 0.96.
            batch_size: Number of sequences to generate per batch. Default 128.
            show_progress: Whether to show a progress bar. Default False.

        Returns:
            List of DNA sequence strings (A, C, G, T)

        Example:
            >>> # Generate 100 sequences of ~165bp
            >>> sequences = generator.generate(
            ...     n_sequences=100,
            ...     fragment_lengths=165,
            ...     target_gc=0.42,
            ...     target_ff=0.10,
            ... )
            >>>
            >>> # Generate with varying lengths
            >>> import numpy as np
            >>> lengths = np.random.normal(167, 12, size=100).astype(int)
            >>> sequences = generator.generate(
            ...     n_sequences=100,
            ...     fragment_lengths=lengths,
            ... )
        """
        # Handle fragment lengths
        if isinstance(fragment_lengths, int):
            lengths = np.full(n_sequences, fragment_lengths)
        elif isinstance(fragment_lengths, list):
            lengths = np.array(fragment_lengths)
            if len(lengths) == 1:
                lengths = np.full(n_sequences, lengths[0])
        else:
            lengths = np.asarray(fragment_lengths)

        if len(lengths) != n_sequences:
            raise ValueError(
                f"fragment_lengths has {len(lengths)} elements but n_sequences={n_sequences}"
            )

        if self.engine is not None:
            return self.engine.generate_sequences(
                n_sequences=n_sequences,
                fragment_lengths=lengths,
                target_gc=target_gc,
                target_ff=target_ff,
            )

        # Legacy AR generation in batches
        all_sequences = []
        n_batches = (n_sequences + batch_size - 1) // batch_size

        iterator = range(n_batches)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Generating", unit="batch")
            except ImportError:
                pass

        for batch_idx in iterator:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_sequences)
            batch_lengths = lengths[start_idx:end_idx]

            batch_sequences = self._generate_batch(
                batch_lengths=batch_lengths,
                target_gc=target_gc,
                target_ff=target_ff,
                temperature=temperature,
                top_p=top_p,
            )
            all_sequences.extend(batch_sequences)

        return all_sequences

    def _generate_batch(
        self,
        batch_lengths: np.ndarray,
        target_gc: Optional[float],
        target_ff: Optional[float],
        temperature: float,
        top_p: float,
    ) -> List[str]:
        """Generate a batch of sequences."""
        batch_size = len(batch_lengths)
        device = self.device

        # Build condition tokens
        condition_tokens = []
        for length in batch_lengths:
            tokens = [
                get_len_bin_token(int(length)),
            ]
            if target_gc is not None:
                tokens.append(get_gc_bin_token(target_gc))
            if target_ff is not None:
                tokens.append(get_ff_bin_token(target_ff))
            condition_tokens.append(tokens)

        # Pad to same length
        max_cond_len = max(len(t) for t in condition_tokens)
        condition_tokens = [
            t + [0] * (max_cond_len - len(t)) for t in condition_tokens
        ]

        # Convert to tensors
        condition_tokens = torch.tensor(condition_tokens, dtype=torch.long, device=device)
        fragment_lengths = torch.tensor(batch_lengths, dtype=torch.long, device=device)

        target_gc_tensor = None
        target_ff_tensor = None
        if target_gc is not None:
            target_gc_tensor = torch.full((batch_size,), target_gc, device=device)
        if target_ff is not None:
            target_ff_tensor = torch.full((batch_size,), target_ff, device=device)

        # Generate
        max_length = int(batch_lengths.max()) + 10
        with torch.no_grad():
            generated_tokens = self.model.generate(
                condition_tokens=condition_tokens,
                fragment_length=fragment_lengths,
                target_gc=target_gc_tensor,
                target_ff=target_ff_tensor,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                enforce_length=True,
            )

        # Convert to sequences
        sequences = []
        for i, tokens in enumerate(generated_tokens):
            # Remove EOS and PAD tokens
            seq_tokens = []
            for t in tokens.cpu().numpy():
                if t == TOKEN_EOS or t == TOKEN_PAD:
                    break
                seq_tokens.append(t)
            seq = tokens_to_sequence(seq_tokens)
            sequences.append(seq)

        return sequences

    def generate_with_metadata(
        self,
        n_sequences: int,
        fragment_lengths: Union[int, List[int], np.ndarray],
        target_gc: Optional[float] = 0.42,
        target_ff: Optional[float] = 0.10,
        **kwargs,
    ) -> List[dict]:
        """
        Generate sequences with metadata.

        Returns a list of dicts with 'sequence', 'length', 'gc_content', etc.

        Args:
            n_sequences: Number of sequences to generate
            fragment_lengths: Target fragment length(s) in base pairs
            target_gc: Target GC content (0.0-1.0)
            target_ff: Target fetal fraction (0.0-0.5)
            **kwargs: Additional arguments passed to generate()

        Returns:
            List of dicts with sequence and metadata

        Example:
            >>> results = generator.generate_with_metadata(
            ...     n_sequences=10,
            ...     fragment_lengths=165,
            ... )
            >>> for r in results[:3]:
            ...     print(f"Length: {r['length']}, GC: {r['gc_content']:.2f}")
        """
        sequences = self.generate(
            n_sequences=n_sequences,
            fragment_lengths=fragment_lengths,
            target_gc=target_gc,
            target_ff=target_ff,
            **kwargs,
        )

        results = []
        for seq in sequences:
            gc_count = seq.count('G') + seq.count('C')
            gc_content = gc_count / len(seq) if len(seq) > 0 else 0.0

            results.append({
                'sequence': seq,
                'length': len(seq),
                'gc_content': gc_content,
                'target_gc': target_gc,
                'target_ff': target_ff,
            })

        return results

    def generate_fastq(
        self,
        n_sequences: int,
        fragment_lengths: Union[int, List[int], np.ndarray],
        output_path: Union[str, Path],
        target_gc: Optional[float] = 0.42,
        target_ff: Optional[float] = 0.10,
        quality_score: int = 30,
        **kwargs,
    ) -> int:
        """
        Generate sequences and write directly to a FASTQ file.

        Args:
            n_sequences: Number of sequences to generate
            fragment_lengths: Target fragment length(s) in base pairs
            output_path: Path to output FASTQ file (.fastq or .fastq.gz)
            target_gc: Target GC content (0.0-1.0)
            target_ff: Target fetal fraction (0.0-0.5)
            quality_score: Phred quality score for all bases (default: 30)
            **kwargs: Additional arguments passed to generate()

        Returns:
            Number of sequences written

        Example:
            >>> generator.generate_fastq(
            ...     n_sequences=10000,
            ...     fragment_lengths=165,
            ...     output_path="synthetic.fastq.gz",
            ... )
        """
        import gzip

        output_path = Path(output_path)
        sequences = self.generate(
            n_sequences=n_sequences,
            fragment_lengths=fragment_lengths,
            target_gc=target_gc,
            target_ff=target_ff,
            **kwargs,
        )

        quality_char = chr(quality_score + 33)

        open_fn = gzip.open if str(output_path).endswith('.gz') else open
        mode = 'wt' if str(output_path).endswith('.gz') else 'w'

        with open_fn(output_path, mode) as f:
            for i, seq in enumerate(sequences):
                f.write(f"@synthetic_cfdna_{i:08d}\n")
                f.write(f"{seq}\n")
                f.write("+\n")
                f.write(f"{quality_char * len(seq)}\n")

        return len(sequences)

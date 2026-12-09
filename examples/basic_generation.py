#!/usr/bin/env python3
"""Generate a few cfDNA fragments with the default v2.6 engine.

The constructor loads the cached GRCh38 primary assembly and downloads it on the first run.
"""

from cfdna_gen import FastCfDNAEngine


def main():
    engine = FastCfDNAEngine(backend="cpu")
    print(f"profile={engine.profile.name} platform={engine.profile.platform}")
    sequences = engine.generate_sequences(
        n_sequences=8,
        fragment_lengths=120,
        target_ff=0.10,
    )
    for i, seq in enumerate(sequences, start=1):
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        print(f"{i}: len={len(seq)} gc={gc:.2f} {seq[:40]}")


if __name__ == "__main__":
    main()

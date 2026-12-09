#!/usr/bin/env python3
"""Write a small FASTQ with the default v2.6 engine and print the wall time.

The constructor loads the cached GRCh38 primary assembly and downloads it on the first run.
"""

import tempfile
import time
from pathlib import Path

from cfdna_gen import FastCfDNAEngine


def main():
    engine = FastCfDNAEngine(backend="cpu")
    print(f"profile={engine.profile.name} platform={engine.profile.platform}")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "batch"
        t0 = time.perf_counter()
        result = engine.generate_fastq(
            n_fragments=200,
            output_dir=out,
            sample_id="batch",
            seed=3,
            write_truth=False,
        )
        elapsed = time.perf_counter() - t0
        print(f"fragments={result.n_fragments} seconds={elapsed:.2f}")
        print(f"r1={result.r1_path.name}")


if __name__ == "__main__":
    main()

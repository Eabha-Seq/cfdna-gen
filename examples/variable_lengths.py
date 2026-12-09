#!/usr/bin/env python3
"""Draw cfDNA insert lengths from the v2.6 profile length ladder.

The constructor loads the cached GRCh38 primary assembly and downloads it on the first run.
"""

import numpy as np

from cfdna_gen import FastCfDNAEngine
from cfdna_gen.hooks import ConditionHooks


def main():
    engine = FastCfDNAEngine(backend="cpu")
    fetal_fraction = 0.10
    hooks = ConditionHooks.euploid(fetal_fraction=fetal_fraction, fetal_sex="female")
    result = engine.generate_fragments(40, hooks=hooks, seed=7)
    lengths = np.asarray(result["lengths"])
    print(f"profile={engine.profile.name} fetal_fraction={fetal_fraction}")
    print(f"n={len(lengths)} mean={lengths.mean():.1f} min={lengths.min()} max={lengths.max()}")
    for i, seq in enumerate(result["sequences"][:5], start=1):
        print(f"  {i}. len={len(seq)} {seq[:40]}")


if __name__ == "__main__":
    main()

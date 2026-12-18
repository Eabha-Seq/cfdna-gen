"""Backward-compatible module alias for `cfdna_gen.core.haplotypes`."""

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("cfdna_gen.core.haplotypes")

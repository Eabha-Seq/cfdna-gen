"""Allow `python -m cfdna_gen.cli ...` invocation."""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())

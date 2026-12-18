"""Unified CLI package for cfdna-gen."""

from ..core.reference import resolve_reference
from .main import main

__all__ = ["main", "resolve_reference"]

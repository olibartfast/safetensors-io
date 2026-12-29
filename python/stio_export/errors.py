"""Errors raised by stio-export."""

from __future__ import annotations


class ExportError(RuntimeError):
    """A safetensors model or a requested export backend could not be processed."""

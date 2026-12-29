"""Export manifest writer."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .model import ModelInfo

SCHEMA = "stio-export.manifest.v1"


def build_manifest(
    info: ModelInfo,
    requested_backends: list[str],
    task: str | None,
    inferred_task: str | None,
    backend_results: dict[str, Any],
    ok: bool,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "ok": ok,
        "tool": {"name": "stio-export", "version": __version__},
        "source": info.to_dict(),
        "task": task,
        "inferred_task": inferred_task,
        "requested_backends": list(requested_backends),
        "backends": backend_results,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)

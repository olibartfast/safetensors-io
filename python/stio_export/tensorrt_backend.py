"""TensorRT engine building from ONNX via trtexec."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ExportError

_PRECISIONS = ("fp32", "fp16", "bf16", "int8")


@dataclass
class TensorRTOptions:
    trtexec: str | None = None
    precision: str = "fp32"
    workspace_mb: int | None = None
    shapes: str | None = None
    opt_level: int | None = None
    extra_args: list[str] = field(default_factory=list)


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_trtexec(explicit: str | None = None) -> str:
    if explicit:
        path = Path(explicit).expanduser()
        if not _is_executable(path):
            raise ExportError(f"trtexec executable not found or not executable: '{explicit}'")
        return str(path)

    env_path = os.environ.get("TRTEXEC")
    if env_path:
        path = Path(env_path).expanduser()
        if not _is_executable(path):
            raise ExportError(f"TRTEXEC points to a missing executable: '{env_path}'")
        return str(path)

    which = shutil.which("trtexec")
    if which:
        return which

    candidates: list[Path] = []
    for env_name in ("TENSORRT_ROOT", "TRT_ROOT", "TENSORRT_ROOTDIR"):
        root = os.environ.get(env_name)
        if root:
            candidates.append(Path(root) / "bin" / "trtexec")
    candidates.extend(
        [
            Path("/usr/src/tensorrt/bin/trtexec"),
            Path("/usr/local/cuda/bin/trtexec"),
            Path("/opt/tensorrt/bin/trtexec"),
        ]
    )
    for pattern in (
        "/usr/local/TensorRT*/bin/trtexec",
        "/opt/TensorRT*/bin/trtexec",
        "/opt/nvidia/TensorRT*/bin/trtexec",
    ):
        candidates.extend(Path(item) for item in glob.glob(pattern))
    for candidate in candidates:
        if _is_executable(candidate):
            return str(candidate)

    raise ExportError(
        "trtexec was not found. Install TensorRT (trtexec on PATH or $TENSORRT_ROOT/bin/trtexec), "
        "pass --trtexec /path/to/trtexec, or set TRTEXEC=/path/to/trtexec."
    )


def build_trtexec_command(
    onnx_path: Path,
    engine_path: Path,
    options: TensorRTOptions,
    executable: str,
) -> list[str]:
    if options.precision not in _PRECISIONS:
        raise ExportError(
            f"unsupported TensorRT precision '{options.precision}'; choose from {', '.join(_PRECISIONS)}"
        )
    command = [executable, f"--onnx={onnx_path}", f"--saveEngine={engine_path}"]
    if options.precision == "fp16":
        command.append("--fp16")
    elif options.precision == "bf16":
        command.append("--bf16")
    elif options.precision == "int8":
        command.append("--int8")
    if options.workspace_mb is not None:
        if options.workspace_mb <= 0:
            raise ExportError("--trt-workspace-mb must be positive")
        command.append(f"--memPoolSize=workspace:{options.workspace_mb}MiB")
    if options.shapes:
        command.append(f"--shapes={options.shapes}")
    if options.opt_level is not None:
        if not 0 <= options.opt_level <= 5:
            raise ExportError("--trt-opt-level must be between 0 and 5")
        command.append(f"--builderOptimizationLevel={options.opt_level}")
    command += list(options.extra_args)
    return command


def _tail(text: str, limit: int = 4000) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def build_engine(onnx_path: Path, engine_path: Path, options: TensorRTOptions | None = None) -> dict[str, Any]:
    options = options or TensorRTOptions()
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    if not onnx_path.is_file():
        raise ExportError(f"ONNX file not found: '{onnx_path}'")
    executable = find_trtexec(options.trtexec)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    staged_engine = engine_path.parent / f".{engine_path.name}.tmp-{uuid.uuid4().hex}"
    command = build_trtexec_command(onnx_path, staged_engine, options, executable)
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            details = _tail((result.stderr or "") + "\n" + (result.stdout or ""))
            raise ExportError(
                f"trtexec failed with exit code {result.returncode} for '{onnx_path}'.\n"
                f"command: {' '.join(command)}\n{details}"
            )
        if not staged_engine.is_file() or staged_engine.stat().st_size == 0:
            raise ExportError(
                f"trtexec reported success but did not write a non-empty engine for '{onnx_path}'.\n"
                f"command: {' '.join(command)}"
            )
        os.replace(staged_engine, engine_path)
        size_bytes = engine_path.stat().st_size
    finally:
        if staged_engine.exists():
            staged_engine.unlink(missing_ok=True)
    return {
        "onnx": str(onnx_path),
        "engine": engine_path.name,
        "path": str(engine_path),
        "bytes": int(size_bytes),
        "precision": options.precision,
        "executable": executable,
        "command": command,
    }


def export_tensorrt(onnx_source: Path, output_dir: Path, options: TensorRTOptions | None = None) -> dict[str, Any]:
    options = options or TensorRTOptions()
    source = Path(onnx_source)
    output_dir = Path(output_dir)
    if source.is_file():
        if source.suffix != ".onnx":
            raise ExportError(f"expected an .onnx file or directory, got '{source}'")
        onnx_files = [source]
        base = source.parent
    elif source.is_dir():
        onnx_files = sorted(path for path in source.rglob("*.onnx") if path.is_file())
        base = source
        if not onnx_files:
            raise ExportError(f"no .onnx files found under '{source}'")
    else:
        raise ExportError(f"ONNX source not found: '{source}'")

    output_dir.mkdir(parents=True, exist_ok=True)
    engines: list[dict[str, Any]] = []
    for onnx_file in onnx_files:
        relative = onnx_file.relative_to(base) if source.is_dir() else Path(onnx_file.name)
        engine_relative = relative.with_suffix(".engine")
        engine_path = output_dir / engine_relative
        entry = build_engine(onnx_file, engine_path, options)
        entry["onnx"] = str(relative)
        entry["engine"] = str(engine_relative)
        entry.pop("path", None)
        engines.append(entry)

    return {
        "backend": "tensorrt",
        "tool": "trtexec",
        "executable": engines[0]["executable"] if engines else None,
        "precision": options.precision,
        "output_dir": str(output_dir.resolve()),
        "engines": engines,
        "files": [entry["engine"] for entry in engines],
    }

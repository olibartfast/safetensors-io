"""ONNX export through Hugging Face Optimum."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ExportError

_SHAPE_OPTIONS: tuple[str, ...] = (
    "batch_size",
    "sequence_length",
    "num_choices",
    "width",
    "height",
    "num_channels",
    "feature_size",
    "nb_max_frames",
    "audio_sequence_length",
    "point_batch_size",
    "nb_points_per_image",
    "visual_seq_length",
)


@dataclass
class OnnxExportOptions:
    task: str | None = None
    library_name: str | None = None
    opset: int | None = None
    dtype: str | None = None
    device: str | None = None
    optimize: str | None = None
    monolith: bool = False
    no_post_process: bool = False
    no_dynamic_axes: bool = False
    slim: bool = False
    dynamo: bool = False
    trust_remote_code: bool = False
    variant: str | None = None
    cache_dir: str | None = None
    atol: float | None = None
    model_kwargs: str | None = None
    shape_args: dict[str, int] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    verify: bool = True
    optimum_cli: str | None = None


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def optimum_command_prefix(optimum_cli: str | None = None) -> list[str]:
    if optimum_cli:
        path = Path(optimum_cli)
        if not path.is_file():
            raise ExportError(f"optimum CLI not found: '{optimum_cli}'")
        return [str(path)]
    if _module_available("optimum.commands.optimum_cli"):
        return [sys.executable, "-m", "optimum.commands.optimum_cli"]
    local_cli = Path(sys.executable).with_name("optimum-cli")
    if local_cli.is_file():
        return [str(local_cli)]
    which_cli = shutil.which("optimum-cli")
    if which_cli:
        return [which_cli]
    raise ExportError(
        "Optimum is not installed. Install the exporter dependencies with "
        "'pip install -e ./python' or 'pip install \"optimum[onnx]>=2.1\" transformers torch'."
    )


def build_onnx_command(
    model: str,
    output_dir: Path,
    options: OnnxExportOptions,
    command_prefix: list[str] | None = None,
) -> list[str]:
    command = list(command_prefix) if command_prefix else optimum_command_prefix(options.optimum_cli)
    command += ["export", "onnx", "--model", model]
    if options.task:
        command += ["--task", options.task]
    if options.library_name:
        command += ["--library-name", options.library_name]
    if options.opset is not None:
        command += ["--opset", str(options.opset)]
    if options.dtype:
        command += ["--dtype", options.dtype]
    if options.device:
        command += ["--device", options.device]
    if options.optimize:
        command += ["--optimize", options.optimize]
    for flag, enabled in (
        ("--monolith", options.monolith),
        ("--no-post-process", options.no_post_process),
        ("--no-dynamic-axes", options.no_dynamic_axes),
        ("--slim", options.slim),
        ("--dynamo", options.dynamo),
        ("--trust-remote-code", options.trust_remote_code),
    ):
        if enabled:
            command.append(flag)
    if options.variant:
        command += ["--variant", options.variant]
    if options.cache_dir:
        command += ["--cache_dir", options.cache_dir]
    if options.atol is not None:
        command += ["--atol", str(options.atol)]
    if options.model_kwargs:
        command += ["--model-kwargs", options.model_kwargs]
    for key, value in options.shape_args.items():
        if key not in _SHAPE_OPTIONS:
            raise ExportError(f"unsupported Optimum shape option '{key}'")
        command += [f"--{key}", str(value)]
    command += list(options.extra_args)
    command.append(str(output_dir))
    return command


def _tail(text: str, limit: int = 4000) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def _verify_onnx_files(onnx_files: list[Path]) -> dict[str, Any]:
    report: dict[str, Any] = {"onnx_checker": "unavailable", "onnxruntime": "unavailable", "models": []}
    onnx_module = None
    if _module_available("onnx"):
        try:
            import onnx

            onnx_module = onnx
            report["onnx_checker"] = "ok"
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ExportError(f"cannot import onnx to verify export: {exc}") from exc

    ort_module = None
    if _module_available("onnxruntime"):
        try:
            import onnxruntime

            ort_module = onnxruntime
            report["onnxruntime"] = "ok"
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ExportError(f"cannot import onnxruntime to verify export: {exc}") from exc

    models: list[dict[str, Any]] = []
    for path in onnx_files:
        entry: dict[str, Any] = {"file": path.name}
        if onnx_module is not None:
            try:
                model_proto = onnx_module.load(str(path))
                onnx_module.checker.check_model(model_proto)
                entry["ir_version"] = int(model_proto.ir_version)
                entry["opsets"] = [
                    {"domain": str(opset.domain), "version": int(opset.version)}
                    for opset in model_proto.opset_import
                ]
                entry["producer"] = f"{model_proto.producer_name} {model_proto.producer_version}".strip()
            except Exception as exc:
                raise ExportError(f"ONNX validation failed for '{path}': {exc}") from exc
        if ort_module is not None:
            try:
                session = ort_module.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
                entry["inputs"] = [
                    {"name": item.name, "type": item.type, "shape": list(item.shape)}
                    for item in session.get_inputs()
                ]
                entry["outputs"] = [
                    {"name": item.name, "type": item.type, "shape": list(item.shape)}
                    for item in session.get_outputs()
                ]
            except Exception as exc:
                raise ExportError(f"ONNX Runtime failed to load '{path}': {exc}") from exc
        models.append(entry)
    report["models"] = models
    return report


def _replace_directory(staged: Path, target: Path) -> None:
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if target.exists():
        backup = parent / f".{target.name}.old-{uuid.uuid4().hex}"
        os.replace(target, backup)
    try:
        os.replace(staged, target)
    except Exception:
        if backup is not None and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup is not None:
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.unlink(missing_ok=True)


def export_onnx(model: str, output_dir: Path, options: OnnxExportOptions | None = None) -> dict[str, Any]:
    options = options or OnnxExportOptions()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    command_prefix = optimum_command_prefix(options.optimum_cli)
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.stio-onnx-", dir=str(output_dir.parent))
    )
    staged_output = staging_root / "onnx"
    try:
        command = build_onnx_command(model, staged_output, options, command_prefix)
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            details = _tail((result.stderr or "") + "\n" + (result.stdout or ""))
            raise ExportError(
                f"Optimum ONNX export failed with exit code {result.returncode}.\n"
                f"command: {' '.join(command)}\n{details}"
            )
        if not staged_output.is_dir():
            raise ExportError(
                f"Optimum export reported success but did not create '{staged_output}'.\n"
                f"command: {' '.join(command)}"
            )
        onnx_files = sorted(path for path in staged_output.rglob("*.onnx") if path.is_file())
        if not onnx_files:
            raise ExportError(f"Optimum export created no .onnx files in '{staged_output}'")
        verification = (
            _verify_onnx_files(onnx_files)
            if options.verify
            else {"skipped": True, "models": []}
        )
        files = sorted(
            str(path.relative_to(staged_output)) for path in staged_output.rglob("*") if path.is_file()
        )
        onnx_relatives = [str(path.relative_to(staged_output)) for path in onnx_files]
        _replace_directory(staged_output, output_dir)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    return {
        "backend": "onnx",
        "tool": "optimum",
        "task": options.task,
        "library_name": options.library_name,
        "output_dir": str(output_dir),
        "files": files,
        "onnx_files": onnx_relatives,
        "runtime": verification,
        "command": command,
    }

"""Command line interface for stio-export."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .errors import ExportError
from .libtorch_backend import LibTorchOptions, export_libtorch
from .manifest import build_manifest, write_manifest
from .model import infer_task, inspect_model
from .onnx_backend import OnnxExportOptions, export_onnx
from .tensorrt_backend import TensorRTOptions, export_tensorrt

_ALL_BACKENDS = ("onnx", "tensorrt", "libtorch")
_SHAPE_ARG_NAMES = (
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


def _parse_backends(values: list[str] | None) -> list[str]:
    if not values:
        return ["onnx"]
    result: list[str] = []
    for raw in values:
        for item in raw.split(","):
            name = item.strip().lower()
            if not name:
                continue
            if name == "all":
                for backend in _ALL_BACKENDS:
                    if backend not in result:
                        result.append(backend)
            elif name in _ALL_BACKENDS:
                if name not in result:
                    result.append(name)
            else:
                raise ExportError(
                    f"unknown backend '{name}'; choose from {', '.join(_ALL_BACKENDS)}, or all"
                )
    if not result:
        raise ExportError("no backend selected")
    return result


def _add_onnx_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", default=None, help="Optimum task (auto-inferred where possible)")
    parser.add_argument(
        "--library-name",
        choices=["transformers", "diffusers", "timm", "sentence_transformers"],
        default=None,
        help="Library that owns the model architecture (Optimum --library-name)",
    )
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset version")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default=None, help="ONNX export dtype")
    parser.add_argument("--device", default=None, help="Optimum export device (default: cpu)")
    parser.add_argument("--optimize", choices=["O1", "O2", "O3", "O4"], default=None)
    parser.add_argument("--monolith", action="store_true", help="Force a single ONNX file")
    parser.add_argument("--no-post-process", action="store_true")
    parser.add_argument("--no-dynamic-axes", action="store_true")
    parser.add_argument("--slim", action="store_true", help="Run onnxslim optimization")
    parser.add_argument("--dynamo", action="store_true", help="Use the torch.export/dynamo ONNX exporter")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--variant", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--model-kwargs", default=None, help="JSON kwargs passed to the model forward")
    parser.add_argument(
        "--optimum-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="Extra raw argument forwarded to optimum-cli (repeatable)",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip onnx.checker/onnxruntime validation")
    for name in _SHAPE_ARG_NAMES:
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, dest=name, type=int, default=None, metavar="N")


def _add_tensorrt_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trtexec",
        default=None,
        help="Path to trtexec (default: $TRTEXEC, PATH, $TENSORRT_ROOT/bin/trtexec, ...)",
    )
    parser.add_argument(
        "--trt-precision",
        choices=["fp32", "fp16", "bf16", "int8"],
        default="fp32",
        help="TensorRT builder precision",
    )
    parser.add_argument("--trt-workspace-mb", type=int, default=None)
    parser.add_argument("--trt-shapes", default=None, help="trtexec --shapes specification")
    parser.add_argument("--trt-opt-level", type=int, default=None, help="trtexec builderOptimizationLevel")
    parser.add_argument(
        "--trt-extra-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="Extra raw argument passed to trtexec (repeatable)",
    )


def _add_libtorch_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--torchscript-mode",
        choices=["trace", "script"],
        default="trace",
        help="TorchScript export mode for LibTorch",
    )
    parser.add_argument(
        "--torchscript-dtype",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="dtype loaded before tracing/scripting the LibTorch module",
    )
    parser.add_argument(
        "--model-class",
        default=None,
        metavar="MODULE:CLASS",
        help="Custom torch.nn.Module class to load instead of a Transformers AutoModel",
    )
    parser.add_argument(
        "--example-inputs",
        default=None,
        metavar="PATH",
        help="torch.save'd dict or tuple/list of example tensors for tracing/validation",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stio-export",
        description=(
            "Export safetensors checkpoints to ONNX Runtime (Optimum), TensorRT engines, and "
            "LibTorch TorchScript where the architecture is available."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect a safetensors model checkpoint")
    inspect_parser.add_argument("model", help="Local model directory or Hugging Face Hub id")
    inspect_parser.add_argument("--json", action="store_true", dest="json_output")

    export_parser = subparsers.add_parser("export", help="Export a safetensors model")
    export_parser.add_argument("model", help="Local model directory or Hugging Face Hub id")
    export_parser.add_argument("-o", "--output-dir", required=True, type=Path)
    export_parser.add_argument(
        "--backend",
        action="append",
        default=None,
        help="onnx, tensorrt, libtorch, or all (repeatable/comma-separated; default: onnx)",
    )
    export_parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=None,
        help="Use existing ONNX files for --backend tensorrt instead of exporting with Optimum",
    )
    _add_onnx_options(export_parser)
    _add_tensorrt_options(export_parser)
    _add_libtorch_options(export_parser)
    export_parser.add_argument("--verbose", action="store_true")

    trt_parser = subparsers.add_parser("tensorrt", help="Build TensorRT engines from ONNX")
    trt_parser.add_argument("onnx", type=Path, help="ONNX file or directory")
    trt_parser.add_argument("-o", "--output-dir", required=True, type=Path)
    _add_tensorrt_options(trt_parser)
    trt_parser.add_argument("--verbose", action="store_true")
    return parser


def _onnx_options(args: argparse.Namespace, task: str | None) -> OnnxExportOptions:
    shape_args = {
        name: int(getattr(args, name))
        for name in _SHAPE_ARG_NAMES
        if getattr(args, name, None) is not None
    }
    return OnnxExportOptions(
        task=task,
        library_name=args.library_name,
        opset=args.opset,
        dtype=args.dtype,
        device=args.device,
        optimize=args.optimize,
        monolith=args.monolith,
        no_post_process=args.no_post_process,
        no_dynamic_axes=args.no_dynamic_axes,
        slim=args.slim,
        dynamo=args.dynamo,
        trust_remote_code=args.trust_remote_code,
        variant=args.variant,
        cache_dir=args.cache_dir,
        atol=args.atol,
        model_kwargs=args.model_kwargs,
        shape_args=shape_args,
        extra_args=list(args.optimum_arg),
        verify=not args.no_verify,
    )


def _tensorrt_options(args: argparse.Namespace) -> TensorRTOptions:
    return TensorRTOptions(
        trtexec=args.trtexec,
        precision=args.trt_precision,
        workspace_mb=args.trt_workspace_mb,
        shapes=args.trt_shapes,
        opt_level=args.trt_opt_level,
        extra_args=list(args.trt_extra_arg),
    )


def _libtorch_options(args: argparse.Namespace, task: str | None) -> LibTorchOptions:
    return LibTorchOptions(
        task=task,
        library_name=args.library_name,
        model_class=args.model_class,
        example_inputs=args.example_inputs,
        mode=args.torchscript_mode,
        dtype=args.torchscript_dtype,
        batch_size=args.batch_size if args.batch_size is not None else 1,
        sequence_length=args.sequence_length if args.sequence_length is not None else 8,
        width=args.width,
        height=args.height,
        num_channels=args.num_channels,
        trust_remote_code=args.trust_remote_code,
    )


def _print_inspection(info: Any, json_output: bool) -> None:
    payload = info.to_dict()
    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    print(f"source: {payload['source']}")
    print(f"kind: {payload['kind']}")
    if payload["kind"] == "local":
        print(
            f"safetensors: {len(payload['safetensors_files'])} file(s), "
            f"{payload['tensor_count']} tensors, {payload['total_bytes']} bytes"
        )
        for item in payload["safetensors_files"]:
            dtypes = ", ".join(f"{dtype}={count}" for dtype, count in item["dtypes"].items())
            print(f"  {item['path']}: {item['tensors']} tensors, {item['bytes']} bytes ({dtypes})")
        if payload["index_paths"]:
            print(f"index files: {', '.join(payload['index_paths'])}")
        print(f"config: {payload['config_path']} (library: {payload['library']})")
        if payload["architectures"]:
            print(f"architectures: {', '.join(payload['architectures'])}")
        if payload["model_type"]:
            print(f"model_type: {payload['model_type']}")
    else:
        print("remote Hub model id; files will be fetched by Optimum/Transformers during export")


def _run_inspect(args: argparse.Namespace) -> int:
    info = inspect_model(args.model)
    _print_inspection(info, args.json_output)
    return 0


def _record_backend(
    name: str,
    function: Any,
    results: dict[str, Any],
    failures: list[str],
    verbose: bool,
) -> Any:
    try:
        result = function()
        if isinstance(result, dict):
            result = dict(result)
            result.setdefault("status", "ok")
        results[name] = result
        print(f"[stio-export] {name}: ok")
        return result
    except Exception as exc:
        results[name] = {"backend": name, "status": "error", "error": str(exc)}
        failures.append(name)
        print(f"[stio-export] {name}: FAILED: {exc}", file=sys.stderr)
        if verbose:
            traceback.print_exc()
        return None


def _run_export(args: argparse.Namespace) -> int:
    backends = _parse_backends(args.backend)
    if args.onnx_dir is not None and "onnx" in backends:
        raise ExportError("--onnx-dir cannot be combined with --backend onnx; omit --backend onnx to reuse ONNX files")
    if args.onnx_dir is not None and "tensorrt" not in backends:
        raise ExportError("--onnx-dir is only used with --backend tensorrt")

    info = inspect_model(args.model)
    inferred_task = infer_task(info, args.library_name)
    task = args.task or inferred_task
    needs_optimum_task = "onnx" in backends or ("tensorrt" in backends and args.onnx_dir is None)
    if needs_optimum_task and task is None and info.kind == "local":
        raise ExportError(
            "could not infer an Optimum task from the model config for this local directory; "
            "pass --task (for example text-classification, feature-extraction, image-classification, "
            "automatic-speech-recognition, text-to-image, ...) and, if needed, --library-name "
            "(transformers, diffusers, timm, sentence_transformers)."
        )

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    failures: list[str] = []

    onnx_output = output_dir / "onnx"
    onnx_ready = False
    if "onnx" in backends or ("tensorrt" in backends and args.onnx_dir is None):
        result = _record_backend(
            "onnx",
            lambda: export_onnx(info.source, onnx_output, _onnx_options(args, task)),
            results,
            failures,
            args.verbose,
        )
        onnx_ready = result is not None
        if result is not None and "onnx" not in backends:
            results["onnx"]["role"] = "prerequisite"

    if "tensorrt" in backends:
        trt_source = Path(args.onnx_dir).expanduser() if args.onnx_dir is not None else onnx_output
        if args.onnx_dir is None and not onnx_ready:
            results["tensorrt"] = {
                "backend": "tensorrt",
                "status": "error",
                "error": "skipped: ONNX export failed",
            }
            failures.append("tensorrt")
            print("[stio-export] tensorrt: FAILED: skipped: ONNX export failed", file=sys.stderr)
        else:
            _record_backend(
                "tensorrt",
                lambda: export_tensorrt(trt_source, output_dir / "tensorrt", _tensorrt_options(args)),
                results,
                failures,
                args.verbose,
            )

    if "libtorch" in backends:
        _record_backend(
            "libtorch",
            lambda: export_libtorch(
                info.source, output_dir / "libtorch", _libtorch_options(args, task), info
            ),
            results,
            failures,
            args.verbose,
        )

    successful = not failures
    manifest = build_manifest(info, backends, task, inferred_task, results, successful)
    manifest_path = output_dir / "export_manifest.json"
    write_manifest(manifest_path, manifest)
    print(f"[stio-export] manifest: {manifest_path}")
    if failures:
        print(f"[stio-export] failed backends: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


def _run_tensorrt(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).expanduser()
    result = export_tensorrt(args.onnx, output_dir, _tensorrt_options(args))
    for engine in result["engines"]:
        print(f"[stio-export] built {engine['engine']} from {engine['onnx']} ({engine['bytes']} bytes)")
    print(f"[stio-export] tensorrt: ok ({len(result['engines'])} engine(s))")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return _run_inspect(args)
        if args.command == "export":
            return _run_export(args)
        if args.command == "tensorrt":
            return _run_tensorrt(args)
        parser.error(f"unknown command '{args.command}'")
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if getattr(args, "verbose", False):
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2

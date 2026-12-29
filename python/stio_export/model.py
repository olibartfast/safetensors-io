"""Safetensors checkpoint inspection and task inference.

The exporter needs a model architecture (from config.json / model_index.json plus model code)
because safetensors itself stores weights only. This module validates the safetensors files and
gathers the metadata recorded in the export manifest.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ExportError

# Same 22 dtypes as the C++ reader/writer.
DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "F64": 64,
    "I64": 64,
    "U64": 64,
}

_HUB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")

# Confident mappings from Transformers config["architectures"] to Optimum tasks.
_ARCH_TO_TASK: tuple[tuple[str, str], ...] = (
    ("ForZeroShotImageClassification", "zero-shot-image-classification"),
    ("ForImageClassification", "image-classification"),
    ("ForSequenceClassification", "text-classification"),
    ("ForTokenClassification", "token-classification"),
    ("ForQuestionAnswering", "question-answering"),
    ("ForMaskedLM", "fill-mask"),
    ("ForCausalLM", "text-generation"),
    ("ForSeq2SeqLM", "text2text-generation"),
    ("ForObjectDetection", "object-detection"),
    ("ForDepthEstimation", "depth-estimation"),
    ("ForSemanticSegmentation", "semantic-segmentation"),
    ("ForImageSegmentation", "image-segmentation"),
    ("ForImageToText", "image-to-text"),
    ("ForVision2Seq", "image-to-text"),
    ("ForSpeechSeq2Seq", "automatic-speech-recognition"),
    ("ForCTC", "automatic-speech-recognition"),
    ("ForAudioClassification", "audio-classification"),
    ("ForAudioFrameClassification", "audio-frame-classification"),
    ("WhisperForConditionalGeneration", "automatic-speech-recognition"),
    ("ForConditionalGeneration", "text2text-generation"),
)


@dataclass
class SafetensorsFileInfo:
    path: str
    tensors: int
    bytes: int
    dtypes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "tensors": self.tensors,
            "bytes": self.bytes,
            "dtypes": dict(sorted(self.dtypes.items())),
        }


@dataclass
class ModelInfo:
    source: str
    kind: str  # "local" or "hub"
    safetensors_files: list[SafetensorsFileInfo] = field(default_factory=list)
    tensor_count: int | None = None
    total_bytes: int | None = None
    dtype_counts: dict[str, int] = field(default_factory=dict)
    config: dict[str, Any] | None = None
    config_path: str | None = None
    index_paths: list[str] = field(default_factory=list)
    library: str | None = None

    @property
    def architectures(self) -> list[str]:
        if not self.config:
            return []
        raw = self.config.get("architectures")
        if isinstance(raw, list):
            return [str(item) for item in raw]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "kind": self.kind,
            "safetensors_files": [item.to_dict() for item in self.safetensors_files],
            "tensor_count": self.tensor_count,
            "total_bytes": self.total_bytes,
            "dtypes": dict(sorted(self.dtype_counts.items())),
            "config_path": self.config_path,
            "index_paths": list(self.index_paths),
            "library": self.library,
            "architectures": self.architectures,
            "model_type": self.config.get("model_type") if isinstance(self.config, dict) else None,
            "class_name": (
                self.config.get("_class_name")
                if isinstance(self.config, dict) and "_class_name" in self.config
                else None
            ),
        }


def _read_json(path: Path, description: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ExportError(f"cannot read {description} '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExportError(f"invalid JSON in {description} '{path}': {exc}") from exc


def _tensor_bytes(dtype: str, shape: list[int]) -> int:
    bits = DTYPE_BITS.get(dtype)
    if bits is None:
        raise ExportError(f"unknown safetensors dtype '{dtype}'")
    if any(dim < 0 for dim in shape):
        raise ExportError(f"invalid negative tensor dimension in shape {shape}")
    elements = math.prod(shape) if shape else 1
    if any(dim == 0 for dim in shape):
        return 0
    total_bits = elements * bits
    if total_bits % 8 != 0:
        raise ExportError(f"sub-byte tensor shape {shape} ({dtype}) does not end on a byte boundary")
    return total_bits // 8


def _inspect_safetensors_file(path: Path) -> SafetensorsFileInfo:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - exercised only without dependencies
        raise ExportError(
            "the Python package 'safetensors' is required to inspect safetensors files; "
            "install with: pip install stio-export"
        ) from exc

    dtypes: dict[str, int] = {}
    total_bytes = 0
    tensor_count = 0
    try:
        with safe_open(str(path), framework="numpy") as handle:
            for name in handle.keys():
                tensor_slice = handle.get_slice(name)
                dtype = str(tensor_slice.get_dtype())
                shape = [int(dim) for dim in tensor_slice.get_shape()]
                total_bytes += _tensor_bytes(dtype, shape)
                dtypes[dtype] = dtypes.get(dtype, 0) + 1
                tensor_count += 1
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"invalid safetensors file '{path}': {exc}") from exc
    return SafetensorsFileInfo(path=str(path), tensors=tensor_count, bytes=total_bytes, dtypes=dtypes)


def _visible_relative_files(directory: Path, pattern: str) -> list[Path]:
    matches: list[Path] = []
    for path in directory.rglob(pattern):
        if not path.is_file():
            continue
        relative = path.relative_to(directory)
        if any(part.startswith(".") for part in relative.parts):
            continue
        matches.append(path)
    return sorted(matches)


def _validate_indexes(directory: Path, files: list[Path]) -> list[str]:
    known = {path.resolve() for path in files}
    index_paths: list[str] = []
    for index_path in _visible_relative_files(directory, "*.safetensors.index.json"):
        payload = _read_json(index_path, "safetensors index")
        if not isinstance(payload, dict) or not isinstance(payload.get("weight_map"), dict):
            raise ExportError(f"invalid safetensors index '{index_path}': missing weight_map object")
        weight_map = payload["weight_map"]
        if not weight_map:
            raise ExportError(f"invalid safetensors index '{index_path}': empty weight_map")
        for tensor_name, shard_name in weight_map.items():
            if not isinstance(tensor_name, str) or not isinstance(shard_name, str) or not shard_name:
                raise ExportError(f"invalid weight_map entry in '{index_path}'")
            shard_path = Path(shard_name)
            if shard_path.is_absolute() or ".." in shard_path.parts:
                raise ExportError(f"unsafe shard path '{shard_name}' in '{index_path}'")
            resolved = (index_path.parent / shard_path).resolve()
            if resolved not in known:
                raise ExportError(
                    f"shard '{shard_name}' referenced by '{index_path}' is missing or not a safetensors file"
                )
        index_paths.append(str(index_path.relative_to(directory)))
    return sorted(index_paths)


def _inspect_local_directory(directory: Path) -> ModelInfo:
    files = _visible_relative_files(directory, "*.safetensors")
    if not files:
        raise ExportError(
            f"no .safetensors files found under '{directory}'; this exporter supports only "
            "safetensors checkpoints (.bin/.pth/.pt need conversion first, e.g. the model's "
            "save_pretrained(..., safe_serialization=True))"
        )

    index_paths = _validate_indexes(directory, files)

    file_infos: list[SafetensorsFileInfo] = []
    dtype_counts: dict[str, int] = {}
    total_bytes = 0
    tensor_count = 0
    for path in files:
        info = _inspect_safetensors_file(path)
        info.path = str(path.relative_to(directory))
        file_infos.append(info)
        total_bytes += info.bytes
        tensor_count += info.tensors
        for dtype, count in info.dtypes.items():
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + count

    model_index_path = directory / "model_index.json"
    config_path = directory / "config.json"
    if model_index_path.is_file():
        config = _read_json(model_index_path, "model_index.json")
        if not isinstance(config, dict):
            raise ExportError(f"invalid model_index.json '{model_index_path}': expected a JSON object")
        config_rel = "model_index.json"
        library = "diffusers"
    elif config_path.is_file():
        config = _read_json(config_path, "config.json")
        if not isinstance(config, dict):
            raise ExportError(f"invalid config.json '{config_path}': expected a JSON object")
        config_rel = "config.json"
        library = "transformers"
    else:
        raise ExportError(
            f"missing config.json in '{directory}': safetensors weights alone do not encode the "
            "model architecture. Pass a model directory with config.json (or model_index.json), "
            "or --model-class for a custom TorchScript source."
        )

    return ModelInfo(
        source=str(directory),
        kind="local",
        safetensors_files=file_infos,
        tensor_count=tensor_count,
        total_bytes=total_bytes,
        dtype_counts=dtype_counts,
        config=config,
        config_path=config_rel,
        index_paths=index_paths,
        library=library,
    )


def inspect_model(model: str) -> ModelInfo:
    """Validate a local safetensors model directory or describe a Hub model id."""
    expanded = Path(model).expanduser()
    if expanded.exists():
        if expanded.is_dir():
            return _inspect_local_directory(expanded.resolve())
        if expanded.is_file():
            if expanded.suffix == ".safetensors":
                raise ExportError(
                    f"'{expanded}' is a weights-only .safetensors file; model architecture is not "
                    "stored in it. Pass the model directory containing config.json and the weights "
                    "(for custom weights create a directory with config.json and use --trust-remote-code "
                    "or --model-class)."
                )
            raise ExportError(f"expected a model directory, got file '{expanded}'")
        raise ExportError(f"unsupported model path '{expanded}'")

    if (
        model.startswith((".", "/", "~"))
        or "\\" in model
        or model.endswith(".safetensors")
        or not _HUB_ID_RE.match(model)
    ):
        raise ExportError(f"model path not found: '{model}'")
    # A Hub id. Optimum/Transformers will download it during export; inspection stays offline.
    return ModelInfo(source=model, kind="hub", library=None)


def infer_task(info: ModelInfo, library: str | None = None) -> str | None:
    """Infer an Optimum task from config.json for common Transformers architectures."""
    effective_library = library or info.library
    if effective_library not in (None, "transformers"):
        return None
    if not info.config:
        return None
    if info.config.get("pipeline_tag"):
        return str(info.config["pipeline_tag"])
    architectures = info.architectures
    for architecture in architectures:
        for suffix, task in _ARCH_TO_TASK:
            if architecture.endswith(suffix):
                return task
    for architecture in architectures:
        if architecture.endswith("Model"):
            return "feature-extraction"
    return None

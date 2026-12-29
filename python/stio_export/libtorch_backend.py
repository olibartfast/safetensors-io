"""LibTorch TorchScript export.

Optimum exports ONNX only. LibTorch runs TorchScript (or C++ model code), so this backend attempts
a best-effort torch.jit.trace/script export for traceable Transformers/custom modules. Custom
architectures can supply --model-class or --example-inputs; non-traceable models fail with an
actionable error while the ONNX/TensorRT backends remain usable.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import keyword
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ExportError
from .model import ModelInfo

TASK_TO_AUTO_MODEL: dict[str, str] = {
    "text-classification": "AutoModelForSequenceClassification",
    "token-classification": "AutoModelForTokenClassification",
    "question-answering": "AutoModelForQuestionAnswering",
    "fill-mask": "AutoModelForMaskedLM",
    "text-generation": "AutoModelForCausalLM",
    "text2text-generation": "AutoModelForSeq2SeqLM",
    "feature-extraction": "AutoModel",
    "image-classification": "AutoModelForImageClassification",
    "image-segmentation": "AutoModelForImageSegmentation",
    "semantic-segmentation": "AutoModelForSemanticSegmentation",
    "object-detection": "AutoModelForObjectDetection",
    "depth-estimation": "AutoModelForDepthEstimation",
    "zero-shot-image-classification": "AutoModelForZeroShotImageClassification",
    "image-to-text": "AutoModelForVision2Seq",
    "automatic-speech-recognition": "AutoModelForSpeechSeq2Seq",
    "audio-classification": "AutoModelForAudioClassification",
}

_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


@dataclass
class LibTorchOptions:
    task: str | None = None
    library_name: str | None = None
    model_class: str | None = None
    example_inputs: str | None = None
    mode: str = "trace"  # trace | script
    dtype: str = "fp32"
    batch_size: int = 1
    sequence_length: int = 8
    width: int | None = None
    height: int | None = None
    num_channels: int | None = None
    trust_remote_code: bool = False


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dependency error
        raise ExportError(
            "PyTorch is required for LibTorch export; install with: pip install torch"
        ) from exc
    return torch


def _require_transformers():
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - dependency error
        raise ExportError(
            "Transformers is required for LibTorch export of Hugging Face models; "
            "install with: pip install transformers"
        ) from exc
    return transformers


def _config_to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return config
    if hasattr(config, "to_dict"):
        try:
            value = config.to_dict()
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    return dict(getattr(config, "__dict__", {}))


def _config_value(config: dict[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        for container in (config, config.get("text_config"), config.get("vision_config"), config.get("audio_config")):
            if not isinstance(container, dict):
                continue
            value = container.get(name)
            if value is not None and not isinstance(value, (dict, list)):
                return value
    return default


def _load_model(model: str, info: ModelInfo | None, options: LibTorchOptions) -> Any:
    torch = _require_torch()
    dtype_name = _DTYPES.get(options.dtype)
    if dtype_name is None:
        raise ExportError(f"unsupported LibTorch dtype '{options.dtype}'; choose from {', '.join(_DTYPES)}")
    torch_dtype = getattr(torch, dtype_name)

    if options.model_class:
        module_name, separator, class_name = options.model_class.partition(":")
        if not separator or not module_name or not class_name:
            raise ExportError("--model-class must have the form MODULE:CLASS (for example my_pkg.model:Model)")
        try:
            module = importlib.import_module(module_name)
            model_cls = getattr(module, class_name)
        except Exception as exc:
            raise ExportError(f"cannot import --model-class '{options.model_class}': {exc}") from exc
        try:
            if hasattr(model_cls, "from_pretrained"):
                model_obj = _from_pretrained(model_cls, model, options.trust_remote_code, torch_dtype)
            else:
                model_obj = model_cls()
        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"cannot instantiate --model-class '{options.model_class}': {exc}") from exc
        if not isinstance(model_obj, torch.nn.Module):
            raise ExportError(f"--model-class '{options.model_class}' did not produce a torch.nn.Module")
        return model_obj

    library = options.library_name or (info.library if info else None)
    if library == "diffusers":
        raise ExportError(
            "LibTorch TorchScript export for Diffusers pipelines is not supported generically; "
            "export ONNX/TensorRT, or pass --model-class with a traceable wrapper module."
        )
    if library and library != "transformers":
        raise ExportError(
            f"LibTorch TorchScript export for library '{library}' is not supported generically; "
            "pass --model-class with a traceable module."
        )
    transformers = _require_transformers()
    if options.task:
        auto_name = TASK_TO_AUTO_MODEL.get(options.task)
        if auto_name is None:
            raise ExportError(
                f"no automatic LibTorch model class for task '{options.task}'; "
                "pass --model-class MODULE:CLASS or omit --task to use AutoModel."
            )
        model_cls = getattr(transformers, auto_name, None)
        if model_cls is None:
            raise ExportError(
                f"Transformers has no {auto_name} for task '{options.task}'; pass --model-class."
            )
    else:
        model_cls = transformers.AutoModel
    try:
        model_obj = _from_pretrained(model_cls, model, options.trust_remote_code, torch_dtype)
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(
            f"cannot load model '{model}' with {getattr(model_cls, '__name__', model_cls)}: {exc}"
        ) from exc
    if not isinstance(model_obj, torch.nn.Module):
        raise ExportError(f"{getattr(model_cls, '__name__', model_cls)} did not produce a torch.nn.Module")
    return model_obj


def _from_pretrained(model_cls: Any, model: str, trust_remote_code: bool, torch_dtype: Any) -> Any:
    attempts: list[dict[str, Any]] = []
    if trust_remote_code:
        attempts.append({"trust_remote_code": True, "torch_dtype": torch_dtype})
        attempts.append({"trust_remote_code": True})
    else:
        attempts.append({"torch_dtype": torch_dtype})
        attempts.append({})
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            return model_cls.from_pretrained(model, **kwargs)
        except TypeError as exc:
            message = str(exc)
            if "unexpected keyword" not in message and "got an unexpected" not in message:
                raise
            last_error = exc
        except Exception as exc:
            raise ExportError(f"cannot load model '{model}' with {getattr(model_cls, '__name__', model_cls)}: {exc}") from exc
    if last_error is not None:
        raise ExportError(f"cannot load model '{model}': {last_error}") from last_error
    raise ExportError(f"cannot load model '{model}'")


def _load_example_inputs(torch: Any, path: str, model: Any) -> tuple[list[str], list[Any], bool]:
    example_path = Path(path).expanduser()
    if not example_path.is_file():
        raise ExportError(f"--example-inputs file not found: '{path}'")
    try:
        payload = torch.load(str(example_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ExportError(f"cannot load --example-inputs '{path}': {exc}") from exc
    if isinstance(payload, dict):
        if not payload:
            raise ExportError("--example-inputs dict is empty")
        names = [str(key) for key in payload.keys()]
        values = [value for value in payload.values()]
        is_kwargs = True
    elif isinstance(payload, (list, tuple)):
        if not payload:
            raise ExportError("--example-inputs sequence is empty")
        names = [f"arg{index}" for index in range(len(payload))]
        values = list(payload)
        is_kwargs = False
    else:
        raise ExportError("--example-inputs must contain a dict or list/tuple of torch tensors")
    for index, value in enumerate(values):
        if not isinstance(value, torch.Tensor):
            raise ExportError(f"--example-inputs entry {index} is not a torch.Tensor")
        values[index] = value.detach().to("cpu")
    return names, values, is_kwargs


def _generate_dummy_inputs(
    torch: Any, model: Any, config: dict[str, Any], options: LibTorchOptions
) -> tuple[list[str], list[Any], bool]:
    if options.batch_size <= 0:
        raise ExportError("--batch-size must be positive")
    if options.sequence_length <= 0:
        raise ExportError("--sequence-length must be positive")
    batch = options.batch_size
    sequence = options.sequence_length
    vocab_size = int(_config_value(config, ("vocab_size",), 1024))
    hidden_size = int(_config_value(config, ("hidden_size", "d_model", "n_embd"), 64))
    image_size_value = _config_value(config, ("image_size",), 64)
    if isinstance(image_size_value, (list, tuple)) and image_size_value:
        default_height = int(image_size_value[0])
        default_width = int(image_size_value[-1])
    else:
        default_height = int(image_size_value) if image_size_value else 64
        default_width = default_height
    height = int(options.height) if options.height else default_height
    width = int(options.width) if options.width else default_width
    channels = int(options.num_channels) if options.num_channels else int(_config_value(config, ("num_channels",), 3))
    num_mel_bins = int(_config_value(config, ("num_mel_bins", "feature_size"), 80))
    if min(batch, sequence, height, width, channels, num_mel_bins, hidden_size, vocab_size) <= 0:
        raise ExportError("dummy input dimensions must be positive")

    generator = torch.Generator()
    generator.manual_seed(0)

    def randn(*shape: int) -> Any:
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    def ids(shape: tuple[int, ...]) -> Any:
        upper = max(2, min(vocab_size, 1000))
        return torch.randint(0, upper, shape, generator=generator, dtype=torch.long)

    def zeros_long(shape: tuple[int, ...]) -> Any:
        return torch.zeros(shape, dtype=torch.long)

    def ones_long(shape: tuple[int, ...]) -> Any:
        return torch.ones(shape, dtype=torch.long)

    candidates: dict[str, Any] = {
        "input_ids": ids((batch, sequence)),
        "attention_mask": ones_long((batch, sequence)),
        "token_type_ids": zeros_long((batch, sequence)),
        "position_ids": torch.arange(sequence, dtype=torch.long).unsqueeze(0).expand(batch, sequence).clone(),
        "inputs_embeds": randn(batch, sequence, hidden_size),
        "decoder_input_ids": ids((batch, sequence)),
        "decoder_attention_mask": ones_long((batch, sequence)),
        "decoder_inputs_embeds": randn(batch, sequence, hidden_size),
        "pixel_values": randn(batch, channels, height, width),
        "pixel_mask": ones_long((batch, height, width)),
        "input_features": randn(batch, num_mel_bins, sequence),
        "input_values": randn(batch, sequence),
        "bbox": randn(batch, sequence, 4),
    }

    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError) as exc:
        raise ExportError(
            f"cannot inspect model.forward to generate dummy inputs ({exc}); pass --example-inputs."
        ) from exc

    selected_names: list[str] = []
    selected_values: list[Any] = []
    has_input_ids = "input_ids" in signature.parameters
    for name, parameter in signature.parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name == "inputs_embeds" and has_input_ids:
            continue
        if name in candidates:
            selected_names.append(name)
            selected_values.append(candidates[name])
            continue
        if parameter.default is inspect.Parameter.empty:
            raise ExportError(
                f"cannot generate dummy input for required forward argument '{name}'; "
                "pass --example-inputs with a torch.save'd dict of tensors."
            )
    if not selected_names:
        raise ExportError(
            "could not determine any tensor inputs for model.forward; pass --example-inputs "
            "with a torch.save'd dict/tuple of example tensors."
        )
    return selected_names, selected_values, True


def _wrapper_source(names: list[str], is_kwargs: bool) -> str:
    if not is_kwargs:
        return (
            "import torch\n"
            "class _StioWrapper(torch.nn.Module):\n"
            "    def __init__(self, model):\n"
            "        super().__init__()\n"
            "        self.model = model\n"
            "    def forward(self, *args):\n"
            "        return self.model(*args)\n"
        )
    arguments = ", ".join(names)
    call = ", ".join(f"{name}={name}" for name in names)
    return (
        "import torch\n"
        "class _StioWrapper(torch.nn.Module):\n"
        "    def __init__(self, model):\n"
        "        super().__init__()\n"
        "        self.model = model\n"
        f"    def forward(self, {arguments}):\n"
        f"        return self.model({call})\n"
    )


def _make_wrapper(torch: Any, model: Any, names: list[str], is_kwargs: bool) -> tuple[Any, Path]:
    if is_kwargs:
        for name in names:
            if not name.isidentifier() or keyword.iskeyword(name):
                raise ExportError(
                    f"example input name '{name}' is not a valid Python identifier; use a tuple/list "
                    "of tensors instead of a dict for positional inputs."
                )
    source = _wrapper_source(names, is_kwargs)
    fd, temp_name = tempfile.mkstemp(prefix="stio_torchscript_wrapper_", suffix=".py")
    wrapper_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(source)
        module_name = f"_stio_wrapper_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, wrapper_path)
        if spec is None or spec.loader is None:
            raise ExportError("cannot create the TorchScript wrapper module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module._StioWrapper(model), wrapper_path
    except Exception:
        wrapper_path.unlink(missing_ok=True)
        raise


def _tensor_descriptions(torch: Any, names: list[str], values: list[Any]) -> list[dict[str, Any]]:
    descriptions = []
    for name, value in zip(names, values):
        descriptions.append(
            {
                "name": name,
                "shape": [int(dim) for dim in value.shape],
                "dtype": str(value.dtype).replace("torch.", ""),
            }
        )
    return descriptions


def export_libtorch(
    model: str,
    output_dir: Path,
    options: LibTorchOptions | None = None,
    info: ModelInfo | None = None,
) -> dict[str, Any]:
    options = options or LibTorchOptions()
    if options.mode not in ("trace", "script"):
        raise ExportError("--torchscript-mode must be 'trace' or 'script'")
    torch = _require_torch()
    model_obj = _load_model(model, info, options)
    model_obj = model_obj.to("cpu").eval()

    config = _config_to_dict(getattr(model_obj, "config", None))
    if not config and info is not None and info.config:
        config = dict(info.config)

    if options.example_inputs:
        names, values, is_kwargs = _load_example_inputs(torch, options.example_inputs, model_obj)
    else:
        names, values, is_kwargs = _generate_dummy_inputs(torch, model_obj, config, options)

    wrapper, wrapper_path = _make_wrapper(torch, model_obj, names, is_kwargs)
    try:
        try:
            if options.mode == "script":
                scripted = torch.jit.script(wrapper)
            else:
                scripted = torch.jit.trace(wrapper, tuple(values), strict=False, check_trace=False)
        except Exception as exc:
            raise ExportError(
                f"TorchScript {options.mode} export failed: {exc}. TorchScript needs a traceable module; "
                "pass --example-inputs, a custom --model-class wrapper, or use the ONNX/TensorRT backends."
            ) from exc
    finally:
        wrapper_path.unlink(missing_ok=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "model.pt"
    staged_path = output_dir / f".{artifact_path.name}.tmp-{uuid.uuid4().hex}"
    try:
        torch.jit.save(scripted, str(staged_path))
        loaded = torch.jit.load(str(staged_path), map_location="cpu")
        try:
            loaded(*values)
        except Exception as exc:
            raise ExportError(f"exported TorchScript module failed to run after reload: {exc}") from exc
        os.replace(staged_path, artifact_path)
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"cannot save TorchScript artifact: {exc}") from exc
    finally:
        if staged_path.exists():
            staged_path.unlink(missing_ok=True)

    inputs_payload: Any
    if is_kwargs:
        inputs_payload = {name: value for name, value in zip(names, values)}
    else:
        inputs_payload = list(values)
    torch.save(inputs_payload, str(output_dir / "example_inputs.pt"))

    inputs_description = _tensor_descriptions(torch, names, values)
    (output_dir / "torchscript_inputs.json").write_text(
        json.dumps(
            {
                "artifact": artifact_path.name,
                "mode": options.mode,
                "input_order": names,
                "inputs": inputs_description,
                "call": "kwargs" if is_kwargs else "positional",
                "load": "torch::jit::load",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if config:
        (output_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    files = sorted(path.name for path in output_dir.iterdir() if path.is_file() and not path.name.startswith("."))
    return {
        "backend": "libtorch",
        "tool": "torchscript",
        "mode": options.mode,
        "task": options.task,
        "model_class": options.model_class,
        "output_dir": str(output_dir.resolve()),
        "artifact": artifact_path.name,
        "files": files,
        "input_order": names,
        "inputs": inputs_description,
        "call": "kwargs" if is_kwargs else "positional",
        "load": "torch::jit::load",
    }

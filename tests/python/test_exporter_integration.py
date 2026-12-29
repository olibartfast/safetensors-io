#!/usr/bin/env python3
"""End-to-end stio-export integration test with a tiny local BERT checkpoint.

Requires torch, transformers, optimum[onnx], safetensors, onnxruntime, onnx.
Exits 77 (CTest skip) when these optional exporter dependencies are absent.
"""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED = ("torch", "transformers", "optimum", "safetensors", "onnxruntime", "onnx")
missing = []
for module in REQUIRED:
    try:
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    except (ImportError, ModuleNotFoundError, ValueError):
        missing.append(module)
if missing:
    print(f"SKIP: missing optional exporter dependencies: {', '.join(missing)}")
    raise SystemExit(77)

import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
import torch  # noqa: E402
from transformers import BertConfig, BertForSequenceClassification  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_ENV = os.environ.copy()
existing_path = CLI_ENV.get("PYTHONPATH", "")
CLI_ENV["PYTHONPATH"] = str(REPO_ROOT / "python") + (os.pathsep + existing_path if existing_path else "")


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, text=True, capture_output=True, env=CLI_ENV)
    if result.returncode != 0:
        raise AssertionError(
            f"command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="stio_exporter_integration_") as temp:
        directory = Path(temp)
        model_dir = directory / "tiny_bert"
        torch.manual_seed(0)
        config = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=2,
        )
        model = BertForSequenceClassification(config).eval()
        model.save_pretrained(model_dir, safe_serialization=True)
        assert (model_dir / "model.safetensors").is_file()
        assert (model_dir / "config.json").is_file()

        fake_trtexec = directory / "fake_trtexec"
        fake_trtexec.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'engine=""\n'
            'for arg in "$@"; do case "$arg" in --saveEngine=*) engine="${arg#--saveEngine=}" ;; esac; done\n'
            '[[ -n "$engine" ]] || { echo "missing engine" >&2; exit 2; }\n'
            'printf "FAKE-TENSORRT-ENGINE" > "$engine"\n',
            encoding="utf-8",
        )
        fake_trtexec.chmod(fake_trtexec.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        inspect = run([sys.executable, "-m", "stio_export", "inspect", str(model_dir), "--json"])
        inspect_payload = json.loads(inspect.stdout)
        assert inspect_payload["kind"] == "local"
        assert inspect_payload["tensor_count"] > 0
        assert inspect_payload["library"] == "transformers"
        print("PASS inspect: local safetensors model directory detected")

        output_dir = directory / "exported"
        export = run(
            [
                sys.executable,
                "-m",
                "stio_export",
                "export",
                str(model_dir),
                "--backend",
                "all",
                "--output-dir",
                str(output_dir),
                "--trtexec",
                str(fake_trtexec),
                "--trt-precision",
                "fp16",
            ]
        )
        assert "[stio-export] onnx: ok" in export.stdout
        assert "[stio-export] tensorrt: ok" in export.stdout
        assert "[stio-export] libtorch: ok" in export.stdout
        manifest = json.loads((output_dir / "export_manifest.json").read_text(encoding="utf-8"))
        assert manifest["ok"] is True
        assert manifest["task"] == "text-classification"
        for backend in ("onnx", "tensorrt", "libtorch"):
            assert manifest["backends"][backend]["status"] == "ok", backend
        print("PASS export all: inferred task text-classification, ONNX/TensorRT/LibTorch produced")

        onnx_path = output_dir / "onnx" / "model.onnx"
        assert onnx_path.is_file()
        engine_path = output_dir / "tensorrt" / "model.engine"
        assert engine_path.is_file() and engine_path.stat().st_size > 0
        artifact_path = output_dir / "libtorch" / "model.pt"
        inputs_path = output_dir / "libtorch" / "example_inputs.pt"
        assert artifact_path.is_file() and inputs_path.is_file()

        inputs = torch.load(str(inputs_path), map_location="cpu", weights_only=True)
        with torch.no_grad():
            reference = model(**inputs)["logits"].numpy()

        session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_names = [item.name for item in session.get_inputs()]
        feeds = {}
        for name in input_names:
            tensor = inputs[name]
            feeds[name] = tensor.numpy()
        onnx_outputs = session.run(None, feeds)
        assert len(onnx_outputs) == 1
        np.testing.assert_allclose(onnx_outputs[0], reference, rtol=1e-4, atol=1e-4)
        print("PASS onnxruntime: exported ONNX runs and matches PyTorch logits")

        traced = torch.jit.load(str(artifact_path), map_location="cpu")
        with torch.no_grad():
            traced_logits = traced(*inputs.values())
        if isinstance(traced_logits, dict):
            traced_tensor = traced_logits["logits"]
        elif isinstance(traced_logits, (list, tuple)):
            traced_tensor = traced_logits[0]
        else:
            traced_tensor = traced_logits
        np.testing.assert_allclose(traced_tensor.numpy(), reference, rtol=1e-4, atol=1e-4)
        print("PASS libtorch: TorchScript model loads and matches PyTorch logits")

        tensorrt = run(
            [
                sys.executable,
                "-m",
                "stio_export",
                "tensorrt",
                str(onnx_path),
                "--output-dir",
                str(directory / "trt_only"),
                "--trtexec",
                str(fake_trtexec),
            ]
        )
        assert "tensorrt: ok" in tensorrt.stdout
        assert (directory / "trt_only" / "model.engine").is_file()
        print("PASS tensorrt subcommand: builds an engine from an existing ONNX file")

    print("ALL STIO-EXPORT INTEGRATION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

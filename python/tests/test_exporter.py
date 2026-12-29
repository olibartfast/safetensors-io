from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from stio_export import cli, libtorch_backend, onnx_backend, tensorrt_backend  # noqa: E402
from stio_export.errors import ExportError  # noqa: E402
from stio_export.model import (  # noqa: E402
    ModelInfo,
    _tensor_bytes,
    infer_task,
    inspect_model,
)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


HAS_SAFETENSORS = _has_module("safetensors")
HAS_TORCH = _has_module("torch")
HAS_ONNX = _has_module("onnx")
HAS_ORT = _has_module("onnxruntime")


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, stdout.getvalue(), stderr.getvalue()


def _make_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@unittest.skipUnless(HAS_SAFETENSORS, "safetensors Python package is not installed")
class ModelInspectionTests(unittest.TestCase):
    def test_inspect_local_model_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            shutil.copy(ROOT / "tests" / "fixtures" / "sample.safetensors", directory / "model.safetensors")
            (directory / "config.json").write_text(
                json.dumps({"architectures": ["BertForSequenceClassification"], "model_type": "bert"}),
                encoding="utf-8",
            )
            info = inspect_model(str(directory))
            self.assertEqual(info.kind, "local")
            self.assertEqual(info.tensor_count, 2)
            self.assertEqual(info.total_bytes, 11)
            self.assertEqual(info.dtype_counts, {"F32": 1, "U8": 1})
            self.assertEqual(info.library, "transformers")
            self.assertEqual(info.architectures, ["BertForSequenceClassification"])
            self.assertEqual(info.safetensors_files[0].path, "model.safetensors")
            self.assertEqual(infer_task(info), "text-classification")

            code, stdout, stderr = _run_cli(["inspect", str(directory), "--json"])
            self.assertEqual(code, 0, stderr)
            payload = json.loads(stdout)
            self.assertEqual(payload["tensor_count"], 2)
            self.assertEqual(payload["total_bytes"], 11)
            self.assertEqual(payload["architectures"], ["BertForSequenceClassification"])

            code, stdout, _ = _run_cli(["inspect", str(directory)])
            self.assertEqual(code, 0)
            self.assertIn("2 tensors", stdout)
            self.assertIn("BertForSequenceClassification", stdout)

    def test_sharded_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            shutil.copytree(ROOT / "tests" / "fixtures" / "sharded", directory / "sharded")
            target = directory / "sharded"
            (target / "config.json").write_text(
                json.dumps({"architectures": ["BertForMaskedLM"], "model_type": "bert"}),
                encoding="utf-8",
            )
            info = inspect_model(str(target))
            self.assertEqual(info.tensor_count, 2)
            self.assertEqual(info.total_bytes, 12)
            self.assertEqual(info.index_paths, ["model.safetensors.index.json"])
            self.assertEqual(info.library, "transformers")
            self.assertEqual(infer_task(info), "fill-mask")

    def test_inspection_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ExportError, "weights-only"):
                inspect_model(str(ROOT / "tests" / "fixtures" / "sample.safetensors"))

            with self.assertRaisesRegex(ExportError, "no .safetensors"):
                inspect_model(str(directory))

            shutil.copy(ROOT / "tests" / "fixtures" / "sample.safetensors", directory / "model.safetensors")
            with self.assertRaisesRegex(ExportError, "missing config.json"):
                inspect_model(str(directory))

            (directory / "config.json").write_text("{}", encoding="utf-8")
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "missing.safetensors"}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ExportError, "missing or not a safetensors file"):
                inspect_model(str(directory))

    def test_hub_ids_and_missing_paths(self) -> None:
        info = inspect_model("org/model-name")
        self.assertEqual(info.kind, "hub")
        self.assertEqual(info.source, "org/model-name")
        with self.assertRaisesRegex(ExportError, "model path not found"):
            inspect_model("./missing-model-dir")
        with self.assertRaisesRegex(ExportError, "model path not found"):
            inspect_model("missing.safetensors")

    def test_tensor_size_rules(self) -> None:
        self.assertEqual(_tensor_bytes("F32", [2, 3]), 24)
        self.assertEqual(_tensor_bytes("F4", [4]), 2)
        self.assertEqual(_tensor_bytes("F6_E2M3", [4]), 3)
        self.assertEqual(_tensor_bytes("U8", [0, 3]), 0)
        with self.assertRaisesRegex(ExportError, "sub-byte"):
            _tensor_bytes("F4", [1])
        with self.assertRaisesRegex(ExportError, "unknown safetensors dtype"):
            _tensor_bytes("NOPE", [1])

    def test_task_inference(self) -> None:
        cases = {
            "BertForSequenceClassification": "text-classification",
            "BertForTokenClassification": "token-classification",
            "BertForQuestionAnswering": "question-answering",
            "BertForMaskedLM": "fill-mask",
            "LlamaForCausalLM": "text-generation",
            "T5ForConditionalGeneration": "text2text-generation",
            "ViTForImageClassification": "image-classification",
            "DetrForObjectDetection": "object-detection",
            "BertModel": "feature-extraction",
        }
        for architecture, expected in cases.items():
            info = ModelInfo(source="x", kind="local", config={"architectures": [architecture]})
            self.assertEqual(infer_task(info), expected, architecture)
        unknown = ModelInfo(source="x", kind="local", config={"architectures": ["MyCustomForThing"]})
        self.assertIsNone(infer_task(unknown))
        self.assertIsNone(infer_task(ModelInfo(source="x", kind="local", config={}, library="diffusers")))


class OnnxBackendTests(unittest.TestCase):
    def test_build_command(self) -> None:
        options = onnx_backend.OnnxExportOptions(
            task="text-classification",
            library_name="transformers",
            opset=17,
            dtype="fp16",
            device="cpu",
            optimize="O2",
            monolith=True,
            no_post_process=True,
            no_dynamic_axes=True,
            slim=True,
            dynamo=True,
            trust_remote_code=True,
            variant="fp16",
            cache_dir="/tmp/cache",
            atol=0.01,
            model_kwargs='{"output_hidden_states": true}',
            shape_args={"batch_size": 2, "sequence_length": 16},
            extra_args=["--custom", "value"],
            verify=False,
        )
        command = onnx_backend.build_onnx_command("model_dir", Path("out"), options, ["optimum-cli"])
        self.assertEqual(command[:5], ["optimum-cli", "export", "onnx", "--model", "model_dir"])
        self.assertIn("--task", command)
        self.assertIn("text-classification", command)
        self.assertIn("--opset", command)
        self.assertIn("17", command)
        self.assertIn("--monolith", command)
        self.assertIn("--trust-remote-code", command)
        self.assertIn("--dynamo", command)
        self.assertIn("--batch_size", command)
        self.assertIn("16", command)
        self.assertEqual(command[-3:], ["--custom", "value", "out"])
        self.assertIn("--model-kwargs", command)

    def test_prefix_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            fake_cli = Path(temp) / "optimum-cli"
            fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
            self.assertEqual(onnx_backend.optimum_command_prefix(str(fake_cli)), [str(fake_cli)])
        with self.assertRaisesRegex(ExportError, "not found"):
            onnx_backend.optimum_command_prefix("/nonexistent/optimum-cli")
        with mock.patch.object(onnx_backend, "_module_available", return_value=False), mock.patch.object(
            onnx_backend.shutil, "which", return_value=None
        ), mock.patch.object(onnx_backend.Path, "is_file", return_value=False):
            with self.assertRaisesRegex(ExportError, "Optimum is not installed"):
                onnx_backend.optimum_command_prefix()
        with mock.patch.object(onnx_backend, "_module_available", return_value=True):
            self.assertEqual(
                onnx_backend.optimum_command_prefix(),
                [sys.executable, "-m", "optimum.commands.optimum_cli"],
            )

    def test_export_stages_and_replaces_output(self) -> None:
        calls: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
            calls.append(command)
            output = Path(command[-1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "model.onnx").write_bytes(b"fake onnx")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "onnx"
            output_dir.mkdir()
            (output_dir / "stale.txt").write_text("stale", encoding="utf-8")
            options = onnx_backend.OnnxExportOptions(task="feature-extraction", verify=False)
            with mock.patch.object(onnx_backend, "optimum_command_prefix", return_value=["optimum-cli"]), mock.patch.object(
                onnx_backend.subprocess, "run", side_effect=fake_run
            ):
                result = onnx_backend.export_onnx("model", output_dir, options)
            self.assertEqual(result["backend"], "onnx")
            self.assertEqual(result["task"], "feature-extraction")
            self.assertEqual(result["files"], ["model.onnx"])
            self.assertTrue((output_dir / "model.onnx").is_file())
            self.assertFalse((output_dir / "stale.txt").exists())
            self.assertEqual(calls[0][0], "optimum-cli")
            self.assertEqual(calls[0][1:4], ["export", "onnx", "--model"])

    def test_export_failure_keeps_old_output(self) -> None:
        def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(returncode=3, stdout="bad stdout", stderr="bad stderr")

        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "onnx"
            output_dir.mkdir()
            (output_dir / "old.txt").write_text("old", encoding="utf-8")
            with mock.patch.object(onnx_backend, "optimum_command_prefix", return_value=["optimum-cli"]), mock.patch.object(
                onnx_backend.subprocess, "run", side_effect=fake_run
            ):
                with self.assertRaisesRegex(ExportError, "exit code 3"):
                    onnx_backend.export_onnx("model", output_dir, onnx_backend.OnnxExportOptions(verify=False))
            self.assertEqual((output_dir / "old.txt").read_text(encoding="utf-8"), "old")

    @unittest.skipUnless(HAS_ONNX and HAS_ORT, "onnx/onnxruntime not installed")
    def test_verify_onnx_files(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tiny.onnx"
            node = helper.make_node("Add", ["x", "one"], ["y"])
            graph = helper.make_graph(
                [node],
                "tiny",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                initializer=[helper.make_tensor("one", TensorProto.FLOAT, [1], np.array([1.0], dtype=np.float32))],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            onnx.save(model, str(path))
            report = onnx_backend._verify_onnx_files([path])
            self.assertEqual(report["onnx_checker"], "ok")
            self.assertEqual(report["onnxruntime"], "ok")
            entry = report["models"][0]
            self.assertEqual(entry["file"], "tiny.onnx")
            self.assertEqual(entry["inputs"][0]["name"], "x")
            self.assertEqual(entry["outputs"][0]["name"], "y")


class TensorRTBackendTests(unittest.TestCase):
    def test_command_builder(self) -> None:
        options = tensorrt_backend.TensorRTOptions(
            precision="fp16",
            workspace_mb=1024,
            shapes="input:1x3x224x224",
            opt_level=3,
            extra_args=["--verbose"],
        )
        command = tensorrt_backend.build_trtexec_command(
            Path("model.onnx"), Path("model.engine"), options, "/usr/bin/trtexec"
        )
        self.assertEqual(command[0], "/usr/bin/trtexec")
        self.assertIn("--onnx=model.onnx", command)
        self.assertIn("--saveEngine=model.engine", command)
        self.assertIn("--fp16", command)
        self.assertIn("--memPoolSize=workspace:1024MiB", command)
        self.assertIn("--shapes=input:1x3x224x224", command)
        self.assertIn("--builderOptimizationLevel=3", command)
        self.assertEqual(command[-1], "--verbose")
        with self.assertRaisesRegex(ExportError, "precision"):
            tensorrt_backend.build_trtexec_command(
                Path("a"), Path("b"), tensorrt_backend.TensorRTOptions(precision="nope"), "t"
            )
        with self.assertRaisesRegex(ExportError, "positive"):
            tensorrt_backend.build_trtexec_command(
                Path("a"), Path("b"), tensorrt_backend.TensorRTOptions(workspace_mb=0), "t"
            )

    def _fake_trtexec(self, directory: Path, exit_code: int = 0) -> Path:
        script = directory / "fake_trtexec"
        _make_executable(
            script,
            f"""#!/usr/bin/env bash
set -euo pipefail
engine=""
for arg in "$@"; do
  case "$arg" in --saveEngine=*) engine="${{arg#--saveEngine=}}" ;; esac
done
if [[ -z "$engine" ]]; then echo "no engine" >&2; exit 2; fi
if [[ {exit_code} -ne 0 ]]; then echo "fake failure" >&2; exit {exit_code}; fi
printf 'engine-bytes' > "$engine"
""",
        )
        return script

    def test_build_engine_and_export_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            trtexec = self._fake_trtexec(directory)
            onnx_dir = directory / "onnx"
            onnx_dir.mkdir()
            (onnx_dir / "a.onnx").write_bytes(b"a")
            (onnx_dir / "b.onnx").write_bytes(b"b")
            out_dir = directory / "engines"
            result = tensorrt_backend.export_tensorrt(
                onnx_dir, out_dir, tensorrt_backend.TensorRTOptions(trtexec=str(trtexec), precision="bf16")
            )
            self.assertEqual(result["backend"], "tensorrt")
            self.assertEqual(len(result["engines"]), 2)
            self.assertTrue((out_dir / "a.engine").is_file())
            self.assertTrue((out_dir / "b.engine").is_file())
            self.assertIn("--bf16", result["engines"][0]["command"])

    def test_build_engine_failure_and_missing_trtexec(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            onnx_path = directory / "a.onnx"
            onnx_path.write_bytes(b"a")
            trtexec = self._fake_trtexec(directory, exit_code=7)
            with self.assertRaisesRegex(ExportError, "exit code 7"):
                tensorrt_backend.build_engine(
                    onnx_path, directory / "a.engine", tensorrt_backend.TensorRTOptions(trtexec=str(trtexec))
                )
            self.assertFalse((directory / "a.engine").exists())
            with self.assertRaisesRegex(ExportError, "not found"):
                tensorrt_backend.build_engine(
                    onnx_path, directory / "b.engine", tensorrt_backend.TensorRTOptions(trtexec=str(directory / "missing"))
                )

    def test_export_requires_onnx_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ExportError, "no .onnx files"):
                tensorrt_backend.export_tensorrt(Path(temp), Path(temp) / "out")


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class LibTorchBackendTests(unittest.TestCase):
    def test_trace_custom_module_with_example_inputs(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            module_dir = directory / "mods"
            module_dir.mkdir()
            (module_dir / "tiny_stio_module.py").write_text(
                "import torch\n"
                "class Tiny(torch.nn.Module):\n"
                "    def forward(self, x, y):\n"
                "        return {'sum': x + y, 'double': x * 2.0}\n",
                encoding="utf-8",
            )
            inputs_path = directory / "inputs.pt"
            torch.save({"x": torch.ones(2, 3), "y": torch.full((2, 3), 2.0)}, str(inputs_path))
            sys.path.insert(0, str(module_dir))
            try:
                out_dir = directory / "libtorch"
                result = libtorch_backend.export_libtorch(
                    "unused",
                    out_dir,
                    libtorch_backend.LibTorchOptions(
                        model_class="tiny_stio_module:Tiny", example_inputs=str(inputs_path)
                    ),
                )
            finally:
                sys.path.remove(str(module_dir))
            self.assertEqual(result["backend"], "libtorch")
            self.assertEqual(result["artifact"], "model.pt")
            self.assertEqual(result["input_order"], ["x", "y"])
            self.assertTrue((out_dir / "model.pt").is_file())
            self.assertTrue((out_dir / "example_inputs.pt").is_file())
            self.assertTrue((out_dir / "torchscript_inputs.json").is_file())
            loaded = torch.jit.load(str(out_dir / "model.pt"))
            outputs = loaded(torch.ones(2, 3), torch.full((2, 3), 2.0))
            self.assertTrue(torch.equal(outputs["sum"], torch.full((2, 3), 3.0)))
            self.assertTrue(torch.equal(outputs["double"], torch.full((2, 3), 2.0)))

    def test_script_mode_and_positional_inputs(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            module_dir = directory / "mods"
            module_dir.mkdir()
            (module_dir / "tiny_script_module.py").write_text(
                "import torch\n"
                "class AddOne(torch.nn.Module):\n"
                "    def forward(self, x):\n"
                "        return x + 1.0\n",
                encoding="utf-8",
            )
            inputs_path = directory / "inputs.pt"
            torch.save({"x": torch.zeros(2, 2)}, str(inputs_path))
            sys.path.insert(0, str(module_dir))
            try:
                out_dir = directory / "libtorch"
                result = libtorch_backend.export_libtorch(
                    "unused",
                    out_dir,
                    libtorch_backend.LibTorchOptions(
                        model_class="tiny_script_module:AddOne",
                        example_inputs=str(inputs_path),
                        mode="script",
                    ),
                )
            finally:
                sys.path.remove(str(module_dir))
            self.assertEqual(result["mode"], "script")
            self.assertEqual(result["call"], "kwargs")
            loaded = torch.jit.load(str(out_dir / "model.pt"))
            result_tensor = loaded(torch.zeros(2, 2))
            self.assertTrue(torch.equal(result_tensor, torch.ones(2, 2)))

    def test_dummy_input_generation(self) -> None:
        import torch

        class TextModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                return input_ids.float().sum(dim=-1) + attention_mask.sum(dim=-1)

        model = TextModel()
        options = libtorch_backend.LibTorchOptions(batch_size=2, sequence_length=5)
        names, values, is_kwargs = libtorch_backend._generate_dummy_inputs(
            torch, model, {"vocab_size": 100}, options
        )
        self.assertTrue(is_kwargs)
        self.assertEqual(names, ["input_ids", "attention_mask"])
        self.assertEqual([list(v.shape) for v in values], [[2, 5], [2, 5]])
        self.assertTrue(torch.all(values[1] == 1))

        class RequiredUnknown(torch.nn.Module):
            def forward(self, mystery_input):
                return mystery_input

        with self.assertRaisesRegex(ExportError, "mystery_input"):
            libtorch_backend._generate_dummy_inputs(torch, RequiredUnknown(), {}, options)

    def test_example_inputs_validation(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            bad = directory / "bad.pt"
            torch.save({"x": [1, 2, 3]}, str(bad))
            with self.assertRaisesRegex(ExportError, "not a torch.Tensor"):
                libtorch_backend._load_example_inputs(torch, str(bad), None)
            with self.assertRaisesRegex(ExportError, "not found"):
                libtorch_backend._load_example_inputs(torch, str(directory / "missing.pt"), None)


class CliOrchestrationTests(unittest.TestCase):
    def _info(self, architectures: list[str] | None = None) -> ModelInfo:
        return ModelInfo(
            source="/tmp/fake-model",
            kind="local",
            safetensors_files=[],
            tensor_count=1,
            total_bytes=4,
            dtype_counts={"F32": 1},
            config={"architectures": architectures or ["BertForSequenceClassification"], "model_type": "bert"},
            config_path="config.json",
            library="transformers",
        )

    def test_export_all_success_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "out"
            with mock.patch.object(cli, "inspect_model", return_value=self._info()), mock.patch.object(
                cli, "export_onnx", return_value={"backend": "onnx", "files": ["model.onnx"]}
            ) as onnx_mock, mock.patch.object(
                cli, "export_tensorrt", return_value={"backend": "tensorrt", "engines": []}
            ) as trt_mock, mock.patch.object(
                cli, "export_libtorch", return_value={"backend": "libtorch", "files": ["model.pt"]}
            ) as torch_mock:
                code, stdout, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "all", "-o", str(output_dir)]
                )
            self.assertEqual(code, 0, stderr)
            self.assertIn("onnx: ok", stdout)
            manifest = json.loads((output_dir / "export_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["ok"])
            self.assertEqual(manifest["requested_backends"], ["onnx", "tensorrt", "libtorch"])
            self.assertEqual(manifest["task"], "text-classification")
            self.assertEqual(manifest["inferred_task"], "text-classification")
            for name in ("onnx", "tensorrt", "libtorch"):
                self.assertEqual(manifest["backends"][name]["status"], "ok")
            onnx_mock.assert_called_once()
            trt_mock.assert_called_once()
            torch_mock.assert_called_once()

    def test_export_continues_after_backend_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "out"
            with mock.patch.object(cli, "inspect_model", return_value=self._info()), mock.patch.object(
                cli, "export_onnx", return_value={"backend": "onnx", "files": ["model.onnx"]}
            ), mock.patch.object(
                cli, "export_tensorrt", return_value={"backend": "tensorrt", "engines": []}
            ), mock.patch.object(
                cli, "export_libtorch", side_effect=ExportError("trace failed")
            ):
                code, stdout, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "onnx,libtorch", "--backend", "tensorrt",
                     "-o", str(output_dir)]
                )
            self.assertEqual(code, 1)
            self.assertIn("libtorch: FAILED: trace failed", stderr)
            manifest = json.loads((output_dir / "export_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["backends"]["onnx"]["status"], "ok")
            self.assertEqual(manifest["backends"]["tensorrt"]["status"], "ok")
            self.assertEqual(manifest["backends"]["libtorch"]["status"], "error")
            self.assertIn("trace failed", manifest["backends"]["libtorch"]["error"])

    def test_tensorrt_only_with_existing_onnx_dir_skips_task_inference(self) -> None:
        unknown_info = ModelInfo(
            source="/tmp/fake-model",
            kind="local",
            safetensors_files=[],
            tensor_count=1,
            total_bytes=4,
            config={"architectures": ["CustomUnknownForThing"]},
            config_path="config.json",
            library="transformers",
        )
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "out"
            onnx_dir = Path(temp) / "existing_onnx"
            with mock.patch.object(cli, "inspect_model", return_value=unknown_info), mock.patch.object(
                cli, "export_onnx"
            ) as onnx_mock, mock.patch.object(
                cli, "export_tensorrt", return_value={"backend": "tensorrt", "engines": []}
            ) as trt_mock:
                code, _, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "tensorrt", "--onnx-dir", str(onnx_dir),
                     "-o", str(output_dir)]
                )
            self.assertEqual(code, 0, stderr)
            onnx_mock.assert_not_called()
            trt_mock.assert_called_once()
            self.assertEqual(trt_mock.call_args[0][0], onnx_dir)
            self.assertFalse((output_dir / "onnx").exists())
            manifest = json.loads((output_dir / "export_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["ok"])
            self.assertNotIn("onnx", manifest["backends"])

    def test_onnx_prerequisite_failure_marks_tensorrt_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "out"
            with mock.patch.object(cli, "inspect_model", return_value=self._info()), mock.patch.object(
                cli, "export_onnx", side_effect=ExportError("optimum missing")
            ), mock.patch.object(cli, "export_tensorrt") as trt_mock:
                code, _, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "tensorrt", "-o", str(output_dir)]
                )
            self.assertEqual(code, 1)
            self.assertIn("skipped", stderr)
            trt_mock.assert_not_called()
            manifest = json.loads((output_dir / "export_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["backends"]["onnx"]["status"], "error")
            self.assertEqual(manifest["backends"]["tensorrt"]["status"], "error")
            self.assertIn("skipped", manifest["backends"]["tensorrt"]["error"])

    def test_cli_usage_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "out"
            with mock.patch.object(cli, "inspect_model", return_value=self._info()):
                code, _, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "bogus", "-o", str(output_dir)]
                )
                self.assertEqual(code, 1)
                self.assertIn("unknown backend", stderr)

                code, _, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "onnx", "--onnx-dir", temp, "-o", str(output_dir)]
                )
                self.assertEqual(code, 1)
                self.assertIn("--onnx-dir cannot be combined", stderr)
            code, stdout, _ = _run_cli(["--version"])
            self.assertEqual(code, 0)
            self.assertIn("stio-export 0.1.0", stdout)

    def test_local_unknown_task_requires_task(self) -> None:
        unknown_info = ModelInfo(
            source="/tmp/fake-model",
            kind="local",
            safetensors_files=[],
            tensor_count=1,
            total_bytes=4,
            config={"architectures": ["CustomUnknownForThing"]},
            config_path="config.json",
            library="transformers",
        )
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.object(cli, "inspect_model", return_value=unknown_info):
                code, _, stderr = _run_cli(
                    ["export", "fake-model", "--backend", "onnx", "-o", str(Path(temp) / "out")]
                )
            self.assertEqual(code, 1)
            self.assertIn("pass --task", stderr)


if __name__ == "__main__":
    unittest.main()

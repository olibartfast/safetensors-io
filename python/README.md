# stio-export

Optional standalone Python exporter for safetensors checkpoints. It lives beside the C++ library
in the [safetensors-io](https://github.com/olibartfast/safetensors-io) repository and does not
change the C++ targets.

```bash
python3 -m pip install -e ./python
stio-export inspect ./model_dir
stio-export export ./model_dir --backend all --output-dir out --task text-classification
```

Backends:

- `onnx` — Hugging Face Optimum ONNX export (`optimum.exporters.onnx`), optionally verified with
  `onnx.checker` and an ONNX Runtime CPU session.
- `tensorrt` — builds `.engine` files from the exported ONNX using `trtexec` (or an explicit
  `--trtexec` path / `TRTEXEC`).
- `libtorch` — best-effort TorchScript trace/script export for LibTorch (`torch::jit::load`),
  using generated dummy inputs, `--task`, `--model-class`, or `--example-inputs`.

A safetensors file stores tensors only; architecture information comes from the model directory's
`config.json` / `model_index.json` and the Transformers/Optimum-aware model code. Weights-only
files without an architecture cannot be exported to a runnable graph by any tool; custom
architectures need `--trust-remote-code` and/or a custom `--model-class` / TorchScript wrapper.
See the main [README](../README.md) for the full CLI reference.

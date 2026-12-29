# Third-party notices

safetensors-io is MIT-licensed (see [LICENSE](LICENSE)). It uses the following third-party
components:

| Component | License | Use |
|---|---|---|
| [nlohmann/json](https://github.com/nlohmann/json) v3.12.0 | MIT | Internal JSON parsing of safetensors headers and shard indexes; not exposed in public headers |
| [GoogleTest](https://github.com/google/googletest) 1.12.1 (or system package) | BSD-3-Clause | Unit tests only |
| [Hugging Face safetensors](https://github.com/huggingface/safetensors) Python package | Apache-2.0 | Interoperability tests and `stio-export` model inspection (optional) |
| [Hugging Face Optimum](https://github.com/huggingface/optimum), Transformers, Diffusers, Timm, SentenceTransformers | Apache-2.0 | Optional `stio-export` ONNX export and model architecture loading |
| [PyTorch](https://pytorch.org) | BSD-3-Clause | Optional `stio-export` LibTorch TorchScript export and safetensors interop tests |
| [ONNX](https://onnx.ai) / [ONNX Runtime](https://onnxruntime.ai) | Apache-2.0 / MIT | Optional `stio-export` ONNX validation and runtime verification |
| [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) | NVIDIA TensorRT License (not bundled) | Optional `stio-export` TensorRT engine building via a user-installed `trtexec` |

The safetensors file format was defined by Hugging Face; this project is an independent C++
implementation of the format.

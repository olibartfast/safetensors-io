# Third-party notices

safetensors-io is MIT-licensed (see [LICENSE](LICENSE)). It uses the following third-party
components:

| Component | License | Use |
|---|---|---|
| [nlohmann/json](https://github.com/nlohmann/json) v3.12.0 | MIT | Internal JSON parsing of safetensors headers and shard indexes; not exposed in public headers |
| [GoogleTest](https://github.com/google/googletest) 1.12.1 (or system package) | BSD-3-Clause | Unit tests only |
| [Hugging Face safetensors](https://github.com/huggingface/safetensors) Python package | Apache-2.0 | Interoperability tests only (optional) |

The safetensors file format was defined by Hugging Face; this project is an independent C++
implementation of the format.

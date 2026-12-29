# safetensors-io

C++20 reader/writer for [Hugging Face safetensors](https://github.com/huggingface/safetensors)
files, designed to be interchangeable with the Python `safetensors` package. It provides the
`stio::core` static library (`stio::core` CMake target), an optional LibTorch adapter
(`stio::torch`), sharded checkpoint support, and a small `stio` CLI.

It was built to replace the custom safetensors loader in
[foundation-flow-cpp-inference](https://github.com/olibartfast/foundation-flow-cpp-inference).

## Features

- **Reader** (`stio::Reader`)
  - Opens by mmap (`Reader::open`), owned byte buffer (`Reader::from_buffer`), or non-owning
    memory span (`Reader::from_span`).
  - Parses and validates the complete header before exposing any tensor: JSON types,
    duplicate names/keys, all 22 dtypes, shape/overflow checks, sub-byte alignment, contiguous
    offsets, gaps, overlaps, trailing/truncated bytes, and a 100 MB header limit.
  - Exposes all 22 dtypes as raw bytes (`TensorView::bytes()`), with typed
    `std::span<T>` access (`TensorView::as<T>()`) only when the dtype matches exactly and the
    pointer satisfies `alignof(T)`.
  - Tensor views keep their underlying storage (mapping, owned buffer, or span) alive via
    shared ownership.
- **Writer** (`stio::Writer`)
  - Takes all `TensorSpec`s up front, so the header and every tensor offset are fixed before
    any data arrives.
  - Streams one tensor at a time straight to a sibling temporary file; peak RAM is bounded by
    the caller's largest tensor, not the model size.
  - Writes deterministic headers in upstream safetensors tensor order (descending dtype
    alignment, then name), with sorted metadata and 8-byte header padding.
  - `commit()` closes and atomically renames over the target; failures and destroyed
    uncommitted writers leave the old target intact and clean up the temp file.
- **Sharding** (`stio::ShardedReader`, `stio::ShardedWriter`, `stio::ShardIndex`)
  - Reads and writes Hugging Face `model.safetensors.index.json` files.
  - Validates the index against every shard: duplicate keys, missing/extra tensors, wrong shard
    mapping, path traversal/absolute paths, and `metadata.total_size`.
  - `plan_shards()` deterministically packs tensors into shards up to a byte limit.
  - `write_index()` also uses temp-file + rename.
- **LibTorch adapter** (`stio::torch`, available with `STIO_WITH_TORCH=ON`)
  - `to_tensor()` returns zero-copy CPU tensors backed by the mmap/owned buffer, keeping the
    mapping alive through a torch deleter. Mmap pages are mapped `MAP_PRIVATE` read/write, so
    in-place tensor mutations use copy-on-write and never change the file on disk.
  - Read-only spans and misaligned views are copied into owned torch storage. Non-CPU devices
    receive a copy.
  - Covers all torch-representable dtypes, including F16/BF16, FP8 variants, complex64,
    uint16/32/64, and packed F4.
  - `spec()` and `write_tensor()` stream torch tensors (including non-contiguous ones)
    directly into a `Writer`.
- **CLI** (`stio`)
  - `stio inspect <file> [--json]` lists metadata and tensor layout for a file or sharded index.
  - `stio verify <file>` validates a safetensors file or sharded index, exiting non-zero on error.
- **Optional model exporter** (`stio-export`, independent Python tool under `python/`)
  - Exports a safetensors checkpoint directory to **ONNX via Hugging Face Optimum**
    (`optimum[onnx]`, verified with `onnx.checker` and ONNX Runtime), builds **TensorRT**
    engines with `trtexec`, and exports **LibTorch** TorchScript (`model.pt`) where the model is
    traceable/scriptable.
  - Supports Transformers/Diffusers/Timm/SentenceTransformers checkpoints that Optimum knows
    (with `--trust-remote-code` and `--task` for custom/local models), plus custom TorchScript
    classes via `--model-class` and `--example-inputs`.
  - Writes an `export_manifest.json` with safetensors tensor counts/bytes/dtypes, chosen task,
    backend outputs, runtime input/output signatures, and per-backend errors. `export --backend all`
    continues across backends and exits non-zero if any backend failed.
  - The C++ targets remain Python-free; safetensors weights alone still need model architecture
    metadata/code (a weights-only `.safetensors` file cannot become a runnable graph).

Out of scope for v1: `.pth` reading, dtype conversion, quantization, Hub downloads in the C++
library, GPUDirect, big-endian hosts, and Python bindings.

## Build

Requirements: CMake ≥ 3.21, Ninja or Make, a C++20 compiler, and (for tests) GoogleTest or
network access for FetchContent. `nlohmann/json` is fetched privately (v3.12.0, pinned) or
reused from a system/parent package; it is never included by public headers. LibTorch is only
needed for `stio::torch`.

```bash
cmake --preset default
cmake --build build
ctest --test-dir build --output-on-failure
```

With LibTorch:

```bash
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTIO_WITH_TORCH=ON -DSTIO_BUILD_TESTS=ON -DSTIO_WERROR=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch
ctest --test-dir build-torch --output-on-failure
```

Sanitizers:

```bash
cmake --preset debug-sanitizers
cmake --build build-san
ctest --test-dir build-san --output-on-failure
```

Fuzzing (Clang/libFuzzer):

```bash
cmake -S . -B build-fuzz -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
  -DSTIO_BUILD_FUZZERS=ON -DSTIO_SANITIZERS=ON -DSTIO_BUILD_TESTS=OFF -DSTIO_BUILD_CLI=OFF
cmake --build build-fuzz
./build-fuzz/tests/fuzz_safetensors -max_total_time=30 tests/fuzz/corpus/safetensors
./build-fuzz/tests/fuzz_index -max_total_time=30 tests/fuzz/corpus/index
```

CMake options: `STIO_BUILD_TESTS`, `STIO_BUILD_CLI`, `STIO_WITH_TORCH`, `STIO_WERROR`,
`STIO_SANITIZERS`, `STIO_BUILD_FUZZERS`, `STIO_PYTHON_EXECUTABLE`.

Targets: `stio::core` (static library), `stio::torch` (static library, only when
`STIO_WITH_TORCH=ON`), and `stio_cli` (output name `stio`). Installation exports
`safetensors-ioConfig.cmake` with the `stio::core` / `stio::torch` targets.

## Usage

### Reader

```cpp
#include <stio/reader.hpp>

stio::Reader reader = stio::Reader::open("model.safetensors");

// Every tensor in the file shares this immutable header metadata.
const auto &metadata = reader.metadata();
const stio::TensorInfo &info = reader.info("layer.weight");  // dtype, shape, offsets, bytes

stio::TensorView view = reader.tensor("layer.weight");
std::span<const std::byte> raw = view.bytes();               // any of the 22 dtypes
std::span<const float> values = view.as<float>();             // throws unless dtype F32 + aligned
```

`Reader::from_buffer(std::move(bytes))` owns the bytes; `Reader::from_span(span)` is
non-owning and requires the caller to keep the span alive. `TensorView` objects themselves keep
the reader's storage alive (for mmap and owned buffers).

**Known risk:** truncating a file while it is mmap'd raises `SIGBUS` on access. Use
`Reader::from_buffer()` for untrusted or concurrently changing files.

### Writer

```cpp
#include <stio/writer.hpp>

std::vector<stio::TensorSpec> specs = {
    {"weight", stio::DType::F32, {1024, 1024}},
    {"bias", stio::DType::F32, {1024}},
};
stio::Writer writer("model.safetensors", specs, {{"format", "pt"}});
writer.write("weight", weight_bytes);  // spans can be supplied in any order
writer.write("bias", bias_bytes);
writer.commit();                       // atomic rename over existing target
```

All specs are validated in the constructor before the temp file is created. Each tensor must
be written exactly once with the expected byte count.

### Sharding

```cpp
#include <stio/sharding.hpp>

auto shards = stio::plan_shards("model", specs, 2ULL << 30);  // <= 2 GiB per shard
stio::ShardedWriter writer(directory / "model.safetensors.index.json", shards);
for (const auto &tensor : tensors) {
    writer.write(tensor.name, tensor.bytes);
}
writer.commit();  // commits each shard, then writes model.safetensors.index.json

stio::ShardedReader reader = stio::ShardedReader::open(
    directory / "model.safetensors.index.json");
stio::TensorView view = reader.tensor("layer.weight");
```

### LibTorch

```cpp
#include <stio/torch.hpp>

// Zero-copy CPU tensors; the mmap stays alive while any tensor uses it.
auto tensors = stio::torch::load_file("model.safetensors", torch::Device(torch::kCPU));
torch::Tensor weight = stio::torch::to_tensor(reader, "layer.weight");

// Writing torch tensors (one at a time; non-contiguous/GPU tensors are copied per tensor).
std::vector<stio::TensorSpec> specs = {
    stio::torch::spec("weight", weight),
    stio::torch::spec("bias", bias),
};
stio::Writer writer("out.safetensors", specs);
stio::torch::write_tensor(writer, "weight", weight);
stio::torch::write_tensor(writer, "bias", bias);
writer.commit();
```

### CLI

```bash
stio inspect model.safetensors
stio inspect model.safetensors --json
stio verify model.safetensors
stio inspect model.safetensors.index.json
stio verify model.safetensors.index.json
```

### Model exporter (`stio-export`)

`python/` is an optional, standalone Python package (`stio-export`) for exporting safetensors
checkpoints to runtime artifacts. It does not modify or depend on the C++ library targets.

```bash
# Install into a Python environment (requires torch; pulls Optimum/Transformers/ONNX/ORT)
python3 -m pip install -e ./python

# Inspect a safetensors model directory (validates safetensors headers/config.json)
stio-export inspect ./model-dir --json

# Export ONNX (Optimum), TensorRT (trtexec), and LibTorch TorchScript
stio-export export ./model-dir --backend all --output-dir out
# Or a single backend:
stio-export export ./model-dir --backend onnx --output-dir out/onnx
stio-export export ./model-dir --backend tensorrt --onnx-dir out/onnx --output-dir out/trt \
  --trtexec /path/to/trtexec --trt-precision fp16
stio-export export ./model-dir --backend libtorch --output-dir out/libtorch
```

Layout for `export --backend all`:

```
out/
  onnx/                  # Optimum export (model.onnx, config/processor files, ...)
  tensorrt/              # *.engine built with trtexec from the ONNX files
  libtorch/              # model.pt (TorchScript), example_inputs.pt, torchscript_inputs.json
  export_manifest.json   # source safetensors summary, task, backend results and errors
```

Notes and limits:

- **Optimum** exports Transformers/Diffusers/Timm/SentenceTransformers models to **ONNX**; it
  does not export LibTorch or TensorRT directly. TensorRT engines are built from the exported
  ONNX with `trtexec` (found on `PATH`, `$TRTEXEC`, `$TENSORRT_ROOT/bin/trtexec`, or `--trtexec`).
- **LibTorch** uses TorchScript (`torch.jit.trace`/`script`) with generated dummy inputs or
  `--example-inputs inputs.pt` (a `torch.save` dict/tuple of tensors); custom modules can be
  selected with `--model-class module:Class`. Non-traceable architectures fail that backend with
  an actionable error while ONNX/TensorRT outputs remain available (exit status is non-zero if
  any requested backend fails).
- Task inference covers common `config.json` architectures; for local models that Optimum cannot
  infer automatically, pass `--task` (and `--library-name` for non-Transformers libraries). Hub
  repo ids and `--trust-remote-code` are supported by Optimum/Transformers.
- A weights-only `.safetensors` file has no architecture graph; `stio-export` requires a model
  directory with `config.json`/`model_index.json`. Custom weights need model code or a
  `--model-class` TorchScript wrapper.
- `stio-export tensorrt model.onnx --output-dir engines --trtexec ...` builds engines from an
  existing ONNX file/directory without re-exporting.

## Validation

- **Unit tests** cover header validation errors, all 22 dtypes, typed access/alignment, reader
  source modes and lifetimes, writer determinism/atomicity/escaping, sharding validation, and
  the LibTorch adapter (mapping lifetime, copy-on-write, dtype coverage, non-contiguous writes).
- **Python interoperability** (`tests/python/test_roundtrip.py`, registered as
  `PythonRoundTrip` when a Python interpreter is found): creates files with the Python
  `safetensors` package, round-trips them through C++, compares tensor data byte for byte,
  compares header tensor order, checks sharded index/shard round trips, and exercises the CLI.
  It covers all 22 dtypes (20 via Python's `TensorSpec` API plus F6 via manual raw files, plus
  C++ generation/verification of all 22). Requires `safetensors`; exits 77 (CTest skip) when the
  package is missing.
- **Fuzzing**: `fuzz_safetensors` and `fuzz_index` build with libFuzzer + ASan/UBSan; seed
  corpora live under `tests/fuzz/corpus/`.
- **Streaming memory**: `WriteMemoryStreams` writes 32 × 8 MiB tensors (256 MiB) reusing one
  8 MiB buffer and fails if peak RSS exceeds 128 MiB (typically ~13 MiB in release, ~25 MiB
  under ASan).
- **Exporter tests**: `python/tests/test_exporter.py` (stdlib `unittest`, runs as
  `ExporterUnitTests`) covers inspection, Optimum command construction, staged ONNX output,
  TensorRT command/engine handling, TorchScript export, and CLI orchestration.
  `tests/python/test_exporter_integration.py` (`ExporterIntegration`, skips with exit 77 when
  optional dependencies are absent) creates a tiny BERT checkpoint and verifies real
  Optimum/ONNX Runtime, TorchScript, and TensorRT-subcommand exports, including output parity
  against PyTorch.

## Layout

```
include/stio/       public headers (no nlohmann/json)
src/                core implementation, internal JSON/validation, CLI/torch sources
apps/               stio CLI
python/             optional standalone stio-export package (Optimum/TensorRT/LibTorch)
tests/              GoogleTest tests, Python interop, exporter integration, memory probe, fuzzers, fixtures
```

## License

MIT — see [LICENSE](LICENSE). `nlohmann/json` (MIT) is used internally for header/index JSON
parsing; GoogleTest (BSD-3-Clause) is used only by tests. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

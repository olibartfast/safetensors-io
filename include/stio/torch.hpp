#pragma once

#include <stio/reader.hpp>
#include <stio/tensor.hpp>
#include <stio/writer.hpp>

#include <torch/torch.h>

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace stio::torch {

// Creates a TensorSpec matching a torch tensor's logical shape and dtype.
// Throws Error for torch dtypes with no safetensors representation.
[[nodiscard]] TensorSpec spec(std::string name, const ::torch::Tensor &tensor);

// Converts a validated TensorView to a torch tensor. On CPU, tensors backed by
// writable storage (mmap or owned buffer) are zero-copy and keep that storage
// alive; mmap-backed tensors use copy-on-write. Read-only spans or misaligned
// views are copied into owned torch storage. Non-CPU devices receive a copy.
[[nodiscard]] ::torch::Tensor to_tensor(const TensorView &view,
                                        const ::torch::Device &device = ::torch::Device(::torch::kCPU));

[[nodiscard]] ::torch::Tensor to_tensor(const Reader &reader, std::string_view name,
                                        const ::torch::Device &device = ::torch::Device(::torch::kCPU));

// Loads all tensors from a file (or an existing Reader) into a name -> tensor map.
[[nodiscard]] std::unordered_map<std::string, ::torch::Tensor>
load_file(const std::filesystem::path &path, const ::torch::Device &device = ::torch::Device(::torch::kCPU));
[[nodiscard]] std::unordered_map<std::string, ::torch::Tensor>
load_file(const Reader &reader, const ::torch::Device &device = ::torch::Device(::torch::kCPU));

// Writes a torch tensor to a Writer whose spec matches `name` and `tensor`.
// Non-contiguous or non-CPU tensors are converted one tensor at a time.
void write_tensor(Writer &writer, std::string_view name, const ::torch::Tensor &tensor);

} // namespace stio::torch

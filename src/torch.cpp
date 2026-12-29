#include <stio/torch.hpp>

#include "storage.hpp"

#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace stio::detail {

struct TensorViewAccess {
    [[nodiscard]] static const std::shared_ptr<Storage> &storage(const TensorView &view) noexcept {
        return view.storage_;
    }
    [[nodiscard]] static std::byte *mutable_data(const TensorView &view) noexcept {
        return (view.storage_ && view.storage_->writable) ? const_cast<std::byte *>(view.data_) : nullptr;
    }
};

} // namespace stio::detail

namespace stio::torch {
namespace {

[[nodiscard]] c10::ScalarType to_scalar_type(DType dtype) {
    switch (dtype) {
    case DType::BOOL:
        return c10::ScalarType::Bool;
    case DType::U8:
        return c10::ScalarType::Byte;
    case DType::I8:
        return c10::ScalarType::Char;
    case DType::I16:
        return c10::ScalarType::Short;
    case DType::U16:
        return c10::ScalarType::UInt16;
    case DType::I32:
        return c10::ScalarType::Int;
    case DType::U32:
        return c10::ScalarType::UInt32;
    case DType::I64:
        return c10::ScalarType::Long;
    case DType::U64:
        return c10::ScalarType::UInt64;
    case DType::F16:
        return c10::ScalarType::Half;
    case DType::BF16:
        return c10::ScalarType::BFloat16;
    case DType::F32:
        return c10::ScalarType::Float;
    case DType::F64:
        return c10::ScalarType::Double;
    case DType::C64:
        return c10::ScalarType::ComplexFloat;
    case DType::F8_E5M2:
        return c10::ScalarType::Float8_e5m2;
    case DType::F8_E4M3:
        return c10::ScalarType::Float8_e4m3fn;
    case DType::F8_E5M2FNUZ:
        return c10::ScalarType::Float8_e5m2fnuz;
    case DType::F8_E4M3FNUZ:
        return c10::ScalarType::Float8_e4m3fnuz;
    case DType::F8_E8M0:
        return c10::ScalarType::Float8_e8m0fnu;
    case DType::F4:
        return c10::ScalarType::Float4_e2m1fn_x2;
    case DType::F6_E2M3:
    case DType::F6_E3M2:
        break;
    }
    throw Error("LibTorch adapter does not support dtype '" + std::string(dtype_name(dtype)) + "'");
}

[[nodiscard]] std::optional<DType> from_scalar_type(c10::ScalarType type) noexcept {
    switch (type) {
    case c10::ScalarType::Bool:
        return DType::BOOL;
    case c10::ScalarType::Byte:
        return DType::U8;
    case c10::ScalarType::Char:
        return DType::I8;
    case c10::ScalarType::Short:
        return DType::I16;
    case c10::ScalarType::UInt16:
        return DType::U16;
    case c10::ScalarType::Int:
        return DType::I32;
    case c10::ScalarType::UInt32:
        return DType::U32;
    case c10::ScalarType::Long:
        return DType::I64;
    case c10::ScalarType::UInt64:
        return DType::U64;
    case c10::ScalarType::Half:
        return DType::F16;
    case c10::ScalarType::BFloat16:
        return DType::BF16;
    case c10::ScalarType::Float:
        return DType::F32;
    case c10::ScalarType::Double:
        return DType::F64;
    case c10::ScalarType::ComplexFloat:
        return DType::C64;
    case c10::ScalarType::Float8_e5m2:
        return DType::F8_E5M2;
    case c10::ScalarType::Float8_e4m3fn:
        return DType::F8_E4M3;
    case c10::ScalarType::Float8_e5m2fnuz:
        return DType::F8_E5M2FNUZ;
    case c10::ScalarType::Float8_e4m3fnuz:
        return DType::F8_E4M3FNUZ;
    case c10::ScalarType::Float8_e8m0fnu:
        return DType::F8_E8M0;
    case c10::ScalarType::Float4_e2m1fn_x2:
        return DType::F4;
    default:
        return std::nullopt;
    }
}

} // namespace

TensorSpec spec(std::string name, const ::torch::Tensor &tensor) {
    if (!tensor.defined()) {
        throw Error("cannot create a tensor spec from an undefined tensor");
    }
    const auto dtype = from_scalar_type(tensor.scalar_type());
    if (!dtype.has_value()) {
        throw Error("LibTorch scalar type '" + std::string(c10::toString(tensor.scalar_type())) +
                    "' has no safetensors representation");
    }
    TensorSpec result;
    result.name = std::move(name);
    result.dtype = *dtype;
    const auto sizes = tensor.sizes();
    result.shape.assign(sizes.begin(), sizes.end());
    if (*dtype == DType::F4) {
        if (result.shape.empty()) {
            throw Error("LibTorch F4 tensors require at least one dimension");
        }
        if (result.shape.back() > std::numeric_limits<std::int64_t>::max() / 2) {
            throw Error("tensor dimension overflow for '" + result.name + "'");
        }
        result.shape.back() *= 2;
    }
    return result;
}

::torch::Tensor to_tensor(const TensorView &view, const ::torch::Device &device) {
    const DType dtype = view.dtype();
    const c10::ScalarType scalar_type = to_scalar_type(dtype);
    std::vector<std::int64_t> sizes = view.shape();
    if (dtype == DType::F4) {
        if (sizes.empty()) {
            throw Error("LibTorch F4 tensors require at least one dimension");
        }
        if ((sizes.back() % 2) != 0) {
            throw Error("LibTorch F4 tensors require an even last dimension for tensor '" + view.name() + "'");
        }
        sizes.back() /= 2;
    }

    const auto options = ::torch::TensorOptions().dtype(scalar_type).device(::torch::kCPU);
    ::torch::Tensor cpu;
    const auto storage = detail::TensorViewAccess::storage(view);
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(view.data());
    const auto alignment = static_cast<std::uintptr_t>(dtype_bytes(dtype));
    const bool aligned = (address % alignment) == 0U;
    const bool zero_sized = view.size_bytes() == 0U || view.element_count() == 0U;
    const bool zero_dim = view.rank() == 0U;

    if (storage && storage->writable && aligned && !zero_sized && !zero_dim) {
        auto keepalive = storage;
        std::byte *mutable_pointer = detail::TensorViewAccess::mutable_data(view);
        cpu = ::torch::from_blob(static_cast<void *>(mutable_pointer), sizes,
                                 [keepalive](void *) {}, options);
    } else {
        cpu = ::torch::empty(sizes, options);
        if (view.size_bytes() > 0U) {
            const auto tensor_bytes = static_cast<std::size_t>(cpu.numel()) *
                                      static_cast<std::size_t>(cpu.element_size());
            if (tensor_bytes != view.size_bytes()) {
                throw Error("tensor byte size mismatch while converting '" + view.name() + "'");
            }
            std::memcpy(cpu.data_ptr(), view.data(), view.size_bytes());
        }
    }
    if (device.type() != ::torch::kCPU) {
        return cpu.to(device);
    }
    return cpu;
}

::torch::Tensor to_tensor(const Reader &reader, std::string_view name, const ::torch::Device &device) {
    return to_tensor(reader.tensor(name), device);
}

std::unordered_map<std::string, ::torch::Tensor> load_file(const std::filesystem::path &path,
                                                            const ::torch::Device &device) {
    return load_file(Reader::open(path), device);
}

std::unordered_map<std::string, ::torch::Tensor> load_file(const Reader &reader, const ::torch::Device &device) {
    std::unordered_map<std::string, ::torch::Tensor> result;
    result.reserve(reader.size());
    for (const TensorInfo &tensor_info : reader.infos()) {
        result.emplace(tensor_info.name, to_tensor(reader.tensor(tensor_info.name), device));
    }
    return result;
}

void write_tensor(Writer &writer, std::string_view name, const ::torch::Tensor &tensor) {
    const TensorInfo &expected = writer.info(name);
    const TensorSpec actual = spec(std::string(name), tensor);
    if (actual.dtype != expected.dtype || actual.shape != expected.shape) {
        throw Error("torch tensor does not match the writer spec for '" + std::string(name) + "'");
    }
    ::torch::Tensor cpu = tensor;
    if (cpu.device().type() != ::torch::kCPU) {
        cpu = cpu.to(::torch::kCPU);
    }
    if (!cpu.is_contiguous()) {
        cpu = cpu.contiguous();
    }
    const auto byte_count = static_cast<std::uint64_t>(cpu.numel()) *
                            static_cast<std::uint64_t>(cpu.element_size());
    if (byte_count != expected.data_size) {
        throw Error("torch tensor byte size does not match the writer spec for '" + std::string(name) + "'");
    }
    if (byte_count == 0U) {
        writer.write(name, nullptr, 0U);
    } else {
        writer.write(name, cpu.data_ptr(), static_cast<std::size_t>(byte_count));
    }
}

} // namespace stio::torch

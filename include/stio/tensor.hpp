#pragma once

#include <stio/dtype.hpp>
#include <stio/error.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stio {

namespace detail {
struct Storage;
struct TensorViewAccess;
} // namespace detail

// Header information for one tensor. Data offsets are relative to the start of
// the tensor data section (immediately after the JSON header).
struct TensorInfo {
    std::string name;
    DType dtype{DType::U8};
    std::vector<std::int64_t> shape;
    std::uint64_t data_offset{0};
    std::uint64_t data_size{0};

    [[nodiscard]] std::uint64_t element_count() const noexcept;
    [[nodiscard]] std::uint64_t data_end() const noexcept { return data_offset + data_size; }
};

// Description supplied to Writer before any tensor data arrives.
struct TensorSpec {
    std::string name;
    DType dtype{DType::U8};
    std::vector<std::int64_t> shape;

    // Throws Error on negative dimensions or element-count overflow.
    [[nodiscard]] std::uint64_t element_count() const;
    // Throws Error if the shape is invalid, sub-byte elements do not end on a
    // byte boundary, or the byte size overflows.
    [[nodiscard]] std::uint64_t data_size() const;
};

// A validated view of one tensor. The view keeps the underlying storage (mmap,
// owned buffer, or externally owned span) alive through shared ownership.
class TensorView {
  public:
    TensorView() = default;

    [[nodiscard]] const TensorInfo &info() const noexcept { return info_; }
    [[nodiscard]] const std::string &name() const noexcept { return info_.name; }
    [[nodiscard]] DType dtype() const noexcept { return info_.dtype; }
    [[nodiscard]] const std::vector<std::int64_t> &shape() const noexcept { return info_.shape; }
    [[nodiscard]] std::size_t rank() const noexcept { return info_.shape.size(); }
    [[nodiscard]] std::uint64_t element_count() const noexcept { return info_.element_count(); }
    [[nodiscard]] std::uint64_t data_offset() const noexcept { return info_.data_offset; }
    [[nodiscard]] std::uint64_t size_bytes() const noexcept { return info_.data_size; }

    [[nodiscard]] const std::byte *data() const noexcept { return data_; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
        return {data_, static_cast<std::size_t>(info_.data_size)};
    }

    // Typed access is available only when the dtype matches T exactly and the
    // data pointer satisfies alignof(T).
    template <typename T> [[nodiscard]] bool can_as() const noexcept {
        if constexpr (HasDType<T>) {
            return info_.dtype == dtype_of<T>() &&
                   reinterpret_cast<std::uintptr_t>(data_) % alignof(T) == 0U;
        } else {
            return false;
        }
    }

    template <typename T> [[nodiscard]] std::span<const T> as() const {
        static_assert(HasDType<T>, "stio: no safetensors DType mapping for this C++ type");
        if constexpr (HasDType<T>) {
            if (info_.dtype != dtype_of<T>()) {
                throw Error("typed access dtype mismatch for tensor '" + info_.name + "': expected " +
                            std::string(dtype_name(dtype_of<T>())) + ", got " +
                            std::string(dtype_name(info_.dtype)));
            }
            if (reinterpret_cast<std::uintptr_t>(data_) % alignof(T) != 0U) {
                throw Error("tensor '" + info_.name + "' data is not aligned for typed access");
            }
            const auto count = static_cast<std::size_t>(info_.element_count());
            return {reinterpret_cast<const T *>(data_), count};
        } else {
            return {};
        }
    }

  private:
    TensorInfo info_;
    const std::byte *data_{nullptr};
    std::shared_ptr<detail::Storage> storage_;

    friend class Reader;
    friend struct detail::TensorViewAccess;
};

} // namespace stio

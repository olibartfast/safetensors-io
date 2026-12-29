#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>

namespace stio {

// All 22 dtypes in the safetensors format. The enum order matches the upstream
// Rust Dtype declaration (increasing alignment order); the writer relies on it
// to reproduce upstream's tensor ordering.
enum class DType : std::uint8_t {
    BOOL = 0,
    F4 = 1,
    F6_E2M3 = 2,
    F6_E3M2 = 3,
    U8 = 4,
    I8 = 5,
    F8_E5M2 = 6,
    F8_E4M3 = 7,
    F8_E8M0 = 8,
    F8_E4M3FNUZ = 9,
    F8_E5M2FNUZ = 10,
    I16 = 11,
    U16 = 12,
    F16 = 13,
    BF16 = 14,
    I32 = 15,
    U32 = 16,
    F32 = 17,
    C64 = 18,
    F64 = 19,
    I64 = 20,
    U64 = 21,
};

inline constexpr std::size_t kDTypeCount = 22;

// Canonical safetensors dtype code (e.g. "F32", "BF16").
[[nodiscard]] std::string_view dtype_name(DType dtype) noexcept;

// Parses a canonical dtype code. Returns std::nullopt for unknown codes.
[[nodiscard]] std::optional<DType> parse_dtype(std::string_view name) noexcept;

// Size of one element in bits. May be less than 8 for packed dtypes (F4/F6).
[[nodiscard]] constexpr std::uint8_t dtype_bits(DType dtype) noexcept {
    switch (dtype) {
    case DType::F4:
        return 4;
    case DType::F6_E2M3:
    case DType::F6_E3M2:
        return 6;
    case DType::BOOL:
    case DType::U8:
    case DType::I8:
    case DType::F8_E5M2:
    case DType::F8_E4M3:
    case DType::F8_E8M0:
    case DType::F8_E4M3FNUZ:
    case DType::F8_E5M2FNUZ:
        return 8;
    case DType::I16:
    case DType::U16:
    case DType::F16:
    case DType::BF16:
        return 16;
    case DType::I32:
    case DType::U32:
    case DType::F32:
        return 32;
    case DType::C64:
    case DType::F64:
    case DType::I64:
    case DType::U64:
        return 64;
    }
    return 0;
}

// Size of one element in whole bytes (rounded up for packed dtypes).
[[nodiscard]] constexpr std::uint8_t dtype_bytes(DType dtype) noexcept {
    return static_cast<std::uint8_t>((static_cast<unsigned>(dtype_bits(dtype)) + 7U) / 8U);
}

// Mapping from C++ types to dtypes for typed TensorView access.
template <typename T> struct DTypeOf;

template <> struct DTypeOf<bool> {
    static constexpr DType value = DType::BOOL;
};
template <> struct DTypeOf<std::uint8_t> {
    static constexpr DType value = DType::U8;
};
template <> struct DTypeOf<std::int8_t> {
    static constexpr DType value = DType::I8;
};
template <> struct DTypeOf<std::int16_t> {
    static constexpr DType value = DType::I16;
};
template <> struct DTypeOf<std::uint16_t> {
    static constexpr DType value = DType::U16;
};
template <> struct DTypeOf<std::int32_t> {
    static constexpr DType value = DType::I32;
};
template <> struct DTypeOf<std::uint32_t> {
    static constexpr DType value = DType::U32;
};
template <> struct DTypeOf<std::int64_t> {
    static constexpr DType value = DType::I64;
};
template <> struct DTypeOf<std::uint64_t> {
    static constexpr DType value = DType::U64;
};
template <> struct DTypeOf<float> {
    static constexpr DType value = DType::F32;
};
template <> struct DTypeOf<double> {
    static constexpr DType value = DType::F64;
};
template <> struct DTypeOf<std::complex<float>> {
    static constexpr DType value = DType::C64;
};

template <typename T>
concept HasDType = requires { DTypeOf<std::remove_cv_t<T>>::value; };

template <typename T> [[nodiscard]] constexpr DType dtype_of() noexcept {
    static_assert(HasDType<T>, "stio: no safetensors DType mapping for this C++ type");
    return DTypeOf<std::remove_cv_t<T>>::value;
}

} // namespace stio

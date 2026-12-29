#include <stio/dtype.hpp>
#include <stio/error.hpp>

#include <gtest/gtest.h>

#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace {

static_assert(std::is_base_of_v<std::runtime_error, stio::Error>);

TEST(DType, All22NamesRoundTrip) {
    std::unordered_set<std::string> names;
    for (std::size_t index = 0; index < stio::kDTypeCount; ++index) {
        const auto dtype = static_cast<stio::DType>(index);
        const std::string_view name = stio::dtype_name(dtype);
        EXPECT_FALSE(name.empty()) << "index " << index;
        EXPECT_TRUE(names.insert(std::string(name)).second) << name;
        const auto parsed = stio::parse_dtype(name);
        ASSERT_TRUE(parsed.has_value()) << name;
        EXPECT_EQ(*parsed, dtype) << name;
    }
    EXPECT_EQ(names.size(), stio::kDTypeCount);
    EXPECT_EQ(stio::kDTypeCount, 22U);
}

TEST(DType, BitAndByteSizes) {
    using stio::DType;
    EXPECT_EQ(stio::dtype_bits(DType::BOOL), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F4), 4);
    EXPECT_EQ(stio::dtype_bits(DType::F6_E2M3), 6);
    EXPECT_EQ(stio::dtype_bits(DType::F6_E3M2), 6);
    EXPECT_EQ(stio::dtype_bits(DType::U8), 8);
    EXPECT_EQ(stio::dtype_bits(DType::I8), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F8_E5M2), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F8_E4M3), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F8_E8M0), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F8_E4M3FNUZ), 8);
    EXPECT_EQ(stio::dtype_bits(DType::F8_E5M2FNUZ), 8);
    EXPECT_EQ(stio::dtype_bits(DType::I16), 16);
    EXPECT_EQ(stio::dtype_bits(DType::U16), 16);
    EXPECT_EQ(stio::dtype_bits(DType::F16), 16);
    EXPECT_EQ(stio::dtype_bits(DType::BF16), 16);
    EXPECT_EQ(stio::dtype_bits(DType::I32), 32);
    EXPECT_EQ(stio::dtype_bits(DType::U32), 32);
    EXPECT_EQ(stio::dtype_bits(DType::F32), 32);
    EXPECT_EQ(stio::dtype_bits(DType::C64), 64);
    EXPECT_EQ(stio::dtype_bits(DType::F64), 64);
    EXPECT_EQ(stio::dtype_bits(DType::I64), 64);
    EXPECT_EQ(stio::dtype_bits(DType::U64), 64);
    EXPECT_EQ(stio::dtype_bytes(DType::F4), 1);
    EXPECT_EQ(stio::dtype_bytes(DType::F6_E2M3), 1);
    EXPECT_EQ(stio::dtype_bytes(DType::F32), 4);
    EXPECT_EQ(stio::dtype_bytes(DType::U64), 8);
}

TEST(DType, UnknownNamesAndValues) {
    EXPECT_FALSE(stio::parse_dtype("").has_value());
    EXPECT_FALSE(stio::parse_dtype("F32X").has_value());
    EXPECT_FALSE(stio::parse_dtype("f32").has_value());
    EXPECT_FALSE(stio::parse_dtype("float32").has_value());
    EXPECT_TRUE(stio::dtype_name(static_cast<stio::DType>(255)).empty());
}

TEST(DType, TypedMapping) {
    static_assert(stio::HasDType<bool>);
    static_assert(stio::HasDType<float>);
    static_assert(stio::HasDType<double>);
    static_assert(stio::HasDType<std::complex<float>>);
    static_assert(!stio::HasDType<std::complex<double>>);
    static_assert(!stio::HasDType<std::string>);
    EXPECT_EQ(stio::dtype_of<float>(), stio::DType::F32);
    EXPECT_EQ(stio::dtype_of<std::uint8_t>(), stio::DType::U8);
    EXPECT_EQ(stio::dtype_of<std::int64_t>(), stio::DType::I64);
    EXPECT_EQ(stio::dtype_of<std::complex<float>>(), stio::DType::C64);
}

} // namespace

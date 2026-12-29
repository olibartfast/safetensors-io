#include <stio/dtype.hpp>

#include <array>

namespace stio {
namespace {

struct DTypeEntry {
    DType dtype;
    std::string_view name;
};

constexpr std::array<DTypeEntry, kDTypeCount> kDTypeTable{{
    {DType::BOOL, "BOOL"},
    {DType::F4, "F4"},
    {DType::F6_E2M3, "F6_E2M3"},
    {DType::F6_E3M2, "F6_E3M2"},
    {DType::U8, "U8"},
    {DType::I8, "I8"},
    {DType::F8_E5M2, "F8_E5M2"},
    {DType::F8_E4M3, "F8_E4M3"},
    {DType::F8_E8M0, "F8_E8M0"},
    {DType::F8_E4M3FNUZ, "F8_E4M3FNUZ"},
    {DType::F8_E5M2FNUZ, "F8_E5M2FNUZ"},
    {DType::I16, "I16"},
    {DType::U16, "U16"},
    {DType::F16, "F16"},
    {DType::BF16, "BF16"},
    {DType::I32, "I32"},
    {DType::U32, "U32"},
    {DType::F32, "F32"},
    {DType::C64, "C64"},
    {DType::F64, "F64"},
    {DType::I64, "I64"},
    {DType::U64, "U64"},
}};

} // namespace

std::string_view dtype_name(DType dtype) noexcept {
    const auto index = static_cast<std::size_t>(dtype);
    if (index >= kDTypeTable.size() || kDTypeTable[index].dtype != dtype) {
        return {};
    }
    return kDTypeTable[index].name;
}

std::optional<DType> parse_dtype(std::string_view name) noexcept {
    for (const auto &entry : kDTypeTable) {
        if (entry.name == name) {
            return entry.dtype;
        }
    }
    return std::nullopt;
}

} // namespace stio

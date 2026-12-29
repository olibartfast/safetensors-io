#pragma once

#include <stio/dtype.hpp>
#include <stio/error.hpp>
#include <stio/tensor.hpp>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stio::detail {

inline constexpr std::uint64_t kMaxHeaderSize = 100'000'000ULL;
inline constexpr std::size_t kMaxJsonDepth = 16U;

struct ParsedHeader {
    std::uint64_t header_size{0};
    std::uint64_t data_offset{0};
    std::uint64_t data_size{0};
    std::vector<TensorInfo> tensors;
    std::map<std::string, std::string> metadata;
};

[[nodiscard]] std::uint64_t read_u64_le(const std::byte *bytes) noexcept;
[[nodiscard]] std::uint64_t checked_tensor_bytes(DType dtype, const std::vector<std::int64_t> &shape,
                                                 std::string_view name);
void validate_utf8(std::string_view text, std::string_view what);
void check_json_nesting(std::string_view text, std::size_t max_depth, std::string_view what);
[[nodiscard]] std::string json_escape(std::string_view text);

// Parses JSON, rejecting duplicate object keys and excessive nesting. When
// top_level_tensor_names is true, duplicate keys of the root object are
// reported as duplicate tensor names.
[[nodiscard]] nlohmann::json parse_json_unique(std::string_view text, std::string_view what,
                                                bool top_level_tensor_names);

[[nodiscard]] ParsedHeader parse_file_header(std::span<const std::byte> buffer);

} // namespace stio::detail

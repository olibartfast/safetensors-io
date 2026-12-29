#include "format.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <unordered_set>

namespace stio::detail {
namespace {

struct RawTensor {
    std::string name;
    DType dtype{DType::U8};
    std::vector<std::int64_t> shape;
    std::uint64_t begin{0};
    std::uint64_t end{0};
    std::uint64_t expected_size{0};
};

[[nodiscard]] std::uint64_t read_unsigned_value(const nlohmann::json &value, std::string_view name,
                                                std::string_view field) {
    if (!value.is_number_unsigned()) {
        throw Error("invalid " + std::string(field) + " for tensor '" + std::string(name) +
                    "': expected a non-negative integer");
    }
    return value.get<std::uint64_t>();
}

} // namespace

std::uint64_t read_u64_le(const std::byte *bytes) noexcept {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < 8U; ++i) {
        const auto byte = static_cast<std::uint64_t>(std::to_integer<unsigned>(bytes[i]));
        value |= byte << (8U * i);
    }
    return value;
}

std::uint64_t checked_tensor_bytes(DType dtype, const std::vector<std::int64_t> &shape, std::string_view name) {
    std::uint64_t bits = dtype_bits(dtype);
    if (bits == 0U) {
        throw Error("invalid dtype for tensor '" + std::string(name) + "'");
    }
    bool has_zero = false;
    for (const std::int64_t raw_dim : shape) {
        if (raw_dim < 0) {
            throw Error("invalid tensor dimensions for " + std::string(name));
        }
        const auto dim = static_cast<std::uint64_t>(raw_dim);
        if (dim == 0U) {
            has_zero = true;
            continue;
        }
        if (bits > std::numeric_limits<std::uint64_t>::max() / dim) {
            throw Error("invalid tensor dimensions for " + std::string(name));
        }
        bits *= dim;
    }
    if (has_zero) {
        bits = 0U;
    }
    if ((bits % 8U) != 0U) {
        throw Error("tensor '" + std::string(name) +
                    "' has a sub-byte shape whose total bits are not a multiple of 8");
    }
    return bits / 8U;
}

void validate_utf8(std::string_view text, std::string_view what) {
    std::size_t index = 0;
    const std::size_t length = text.size();
    while (index < length) {
        const auto first = static_cast<unsigned char>(text[index]);
        if (first < 0x80U) {
            ++index;
            continue;
        }
        std::size_t sequence_length = 0;
        std::uint32_t codepoint = 0;
        if ((first & 0xE0U) == 0xC0U) {
            sequence_length = 2;
            codepoint = static_cast<std::uint32_t>(first & 0x1FU);
        } else if ((first & 0xF0U) == 0xE0U) {
            sequence_length = 3;
            codepoint = static_cast<std::uint32_t>(first & 0x0FU);
        } else if ((first & 0xF8U) == 0xF0U) {
            sequence_length = 4;
            codepoint = static_cast<std::uint32_t>(first & 0x07U);
        } else {
            throw Error("invalid UTF-8 in " + std::string(what));
        }
        if (index + sequence_length > length) {
            throw Error("invalid UTF-8 in " + std::string(what));
        }
        for (std::size_t offset = 1; offset < sequence_length; ++offset) {
            const auto continuation = static_cast<unsigned char>(text[index + offset]);
            if ((continuation & 0xC0U) != 0x80U) {
                throw Error("invalid UTF-8 in " + std::string(what));
            }
            codepoint = (codepoint << 6U) | static_cast<std::uint32_t>(continuation & 0x3FU);
        }
        if ((sequence_length == 2 && codepoint < 0x80U) || (sequence_length == 3 && codepoint < 0x800U) ||
            (sequence_length == 4 && codepoint < 0x10000U) || codepoint > 0x10FFFFU ||
            (codepoint >= 0xD800U && codepoint <= 0xDFFFU)) {
            throw Error("invalid UTF-8 in " + std::string(what));
        }
        index += sequence_length;
    }
}

void check_json_nesting(std::string_view text, std::size_t max_depth, std::string_view what) {
    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char character : text) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (character == '\\') {
                escaped = true;
            } else if (character == '"') {
                in_string = false;
            }
            continue;
        }
        if (character == '"') {
            in_string = true;
        } else if (character == '{' || character == '[') {
            ++depth;
            if (depth > max_depth) {
                throw Error("invalid JSON in " + std::string(what) + ": nesting too deep");
            }
        } else if ((character == '}' || character == ']') && depth > 0U) {
            --depth;
        }
    }
}

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2U);
    for (const char raw : text) {
        const auto character = static_cast<unsigned char>(raw);
        switch (character) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (character < 0x20U) {
                char buffer[7] = {};
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(character));
                out += buffer;
            } else {
                out.push_back(raw);
            }
            break;
        }
    }
    return out;
}

nlohmann::json parse_json_unique(std::string_view text, std::string_view what, bool top_level_tensor_names) {
    validate_utf8(text, what);
    check_json_nesting(text, kMaxJsonDepth, what);

    std::vector<std::unordered_set<std::string>> key_stack;
    std::string duplicate_key;
    std::size_t duplicate_stack_size = 0;
    bool duplicate_found = false;

    auto callback = [&key_stack, &duplicate_key, &duplicate_stack_size, &duplicate_found](
                        int /*depth*/, nlohmann::json::parse_event_t event, nlohmann::json &parsed) -> bool {
        if (event == nlohmann::json::parse_event_t::object_start) {
            key_stack.emplace_back();
            return true;
        }
        if (event == nlohmann::json::parse_event_t::object_end) {
            if (!key_stack.empty()) {
                key_stack.pop_back();
            }
            return true;
        }
        if (event == nlohmann::json::parse_event_t::key) {
            const auto key = parsed.get<std::string>();
            if (!key_stack.empty() && !key_stack.back().insert(key).second) {
                duplicate_found = true;
                duplicate_key = key;
                duplicate_stack_size = key_stack.size();
                return false;
            }
        }
        return true;
    };

    const auto throw_duplicate = [&]() {
        if (top_level_tensor_names && duplicate_stack_size == 1U) {
            throw Error("duplicate tensor name: " + duplicate_key);
        }
        throw Error("duplicate key in " + std::string(what) + ": " + duplicate_key);
    };

    try {
        nlohmann::json result = nlohmann::json::parse(text, callback);
        if (duplicate_found) {
            throw_duplicate();
        }
        return result;
    } catch (const nlohmann::json::parse_error &error) {
        if (duplicate_found) {
            throw_duplicate();
        }
        throw Error("invalid JSON in " + std::string(what) + ": " + error.what());
    } catch (const nlohmann::json::exception &error) {
        if (duplicate_found) {
            throw_duplicate();
        }
        throw Error("invalid JSON in " + std::string(what) + ": " + error.what());
    }
}

ParsedHeader parse_file_header(std::span<const std::byte> buffer) {
    if (buffer.size() < 8U) {
        throw Error("truncated safetensors file: missing 8-byte header length");
    }
    const std::uint64_t header_size = read_u64_le(buffer.data());
    if (header_size > kMaxHeaderSize) {
        throw Error("invalid safetensors file: header length exceeds 100000000 bytes");
    }
    if (header_size > static_cast<std::uint64_t>(buffer.size() - 8U)) {
        throw Error("invalid header length: header extends past end of file");
    }

    const auto header_bytes = buffer.subspan(8U, static_cast<std::size_t>(header_size));
    const std::string header_text(reinterpret_cast<const char *>(header_bytes.data()), header_bytes.size());
    const nlohmann::json root = parse_json_unique(header_text, "safetensors header", true);
    if (!root.is_object()) {
        throw Error("invalid safetensors header: root must be a JSON object");
    }

    ParsedHeader parsed;
    parsed.header_size = header_size;
    parsed.data_offset = 8U + header_size;

    std::vector<RawTensor> entries;
    entries.reserve(root.size());
    for (auto entry_it = root.begin(); entry_it != root.end(); ++entry_it) {
        const std::string &name = entry_it.key();
        const nlohmann::json &value = entry_it.value();
        if (name == "__metadata__") {
            if (value.is_null()) {
                continue;
            }
            if (!value.is_object()) {
                throw Error("invalid __metadata__ in safetensors header: expected an object");
            }
            for (auto metadata_it = value.begin(); metadata_it != value.end(); ++metadata_it) {
                if (!metadata_it.value().is_string()) {
                    throw Error("invalid metadata value for '" + metadata_it.key() + "': expected a string");
                }
                parsed.metadata.emplace(metadata_it.key(), metadata_it.value().get<std::string>());
            }
            continue;
        }

        if (!value.is_object()) {
            throw Error("invalid tensor info for '" + name + "': expected an object");
        }

        const auto dtype_it = value.find("dtype");
        if (dtype_it == value.end() || !dtype_it->is_string()) {
            throw Error("invalid dtype for tensor '" + name + "': expected a string");
        }
        const std::string dtype_text = dtype_it->get<std::string>();
        const auto dtype_parsed = parse_dtype(dtype_text);
        if (!dtype_parsed.has_value()) {
            throw Error("unknown dtype '" + dtype_text + "' for tensor '" + name + "'");
        }

        const auto shape_it = value.find("shape");
        if (shape_it == value.end() || !shape_it->is_array()) {
            throw Error("invalid shape for tensor '" + name + "': expected an array");
        }
        std::vector<std::uint64_t> raw_dims;
        raw_dims.reserve(shape_it->size());
        for (const auto &dim_value : *shape_it) {
            raw_dims.push_back(read_unsigned_value(dim_value, name, "shape dimension"));
        }

        std::uint64_t bits = dtype_bits(*dtype_parsed);
        if (bits == 0U) {
            throw Error("invalid dtype for tensor '" + name + "'");
        }
        bool has_zero = false;
        for (const std::uint64_t dim : raw_dims) {
            if (dim == 0U) {
                has_zero = true;
                continue;
            }
            if (bits > std::numeric_limits<std::uint64_t>::max() / dim) {
                throw Error("invalid tensor dimensions for " + name);
            }
            bits *= dim;
        }
        if (has_zero) {
            bits = 0U;
        }
        if ((bits % 8U) != 0U) {
            throw Error("tensor '" + name + "' has a sub-byte shape whose total bits are not a multiple of 8");
        }
        const std::uint64_t expected_size = bits / 8U;

        const auto offsets_it = value.find("data_offsets");
        if (offsets_it == value.end() || !offsets_it->is_array() || offsets_it->size() != 2U) {
            throw Error("invalid data_offsets for tensor '" + name + "': expected [begin, end]");
        }
        const std::uint64_t begin = read_unsigned_value((*offsets_it)[0], name, "data_offsets");
        const std::uint64_t end = read_unsigned_value((*offsets_it)[1], name, "data_offsets");

        std::vector<std::int64_t> shape;
        shape.reserve(raw_dims.size());
        for (const std::uint64_t dim : raw_dims) {
            if (dim > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                throw Error("invalid tensor dimensions for " + name);
            }
            shape.push_back(static_cast<std::int64_t>(dim));
        }

        entries.push_back(RawTensor{name, *dtype_parsed, std::move(shape), begin, end, expected_size});
    }

    std::stable_sort(entries.begin(), entries.end(), [](const RawTensor &left, const RawTensor &right) {
        if (left.begin != right.begin) {
            return left.begin < right.begin;
        }
        return left.end < right.end;
    });

    std::uint64_t position = 0;
    parsed.tensors.reserve(entries.size());
    for (auto &entry : entries) {
        if (entry.end < entry.begin) {
            throw Error("invalid data_offsets for tensor '" + entry.name + "'");
        }
        if (entry.begin != position) {
            throw Error("tensor data overlaps or has a hole at " + entry.name);
        }
        if (entry.end - entry.begin != entry.expected_size) {
            throw Error("data_offsets do not match the shape of " + entry.name);
        }
        position = entry.end;
        parsed.tensors.push_back(
            TensorInfo{entry.name, entry.dtype, std::move(entry.shape), entry.begin, entry.expected_size});
    }
    parsed.data_size = position;

    const std::uint64_t remaining = static_cast<std::uint64_t>(buffer.size()) - parsed.data_offset;
    if (remaining != position) {
        throw Error("file size does not match the tensor data described by the header");
    }
    return parsed;
}

} // namespace stio::detail

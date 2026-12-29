#include <stio/writer.hpp>

#include "format.hpp"
#include "io.hpp"

#include <algorithm>
#include <limits>
#include <unistd.h>
#include <unordered_set>

namespace stio {

Writer::Writer(std::filesystem::path path, std::vector<TensorSpec> specs,
               std::map<std::string, std::string> metadata)
    : target_(std::move(path)) {
    if (target_.empty() || target_.filename().empty()) {
        throw Error("invalid output path");
    }
    for (const auto &[key, value] : metadata) {
        detail::validate_utf8(key, "metadata key");
        detail::validate_utf8(value, "metadata value");
    }

    std::unordered_set<std::string> names;
    names.reserve(specs.size());
    std::vector<TensorInfo> layout;
    layout.reserve(specs.size());
    std::uint64_t total_data_size = 0;
    for (const TensorSpec &spec : specs) {
        detail::validate_utf8(spec.name, "tensor name");
        if (spec.name == "__metadata__") {
            throw Error("tensor name '__metadata__' is reserved for file metadata");
        }
        if (!names.insert(spec.name).second) {
            throw Error("duplicate tensor name: " + spec.name);
        }
        const std::uint64_t bytes = detail::checked_tensor_bytes(spec.dtype, spec.shape, spec.name);
        if (total_data_size > std::numeric_limits<std::uint64_t>::max() - bytes) {
            throw Error("tensor data size overflow");
        }
        total_data_size += bytes;
        layout.push_back(TensorInfo{spec.name, spec.dtype, spec.shape, 0U, bytes});
    }

    // Upstream safetensors sorts by descending dtype alignment (enum order),
    // then by tensor name ascending. Match that order exactly.
    std::sort(layout.begin(), layout.end(), [](const TensorInfo &left, const TensorInfo &right) {
        if (left.dtype != right.dtype) {
            return static_cast<std::uint8_t>(left.dtype) > static_cast<std::uint8_t>(right.dtype);
        }
        return left.name < right.name;
    });

    std::uint64_t offset = 0;
    for (TensorInfo &tensor_info : layout) {
        tensor_info.data_offset = offset;
        offset += tensor_info.data_size;
    }
    data_size_ = offset;

    std::string header = "{";
    bool first_entry = true;
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        bool first_metadata = true;
        for (const auto &[key, value] : metadata) {
            if (!first_metadata) {
                header += ',';
            }
            first_metadata = false;
            header += '"';
            header += detail::json_escape(key);
            header += "\":\"";
            header += detail::json_escape(value);
            header += '"';
        }
        header += '}';
        first_entry = false;
    }
    for (const TensorInfo &tensor_info : layout) {
        if (!first_entry) {
            header += ',';
        }
        first_entry = false;
        header += '"';
        header += detail::json_escape(tensor_info.name);
        header += "\":{\"dtype\":\"";
        header += dtype_name(tensor_info.dtype);
        header += "\",\"shape\":[";
        for (std::size_t index = 0; index < tensor_info.shape.size(); ++index) {
            if (index > 0U) {
                header += ',';
            }
            header += std::to_string(tensor_info.shape[index]);
        }
        header += "],\"data_offsets\":[";
        header += std::to_string(tensor_info.data_offset);
        header += ',';
        header += std::to_string(tensor_info.data_offset + tensor_info.data_size);
        header += "]}";
    }
    header += '}';

    if (header.size() > detail::kMaxHeaderSize) {
        throw Error("header exceeds maximum size of 100000000 bytes");
    }
    const std::size_t aligned_header_size = ((header.size() + 7U) / 8U) * 8U;
    if (aligned_header_size > detail::kMaxHeaderSize) {
        throw Error("header exceeds maximum size of 100000000 bytes");
    }
    header.append(aligned_header_size - header.size(), ' ');
    data_offset_ = 8U + static_cast<std::uint64_t>(aligned_header_size);

    const auto max_file_size = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (data_offset_ > max_file_size || data_size_ > max_file_size - data_offset_) {
        throw Error("output file size overflow");
    }

    infos_ = std::move(layout);
    index_.reserve(infos_.size());
    for (std::size_t index = 0; index < infos_.size(); ++index) {
        index_.emplace(infos_[index].name, index);
    }
    written_.assign(infos_.size(), false);

    fd_ = detail::create_temp_file(target_, temp_path_);
    try {
        std::string prefix;
        prefix.resize(8U);
        for (std::size_t index = 0; index < 8U; ++index) {
            const auto byte = static_cast<std::uint8_t>((static_cast<std::uint64_t>(aligned_header_size) >> (8U * index)) &
                                                        0xFFU);
            prefix[index] = static_cast<char>(byte);
        }
        detail::write_all_at(fd_, 0U, prefix.data(), prefix.size(), target_);
        detail::write_all_at(fd_, 8U, header.data(), header.size(), target_);
    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        detail::remove_quietly(temp_path_);
        temp_path_.clear();
        throw;
    }
}

Writer::~Writer() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (!committed_ && !temp_path_.empty()) {
        detail::remove_quietly(temp_path_);
    }
}

void Writer::write(std::string_view name, std::span<const std::byte> data) {
    if (committed_) {
        throw Error("writer already committed");
    }
    const auto it = index_.find(std::string(name));
    if (it == index_.end()) {
        throw Error("unknown tensor: " + std::string(name));
    }
    const std::size_t tensor_index = it->second;
    const TensorInfo &tensor_info = infos_[tensor_index];
    if (data.size() != tensor_info.data_size) {
        throw Error("tensor data size mismatch for '" + tensor_info.name + "': expected " +
                    std::to_string(tensor_info.data_size) + ", got " + std::to_string(data.size()));
    }
    if (written_[tensor_index]) {
        throw Error("tensor already written: " + tensor_info.name);
    }
    detail::write_all_at(fd_, data_offset_ + tensor_info.data_offset, data.data(), data.size(), target_);
    written_[tensor_index] = true;
}

void Writer::write(std::string_view name, const void *data, std::size_t size_bytes) {
    if (size_bytes > 0U && data == nullptr) {
        throw Error("null data pointer for tensor '" + std::string(name) + "'");
    }
    write(name, std::span<const std::byte>(static_cast<const std::byte *>(data), size_bytes));
}

void Writer::commit() {
    if (committed_) {
        throw Error("writer already committed");
    }
    if (!is_complete()) {
        for (std::size_t index = 0; index < written_.size(); ++index) {
            if (!written_[index]) {
                throw Error("missing tensor data: " + infos_[index].name);
            }
        }
    }
    detail::close_and_rename(fd_, temp_path_, target_);
    committed_ = true;
}

const TensorInfo &Writer::info(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    if (it == index_.end()) {
        throw Error("unknown tensor: " + std::string(name));
    }
    return infos_[it->second];
}

bool Writer::contains(std::string_view name) const noexcept {
    try {
        return index_.find(std::string(name)) != index_.end();
    } catch (...) {
        return false;
    }
}

bool Writer::is_written(std::string_view name) const noexcept {
    try {
        const auto it = index_.find(std::string(name));
        return it != index_.end() && written_[it->second];
    } catch (...) {
        return false;
    }
}

bool Writer::is_complete() const noexcept {
    return std::all_of(written_.begin(), written_.end(), [](bool written) { return written; });
}

} // namespace stio

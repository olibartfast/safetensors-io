#include <stio/sharding.hpp>

#include "format.hpp"
#include "io.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <unistd.h>
#include <unordered_set>

namespace stio {
namespace {

void validate_shard_file(std::string_view file) {
    if (file.empty()) {
        throw Error("empty shard filename in shard index");
    }
    const std::filesystem::path path{std::string(file)};
    if (path.is_absolute()) {
        throw Error("shard path must be relative: '" + std::string(file) + "'");
    }
    for (const auto &part : path) {
        if (part.string() == "..") {
            throw Error("shard path must not contain '..': '" + std::string(file) + "'");
        }
    }
    if (!path.has_filename()) {
        throw Error("invalid shard path: '" + std::string(file) + "'");
    }
}

std::string shard_file_name(std::string_view prefix, std::size_t index, std::size_t count) {
    std::ostringstream stream;
    stream << prefix << '-' << std::setw(5) << std::setfill('0') << (index + 1U) << "-of-" << std::setw(5)
           << std::setfill('0') << count << ".safetensors";
    return stream.str();
}

} // namespace

ShardIndex parse_index(std::string_view json) {
    const nlohmann::json root = detail::parse_json_unique(json, "shard index", false);
    if (!root.is_object()) {
        throw Error("invalid shard index: root must be a JSON object");
    }

    ShardIndex index;
    const auto weight_map_it = root.find("weight_map");
    if (weight_map_it == root.end() || !weight_map_it->is_object()) {
        throw Error("invalid shard index: missing weight_map object");
    }
    for (auto entry = weight_map_it->begin(); entry != weight_map_it->end(); ++entry) {
        if (!entry.value().is_string()) {
            throw Error("invalid shard index: shard filename for tensor '" + entry.key() + "' must be a string");
        }
        const std::string file = entry.value().get<std::string>();
        if (file.empty()) {
            throw Error("invalid shard index: empty shard filename for tensor '" + entry.key() + "'");
        }
        index.weight_map.emplace(entry.key(), file);
    }

    const auto metadata_it = root.find("metadata");
    if (metadata_it != root.end() && !metadata_it->is_null()) {
        if (!metadata_it->is_object()) {
            throw Error("invalid shard index: metadata must be an object");
        }
        const auto total_it = metadata_it->find("total_size");
        if (total_it != metadata_it->end()) {
            if (!total_it->is_number_unsigned()) {
                throw Error("invalid shard index: metadata.total_size must be a non-negative integer");
            }
            index.total_size = total_it->get<std::uint64_t>();
        }
    }
    return index;
}

std::string serialize_index(const ShardIndex &index) {
    nlohmann::json root = nlohmann::json::object();
    if (index.total_size.has_value()) {
        nlohmann::json metadata = nlohmann::json::object();
        metadata["total_size"] = *index.total_size;
        root["metadata"] = std::move(metadata);
    }
    nlohmann::json weight_map = nlohmann::json::object();
    for (const auto &[name, file] : index.weight_map) {
        detail::validate_utf8(name, "tensor name in shard index");
        detail::validate_utf8(file, "shard filename in shard index");
        if (file.empty()) {
            throw Error("empty shard filename for tensor '" + name + "'");
        }
        weight_map[name] = file;
    }
    root["weight_map"] = std::move(weight_map);
    try {
        return root.dump(2) + "\n";
    } catch (const nlohmann::json::exception &error) {
        throw Error(std::string("cannot serialize shard index: ") + error.what());
    }
}

ShardIndex read_index(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw Error("cannot open shard index '" + path.string() + "'");
    }
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (!stream.good() && !stream.eof()) {
        throw Error("failed to read shard index '" + path.string() + "'");
    }
    return parse_index(text);
}

void write_index(const std::filesystem::path &path, const ShardIndex &index) {
    const std::string text = serialize_index(index);
    std::filesystem::path temp_path;
    int fd = detail::create_temp_file(path, temp_path);
    try {
        detail::write_all_at(fd, 0U, text.data(), text.size(), path);
        detail::close_and_rename(fd, temp_path, path);
    } catch (...) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        detail::remove_quietly(temp_path);
        throw;
    }
}

ShardedReader ShardedReader::open(const std::filesystem::path &index_path) {
    ShardIndex index = read_index(index_path);
    ShardedReader result;
    result.index_ = std::move(index);
    result.index_path_ = index_path;

    std::set<std::string> shard_files;
    for (const auto &[name, file] : result.index_.weight_map) {
        (void)name;
        validate_shard_file(file);
        shard_files.insert(file);
    }
    const std::filesystem::path base_directory =
        index_path.parent_path().empty() ? std::filesystem::path(".") : index_path.parent_path();
    for (const std::string &file : shard_files) {
        result.shards_.emplace(file, Reader::open(base_directory / file));
    }

    std::uint64_t total = 0;
    for (const auto &[file, reader] : result.shards_) {
        for (const TensorInfo &tensor_info : reader.infos()) {
            const auto mapped = result.index_.weight_map.find(tensor_info.name);
            if (mapped == result.index_.weight_map.end()) {
                throw Error("tensor '" + tensor_info.name + "' in shard '" + file +
                            "' is not listed in the shard index");
            }
            if (mapped->second != file) {
                throw Error("tensor '" + tensor_info.name + "' is mapped to shard '" + mapped->second +
                            "' but found in '" + file + "'");
            }
            if (total > std::numeric_limits<std::uint64_t>::max() - tensor_info.data_size) {
                throw Error("shard index total size overflow");
            }
            total += tensor_info.data_size;
        }
    }
    for (const auto &[name, file] : result.index_.weight_map) {
        const auto shard = result.shards_.find(file);
        if (shard == result.shards_.end() || !shard->second.contains(name)) {
            throw Error("tensor '" + name + "' listed in shard index is missing from shard '" + file + "'");
        }
    }
    result.total_size_ = total;
    if (result.index_.total_size.has_value() && *result.index_.total_size != total) {
        throw Error("shard index metadata total_size " + std::to_string(*result.index_.total_size) +
                    " does not match tensor data size " + std::to_string(total));
    }
    return result;
}

bool ShardedReader::contains(std::string_view name) const noexcept {
    try {
        return index_.weight_map.find(std::string(name)) != index_.weight_map.end();
    } catch (...) {
        return false;
    }
}

const TensorInfo &ShardedReader::info(std::string_view name) const {
    const std::string &shard = shard_for(name);
    return shards_.at(shard).info(name);
}

TensorView ShardedReader::tensor(std::string_view name) const {
    const std::string &shard = shard_for(name);
    return shards_.at(shard).tensor(name);
}

const std::string &ShardedReader::shard_for(std::string_view name) const {
    const auto it = index_.weight_map.find(std::string(name));
    if (it == index_.weight_map.end()) {
        throw Error("tensor not found in shard index: " + std::string(name));
    }
    return it->second;
}

std::vector<std::string> ShardedReader::names() const {
    std::vector<std::string> result;
    result.reserve(index_.weight_map.size());
    for (const auto &[name, file] : index_.weight_map) {
        (void)file;
        result.push_back(name);
    }
    return result;
}

std::vector<ShardSpec> plan_shards(std::string_view prefix, const std::vector<TensorSpec> &tensors,
                                   std::uint64_t max_shard_bytes) {
    if (prefix.empty()) {
        throw Error("shard prefix must not be empty");
    }
    if (prefix.find('/') != std::string_view::npos || prefix.find('\\') != std::string_view::npos ||
        prefix == "." || prefix == "..") {
        throw Error("shard prefix must be a simple filename prefix");
    }
    if (max_shard_bytes == 0U) {
        throw Error("max_shard_bytes must be positive");
    }

    std::vector<TensorSpec> ordered = tensors;
    std::sort(ordered.begin(), ordered.end(), [](const TensorSpec &left, const TensorSpec &right) {
        if (left.dtype != right.dtype) {
            return static_cast<std::uint8_t>(left.dtype) > static_cast<std::uint8_t>(right.dtype);
        }
        return left.name < right.name;
    });

    std::unordered_set<std::string> names;
    std::vector<ShardSpec> shards;
    std::uint64_t current_size = 0;
    for (const TensorSpec &spec : ordered) {
        detail::validate_utf8(spec.name, "tensor name");
        if (spec.name == "__metadata__") {
            throw Error("tensor name '__metadata__' is reserved for file metadata");
        }
        if (!names.insert(spec.name).second) {
            throw Error("duplicate tensor name: " + spec.name);
        }
        const std::uint64_t bytes = detail::checked_tensor_bytes(spec.dtype, spec.shape, spec.name);
        const bool fits = bytes <= max_shard_bytes && current_size <= max_shard_bytes - bytes;
        if (shards.empty() || (!fits && !shards.back().tensors.empty())) {
            shards.push_back(ShardSpec{});
            current_size = 0;
        }
        shards.back().tensors.push_back(spec);
        current_size += bytes;
    }
    if (shards.empty()) {
        return shards;
    }
    for (std::size_t index = 0; index < shards.size(); ++index) {
        shards[index].file = shard_file_name(prefix, index, shards.size());
    }
    return shards;
}

ShardedWriter::ShardedWriter(std::filesystem::path index_path, std::vector<ShardSpec> shards,
                             std::map<std::string, std::string> metadata)
    : index_path_(std::move(index_path)) {
    if (index_path_.empty() || index_path_.filename().empty()) {
        throw Error("invalid shard index path");
    }
    const std::filesystem::path base_directory =
        index_path_.parent_path().empty() ? std::filesystem::path(".") : index_path_.parent_path();

    std::set<std::string> shard_files;
    std::unordered_set<std::string> tensor_names;
    std::map<std::string, std::string> weight_map;
    std::uint64_t total = 0;

    for (const ShardSpec &shard : shards) {
        validate_shard_file(shard.file);
        if (!shard_files.insert(shard.file).second) {
            throw Error("duplicate shard filename in shard writer: '" + shard.file + "'");
        }
        for (const TensorSpec &spec : shard.tensors) {
            detail::validate_utf8(spec.name, "tensor name");
            if (spec.name == "__metadata__") {
                throw Error("tensor name '__metadata__' is reserved for file metadata");
            }
            if (!tensor_names.insert(spec.name).second) {
                throw Error("duplicate tensor name: " + spec.name);
            }
            const std::uint64_t bytes = detail::checked_tensor_bytes(spec.dtype, spec.shape, spec.name);
            if (total > std::numeric_limits<std::uint64_t>::max() - bytes) {
                throw Error("tensor data size overflow");
            }
            total += bytes;
            weight_map.emplace(spec.name, shard.file);
        }
    }

    writers_.reserve(shards.size());
    for (const ShardSpec &shard : shards) {
        writers_.push_back(
            std::make_unique<Writer>(base_directory / shard.file, shard.tensors, metadata));
    }
    for (std::size_t shard_index = 0; shard_index < shards.size(); ++shard_index) {
        for (const TensorSpec &spec : shards[shard_index].tensors) {
            routes_.emplace(spec.name, Route{shard_index});
        }
    }
    total_size_ = total;
    index_.total_size = total;
    index_.weight_map = std::move(weight_map);
}

ShardedWriter::~ShardedWriter() = default;

void ShardedWriter::write(std::string_view name, std::span<const std::byte> data) {
    if (committed_) {
        throw Error("sharded writer already committed");
    }
    const auto it = routes_.find(std::string(name));
    if (it == routes_.end()) {
        throw Error("unknown tensor: " + std::string(name));
    }
    writers_[it->second.shard_index]->write(name, data);
}

void ShardedWriter::commit() {
    if (committed_) {
        throw Error("sharded writer already committed");
    }
    for (const auto &[name, file] : index_.weight_map) {
        (void)file;
        const auto route = routes_.find(name);
        if (route == routes_.end() || !writers_[route->second.shard_index]->is_written(name)) {
            throw Error("missing tensor data: " + name);
        }
    }
    for (auto &writer : writers_) {
        writer->commit();
    }
    write_index(index_path_, index_);
    committed_ = true;
}

bool ShardedWriter::contains(std::string_view name) const noexcept {
    try {
        return routes_.find(std::string(name)) != routes_.end();
    } catch (...) {
        return false;
    }
}

} // namespace stio

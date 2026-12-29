#pragma once

#include <stio/reader.hpp>
#include <stio/tensor.hpp>
#include <stio/writer.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stio {

// Hugging Face sharded checkpoint index (model.safetensors.index.json):
//   {
//     "metadata": {"total_size": <bytes>},
//     "weight_map": {"tensor.name": "model-00001-of-00002.safetensors", ...}
//   }
struct ShardIndex {
    std::optional<std::uint64_t> total_size;
    std::map<std::string, std::string> weight_map;
};

// Parses/serializes the index JSON. Parsing rejects duplicate JSON keys and
// invalid field types. Serialization is deterministic (sorted keys, 2-space
// indentation, trailing newline).
[[nodiscard]] ShardIndex parse_index(std::string_view json);
[[nodiscard]] std::string serialize_index(const ShardIndex &index);
[[nodiscard]] ShardIndex read_index(const std::filesystem::path &path);
// Writes the index atomically via a sibling temporary file.
void write_index(const std::filesystem::path &path, const ShardIndex &index);

// Read-only view over all shards referenced by an index. Shard file paths are
// resolved relative to the index file's directory. Opening validates that the
// index, every shard header, the weight map, and metadata.total_size agree.
class ShardedReader {
  public:
    static ShardedReader open(const std::filesystem::path &index_path);

    [[nodiscard]] const ShardIndex &index() const noexcept { return index_; }
    [[nodiscard]] std::size_t tensor_count() const noexcept { return index_.weight_map.size(); }
    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] const TensorInfo &info(std::string_view name) const;
    [[nodiscard]] TensorView tensor(std::string_view name) const;
    [[nodiscard]] const std::string &shard_for(std::string_view name) const;
    [[nodiscard]] std::vector<std::string> names() const;

    // Sum of all tensor data bytes across all shards.
    [[nodiscard]] std::uint64_t total_size() const noexcept { return total_size_; }
    [[nodiscard]] const std::map<std::string, Reader> &shards() const noexcept { return shards_; }
    [[nodiscard]] const std::filesystem::path &path() const noexcept { return index_path_; }

  private:
    ShardIndex index_;
    std::filesystem::path index_path_;
    std::map<std::string, Reader> shards_;
    std::uint64_t total_size_{0};
};

// One shard in a ShardedWriter layout. `file` is relative to the directory of
// the index path and must not escape it.
struct ShardSpec {
    std::string file;
    std::vector<TensorSpec> tensors;
};

// Packs specs into deterministic shards no larger than max_shard_bytes (a
// single larger tensor gets its own shard). Shard files are named
// "<prefix>-00001-of-0000N.safetensors".
[[nodiscard]] std::vector<ShardSpec> plan_shards(std::string_view prefix, const std::vector<TensorSpec> &tensors,
                                                 std::uint64_t max_shard_bytes);

// Writes several .safetensors shards plus model.safetensors.index.json. Shard
// writes are staged in temp files; committing validates completeness of every
// shard before any file is renamed, then writes the index atomically.
class ShardedWriter {
  public:
    ShardedWriter(std::filesystem::path index_path, std::vector<ShardSpec> shards,
                  std::map<std::string, std::string> metadata = {});
    ~ShardedWriter();

    ShardedWriter(const ShardedWriter &) = delete;
    ShardedWriter &operator=(const ShardedWriter &) = delete;
    ShardedWriter(ShardedWriter &&) = delete;
    ShardedWriter &operator=(ShardedWriter &&) = delete;

    void write(std::string_view name, std::span<const std::byte> data);
    void commit();

    [[nodiscard]] const ShardIndex &index() const noexcept { return index_; }
    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] std::uint64_t total_size() const noexcept { return total_size_; }

  private:
    struct Route {
        std::size_t shard_index;
    };

    std::filesystem::path index_path_;
    ShardIndex index_;
    std::uint64_t total_size_{0};
    std::vector<std::unique_ptr<Writer>> writers_;
    std::unordered_map<std::string, Route> routes_;
    bool committed_{false};
};

} // namespace stio

#pragma once

#include <stio/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stio {

// Streaming writer. All tensor specs are provided up front so the header and
// offsets are fixed before data arrives. Data is written directly to a sibling
// temporary file, one tensor at a time, and renamed over the target on commit.
// Destroying an uncommitted writer leaves the old target intact.
class Writer {
  public:
    Writer(std::filesystem::path path, std::vector<TensorSpec> specs,
           std::map<std::string, std::string> metadata = {});
    ~Writer();

    Writer(const Writer &) = delete;
    Writer &operator=(const Writer &) = delete;
    Writer(Writer &&) = delete;
    Writer &operator=(Writer &&) = delete;

    // Writes one tensor's raw bytes at its precomputed offset. Tensors may be
    // supplied in any order, but each must be written exactly once with the
    // exact byte size implied by its spec.
    void write(std::string_view name, std::span<const std::byte> data);
    void write(std::string_view name, const void *data, std::size_t size_bytes);

    // Verifies every tensor was written, closes the temp file, and atomically
    // renames it over the target path.
    void commit();

    [[nodiscard]] const std::vector<TensorInfo> &infos() const noexcept { return infos_; }
    [[nodiscard]] const TensorInfo &info(std::string_view name) const;
    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] bool is_written(std::string_view name) const noexcept;
    [[nodiscard]] bool is_complete() const noexcept;
    [[nodiscard]] std::uint64_t data_size() const noexcept { return data_size_; }
    [[nodiscard]] const std::filesystem::path &path() const noexcept { return target_; }

  private:
    std::filesystem::path target_;
    std::filesystem::path temp_path_;
    int fd_{-1};
    std::vector<TensorInfo> infos_;
    std::unordered_map<std::string, std::size_t> index_;
    std::vector<bool> written_;
    std::uint64_t data_offset_{0};
    std::uint64_t data_size_{0};
    bool committed_{false};
};

} // namespace stio

#pragma once

#include <stio/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stio {

// Read-only safetensors container. The entire header is validated before any
// tensor is exposed. Opening from a path uses mmap; the mapping is kept alive
// by every TensorView returned from it.
class Reader {
  public:
    // Memory-maps the file. Data is mapped MAP_PRIVATE read/write so libtorch
    // tensors sharing the mapping use copy-on-write and never alter the file.
    static Reader open(const std::filesystem::path &path);

    // Owns a copy of the file bytes.
    static Reader from_buffer(std::vector<std::byte> buffer);

    // Non-owning view of a full safetensors file. The caller must keep the span
    // alive while any Reader or TensorView derived from it is used.
    static Reader from_span(std::span<const std::byte> buffer);

    Reader(const Reader &) = default;
    Reader &operator=(const Reader &) = default;
    Reader(Reader &&) noexcept = default;
    Reader &operator=(Reader &&) noexcept = default;
    ~Reader() = default;

    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t size() const noexcept { return infos_.size(); }

    // Throws Error if the tensor name is unknown.
    [[nodiscard]] const TensorInfo &info(std::string_view name) const;
    [[nodiscard]] const TensorInfo &info_at(std::size_t index) const;
    [[nodiscard]] TensorView tensor(std::string_view name) const;

    // Tensor metadata in data-offset order (canonical file order).
    [[nodiscard]] const std::vector<TensorInfo> &infos() const noexcept { return infos_; }
    [[nodiscard]] std::vector<std::string> names() const;

    // Sorted key/value metadata from the "__metadata__" header entry.
    [[nodiscard]] const std::map<std::string, std::string> &metadata() const noexcept { return metadata_; }

    [[nodiscard]] std::uint64_t header_size() const noexcept { return header_size_; }
    [[nodiscard]] std::uint64_t data_size() const noexcept { return data_size_; }
    [[nodiscard]] std::uint64_t file_size() const noexcept;
    [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }

  private:
    Reader(std::shared_ptr<detail::Storage> storage, std::filesystem::path path);

    std::shared_ptr<detail::Storage> storage_;
    std::filesystem::path path_;
    std::vector<TensorInfo> infos_;
    std::unordered_map<std::string, std::size_t> index_;
    std::map<std::string, std::string> metadata_;
    std::uint64_t header_size_{0};
    std::uint64_t data_offset_{0};
    std::uint64_t data_size_{0};
};

} // namespace stio

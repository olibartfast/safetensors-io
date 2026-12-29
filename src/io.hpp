#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace stio::detail {

[[nodiscard]] int create_temp_file(const std::filesystem::path &target, std::filesystem::path &temp_path);
void write_all_at(int fd, std::uint64_t offset, const void *data, std::size_t size,
                  const std::filesystem::path &target);
void close_and_rename(int &fd, const std::filesystem::path &temp_path, const std::filesystem::path &target);
void remove_quietly(const std::filesystem::path &path) noexcept;

} // namespace stio::detail

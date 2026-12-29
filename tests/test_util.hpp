#pragma once

#include <stio/error.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace stio_test {

inline std::vector<std::byte> to_bytes(std::string_view text) {
    std::vector<std::byte> result;
    result.reserve(text.size());
    for (const char character : text) {
        result.push_back(static_cast<std::byte>(static_cast<unsigned char>(character)));
    }
    return result;
}

inline bool bytes_equal(std::span<const std::byte> left, std::span<const std::byte> right) {
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
}

inline void append_u64_le(std::vector<std::byte> &buffer, std::uint64_t value) {
    for (std::size_t index = 0; index < 8U; ++index) {
        buffer.push_back(static_cast<std::byte>(static_cast<unsigned char>((value >> (8U * index)) & 0xFFU)));
    }
}

inline std::vector<std::byte> make_file(std::string_view header, std::span<const std::byte> data) {
    std::vector<std::byte> file;
    file.reserve(8U + header.size() + data.size());
    append_u64_le(file, static_cast<std::uint64_t>(header.size()));
    const auto header_bytes = to_bytes(header);
    file.insert(file.end(), header_bytes.begin(), header_bytes.end());
    file.insert(file.end(), data.begin(), data.end());
    return file;
}

inline std::vector<std::byte> make_file(std::string_view header, std::string_view data) {
    return make_file(header, std::span<const std::byte>(to_bytes(data)));
}

inline std::string aligned_header(std::string header) {
    while ((header.size() % 8U) != 0U) {
        header.push_back(' ');
    }
    return header;
}

inline std::vector<std::byte> make_aligned_file(std::string_view header, std::span<const std::byte> data) {
    return make_file(aligned_header(std::string(header)), data);
}

inline std::vector<std::byte> make_aligned_file(std::string_view header, std::string_view data) {
    return make_file(aligned_header(std::string(header)), std::span<const std::byte>(to_bytes(data)));
}

inline std::vector<std::byte> read_file(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const auto size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        stream.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    return bytes;
}

inline void write_file(const std::filesystem::path &path, std::span<const std::byte> data) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!data.empty()) {
        stream.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    }
}

inline void write_file(const std::filesystem::path &path, std::string_view text) {
    write_file(path, std::span<const std::byte>(to_bytes(text)));
}

class TempDir {
  public:
    TempDir() {
        static std::atomic<std::uint64_t> counter{0};
        const auto id = counter.fetch_add(1U, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("stio_tests_" + std::to_string(static_cast<std::uint64_t>(::getpid())) + "_" + std::to_string(id));
        std::error_code error;
        std::filesystem::remove_all(path_, error);
        std::filesystem::create_directories(path_);
    }

    ~TempDir() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;
    TempDir(TempDir &&) = delete;
    TempDir &operator=(TempDir &&) = delete;

    [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }
    [[nodiscard]] std::filesystem::path file(std::string_view name) const {
        return path_ / std::filesystem::path(std::string(name));
    }

  private:
    std::filesystem::path path_;
};

template <typename Callable>
void expect_error(Callable &&callable, std::string_view substring) {
    try {
        callable();
        ADD_FAILURE() << "expected stio::Error containing '" << substring << "' but no exception was thrown";
    } catch (const stio::Error &error) {
        const std::string_view message = error.what();
        EXPECT_NE(message.find(substring), std::string_view::npos) << "error message: " << error.what();
    } catch (const std::exception &error) {
        ADD_FAILURE() << "expected stio::Error containing '" << substring
                      << "' but caught a different exception: " << error.what();
    }
}

} // namespace stio_test

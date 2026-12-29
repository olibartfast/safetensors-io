#include "io.hpp"

#include <stio/error.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/types.h>
#include <unistd.h>

namespace stio::detail {

int create_temp_file(const std::filesystem::path &target, std::filesystem::path &temp_path) {
    if (target.empty() || target.filename().empty()) {
        throw Error("invalid output path");
    }
    const std::filesystem::path parent = target.parent_path().empty() ? std::filesystem::path(".")
                                                                       : target.parent_path();
    const std::string filename = target.filename().string();
    static std::atomic<std::uint64_t> counter{0};
    const auto pid = static_cast<std::uint64_t>(::getpid());
    for (int attempt = 0; attempt < 256; ++attempt) {
        const auto sequence = counter.fetch_add(1U, std::memory_order_relaxed);
        const std::filesystem::path candidate =
            parent / ("." + filename + ".stio-tmp-" + std::to_string(pid) + "-" + std::to_string(sequence));
        const int fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd >= 0) {
            temp_path = candidate;
            return fd;
        }
        if (errno != EEXIST) {
            throw Error("cannot create temporary file for '" + target.string() + "': " + std::strerror(errno));
        }
    }
    throw Error("cannot create unique temporary file for '" + target.string() + "'");
}

void write_all_at(int fd, std::uint64_t offset, const void *data, std::size_t size,
                  const std::filesystem::path &target) {
    if (size == 0U) {
        return;
    }
    if (data == nullptr) {
        throw Error("null data pointer while writing '" + target.string() + "'");
    }
    using OffsetLimit = std::numeric_limits<off_t>;
    if (offset > static_cast<std::uint64_t>(OffsetLimit::max()) ||
        static_cast<std::uint64_t>(size) > static_cast<std::uint64_t>(OffsetLimit::max()) - offset) {
        throw Error("file size overflow while writing '" + target.string() + "'");
    }
    const auto *bytes = static_cast<const char *>(data);
    std::size_t written = 0;
    while (written < size) {
        const std::uint64_t current_offset = offset + static_cast<std::uint64_t>(written);
        const std::size_t remaining = size - written;
        const auto chunk = std::min(remaining, static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
        const ssize_t result = ::pwrite(fd, bytes + written, chunk, static_cast<off_t>(current_offset));
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw Error("write failed for '" + target.string() + "': " + std::strerror(errno));
        }
        if (result == 0) {
            throw Error("short write for '" + target.string() + "'");
        }
        written += static_cast<std::size_t>(result);
    }
}

void close_and_rename(int &fd, const std::filesystem::path &temp_path, const std::filesystem::path &target) {
    if (fd >= 0) {
        const int close_result = ::close(fd);
        fd = -1;
        if (close_result != 0) {
            throw Error("failed to close temporary file for '" + target.string() + "': " + std::strerror(errno));
        }
    }
    if (::rename(temp_path.c_str(), target.c_str()) != 0) {
        throw Error("cannot rename temporary file to '" + target.string() + "': " + std::strerror(errno));
    }
}

void remove_quietly(const std::filesystem::path &path) noexcept {
    std::error_code error;
    std::filesystem::remove(path, error);
}

} // namespace stio::detail

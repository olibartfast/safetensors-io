#include <stio/reader.hpp>

#include "format.hpp"
#include "storage.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace stio {

Reader::Reader(std::shared_ptr<detail::Storage> storage, std::filesystem::path path)
    : storage_(std::move(storage)), path_(std::move(path)) {
    const detail::ParsedHeader parsed =
        detail::parse_file_header(std::span<const std::byte>(storage_->data, storage_->size));
    infos_ = parsed.tensors;
    metadata_ = parsed.metadata;
    header_size_ = parsed.header_size;
    data_offset_ = parsed.data_offset;
    data_size_ = parsed.data_size;
    index_.reserve(infos_.size());
    for (std::size_t index = 0; index < infos_.size(); ++index) {
        index_.emplace(infos_[index].name, index);
    }
}

Reader Reader::open(const std::filesystem::path &path) {
    if (path.empty()) {
        throw Error("cannot open an empty path");
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw Error("cannot open file '" + path.string() + "': " + std::strerror(errno));
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0) {
        const int error = errno;
        ::close(fd);
        throw Error("cannot stat file '" + path.string() + "': " + std::strerror(error));
    }
    if (!S_ISREG(status.st_mode)) {
        ::close(fd);
        throw Error("not a regular file: '" + path.string() + "'");
    }
    if (status.st_size <= 0) {
        ::close(fd);
        throw Error("truncated safetensors file: missing 8-byte header length");
    }
    if (status.st_size < 8) {
        ::close(fd);
        throw Error("truncated safetensors file: missing 8-byte header length");
    }
    const auto size = static_cast<std::size_t>(status.st_size);

    auto storage = std::make_shared<detail::MappedStorage>();
    void *mapping = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    bool writable = true;
    if (mapping == MAP_FAILED) {
        mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        writable = false;
    }
    const int mapping_error = errno;
    ::close(fd);
    if (mapping == MAP_FAILED) {
        throw Error("cannot mmap file '" + path.string() + "': " + std::strerror(mapping_error));
    }
    storage->mapping = mapping;
    storage->data = static_cast<const std::byte *>(mapping);
    storage->size = size;
    storage->writable = writable;
    return Reader(std::move(storage), path);
}

Reader Reader::from_buffer(std::vector<std::byte> buffer) {
    auto storage = std::make_shared<detail::OwnedStorage>();
    storage->buffer = std::move(buffer);
    storage->data = storage->buffer.data();
    storage->size = storage->buffer.size();
    storage->writable = true;
    return Reader(std::move(storage), {});
}

Reader Reader::from_span(std::span<const std::byte> buffer) {
    auto storage = std::make_shared<detail::SpanStorage>();
    storage->data = buffer.data();
    storage->size = buffer.size();
    storage->writable = false;
    return Reader(std::move(storage), {});
}

bool Reader::contains(std::string_view name) const noexcept {
    try {
        return index_.find(std::string(name)) != index_.end();
    } catch (...) {
        return false;
    }
}

const TensorInfo &Reader::info(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    if (it == index_.end()) {
        throw Error("tensor not found: " + std::string(name));
    }
    return infos_[it->second];
}

const TensorInfo &Reader::info_at(std::size_t index) const {
    if (index >= infos_.size()) {
        throw Error("tensor index out of range: " + std::to_string(index));
    }
    return infos_[index];
}

TensorView Reader::tensor(std::string_view name) const {
    const TensorInfo &tensor_info = info(name);
    TensorView view;
    view.info_ = tensor_info;
    view.data_ = storage_->data + static_cast<std::size_t>(data_offset_ + tensor_info.data_offset);
    view.storage_ = storage_;
    return view;
}

std::vector<std::string> Reader::names() const {
    std::vector<std::string> result;
    result.reserve(infos_.size());
    for (const TensorInfo &tensor_info : infos_) {
        result.push_back(tensor_info.name);
    }
    return result;
}

std::uint64_t Reader::file_size() const noexcept {
    return storage_ ? static_cast<std::uint64_t>(storage_->size) : 0U;
}

} // namespace stio

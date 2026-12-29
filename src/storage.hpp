#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stio::detail {

struct Storage {
    const std::byte *data{nullptr};
    std::size_t size{0};
    bool writable{false};

    Storage() = default;
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    virtual ~Storage();

    [[nodiscard]] std::byte *mutable_data() const noexcept {
        return writable ? const_cast<std::byte *>(data) : nullptr;
    }
};

struct MappedStorage final : Storage {
    void *mapping{nullptr};
    ~MappedStorage() override;
};

struct OwnedStorage final : Storage {
    std::vector<std::byte> buffer;
};

struct SpanStorage final : Storage {};

} // namespace stio::detail

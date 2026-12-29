#include "storage.hpp"

#include <sys/mman.h>

namespace stio::detail {

Storage::~Storage() = default;

MappedStorage::~MappedStorage() {
    if (mapping != nullptr && mapping != MAP_FAILED) {
        ::munmap(mapping, size);
    }
}

} // namespace stio::detail

#include <stio/tensor.hpp>

#include "format.hpp"

#include <limits>

namespace stio {

std::uint64_t TensorInfo::element_count() const noexcept {
    std::uint64_t count = 1;
    for (const std::int64_t dim : shape) {
        if (dim <= 0) {
            return 0U;
        }
        count *= static_cast<std::uint64_t>(dim);
    }
    return count;
}

std::uint64_t TensorSpec::element_count() const {
    std::uint64_t count = 1;
    bool has_zero = false;
    for (const std::int64_t raw_dim : shape) {
        if (raw_dim < 0) {
            throw Error("invalid tensor dimensions for " + name);
        }
        const auto dim = static_cast<std::uint64_t>(raw_dim);
        if (dim == 0U) {
            has_zero = true;
            continue;
        }
        if (count > std::numeric_limits<std::uint64_t>::max() / dim) {
            throw Error("invalid tensor dimensions for " + name);
        }
        count *= dim;
    }
    return has_zero ? 0U : count;
}

std::uint64_t TensorSpec::data_size() const {
    return detail::checked_tensor_bytes(dtype, shape, name);
}

} // namespace stio

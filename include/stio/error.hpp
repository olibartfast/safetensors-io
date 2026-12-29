#pragma once

#include <stdexcept>
#include <string>

namespace stio {

// Base error for all safetensors-io failures: I/O, malformed files, validation,
// and writer state errors. Derived from std::runtime_error so existing callers
// that catch std::runtime_error keep working.
class Error : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;

    Error(const Error &) = default;
    Error &operator=(const Error &) = default;
    Error(Error &&) noexcept = default;
    Error &operator=(Error &&) noexcept = default;
    ~Error() override = default;
};

} // namespace stio

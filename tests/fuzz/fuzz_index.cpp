#include <stio/sharding.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    try {
        const std::string_view text(reinterpret_cast<const char *>(data), size);
        const stio::ShardIndex index = stio::parse_index(text);
        const std::string serialized = stio::serialize_index(index);
        (void)stio::parse_index(serialized);
    } catch (const stio::Error &) {
    } catch (const std::exception &) {
    }
    return 0;
}

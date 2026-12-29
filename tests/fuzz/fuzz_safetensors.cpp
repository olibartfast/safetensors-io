#include <stio/reader.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    try {
        const std::span<const std::byte> bytes(reinterpret_cast<const std::byte *>(data), size);
        const stio::Reader reader = stio::Reader::from_span(bytes);
        for (const stio::TensorInfo &info : reader.infos()) {
            const stio::TensorView view = reader.tensor(info.name);
            const auto raw = view.bytes();
            if (!raw.empty()) {
                volatile auto first = raw.front();
                volatile auto last = raw.back();
                (void)first;
                (void)last;
            }
            if (view.dtype() == stio::DType::F32) {
                try {
                    (void)view.as<float>();
                } catch (const stio::Error &) {
                }
            } else if (view.dtype() == stio::DType::U64) {
                try {
                    (void)view.as<std::uint64_t>();
                } catch (const stio::Error &) {
                }
            }
        }
        const auto names = reader.names();
        for (const std::string &name : names) {
            (void)reader.contains(name);
        }
    } catch (const stio::Error &) {
    } catch (const std::exception &) {
    }
    return 0;
}

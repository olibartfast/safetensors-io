#include <stio/writer.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::uint64_t parse_u64(const char *text, const char *name) {
    if (text == nullptr || *text == '\0') {
        throw std::runtime_error(std::string("missing argument: ") + name);
    }
    std::size_t consumed = 0;
    const std::string value(text);
    const auto result = std::stoull(value, &consumed, 10);
    if (consumed != value.size()) {
        throw std::runtime_error(std::string("invalid integer for ") + name + ": " + value);
    }
    return result;
}

std::uint64_t peak_rss_mib() {
    std::ifstream stream("/proc/self/status");
    std::string line;
    while (std::getline(stream, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream values(line);
            std::string label;
            std::uint64_t kib = 0;
            values >> label >> kib;
            return (kib + 1023U) / 1024U;
        }
    }
    throw std::runtime_error("could not read VmHWM from /proc/self/status");
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 5) {
            std::cerr << "usage: write_memory_probe <output> <tensor_mib> <count> <max_peak_mib>\n";
            return 2;
        }
        const std::filesystem::path output = argv[1];
        const std::uint64_t tensor_mib = parse_u64(argv[2], "tensor_mib");
        const std::uint64_t count = parse_u64(argv[3], "count");
        const std::uint64_t max_peak_mib = parse_u64(argv[4], "max_peak_mib");
        if (tensor_mib == 0U || count == 0U) {
            throw std::runtime_error("tensor_mib and count must be positive");
        }
        const std::uint64_t tensor_bytes = tensor_mib * 1024U * 1024U;
        if ((tensor_bytes % 4U) != 0U) {
            throw std::runtime_error("tensor_mib must produce a multiple of 4 bytes");
        }
        const auto element_count = static_cast<std::int64_t>(tensor_bytes / 4U);

        std::vector<stio::TensorSpec> specs;
        specs.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t index = 0; index < count; ++index) {
            specs.push_back(stio::TensorSpec{"t" + std::to_string(index), stio::DType::F32, {element_count}});
        }
        std::vector<std::byte> buffer(static_cast<std::size_t>(tensor_bytes));
        for (std::size_t index = 0; index < buffer.size(); ++index) {
            buffer[index] = static_cast<std::byte>(static_cast<unsigned char>((index * 13U) & 0xFFU));
        }
        {
            stio::Writer writer(output, specs);
            for (const stio::TensorSpec &spec : specs) {
                writer.write(spec.name, buffer);
            }
            writer.commit();
        }
        const std::uint64_t peak = peak_rss_mib();
        std::error_code error;
        std::filesystem::remove(output, error);
        std::cout << "wrote " << count << " x " << tensor_mib << " MiB (" << (count * tensor_mib)
                  << " MiB total); largest=" << tensor_mib << " MiB; peak_rss=" << peak << " MiB; limit="
                  << max_peak_mib << " MiB\n";
        if (peak > max_peak_mib) {
            std::cerr << "peak RSS " << peak << " MiB exceeds limit " << max_peak_mib << " MiB\n";
            return 1;
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

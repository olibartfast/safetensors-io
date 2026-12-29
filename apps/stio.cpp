#include <stio/reader.hpp>
#include <stio/sharding.hpp>
#include <stio/version.hpp>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2U);
    for (const char raw : text) {
        const auto character = static_cast<unsigned char>(raw);
        switch (character) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (character < 0x20U) {
                static constexpr char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(character >> 4U) & 0x0FU]);
                out.push_back(kHex[character & 0x0FU]);
            } else {
                out.push_back(raw);
            }
            break;
        }
    }
    return out;
}

std::string shape_text(const std::vector<std::int64_t> &shape) {
    std::ostringstream stream;
    stream << '[';
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index > 0U) {
            stream << ',';
        }
        stream << shape[index];
    }
    stream << ']';
    return stream.str();
}

bool is_json_index(const std::filesystem::path &path) {
    const std::string filename = path.filename().string();
    return filename.size() >= 5U && filename.compare(filename.size() - 5U, 5U, ".json") == 0;
}

void inspect_single(const std::filesystem::path &path, bool json_mode) {
    const stio::Reader reader = stio::Reader::open(path);
    if (json_mode) {
        std::cout << "{\n";
        std::cout << "  \"path\": \"" << json_escape(path.string()) << "\",\n";
        std::cout << "  \"format\": \"safetensors\",\n";
        std::cout << "  \"file_bytes\": " << reader.file_size() << ",\n";
        std::cout << "  \"header_bytes\": " << reader.header_size() << ",\n";
        std::cout << "  \"data_bytes\": " << reader.data_size() << ",\n";
        std::cout << "  \"tensor_count\": " << reader.size() << ",\n";
        std::cout << "  \"metadata\": {";
        bool first = true;
        for (const auto &[key, value] : reader.metadata()) {
            if (!first) {
                std::cout << ',';
            }
            first = false;
            std::cout << "\"" << json_escape(key) << "\": \"" << json_escape(value) << "\"";
        }
        std::cout << "},\n";
        std::cout << "  \"tensors\": [";
        for (std::size_t index = 0; index < reader.infos().size(); ++index) {
            const stio::TensorInfo &info = reader.info_at(index);
            std::cout << (index == 0U ? "\n" : ",\n");
            std::cout << "    {\"name\": \"" << json_escape(info.name) << "\", \"dtype\": \""
                      << stio::dtype_name(info.dtype) << "\", \"shape\": " << shape_text(info.shape)
                      << ", \"data_offset\": " << info.data_offset << ", \"data_bytes\": " << info.data_size << "}";
        }
        std::cout << (reader.infos().empty() ? "" : "\n  ") << "]\n}\n";
        return;
    }

    std::cout << "file: " << path.string() << '\n';
    std::cout << "format: safetensors\n";
    std::cout << "file_bytes: " << reader.file_size() << '\n';
    std::cout << "header_bytes: " << reader.header_size() << '\n';
    std::cout << "data_bytes: " << reader.data_size() << '\n';
    std::cout << "tensors: " << reader.size() << '\n';
    std::cout << "metadata:\n";
    if (reader.metadata().empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto &[key, value] : reader.metadata()) {
            std::cout << "  " << key << "=" << value << '\n';
        }
    }
    std::cout << "tensors:\n";
    for (const stio::TensorInfo &info : reader.infos()) {
        std::cout << "  " << info.name << " dtype=" << stio::dtype_name(info.dtype)
                  << " shape=" << shape_text(info.shape) << " offset=" << info.data_offset
                  << " bytes=" << info.data_size << '\n';
    }
}

void inspect_sharded(const std::filesystem::path &path, bool json_mode) {
    const stio::ShardedReader reader = stio::ShardedReader::open(path);
    if (json_mode) {
        std::cout << "{\n";
        std::cout << "  \"path\": \"" << json_escape(path.string()) << "\",\n";
        std::cout << "  \"format\": \"sharded-safetensors\",\n";
        std::cout << "  \"shards\": " << reader.shards().size() << ",\n";
        std::cout << "  \"tensor_count\": " << reader.tensor_count() << ",\n";
        std::cout << "  \"total_bytes\": " << reader.total_size() << ",\n";
        std::cout << "  \"metadata\": {";
        if (reader.index().total_size.has_value()) {
            std::cout << "\"total_size\": " << *reader.index().total_size;
        }
        std::cout << "},\n";
        std::cout << "  \"tensors\": [";
        bool first = true;
        for (const std::string &name : reader.names()) {
            const stio::TensorInfo &info = reader.info(name);
            if (!first) {
                std::cout << ',';
            }
            first = false;
            std::cout << "\n    {\"name\": \"" << json_escape(name) << "\", \"shard\": \""
                      << json_escape(reader.shard_for(name)) << "\", \"dtype\": \""
                      << stio::dtype_name(info.dtype) << "\", \"shape\": " << shape_text(info.shape)
                      << ", \"data_offset\": " << info.data_offset << ", \"data_bytes\": " << info.data_size << "}";
        }
        std::cout << (first ? "" : "\n  ") << "]\n}\n";
        return;
    }

    std::cout << "file: " << path.string() << '\n';
    std::cout << "format: sharded-safetensors\n";
    std::cout << "shards: " << reader.shards().size() << '\n';
    std::cout << "tensors: " << reader.tensor_count() << '\n';
    std::cout << "total_bytes: " << reader.total_size() << '\n';
    std::cout << "metadata:\n";
    if (reader.index().total_size.has_value()) {
        std::cout << "  total_size=" << *reader.index().total_size << '\n';
    } else {
        std::cout << "  (none)\n";
    }
    std::cout << "tensors:\n";
    for (const std::string &name : reader.names()) {
        const stio::TensorInfo &info = reader.info(name);
        std::cout << "  " << name << " shard=" << reader.shard_for(name)
                  << " dtype=" << stio::dtype_name(info.dtype) << " shape=" << shape_text(info.shape)
                  << " offset=" << info.data_offset << " bytes=" << info.data_size << '\n';
    }
}

int verify_file(const std::filesystem::path &path) {
    if (is_json_index(path)) {
        const stio::ShardedReader reader = stio::ShardedReader::open(path);
        std::cout << "OK " << path.string() << ": sharded safetensors, " << reader.shards().size()
                  << " shards, " << reader.tensor_count() << " tensors, " << reader.total_size()
                  << " data bytes\n";
        return 0;
    }
    const stio::Reader reader = stio::Reader::open(path);
    std::cout << "OK " << path.string() << ": safetensors, " << reader.size() << " tensors, "
              << reader.data_size() << " data bytes\n";
    return 0;
}

void print_usage(std::ostream &stream) {
    stream << "Usage: stio <command> <file> [--json]\n"
           << "\n"
           << "Commands:\n"
           << "  inspect <file>   Print header metadata and tensor layout\n"
           << "  verify <file>    Validate a .safetensors file or sharded index\n"
           << "\n"
           << "Options:\n"
           << "  --json           Machine-readable output for inspect\n"
           << "  --help, -h       Show this help\n"
           << "  --version        Show version\n";
}

} // namespace

int main(int argc, char **argv) {
    std::vector<std::string> arguments;
    bool json_mode = false;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--json") {
            json_mode = true;
        } else {
            arguments.emplace_back(argument);
        }
    }
    if (arguments.empty() || arguments[0] == "--help" || arguments[0] == "-h") {
        print_usage(arguments.empty() ? std::cerr : std::cout);
        return arguments.empty() ? 2 : 0;
    }
    if (arguments[0] == "--version") {
        std::cout << "stio " << STIO_VERSION_STRING << '\n';
        return 0;
    }
    if (arguments.size() != 2U) {
        print_usage(std::cerr);
        return 2;
    }
    const std::string &command = arguments[0];
    const std::filesystem::path file(arguments[1]);
    try {
        if (command == "inspect") {
            if (is_json_index(file)) {
                inspect_sharded(file, json_mode);
            } else {
                inspect_single(file, json_mode);
            }
            return 0;
        }
        if (command == "verify") {
            if (json_mode) {
                std::cerr << "error: --json is only supported for inspect\n";
                return 2;
            }
            return verify_file(file);
        }
        std::cerr << "error: unknown command '" << command << "'\n";
        print_usage(std::cerr);
        return 2;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

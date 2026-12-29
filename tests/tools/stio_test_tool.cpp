#include <stio/reader.hpp>
#include <stio/sharding.hpp>
#include <stio/writer.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using stio::DType;
using stio::ShardSpec;
using stio::TensorSpec;

int copy_file(const std::filesystem::path &input, const std::filesystem::path &output) {
    const stio::Reader reader = stio::Reader::open(input);
    std::vector<TensorSpec> specs;
    specs.reserve(reader.size());
    for (const stio::TensorInfo &info : reader.infos()) {
        specs.push_back(TensorSpec{info.name, info.dtype, info.shape});
    }
    stio::Writer writer(output, specs, reader.metadata());
    for (const stio::TensorInfo &info : reader.infos()) {
        writer.write(info.name, reader.tensor(info.name).bytes());
    }
    writer.commit();
    return 0;
}

int generate_file(const std::filesystem::path &output) {
    struct Entry {
        DType dtype;
        std::vector<std::int64_t> shape;
    };
    const std::array<Entry, 22> entries{{
        {DType::BOOL, {5}},        {DType::F4, {4}},         {DType::F6_E2M3, {4}},
        {DType::F6_E3M2, {4}},     {DType::U8, {5}},         {DType::I8, {5}},
        {DType::F8_E5M2, {5}},     {DType::F8_E4M3, {5}},    {DType::F8_E8M0, {5}},
        {DType::F8_E4M3FNUZ, {5}}, {DType::F8_E5M2FNUZ, {5}}, {DType::I16, {2, 3}},
        {DType::U16, {2, 3}},      {DType::F16, {2, 3}},     {DType::BF16, {2, 3}},
        {DType::I32, {2, 2}},      {DType::U32, {2, 2}},     {DType::F32, {2, 2}},
        {DType::C64, {2}},         {DType::F64, {2}},        {DType::I64, {2}},
        {DType::U64, {2}},
    }};
    std::vector<TensorSpec> specs;
    std::vector<std::vector<std::byte>> payloads;
    specs.reserve(entries.size() + 2U);
    payloads.reserve(entries.size() + 2U);
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Entry &entry = entries[index];
        TensorSpec spec{"t_" + std::string(stio::dtype_name(entry.dtype)), entry.dtype, entry.shape};
        const auto size = static_cast<std::size_t>(spec.data_size());
        std::vector<std::byte> bytes(size);
        for (std::size_t byte = 0; byte < size; ++byte) {
            bytes[byte] = static_cast<std::byte>(
                static_cast<unsigned char>((index * 31U + byte * 17U + 5U) & 0xFFU));
        }
        specs.push_back(std::move(spec));
        payloads.push_back(std::move(bytes));
    }
    {
        TensorSpec scalar{"scalar", DType::F32, {}};
        std::vector<std::byte> bytes(4U);
        bytes[0] = static_cast<std::byte>(0x00);
        bytes[1] = static_cast<std::byte>(0x00);
        bytes[2] = static_cast<std::byte>(0x80);
        bytes[3] = static_cast<std::byte>(0x3F);
        specs.push_back(std::move(scalar));
        payloads.push_back(std::move(bytes));
    }
    {
        TensorSpec empty{"empty", DType::U8, {0, 3}};
        specs.push_back(std::move(empty));
        payloads.emplace_back();
    }
    const std::map<std::string, std::string> metadata = {
        {"format", "stio-test"},
        {"unicode", "héllo ✓"},
        {"controls", "line\nfeed\ttab"},
    };
    stio::Writer writer(output, specs, metadata);
    for (std::size_t index = 0; index < specs.size(); ++index) {
        writer.write(specs[index].name, payloads[index]);
    }
    writer.commit();
    return 0;
}

int copy_sharded(const std::filesystem::path &input_index, const std::filesystem::path &output_index) {
    const stio::ShardedReader reader = stio::ShardedReader::open(input_index);
    const std::filesystem::path output_directory =
        output_index.parent_path().empty() ? std::filesystem::path(".") : output_index.parent_path();
    std::filesystem::create_directories(output_directory);

    std::vector<ShardSpec> shards;
    std::map<std::string, std::string> metadata;
    bool have_metadata = false;
    for (const auto &[file, shard_reader] : reader.shards()) {
        ShardSpec shard;
        shard.file = file;
        for (const stio::TensorInfo &info : shard_reader.infos()) {
            shard.tensors.push_back(TensorSpec{info.name, info.dtype, info.shape});
        }
        if (!have_metadata) {
            metadata = shard_reader.metadata();
            have_metadata = true;
        }
        shards.push_back(std::move(shard));
    }
    stio::ShardedWriter writer(output_index, std::move(shards), metadata);
    for (const std::string &name : reader.names()) {
        writer.write(name, reader.tensor(name).bytes());
    }
    writer.commit();
    return 0;
}

void print_usage() {
    std::cerr << "usage: stio_test_tool copy <in> <out>\n"
              << "       stio_test_tool gen <out>\n"
              << "       stio_test_tool copy-sharded <in-index> <out-index>\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 4 && !(argc == 3 && std::string_view(argv[1]) == "gen")) {
            print_usage();
            return 2;
        }
        const std::string command = argv[1];
        if (command == "copy" && argc == 4) {
            return copy_file(argv[2], argv[3]);
        }
        if (command == "gen" && argc == 3) {
            return generate_file(argv[2]);
        }
        if (command == "copy-sharded" && argc == 4) {
            return copy_sharded(argv[2], argv[3]);
        }
        print_usage();
        return 2;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

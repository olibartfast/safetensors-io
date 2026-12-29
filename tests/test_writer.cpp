#include <stio/reader.hpp>
#include <stio/writer.hpp>

#include "test_util.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

namespace {

using stio::DType;
using stio::TensorSpec;
using stio_test::expect_error;
using stio_test::read_file;
using stio_test::TempDir;

std::size_t entry_count(const std::filesystem::path &directory) {
    std::size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        (void)entry;
        ++count;
    }
    return count;
}

stio::TensorSpec make_spec(std::string name, DType dtype, std::vector<std::int64_t> shape) {
    stio::TensorSpec spec;
    spec.name = std::move(name);
    spec.dtype = dtype;
    spec.shape = std::move(shape);
    return spec;
}

TEST(Writer, DeterministicOrderMatchesUpstream) {
    TempDir directory;
    const std::filesystem::path first_path = directory.file("first.safetensors");
    const std::filesystem::path second_path = directory.file("second.safetensors");

    std::vector<TensorSpec> specs = {
        make_spec("z", DType::F32, {1}), make_spec("m", DType::U8, {2}), make_spec("b", DType::I64, {1}),
        make_spec("a", DType::F32, {1}), make_spec("c", DType::BOOL, {1}), make_spec("u", DType::U16, {1}),
        make_spec("i8", DType::I8, {1}),
    };
    std::map<std::string, std::vector<std::byte>> data;
    for (std::size_t index = 0; index < specs.size(); ++index) {
        const std::uint64_t size = specs[index].data_size();
        data[specs[index].name] = std::vector<std::byte>(static_cast<std::size_t>(size),
                                                          static_cast<std::byte>(static_cast<unsigned char>(index + 1U)));
    }
    const std::map<std::string, std::string> metadata = {{"z_key", "last"}, {"a_key", "first"}};

    for (const std::filesystem::path &path : {first_path, second_path}) {
        stio::Writer writer(path, specs, metadata);
        for (auto iterator = specs.rbegin(); iterator != specs.rend(); ++iterator) {
            const auto &bytes = data.at(iterator->name);
            writer.write(iterator->name, bytes);
        }
        writer.commit();
    }
    const auto first_bytes = read_file(first_path);
    const auto second_bytes = read_file(second_path);
    EXPECT_EQ(first_bytes, second_bytes);

    const stio::Reader reader = stio::Reader::open(first_path);
    ASSERT_EQ(reader.size(), specs.size());
    const std::vector<std::string> expected_order = {"b", "a", "z", "u", "i8", "m", "c"};
    EXPECT_EQ(reader.names(), expected_order);
    for (std::size_t index = 0; index < expected_order.size(); ++index) {
        EXPECT_EQ(reader.infos()[index].name, expected_order[index]);
    }
    std::uint64_t expected_offset = 0;
    for (const stio::TensorInfo &info : reader.infos()) {
        EXPECT_EQ(info.data_offset, expected_offset);
        expected_offset += info.data_size;
        EXPECT_TRUE(stio_test::bytes_equal(reader.tensor(info.name).bytes(), data.at(info.name)));
    }
    EXPECT_EQ(reader.metadata().at("a_key"), "first");
    EXPECT_EQ(reader.metadata().at("z_key"), "last");
}

TEST(Writer, ExactHeaderSerialization) {
    TempDir directory;
    const std::filesystem::path path = directory.file("exact.safetensors");
    std::vector<TensorSpec> specs = {
        make_spec("b", DType::F32, {2}),
        make_spec("a", DType::F32, {1}),
    };
    const std::map<std::string, std::string> metadata = {{"z", "1"}, {"a", "2"}};
    const std::array<float, 3> values = {1.0F, 2.0F, 3.0F};
    const std::span<const std::byte> bytes(reinterpret_cast<const std::byte *>(values.data()), sizeof(values));

    stio::Writer writer(path, specs, metadata);
    writer.write("a", bytes.subspan(0U, 4U));
    writer.write("b", bytes.subspan(4U, 8U));
    writer.commit();

    std::string header =
        R"({"__metadata__":{"a":"2","z":"1"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
        R"("b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})";
    while ((header.size() % 8U) != 0U) {
        header.push_back(' ');
    }
    std::vector<std::byte> expected;
    stio_test::append_u64_le(expected, header.size());
    const auto header_bytes = stio_test::to_bytes(header);
    expected.insert(expected.end(), header_bytes.begin(), header_bytes.end());
    expected.insert(expected.end(), bytes.begin(), bytes.end());
    EXPECT_EQ(read_file(path), expected);
    ASSERT_EQ(expected.size() >= 8U, true);
    EXPECT_EQ(stio_test::read_file(path).size(), 8U + header.size() + bytes.size());
}

TEST(Writer, All22DTypesRoundTrip) {
    TempDir directory;
    const std::filesystem::path path = directory.file("all.safetensors");
    struct Entry {
        DType dtype;
        std::vector<std::int64_t> shape;
    };
    const std::array<Entry, 22> entries{{
        {DType::BOOL, {5}},      {DType::F4, {4}},        {DType::F6_E2M3, {4}},
        {DType::F6_E3M2, {4}},   {DType::U8, {5}},        {DType::I8, {5}},
        {DType::F8_E5M2, {5}},   {DType::F8_E4M3, {5}},   {DType::F8_E8M0, {5}},
        {DType::F8_E4M3FNUZ, {5}}, {DType::F8_E5M2FNUZ, {5}}, {DType::I16, {2, 3}},
        {DType::U16, {2, 3}},    {DType::F16, {2, 3}},    {DType::BF16, {2, 3}},
        {DType::I32, {2, 2}},    {DType::U32, {2, 2}},    {DType::F32, {2, 2}},
        {DType::C64, {2}},       {DType::F64, {2}},       {DType::I64, {2}},
        {DType::U64, {2}},
    }};
    std::vector<TensorSpec> specs;
    std::map<std::string, std::vector<std::byte>> data;
    for (const Entry &entry : entries) {
        TensorSpec spec = make_spec("t_" + std::string(stio::dtype_name(entry.dtype)), entry.dtype, entry.shape);
        const auto size = static_cast<std::size_t>(spec.data_size());
        std::vector<std::byte> bytes(size);
        for (std::size_t index = 0; index < size; ++index) {
            bytes[index] = static_cast<std::byte>(
                static_cast<unsigned char>((index * 7U + static_cast<unsigned>(entry.dtype)) & 0xFFU));
        }
        data[spec.name] = std::move(bytes);
        specs.push_back(std::move(spec));
    }
    stio::Writer writer(path, specs);
    for (auto iterator = specs.rbegin(); iterator != specs.rend(); ++iterator) {
        const auto &bytes = data.at(iterator->name);
        writer.write(iterator->name, bytes);
    }
    writer.commit();

    const stio::Reader reader = stio::Reader::open(path);
    ASSERT_EQ(reader.size(), entries.size());
    for (const TensorSpec &spec : specs) {
        const stio::TensorView view = reader.tensor(spec.name);
        EXPECT_EQ(view.dtype(), spec.dtype);
        EXPECT_EQ(view.shape(), spec.shape);
        EXPECT_TRUE(stio_test::bytes_equal(view.bytes(), data.at(spec.name)));
    }
}

TEST(Writer, WritesEmptyFile) {
    TempDir directory;
    const std::filesystem::path path = directory.file("empty.safetensors");
    {
        stio::Writer writer(path, {});
        EXPECT_TRUE(writer.is_complete());
        writer.commit();
    }
    const stio::Reader reader = stio::Reader::open(path);
    EXPECT_EQ(reader.size(), 0U);
    EXPECT_EQ(reader.data_size(), 0U);
    EXPECT_EQ(read_file(path).size(), 16U);
}

TEST(Writer, WriteErrorsAndValidation) {
    TempDir directory;
    const std::filesystem::path path = directory.file("errors.safetensors");
    stio::Writer writer(path, {make_spec("a", DType::U8, {2}), make_spec("empty", DType::U8, {0, 3})});
    const std::array<std::byte, 2> data = {std::byte{1}, std::byte{2}};
    expect_error([&writer] { writer.write("missing", std::span<const std::byte>()); }, "unknown tensor");
    expect_error([&writer, &data] { writer.write("a", std::span<const std::byte>(data.data(), 1U)); },
                 "size mismatch");
    expect_error([&writer] { writer.write("a", nullptr, 1U); }, "null data pointer");
    writer.write("empty", nullptr, 0U);
    EXPECT_TRUE(writer.is_written("empty"));
    EXPECT_FALSE(writer.is_written("a"));
    EXPECT_FALSE(writer.is_complete());
    writer.write("a", data);
    expect_error([&writer, &data] { writer.write("a", data); }, "already written");
    EXPECT_TRUE(writer.is_complete());
    writer.commit();
    expect_error([&writer, &data] { writer.write("a", data); }, "already committed");
    expect_error([&writer] { writer.commit(); }, "already committed");
    const stio::Reader reader = stio::Reader::open(path);
    EXPECT_EQ(reader.tensor("a").bytes()[0], std::byte{1});
    EXPECT_EQ(reader.tensor("empty").size_bytes(), 0U);
}

TEST(Writer, InvalidSpecsAndNames) {
    TempDir directory;
    const auto path = directory.file("invalid.safetensors");
    expect_error([&path] { stio::Writer writer(path, {make_spec("a", DType::U8, {1}), make_spec("a", DType::U8, {1})}); },
                 "duplicate tensor name");
    expect_error([&path] { stio::Writer writer(path, {make_spec("__metadata__", DType::U8, {1})}); },
                 "reserved");
    expect_error([&path] { stio::Writer writer(path, {make_spec("a", DType::U8, {-1})}); },
                 "invalid tensor dimensions");
    expect_error([&path] {
        stio::Writer writer(path, {make_spec("a", DType::F32, {4294967296, 4294967296})});
    }, "invalid tensor dimensions");
    expect_error([&path] { stio::Writer writer(path, {make_spec("a", DType::F4, {1})}); }, "sub-byte");
    std::string invalid_utf8 = "bad";
    invalid_utf8.push_back(static_cast<char>(0xFF));
    expect_error([&path, &invalid_utf8] {
        stio::Writer writer(path, {make_spec(invalid_utf8, DType::U8, {1})});
    }, "invalid UTF-8");
    expect_error([&path, &invalid_utf8] {
        stio::Writer writer(path, {}, {{"key", invalid_utf8}});
    }, "invalid UTF-8");
}

TEST(Writer, UncommittedWriterLeavesOldFileAndCleansTemp) {
    TempDir directory;
    const std::filesystem::path path = directory.file("target.safetensors");
    stio_test::write_file(path, std::string_view("old contents"));
    {
        stio::Writer writer(path, {make_spec("a", DType::U8, {1})});
        EXPECT_EQ(entry_count(directory.path()), 2U);
        const std::array<std::byte, 1> data = {std::byte{9}};
        writer.write("a", data);
    }
    EXPECT_EQ(read_file(path), stio_test::to_bytes("old contents"));
    EXPECT_EQ(entry_count(directory.path()), 1U);

    {
        stio::Writer writer(path, {make_spec("a", DType::U8, {1}), make_spec("b", DType::U8, {1})});
        const std::array<std::byte, 1> data = {std::byte{9}};
        writer.write("a", data);
        expect_error([&writer] { writer.commit(); }, "missing tensor data: b");
    }
    EXPECT_EQ(read_file(path), stio_test::to_bytes("old contents"));
    EXPECT_EQ(entry_count(directory.path()), 1U);
}

TEST(Writer, CommitReplacesOldFileAndKeepsExistingMappings) {
    TempDir directory;
    const std::filesystem::path path = directory.file("replace.safetensors");
    const std::string header1 = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    float first_value = 1.0F;
    std::vector<std::byte> data1(4U);
    std::memcpy(data1.data(), &first_value, 4U);
    stio_test::write_file(path, stio_test::make_aligned_file(header1, data1));
    const stio::Reader old_reader = stio::Reader::open(path);
    const stio::TensorView old_view = old_reader.tensor("a");
    EXPECT_FLOAT_EQ(old_view.as<float>()[0], 1.0F);

    TensorSpec spec = make_spec("a", DType::F32, {1});
    stio::Writer writer(path, {spec});
    float second_value = 2.0F;
    writer.write("a", std::span<const std::byte>(reinterpret_cast<const std::byte *>(&second_value), 4U));
    writer.commit();

    const stio::Reader new_reader = stio::Reader::open(path);
    EXPECT_FLOAT_EQ(new_reader.tensor("a").as<float>()[0], 2.0F);
    EXPECT_FLOAT_EQ(old_view.as<float>()[0], 1.0F);
}

TEST(Writer, RenameFailureLeavesTargetAndCleansTemp) {
    TempDir directory;
    const std::filesystem::path target_directory = directory.file("target_is_directory");
    std::filesystem::create_directories(target_directory);
    {
        stio::Writer writer(target_directory, {make_spec("a", DType::U8, {1})});
        const std::array<std::byte, 1> data = {std::byte{1}};
        writer.write("a", data);
        expect_error([&writer] { writer.commit(); }, "cannot rename");
    }
    EXPECT_TRUE(std::filesystem::is_directory(target_directory));
    EXPECT_EQ(entry_count(directory.path()), 1U);
}

TEST(Writer, JsonEscapingAndUnicodeRoundTrip) {
    TempDir directory;
    const std::filesystem::path path = directory.file("escape.safetensors");
    const std::string name = "tensor\"with\\quote\nand\ttab";
    const std::map<std::string, std::string> metadata = {
        {"unicode", "héllo ✓"},
        {"quotes", "a\"b\\c"},
        {"controls", "line\nfeed\ttab"},
    };
    const TensorSpec spec = make_spec(name, DType::U8, {3});
    const std::array<std::byte, 3> data = {std::byte{1}, std::byte{2}, std::byte{3}};
    {
        stio::Writer writer(path, {spec}, metadata);
        writer.write(name, data);
        writer.commit();
    }
    const stio::Reader reader = stio::Reader::open(path);
    ASSERT_TRUE(reader.contains(name));
    EXPECT_TRUE(stio_test::bytes_equal(reader.tensor(name).bytes(), data));
    EXPECT_EQ(reader.metadata(), metadata);
}

TEST(Writer, InfosAndDataSizeAccessors) {
    TempDir directory;
    const std::filesystem::path path = directory.file("accessors.safetensors");
    stio::Writer writer(path, {make_spec("b", DType::I64, {2}), make_spec("a", DType::F32, {3})});
    EXPECT_EQ(writer.path(), path);
    EXPECT_EQ(writer.data_size(), 16U + 12U);
    ASSERT_EQ(writer.infos().size(), 2U);
    EXPECT_EQ(writer.infos()[0].name, "b");
    EXPECT_EQ(writer.infos()[0].data_offset, 0U);
    EXPECT_EQ(writer.infos()[1].name, "a");
    EXPECT_EQ(writer.infos()[1].data_offset, 16U);
    EXPECT_TRUE(writer.contains("a"));
    EXPECT_FALSE(writer.contains("missing"));
    EXPECT_EQ(writer.info("a").data_size, 12U);
    expect_error([&writer] { (void)writer.info("missing"); }, "unknown tensor");
}

} // namespace

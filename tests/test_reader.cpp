#include <stio/reader.hpp>

#include "test_util.hpp"

#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

using stio_test::expect_error;
using stio_test::make_file;
using stio_test::TempDir;
using stio_test::to_bytes;

std::vector<std::byte> float_file(const std::vector<float> &values) {
    std::vector<std::byte> data(values.size() * sizeof(float));
    if (!data.empty()) {
        std::memcpy(data.data(), values.data(), data.size());
    }
    const std::string header = R"({"a":{"dtype":"F32","shape":[)" + std::to_string(values.size()) +
                               R"(],"data_offsets":[0,)" + std::to_string(data.size()) + R"(]}})";
    return stio_test::make_aligned_file(header, data);
}

TEST(Reader, ReadsFromSpanBufferAndMmap) {
    TempDir directory;
    const std::filesystem::path path = directory.file("values.safetensors");
    const auto file = float_file({1.0F, 2.0F, 3.0F, 4.0F});
    stio_test::write_file(path, file);

    const stio::Reader mapped = stio::Reader::open(path);
    EXPECT_EQ(mapped.path(), path);
    EXPECT_EQ(mapped.file_size(), file.size());
    const stio::TensorView mapped_view = mapped.tensor("a");
    const auto mapped_values = mapped_view.as<float>();
    ASSERT_EQ(mapped_values.size(), 4U);
    EXPECT_FLOAT_EQ(mapped_values[0], 1.0F);
    EXPECT_FLOAT_EQ(mapped_values[3], 4.0F);
    EXPECT_EQ(mapped.tensor("a").data_offset(), 0U);

    stio::Reader buffered = stio::Reader::from_buffer(file);
    EXPECT_TRUE(buffered.path().empty());
    EXPECT_EQ(buffered.tensor("a").as<float>()[2], 3.0F);

    const stio::Reader spanned = stio::Reader::from_span(file);
    EXPECT_EQ(spanned.tensor("a").as<float>()[1], 2.0F);
}

TEST(Reader, OwnedBufferKeepsDataAndViewAlive) {
    stio::TensorView view;
    {
        auto file = float_file({5.0F, 6.0F});
        stio::Reader reader = stio::Reader::from_buffer(std::move(file));
        view = reader.tensor("a");
    }
    const auto values = view.as<float>();
    ASSERT_EQ(values.size(), 2U);
    EXPECT_FLOAT_EQ(values[0], 5.0F);
    EXPECT_FLOAT_EQ(values[1], 6.0F);
    EXPECT_EQ(view.name(), "a");
}

TEST(Reader, SpanViewSurvivesReaderWhileCallerBufferIsAlive) {
    const auto file = float_file({7.0F, 8.0F, 9.0F});
    stio::TensorView view;
    {
        const stio::Reader reader = stio::Reader::from_span(file);
        view = reader.tensor("a");
    }
    EXPECT_EQ(view.as<float>()[2], 9.0F);
}

TEST(Reader, MmapViewKeepsMappingAliveAfterReaderAndUnlink) {
    TempDir directory;
    const std::filesystem::path path = directory.file("mapped.safetensors");
    const auto file = float_file({10.0F, 20.0F, 30.0F});
    stio_test::write_file(path, file);

    stio::TensorView view;
    {
        const stio::Reader reader = stio::Reader::open(path);
        view = reader.tensor("a");
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    ASSERT_FALSE(error);
    const auto values = view.as<float>();
    ASSERT_EQ(values.size(), 3U);
    EXPECT_FLOAT_EQ(values[0], 10.0F);
    EXPECT_FLOAT_EQ(values[2], 30.0F);
}

TEST(Reader, TypedAccessChecksDtype) {
    TempDir directory;
    const std::filesystem::path path = directory.file("typed.safetensors");
    const std::string header = R"({"f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                               R"("i64":{"dtype":"I64","shape":[1],"data_offsets":[8,16]},)"
                               R"("f64":{"dtype":"F64","shape":[1],"data_offsets":[16,24]},)"
                               R"("u8":{"dtype":"U8","shape":[3],"data_offsets":[24,27]}})";
    std::vector<std::byte> data(27U);
    const float floats[2] = {1.5F, -2.5F};
    const std::int64_t int64 = -123456789;
    const double double_value = 3.25;
    const unsigned char bytes[3] = {1U, 2U, 3U};
    std::memcpy(data.data(), floats, sizeof(floats));
    std::memcpy(data.data() + 8U, &int64, sizeof(int64));
    std::memcpy(data.data() + 16U, &double_value, sizeof(double_value));
    std::memcpy(data.data() + 24U, bytes, sizeof(bytes));
    stio_test::write_file(path, stio_test::make_aligned_file(header, data));

    const stio::Reader reader = stio::Reader::open(path);
    const stio::TensorView f32 = reader.tensor("f32");
    EXPECT_TRUE(f32.can_as<float>());
    EXPECT_FALSE(f32.can_as<double>());
    EXPECT_FLOAT_EQ(f32.as<float>()[1], -2.5F);
    expect_error([&f32] { (void)f32.as<double>(); }, "dtype mismatch");
    expect_error([&f32] { (void)f32.as<std::uint8_t>(); }, "dtype mismatch");

    const auto i64 = reader.tensor("i64");
    EXPECT_TRUE(i64.can_as<std::int64_t>());
    EXPECT_EQ(i64.as<std::int64_t>()[0], int64);
    EXPECT_EQ(reader.tensor("f64").as<double>()[0], double_value);
    const auto u8 = reader.tensor("u8").as<std::uint8_t>();
    ASSERT_EQ(u8.size(), 3U);
    EXPECT_EQ(u8[2], 3U);
}

TEST(Reader, TypedAccessRejectsMisalignedData) {
    const std::string header = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    std::string padded = header;
    while (((padded.size() + 8U) % 4U) != 0U) {
        padded.push_back(' ');
    }
    std::vector<std::byte> data(4U);
    const float value = 42.0F;
    std::memcpy(data.data(), &value, sizeof(value));
    const auto file = make_file(padded, data);

    std::vector<std::byte> storage(1U + file.size());
    const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
    const std::size_t start = (base % 4U) == 0U ? 1U : 0U;
    std::memcpy(storage.data() + start, file.data(), file.size());
    const std::span<const std::byte> span(storage.data() + start, file.size());
    const stio::Reader reader = stio::Reader::from_span(span);
    const stio::TensorView view = reader.tensor("a");
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(view.data()) % 4U, 0U);
    EXPECT_FALSE(view.can_as<float>());
    expect_error([&view] { (void)view.as<float>(); }, "not aligned");
    EXPECT_EQ(view.bytes().size(), 4U);
}

TEST(Reader, MissingNamesAndOutOfRangeErrors) {
    const auto file = make_file(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", "x");
    const stio::Reader reader = stio::Reader::from_span(file);
    expect_error([&reader] { (void)reader.info("missing"); }, "tensor not found");
    expect_error([&reader] { (void)reader.tensor("missing"); }, "tensor not found");
    expect_error([&reader] { (void)reader.info_at(1); }, "out of range");
    EXPECT_EQ(reader.info_at(0).name, "a");
}

TEST(Reader, OpenErrors) {
    TempDir directory;
    expect_error([&directory] { (void)stio::Reader::open(directory.file("missing")); }, "cannot open");
    expect_error([&directory] { (void)stio::Reader::open(directory.path()); }, "not a regular file");

    const std::filesystem::path empty_path = directory.file("empty");
    stio_test::write_file(empty_path, std::string_view());
    expect_error([&empty_path] { (void)stio::Reader::open(empty_path); }, "truncated safetensors file");

    const std::filesystem::path tiny_path = directory.file("tiny");
    stio_test::write_file(tiny_path, std::string_view("1234"));
    expect_error([&tiny_path] { (void)stio::Reader::open(tiny_path); }, "truncated safetensors file");

    const std::filesystem::path garbage_path = directory.file("garbage.pth");
    stio_test::write_file(garbage_path, std::string_view("PK\x03\x04 not a safetensors file"));
    expect_error([&garbage_path] { (void)stio::Reader::open(garbage_path); }, "");
}

TEST(Reader, ReadsEmptyFileFromAllSources) {
    const auto file = make_file("{}", std::string_view());
    TempDir directory;
    const std::filesystem::path path = directory.file("empty_valid.safetensors");
    stio_test::write_file(path, file);
    EXPECT_EQ(stio::Reader::open(path).size(), 0U);
    EXPECT_EQ(stio::Reader::from_buffer(file).size(), 0U);
    EXPECT_EQ(stio::Reader::from_span(file).size(), 0U);
}

TEST(Reader, ValidatesEntireHeaderBeforeExposingTensors) {
    const std::string header = R"({"good":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
                               R"("bad":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})";
    const auto file = make_file(header, std::string("abc", 3));
    expect_error([&file] { (void)stio::Reader::from_span(file); }, "overlaps or has a hole");
}

} // namespace

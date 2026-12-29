#include <stio/reader.hpp>
#include <stio/torch.hpp>
#include <stio/writer.hpp>

#include "test_util.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

using stio::DType;
using stio::TensorSpec;
using stio_test::expect_error;
using stio_test::read_file;
using stio_test::TempDir;

std::string raw_bytes(const torch::Tensor &tensor) {
    const auto bytes = static_cast<std::size_t>(tensor.numel()) * static_cast<std::size_t>(tensor.element_size());
    return std::string(static_cast<const char *>(tensor.const_data_ptr()), bytes);
}

TensorSpec raw_spec(std::string name, DType dtype, std::vector<std::int64_t> shape) {
    TensorSpec spec;
    spec.name = std::move(name);
    spec.dtype = dtype;
    spec.shape = std::move(shape);
    return spec;
}

TEST(TorchAdapter, KeepsMappingAliveAfterReaderAndUnlink) {
    TempDir directory;
    const std::filesystem::path path = directory.file("mapped.safetensors");
    const std::string header = R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    const std::array<float, 4> values = {1.0F, 2.0F, 3.0F, 4.0F};
    stio_test::write_file(
        path, stio_test::make_aligned_file(header, std::span<const std::byte>(
                                                      reinterpret_cast<const std::byte *>(values.data()), sizeof(values))));

    torch::Tensor tensor;
    {
        const stio::Reader reader = stio::Reader::open(path);
        tensor = stio::torch::to_tensor(reader, "a");
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    ASSERT_FALSE(error);
    EXPECT_EQ(tensor.scalar_type(), c10::ScalarType::Float);
    EXPECT_EQ(tensor.sizes().vec(), (std::vector<std::int64_t>{4}));
    const auto expected = torch::tensor({1.0F, 2.0F, 3.0F, 4.0F}, torch::TensorOptions().dtype(torch::kFloat32));
    EXPECT_TRUE(torch::equal(tensor, expected));
}

TEST(TorchAdapter, MmapTensorsAreCopyOnWrite) {
    TempDir directory;
    const std::filesystem::path path = directory.file("cow.safetensors");
    const std::string header = R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}})";
    const std::array<float, 3> values = {1.0F, 2.0F, 3.0F};
    stio_test::write_file(
        path, stio_test::make_aligned_file(header, std::span<const std::byte>(
                                                      reinterpret_cast<const std::byte *>(values.data()), sizeof(values))));
    const auto original_file = read_file(path);

    torch::Tensor tensor;
    {
        const stio::Reader reader = stio::Reader::open(path);
        tensor = stio::torch::to_tensor(reader, "a");
    }
    const auto expected = torch::tensor({1.0F, 2.0F, 3.0F}, torch::TensorOptions().dtype(torch::kFloat32));
    EXPECT_TRUE(torch::equal(tensor, expected));
    tensor.add_(10.0F);
    const auto mutated = torch::tensor({11.0F, 12.0F, 13.0F}, torch::TensorOptions().dtype(torch::kFloat32));
    EXPECT_TRUE(torch::equal(tensor, mutated));
    EXPECT_EQ(read_file(path), original_file);

    const stio::Reader reopened = stio::Reader::open(path);
    const auto reloaded = stio::torch::to_tensor(reopened, "a");
    EXPECT_TRUE(torch::equal(reloaded, expected));
}

TEST(TorchAdapter, SpanBackedTensorsAreCopied) {
    TempDir directory;
    const std::filesystem::path path = directory.file("span.safetensors");
    const std::string header = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    const std::array<float, 2> values = {5.0F, 6.0F};
    const auto file = stio_test::make_aligned_file(
        header, std::span<const std::byte>(reinterpret_cast<const std::byte *>(values.data()), sizeof(values)));
    const stio::Reader reader = stio::Reader::from_span(file);
    torch::Tensor tensor = stio::torch::to_tensor(reader, "a");
    tensor.add_(1.0F);
    const auto expected = torch::tensor({6.0F, 7.0F}, torch::TensorOptions().dtype(torch::kFloat32));
    EXPECT_TRUE(torch::equal(tensor, expected));
    const stio::Reader unchanged = stio::Reader::from_span(file);
    EXPECT_EQ(unchanged.tensor("a").as<float>()[0], 5.0F);
}

TEST(TorchAdapter, OwnedBufferTensorsSurviveReader) {
    const std::string header = R"({"a":{"dtype":"I64","shape":[2],"data_offsets":[0,16]}})";
    const std::array<std::int64_t, 2> values = {-4, 9};
    auto file = stio_test::make_aligned_file(
        header, std::span<const std::byte>(reinterpret_cast<const std::byte *>(values.data()), sizeof(values)));
    torch::Tensor tensor;
    {
        stio::Reader reader = stio::Reader::from_buffer(std::move(file));
        tensor = stio::torch::to_tensor(reader, "a");
    }
    const auto expected = torch::tensor({-4, 9}, torch::TensorOptions().dtype(torch::kInt64));
    EXPECT_TRUE(torch::equal(tensor, expected));
}

TEST(TorchAdapter, ConvertsAllTorchRepresentableDtypes) {
    struct Entry {
        DType dtype;
        std::vector<std::int64_t> shape;
        c10::ScalarType scalar_type;
        std::vector<std::int64_t> torch_shape;
    };
    const std::vector<Entry> entries = {
        {DType::BOOL, {3}, c10::ScalarType::Bool, {3}},
        {DType::U8, {3}, c10::ScalarType::Byte, {3}},
        {DType::I8, {3}, c10::ScalarType::Char, {3}},
        {DType::I16, {2}, c10::ScalarType::Short, {2}},
        {DType::U16, {2}, c10::ScalarType::UInt16, {2}},
        {DType::I32, {2}, c10::ScalarType::Int, {2}},
        {DType::U32, {2}, c10::ScalarType::UInt32, {2}},
        {DType::I64, {2}, c10::ScalarType::Long, {2}},
        {DType::U64, {2}, c10::ScalarType::UInt64, {2}},
        {DType::F16, {2}, c10::ScalarType::Half, {2}},
        {DType::BF16, {2}, c10::ScalarType::BFloat16, {2}},
        {DType::F32, {2}, c10::ScalarType::Float, {2}},
        {DType::F64, {2}, c10::ScalarType::Double, {2}},
        {DType::C64, {1}, c10::ScalarType::ComplexFloat, {1}},
        {DType::F8_E5M2, {3}, c10::ScalarType::Float8_e5m2, {3}},
        {DType::F8_E4M3, {3}, c10::ScalarType::Float8_e4m3fn, {3}},
        {DType::F8_E8M0, {3}, c10::ScalarType::Float8_e8m0fnu, {3}},
        {DType::F8_E4M3FNUZ, {3}, c10::ScalarType::Float8_e4m3fnuz, {3}},
        {DType::F8_E5M2FNUZ, {3}, c10::ScalarType::Float8_e5m2fnuz, {3}},
        {DType::F4, {4}, c10::ScalarType::Float4_e2m1fn_x2, {2}},
    };
    TempDir directory;
    const std::filesystem::path path = directory.file("dtypes.safetensors");
    std::vector<TensorSpec> specs;
    std::vector<std::string> payloads;
    payloads.reserve(entries.size());
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Entry &entry = entries[index];
        TensorSpec spec = raw_spec("t" + std::to_string(index), entry.dtype, entry.shape);
        specs.push_back(spec);
        payloads.emplace_back(static_cast<std::size_t>(spec.data_size()),
                              static_cast<char>(static_cast<unsigned char>(index + 1U)));
    }
    stio::Writer writer(path, specs);
    for (std::size_t index = 0; index < specs.size(); ++index) {
        writer.write(specs[index].name,
                     std::span<const std::byte>(reinterpret_cast<const std::byte *>(payloads[index].data()),
                                                payloads[index].size()));
    }
    writer.commit();

    const stio::Reader reader = stio::Reader::open(path);
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Entry &entry = entries[index];
        const std::string name = "t" + std::to_string(index);
        const torch::Tensor tensor = stio::torch::to_tensor(reader, name);
        EXPECT_EQ(tensor.scalar_type(), entry.scalar_type) << name;
        EXPECT_EQ(tensor.sizes().vec(), entry.torch_shape) << name;
        const auto spec = stio::torch::spec(name, tensor);
        EXPECT_EQ(spec.dtype, entry.dtype) << name;
        EXPECT_EQ(spec.shape, entry.shape) << name;
        const auto bytes = static_cast<std::size_t>(tensor.numel()) *
                           static_cast<std::size_t>(tensor.element_size());
        EXPECT_EQ(bytes, reader.tensor(name).size_bytes()) << name;
    }
}

TEST(TorchAdapter, WriteTensorRoundTripsContiguousNonContiguousScalarAndEmpty) {
    TempDir directory;
    const std::filesystem::path path = directory.file("torch_roundtrip.safetensors");
    const auto f32_options = torch::TensorOptions().dtype(torch::kFloat32);
    const auto i64_options = torch::TensorOptions().dtype(torch::kInt64);
    torch::Tensor matrix = torch::arange(6, f32_options).reshape({2, 3}).transpose(0, 1);
    torch::Tensor vector = torch::tensor({7, 8}, i64_options);
    torch::Tensor scalar = torch::tensor(3.5F, f32_options);
    torch::Tensor empty = torch::empty({0, 3}, f32_options);

    std::vector<TensorSpec> specs = {
        stio::torch::spec("matrix", matrix),
        stio::torch::spec("vector", vector),
        stio::torch::spec("scalar", scalar),
        stio::torch::spec("empty", empty),
    };
    EXPECT_EQ(specs[0].shape, (std::vector<std::int64_t>{3, 2}));
    EXPECT_EQ(specs[2].shape, (std::vector<std::int64_t>{}));

    stio::Writer writer(path, specs);
    stio::torch::write_tensor(writer, "matrix", matrix);
    stio::torch::write_tensor(writer, "vector", vector);
    stio::torch::write_tensor(writer, "scalar", scalar);
    stio::torch::write_tensor(writer, "empty", empty);
    writer.commit();

    const stio::Reader reader = stio::Reader::open(path);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(reader.tensor("matrix").data()),
                          reader.tensor("matrix").size_bytes()),
              raw_bytes(matrix.contiguous()));
    const torch::Tensor loaded_matrix = stio::torch::to_tensor(reader, "matrix");
    EXPECT_TRUE(torch::equal(loaded_matrix, matrix.contiguous()));
    const torch::Tensor loaded_vector = stio::torch::to_tensor(reader, "vector");
    EXPECT_TRUE(torch::equal(loaded_vector, vector));
    const torch::Tensor loaded_scalar = stio::torch::to_tensor(reader, "scalar");
    EXPECT_EQ(loaded_scalar.dim(), 0);
    EXPECT_FLOAT_EQ(loaded_scalar.item<float>(), 3.5F);
    const torch::Tensor loaded_empty = stio::torch::to_tensor(reader, "empty");
    EXPECT_EQ(loaded_empty.sizes().vec(), (std::vector<std::int64_t>{0, 3}));

    const auto loaded = stio::torch::load_file(path);
    ASSERT_EQ(loaded.size(), 4U);
    EXPECT_TRUE(torch::equal(loaded.at("vector"), vector));
    const auto loaded_from_reader = stio::torch::load_file(reader);
    ASSERT_EQ(loaded_from_reader.size(), 4U);
    EXPECT_TRUE(torch::equal(loaded_from_reader.at("vector"), vector));
}

TEST(TorchAdapter, F4RoundTrip) {
    TempDir directory;
    const std::filesystem::path path = directory.file("f4.safetensors");
    const auto options = torch::TensorOptions().dtype(c10::ScalarType::Float4_e2m1fn_x2);
    const torch::Tensor tensor = torch::zeros({2, 4}, options);
    const TensorSpec spec = stio::torch::spec("f4", tensor);
    EXPECT_EQ(spec.dtype, DType::F4);
    EXPECT_EQ(spec.shape, (std::vector<std::int64_t>{2, 8}));
    EXPECT_EQ(spec.data_size(), 8U);

    stio::Writer writer(path, {spec});
    stio::torch::write_tensor(writer, "f4", tensor);
    writer.commit();

    const stio::Reader reader = stio::Reader::open(path);
    EXPECT_EQ(reader.info("f4").shape, (std::vector<std::int64_t>{2, 8}));
    const torch::Tensor loaded = stio::torch::to_tensor(reader, "f4");
    EXPECT_EQ(loaded.scalar_type(), c10::ScalarType::Float4_e2m1fn_x2);
    EXPECT_EQ(loaded.sizes().vec(), (std::vector<std::int64_t>{2, 4}));
}

TEST(TorchAdapter, MismatchAndUnsupportedErrors) {
    TempDir directory;
    const std::filesystem::path path = directory.file("mismatch.safetensors");
    stio::Writer writer(path, {raw_spec("a", DType::F32, {2})});
    const torch::Tensor wrong_shape = torch::zeros({3}, torch::TensorOptions().dtype(torch::kFloat32));
    expect_error([&writer, &wrong_shape] { stio::torch::write_tensor(writer, "a", wrong_shape); }, "does not match");
    const torch::Tensor wrong_dtype = torch::zeros({2}, torch::TensorOptions().dtype(torch::kFloat16));
    expect_error([&writer, &wrong_dtype] { stio::torch::write_tensor(writer, "a", wrong_dtype); }, "does not match");
    const torch::Tensor right = torch::zeros({2}, torch::TensorOptions().dtype(torch::kFloat32));
    expect_error([&writer, &right] { stio::torch::write_tensor(writer, "missing", right); }, "unknown tensor");

    const torch::Tensor complex_double =
        torch::zeros({2}, torch::TensorOptions().dtype(c10::ScalarType::ComplexDouble));
    expect_error([&complex_double] { (void)stio::torch::spec("c", complex_double); },
                 "no safetensors representation");
    const torch::Tensor undefined;
    expect_error([&undefined] { (void)stio::torch::spec("u", undefined); }, "undefined");
}

} // namespace

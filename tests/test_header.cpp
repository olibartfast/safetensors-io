#include <stio/reader.hpp>

#include "test_util.hpp"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

using stio::DType;
using stio_test::expect_error;
using stio_test::make_file;
using stio_test::to_bytes;

TEST(HeaderValidation, MinimalValidFile) {
    const std::string header = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    const auto file = make_file(header, std::string("\0\0\0\0\0\0\0\0", 8));
    const stio::Reader reader = stio::Reader::from_span(file);
    ASSERT_EQ(reader.size(), 1U);
    EXPECT_EQ(reader.header_size(), header.size());
    EXPECT_EQ(reader.data_size(), 8U);
    EXPECT_EQ(reader.file_size(), file.size());
    EXPECT_TRUE(reader.contains("a"));
    EXPECT_FALSE(reader.contains("missing"));
    const stio::TensorInfo &info = reader.info("a");
    EXPECT_EQ(info.dtype, DType::F32);
    EXPECT_EQ(info.shape, (std::vector<std::int64_t>{2}));
    EXPECT_EQ(info.data_offset, 0U);
    EXPECT_EQ(info.data_size, 8U);
    EXPECT_EQ(info.element_count(), 2U);
    EXPECT_TRUE(reader.metadata().empty());
    EXPECT_EQ(reader.names(), (std::vector<std::string>{"a"}));
    const stio::TensorView view = reader.tensor("a");
    EXPECT_EQ(view.size_bytes(), 8U);
    EXPECT_EQ(view.bytes().size(), 8U);
}

TEST(HeaderValidation, All22DTypesAccepted) {
    struct Entry {
        DType dtype;
        std::vector<std::int64_t> shape;
    };
    const std::array<Entry, 22> entries{{
        {DType::BOOL, {5}},
        {DType::F4, {4}},
        {DType::F6_E2M3, {4}},
        {DType::F6_E3M2, {4}},
        {DType::U8, {5}},
        {DType::I8, {5}},
        {DType::F8_E5M2, {5}},
        {DType::F8_E4M3, {5}},
        {DType::F8_E8M0, {5}},
        {DType::F8_E4M3FNUZ, {5}},
        {DType::F8_E5M2FNUZ, {5}},
        {DType::I16, {2, 3}},
        {DType::U16, {2, 3}},
        {DType::F16, {2, 3}},
        {DType::BF16, {2, 3}},
        {DType::I32, {2, 2}},
        {DType::U32, {2, 2}},
        {DType::F32, {2, 2}},
        {DType::C64, {2}},
        {DType::F64, {2}},
        {DType::I64, {2}},
        {DType::U64, {2}},
    }};

    std::ostringstream header;
    header << '{';
    std::vector<std::byte> data;
    std::uint64_t offset = 0;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Entry &entry = entries[index];
        std::uint64_t bits = stio::dtype_bits(entry.dtype);
        for (const std::int64_t dim : entry.shape) {
            bits *= static_cast<std::uint64_t>(dim);
        }
        const std::uint64_t size = bits / 8U;
        if (index > 0U) {
            header << ',';
        }
        header << "\"t_" << stio::dtype_name(entry.dtype) << "\":{\"dtype\":\"" << stio::dtype_name(entry.dtype)
               << "\",\"shape\":[";
        for (std::size_t dim_index = 0; dim_index < entry.shape.size(); ++dim_index) {
            if (dim_index > 0U) {
                header << ',';
            }
            header << entry.shape[dim_index];
        }
        header << "],\"data_offsets\":[" << offset << ',' << (offset + size) << "]}";
        for (std::uint64_t byte = 0; byte < size; ++byte) {
            data.push_back(static_cast<std::byte>(static_cast<unsigned char>((byte + index) & 0xFFU)));
        }
        offset += size;
    }
    header << '}';

    const auto file = make_file(header.str(), data);
    const stio::Reader reader = stio::Reader::from_span(file);
    ASSERT_EQ(reader.size(), entries.size());
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Entry &entry = entries[index];
        const std::string name = "t_" + std::string(stio::dtype_name(entry.dtype));
        const stio::TensorInfo &info = reader.info(name);
        EXPECT_EQ(info.dtype, entry.dtype) << name;
        EXPECT_EQ(info.shape, entry.shape) << name;
        const stio::TensorView view = reader.tensor(name);
        ASSERT_EQ(view.info().data_size, info.data_size) << name;
        for (std::size_t byte = 0; byte < view.size_bytes(); ++byte) {
            EXPECT_EQ(std::to_integer<unsigned>(view.bytes()[byte]),
                      static_cast<unsigned>((byte + index) & 0xFFU))
                << name << " byte " << byte;
        }
    }
}

TEST(HeaderValidation, MetadataOrderingAndZeroSizedTensors) {
    const std::string header =
        R"({"__metadata__":{"z":"last","a":"first"},"scalar":{"dtype":"F32","shape":[],"data_offsets":[0,4]},)"
        R"("empty":{"dtype":"U8","shape":[0,3],"data_offsets":[4,4]},)"
        R"("other":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}})";
    const auto file = make_file(header, std::string("012345", 6));
    const stio::Reader reader = stio::Reader::from_span(file);
    ASSERT_EQ(reader.size(), 3U);
    EXPECT_EQ(reader.metadata().at("a"), "first");
    EXPECT_EQ(reader.metadata().at("z"), "last");
    EXPECT_EQ(reader.info("scalar").shape, (std::vector<std::int64_t>{}));
    EXPECT_EQ(reader.tensor("scalar").element_count(), 1U);
    EXPECT_EQ(reader.tensor("empty").element_count(), 0U);
    EXPECT_EQ(reader.tensor("empty").size_bytes(), 0U);
    EXPECT_EQ(reader.tensor("other").size_bytes(), 2U);
    EXPECT_EQ(reader.infos()[0].name, "scalar");
    EXPECT_EQ(reader.infos()[1].name, "empty");
    EXPECT_EQ(reader.infos()[2].name, "other");
}

TEST(HeaderValidation, HeaderOrderIsNormalizedByOffsets) {
    const std::string header = R"({"b":{"dtype":"U8","shape":[4],"data_offsets":[4,8]},)"
                               R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    const auto file = make_file(header, std::string("abcd1234", 8));
    const stio::Reader reader = stio::Reader::from_span(file);
    EXPECT_EQ(reader.names(), (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(reader.tensor("a").data_offset(), 0U);
    EXPECT_EQ(reader.tensor("b").data_offset(), 4U);
}

TEST(HeaderValidation, AcceptsEmptyFileAndNullMetadataAndExtraFields) {
    const auto empty_file = make_file("{}", std::string_view());
    const stio::Reader empty_reader = stio::Reader::from_span(empty_file);
    EXPECT_EQ(empty_reader.size(), 0U);
    EXPECT_EQ(empty_reader.data_size(), 0U);

    const std::string header = R"({"__metadata__":null,)"
                               R"("a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":"ignored"}})";
    const auto file = make_file(header, std::string("x", 1));
    const stio::Reader reader = stio::Reader::from_span(file);
    EXPECT_TRUE(reader.metadata().empty());
    EXPECT_EQ(reader.tensor("a").size_bytes(), 1U);
}

TEST(HeaderValidation, AcceptsUnpaddedHeaderAndTrailingWhitespace) {
    const std::string header = R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}   )";
    const auto file = make_file(header, std::string("x", 1));
    const stio::Reader reader = stio::Reader::from_span(file);
    EXPECT_EQ(reader.header_size(), header.size());
    EXPECT_EQ(reader.tensor("a").size_bytes(), 1U);
}

TEST(HeaderValidation, RejectsTruncatedPrefix) {
    expect_error([] { (void)stio::Reader::from_span({}); }, "truncated safetensors file");
    std::vector<std::byte> partial(7U, std::byte{0});
    expect_error([&partial] { (void)stio::Reader::from_span(partial); }, "truncated safetensors file");
}

TEST(HeaderValidation, RejectsOversizedHeaderLength) {
    for (const std::uint64_t length : {std::uint64_t{100'000'001ULL},
                                       std::uint64_t{0xFFFFFFFFFFFFFFFFULL}}) {
        std::vector<std::byte> file;
        stio_test::append_u64_le(file, length);
        expect_error([&file] { (void)stio::Reader::from_span(file); }, "header length exceeds");
    }
}

TEST(HeaderValidation, RejectsHeaderExtendingPastFile) {
    std::vector<std::byte> file;
    stio_test::append_u64_le(file, 100U);
    const auto body = to_bytes("{}");
    file.insert(file.end(), body.begin(), body.end());
    expect_error([&file] { (void)stio::Reader::from_span(file); }, "header extends past end");
}

TEST(HeaderValidation, RejectsInvalidUtf8) {
    std::string header = R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"note":")";
    header.push_back(static_cast<char>(0xFF));
    header += R"("}})";
    const auto file = make_file(header, std::string("x", 1));
    expect_error([&file] { (void)stio::Reader::from_span(file); }, "invalid UTF-8");

    std::string overlong = R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"note":")";
    overlong.push_back(static_cast<char>(0xC0));
    overlong.push_back(static_cast<char>(0x80));
    overlong += R"("}})";
    const auto overlong_file = make_file(overlong, std::string("x", 1));
    expect_error([&overlong_file] { (void)stio::Reader::from_span(overlong_file); }, "invalid UTF-8");
}

TEST(HeaderValidation, RejectsInvalidJson) {
    expect_error([] { (void)stio::Reader::from_span(make_file("not json", std::string_view())); },
                 "invalid JSON");
    expect_error([] { (void)stio::Reader::from_span(make_file("", std::string_view())); }, "invalid JSON");
    expect_error([] { (void)stio::Reader::from_span(make_file("[]", std::string_view())); },
                 "root must be a JSON object");
    expect_error([] { (void)stio::Reader::from_span(make_file("{} trailing", std::string_view())); },
                 "invalid JSON");
    expect_error([] { (void)stio::Reader::from_span(make_file("{\"a\":", std::string_view())); },
                 "invalid JSON");
}

TEST(HeaderValidation, RejectsDeepNesting) {
    std::string header(40U, '[');
    header.append(40U, ']');
    const auto file = make_file(header, std::string_view());
    expect_error([&file] { (void)stio::Reader::from_span(file); }, "nesting too deep");
}

TEST(HeaderValidation, RejectsDuplicateKeys) {
    const std::string duplicate_tensor =
        R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
        R"("a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    const auto duplicate_file = make_file(duplicate_tensor, std::string("x", 1));
    expect_error([&duplicate_file] { (void)stio::Reader::from_span(duplicate_file); }, "duplicate tensor name: a");

    const std::string duplicate_metadata =
        R"({"__metadata__":{"x":"1","x":"2"},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    const auto metadata_file = make_file(duplicate_metadata, std::string("x", 1));
    expect_error([&metadata_file] { (void)stio::Reader::from_span(metadata_file); }, "duplicate key");

    const std::string duplicate_field =
        R"({"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    const auto field_file = make_file(duplicate_field, std::string("x", 1));
    expect_error([&field_file] { (void)stio::Reader::from_span(field_file); }, "duplicate key");
}

TEST(HeaderValidation, RejectsMissingAndInvalidFields) {
    auto expect_header_error = [](const std::string &header, std::string_view substring) {
        const auto file = make_file(header, std::string("xxxxxxxx", 8));
        expect_error([&file] { (void)stio::Reader::from_span(file); }, substring);
    };

    expect_header_error(R"({"a":1})", "expected an object");
    expect_header_error(R"({"a":{"shape":[1],"data_offsets":[0,4]}})", "dtype");
    expect_header_error(R"({"a":{"dtype":1,"shape":[1],"data_offsets":[0,4]}})", "dtype");
    expect_header_error(R"({"a":{"dtype":"NOPE","shape":[1],"data_offsets":[0,4]}})", "unknown dtype");
    expect_header_error(R"({"a":{"dtype":"f32","shape":[1],"data_offsets":[0,4]}})", "unknown dtype");
    expect_header_error(R"({"a":{"dtype":"F32","data_offsets":[0,4]}})", "shape");
    expect_header_error(R"({"a":{"dtype":"F32","shape":{},"data_offsets":[0,4]}})", "shape");
    expect_header_error(R"({"a":{"dtype":"F32","shape":["1"],"data_offsets":[0,4]}})", "shape dimension");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", "shape dimension");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}})", "shape dimension");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[1]}})", "data_offsets");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}})", "data_offsets");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[-1,4]}})", "data_offsets");
    expect_header_error(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4.0]}})", "data_offsets");
    expect_header_error(R"({"__metadata__":1})", "metadata");
    expect_header_error(R"({"__metadata__":{"x":1}})", "metadata value");
}

TEST(HeaderValidation, RejectsOverflowingDimensions) {
    auto expect_overflow = [](const std::string &shape) {
        const std::string header = R"({"a":{"dtype":"F32","shape":)" + shape + R"(,"data_offsets":[0,4]}})";
        const auto file = make_file(header, std::string("xxxx", 4));
        expect_error([&file] { (void)stio::Reader::from_span(file); }, "invalid tensor dimensions");
    };
    expect_overflow("[4294967296,4294967296]");
    expect_overflow("[2,9223372036854775807]");
    expect_overflow("[18446744073709551615,2]");
    expect_overflow("[0,9223372036854775807]");
}

TEST(HeaderValidation, RejectsMisalignedSubByteShapes) {
    auto expect_subbyte = [](const std::string &dtype, const std::string &shape) {
        const std::string header = R"({"a":{"dtype":")" + dtype + R"(","shape":)" + shape +
                                   R"(,"data_offsets":[0,4]}})";
        const auto file = make_file(header, std::string("xxxx", 4));
        expect_error([&file] { (void)stio::Reader::from_span(file); }, "sub-byte");
    };
    expect_subbyte("F4", "[1]");
    expect_subbyte("F6_E2M3", "[1]");
    expect_subbyte("F6_E3M2", "[2]");
    expect_subbyte("F4", "[3]");
}

TEST(HeaderValidation, RejectsGapsOverlapsAndOffsetMismatch) {
    auto expect_offsets = [](const std::string &body, std::size_t data_size, std::string_view substring) {
        const auto file = make_file(body, std::string(data_size, 'x'));
        expect_error([&file] { (void)stio::Reader::from_span(file); }, substring);
    };
    expect_offsets(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})", 8, "overlaps or has a hole");
    expect_offsets(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                   R"("b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},)"
                   R"("c":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}})",
                   20, "overlaps or has a hole");
    expect_offsets(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                   R"("b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                   4, "overlaps or has a hole");
    expect_offsets(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})", 8, "invalid data_offsets");
    expect_offsets(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})", 4, "data_offsets do not match");
    expect_offsets(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}})", 8, "data_offsets do not match");
}

TEST(HeaderValidation, RejectsTrailingAndTruncatedData) {
    const std::string header = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    const auto trailing = make_file(header, std::string("12345", 5));
    expect_error([&trailing] { (void)stio::Reader::from_span(trailing); }, "file size does not match");
    const auto truncated = make_file(header, std::string("123", 3));
    expect_error([&truncated] { (void)stio::Reader::from_span(truncated); }, "file size does not match");
}

} // namespace

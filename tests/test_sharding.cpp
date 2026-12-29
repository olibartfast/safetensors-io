#include <stio/reader.hpp>
#include <stio/sharding.hpp>
#include <stio/writer.hpp>

#include "test_util.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

namespace {

using stio::DType;
using stio::ShardIndex;
using stio::ShardSpec;
using stio::TensorSpec;
using stio_test::expect_error;
using stio_test::read_file;
using stio_test::TempDir;

TensorSpec u8_spec(std::string name, std::size_t size) {
    TensorSpec spec;
    spec.name = std::move(name);
    spec.dtype = DType::U8;
    spec.shape = {static_cast<std::int64_t>(size)};
    return spec;
}

void write_u8_shard(const std::filesystem::path &path, const std::vector<std::pair<std::string, std::string>> &tensors) {
    std::vector<TensorSpec> specs;
    for (const auto &[name, value] : tensors) {
        specs.push_back(u8_spec(name, value.size()));
    }
    stio::Writer writer(path, specs);
    for (const auto &[name, value] : tensors) {
        writer.write(name, std::span<const std::byte>(reinterpret_cast<const std::byte *>(value.data()), value.size()));
    }
    writer.commit();
}

TEST(Sharding, ParsesAndSerializesHuggingFaceIndex) {
    const std::string text = R"({
      "metadata": {"total_size": 12},
      "weight_map": {
        "b": "model-00002-of-00002.safetensors",
        "a": "model-00001-of-00002.safetensors"
      }
    })";
    const ShardIndex index = stio::parse_index(text);
    ASSERT_TRUE(index.total_size.has_value());
    EXPECT_EQ(*index.total_size, 12U);
    EXPECT_EQ(index.weight_map.size(), 2U);
    EXPECT_EQ(index.weight_map.at("a"), "model-00001-of-00002.safetensors");
    EXPECT_EQ(index.weight_map.at("b"), "model-00002-of-00002.safetensors");

    const std::string serialized = stio::serialize_index(index);
    EXPECT_NE(serialized.find("\"metadata\""), std::string::npos);
    EXPECT_NE(serialized.find("\"total_size\": 12"), std::string::npos);
    EXPECT_LT(serialized.find("\"a\""), serialized.find("\"b\""));
    EXPECT_EQ(serialized.back(), '\n');
    const ShardIndex reparsed = stio::parse_index(serialized);
    EXPECT_EQ(reparsed.total_size, index.total_size);
    EXPECT_EQ(reparsed.weight_map, index.weight_map);

    TempDir directory;
    const auto path = directory.file("model.safetensors.index.json");
    stio::write_index(path, index);
    const ShardIndex loaded = stio::read_index(path);
    EXPECT_EQ(loaded.total_size, index.total_size);
    EXPECT_EQ(loaded.weight_map, index.weight_map);

    ShardIndex without_total;
    without_total.weight_map = {{"x", "one.safetensors"}};
    const auto roundtrip = stio::parse_index(stio::serialize_index(without_total));
    EXPECT_FALSE(roundtrip.total_size.has_value());
    EXPECT_EQ(roundtrip.weight_map, without_total.weight_map);
}

TEST(Sharding, RejectsMalformedIndexes) {
    expect_error([] { (void)stio::parse_index("not json"); }, "invalid JSON");
    expect_error([] { (void)stio::parse_index("[]"); }, "root must be a JSON object");
    expect_error([] { (void)stio::parse_index(R"({"metadata":{"total_size":1}})") ; }, "weight_map");
    expect_error([] { (void)stio::parse_index(R"({"weight_map":[]})"); }, "weight_map");
    expect_error([] { (void)stio::parse_index(R"({"weight_map":{"a":1}})") ; }, "must be a string");
    expect_error([] { (void)stio::parse_index(R"({"weight_map":{"a":""}})") ; }, "empty shard filename");
    expect_error([] { (void)stio::parse_index(R"({"metadata":[],"weight_map":{}})") ; }, "metadata");
    expect_error([] { (void)stio::parse_index(R"({"metadata":{"total_size":-1},"weight_map":{}})") ; },
                 "total_size");
    expect_error([] { (void)stio::parse_index(R"({"metadata":{"total_size":"1"},"weight_map":{}})") ; },
                 "total_size");
    expect_error(
        [] { (void)stio::parse_index(R"({"weight_map":{"a":"x","a":"y"}})") ; }, "duplicate key");
    expect_error(
        [] { (void)stio::parse_index(R"({"weight_map":{"a":"x"},"weight_map":{"b":"y"}})") ; }, "duplicate key");
    std::string deep(40U, '[');
    deep.append(40U, ']');
    expect_error([&deep] { (void)stio::parse_index(deep); }, "nesting too deep");
}

TEST(Sharding, PlanShardsSplitsDeterministically) {
    std::vector<TensorSpec> specs = {
        u8_spec("z", 4), u8_spec("a", 4), u8_spec("huge", 10), u8_spec("b", 2),
    };
    const auto shards = stio::plan_shards("model", specs, 8U);
    ASSERT_EQ(shards.size(), 3U);
    EXPECT_EQ(shards[0].file, "model-00001-of-00003.safetensors");
    EXPECT_EQ(shards[1].file, "model-00002-of-00003.safetensors");
    EXPECT_EQ(shards[2].file, "model-00003-of-00003.safetensors");
    // Upstream order is by name within equal dtype: a, b, huge, z.
    ASSERT_EQ(shards[0].tensors.size(), 2U);
    EXPECT_EQ(shards[0].tensors[0].name, "a");
    EXPECT_EQ(shards[0].tensors[1].name, "b");
    ASSERT_EQ(shards[1].tensors.size(), 1U);
    EXPECT_EQ(shards[1].tensors[0].name, "huge");
    ASSERT_EQ(shards[2].tensors.size(), 1U);
    EXPECT_EQ(shards[2].tensors[0].name, "z");

    const auto mixed = stio::plan_shards("m", {u8_spec("zero", 0), u8_spec("big", 10)}, 8U);
    ASSERT_EQ(mixed.size(), 2U);
    EXPECT_EQ(mixed[0].tensors[0].name, "big");
    EXPECT_EQ(mixed[1].tensors[0].name, "zero");

    EXPECT_TRUE(stio::plan_shards("model", {}, 8U).empty());
    expect_error([&specs] { (void)stio::plan_shards("", specs, 8U); }, "prefix");
    expect_error([&specs] { (void)stio::plan_shards("a/b", specs, 8U); }, "prefix");
    expect_error([&specs] { (void)stio::plan_shards("model", specs, 0U); }, "positive");
}

TEST(Sharding, RoundTripAndDeterministicOutput) {
    TempDir first_dir;
    TempDir second_dir;
    std::vector<TensorSpec> specs;
    std::map<std::string, std::string> data;
    for (int index = 0; index < 6; ++index) {
        const std::string name = "t" + std::to_string(index);
        specs.push_back(u8_spec(name, 5U));
        data[name] = std::string(5U, static_cast<char>('a' + index));
    }
    const auto shards = stio::plan_shards("model", specs, 10U);
    ASSERT_GT(shards.size(), 1U);
    const std::map<std::string, std::string> metadata = {{"format", "pt"}};

    for (const auto &directory : {first_dir.path(), second_dir.path()}) {
        const auto index_path = directory / "model.safetensors.index.json";
        stio::ShardedWriter writer(index_path, shards, metadata);
        for (auto iterator = data.rbegin(); iterator != data.rend(); ++iterator) {
            writer.write(iterator->first,
                         std::span<const std::byte>(reinterpret_cast<const std::byte *>(iterator->second.data()),
                                                    iterator->second.size()));
        }
        writer.commit();
    }

    const auto expected_index = first_dir.file("model.safetensors.index.json");
    const auto actual_index = second_dir.file("model.safetensors.index.json");
    EXPECT_EQ(read_file(expected_index), read_file(actual_index));
    for (const ShardSpec &shard : shards) {
        EXPECT_EQ(read_file(first_dir.file(shard.file)), read_file(second_dir.file(shard.file)));
    }

    stio::ShardedReader reader = stio::ShardedReader::open(expected_index);
    EXPECT_EQ(reader.tensor_count(), specs.size());
    EXPECT_EQ(reader.total_size(), 6U * 5U);
    ASSERT_TRUE(reader.index().total_size.has_value());
    EXPECT_EQ(*reader.index().total_size, 30U);
    EXPECT_EQ(reader.shards().size(), shards.size());
    for (const TensorSpec &spec : specs) {
        EXPECT_TRUE(reader.contains(spec.name));
        const stio::TensorInfo &info = reader.info(spec.name);
        EXPECT_EQ(info.dtype, DType::U8);
        EXPECT_EQ(info.shape, spec.shape);
        const stio::TensorView view = reader.tensor(spec.name);
        const std::string actual(reinterpret_cast<const char *>(view.data()), view.size_bytes());
        EXPECT_EQ(actual, data.at(spec.name));
        EXPECT_EQ(reader.shard_for(spec.name),
                  reader.index().weight_map.at(spec.name));
        const stio::Reader &shard_reader = reader.shards().at(reader.shard_for(spec.name));
        EXPECT_EQ(shard_reader.metadata(), metadata);
    }
    std::vector<std::string> expected_names;
    for (const TensorSpec &spec : specs) {
        expected_names.push_back(spec.name);
    }
    std::sort(expected_names.begin(), expected_names.end());
    EXPECT_EQ(reader.names(), expected_names);
    expect_error([&reader] { (void)reader.tensor("missing"); }, "tensor not found");
    expect_error([&reader] { (void)reader.info("missing"); }, "tensor not found");
    expect_error([&reader] { (void)reader.shard_for("missing"); }, "tensor not found");
}

TEST(Sharding, ReaderValidatesShardConsistency) {
    TempDir directory;
    const auto index_path = directory.file("model.safetensors.index.json");

    // Missing shard file.
    {
        ShardIndex index;
        index.total_size = 1U;
        index.weight_map = {{"a", "missing.safetensors"}};
        stio::write_index(index_path, index);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "cannot open");
    }

    // Extra tensor in shard absent from index.
    {
        write_u8_shard(directory.file("one.safetensors"), {{"a", "x"}, {"b", "y"}});
        ShardIndex index;
        index.total_size = 1U;
        index.weight_map = {{"a", "one.safetensors"}};
        stio::write_index(index_path, index);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "not listed");
    }

    // Tensor listed in index missing from its shard.
    {
        write_u8_shard(directory.file("one.safetensors"), {{"a", "x"}});
        ShardIndex index;
        index.total_size = 2U;
        index.weight_map = {{"a", "one.safetensors"}, {"b", "one.safetensors"}};
        stio::write_index(index_path, index);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "missing from shard");
    }

    // Tensor mapped to the wrong shard.
    {
        write_u8_shard(directory.file("one.safetensors"), {{"a", "x"}});
        write_u8_shard(directory.file("two.safetensors"), {{"b", "y"}});
        ShardIndex index;
        index.total_size = 2U;
        index.weight_map = {{"a", "two.safetensors"}, {"b", "one.safetensors"}};
        stio::write_index(index_path, index);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "mapped to shard");
    }

    // Incorrect metadata.total_size.
    {
        ShardIndex index;
        index.total_size = 99U;
        index.weight_map = {{"a", "one.safetensors"}, {"b", "two.safetensors"}};
        stio::write_index(index_path, index);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "does not match");
    }

    // Metadata total_size omitted is accepted.
    {
        ShardIndex index;
        index.weight_map = {{"a", "one.safetensors"}, {"b", "two.safetensors"}};
        stio::write_index(index_path, index);
        const stio::ShardedReader reader = stio::ShardedReader::open(index_path);
        EXPECT_EQ(reader.total_size(), 2U);
    }

    // Path traversal and absolute shard paths are rejected.
    {
        write_u8_shard(directory.file("one.safetensors"), {{"a", "x"}});
        ShardIndex traversal;
        traversal.weight_map = {{"a", "../one.safetensors"}};
        stio::write_index(index_path, traversal);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "must not contain");
        ShardIndex absolute;
        absolute.weight_map = {{"a", directory.file("one.safetensors").string()}};
        stio::write_index(index_path, absolute);
        expect_error([&index_path] { (void)stio::ShardedReader::open(index_path); }, "must be relative");
    }
}

TEST(Sharding, WriterValidationAndAtomicFailure) {
    TempDir directory;
    const auto index_path = directory.file("model.safetensors.index.json");

    expect_error([&index_path] {
        stio::ShardedWriter writer(index_path, {ShardSpec{"one.safetensors", {u8_spec("a", 1)}},
                                                 ShardSpec{"two.safetensors", {u8_spec("a", 1)}}});
    }, "duplicate tensor name");
    expect_error([&index_path] {
        stio::ShardedWriter writer(index_path, {ShardSpec{"one.safetensors", {u8_spec("a", 1)}},
                                                 ShardSpec{"one.safetensors", {u8_spec("b", 1)}}});
    }, "duplicate shard filename");
    expect_error([&index_path] {
        stio::ShardedWriter writer(index_path, {ShardSpec{"", {u8_spec("a", 1)}}});
    }, "empty shard filename");
    expect_error([&index_path] {
        stio::ShardedWriter writer(index_path, {ShardSpec{"../one.safetensors", {u8_spec("a", 1)}}});
    }, "must not contain");
    expect_error([&index_path] {
        stio::ShardedWriter writer(index_path, {ShardSpec{"/tmp/one.safetensors", {u8_spec("a", 1)}}});
    }, "must be relative");

    const auto shard_path = directory.file("model-00001-of-00001.safetensors");
    stio_test::write_file(shard_path, std::string_view("old shard"));
    {
        stio::ShardedWriter writer(index_path,
                                   {ShardSpec{"model-00001-of-00001.safetensors",
                                              {u8_spec("a", 1), u8_spec("b", 1)}}});
        const std::array<std::byte, 1> data = {std::byte{1}};
        writer.write("a", data);
        EXPECT_TRUE(writer.contains("a"));
        EXPECT_FALSE(writer.contains("missing"));
        expect_error([&writer, &data] { writer.write("missing", data); }, "unknown tensor");
        expect_error([&writer] { writer.commit(); }, "missing tensor data: b");
    }
    EXPECT_EQ(read_file(shard_path), stio_test::to_bytes("old shard"));
    EXPECT_FALSE(std::filesystem::exists(index_path));
}

TEST(Sharding, EmptyShardedIndexWorks) {
    TempDir directory;
    const auto index_path = directory.file("model.safetensors.index.json");
    {
        stio::ShardedWriter writer(index_path, {});
        writer.commit();
    }
    const stio::ShardedReader reader = stio::ShardedReader::open(index_path);
    EXPECT_EQ(reader.tensor_count(), 0U);
    EXPECT_TRUE(reader.shards().empty());
    EXPECT_EQ(reader.total_size(), 0U);
}

} // namespace

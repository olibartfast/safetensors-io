#!/usr/bin/env python3
"""Python <-> C++ safetensors interoperability tests.

Exercises all 22 dtypes (20 through the Python TensorSpec API plus F6 through
raw-file deserialization), metadata, determinism, sharded checkpoints, and the
CLI. Tensor data is compared byte for byte in both directions.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import subprocess
import sys
from pathlib import Path

try:
    import safetensors
    from safetensors import TensorSpec
except ImportError:
    print("SKIP: safetensors Python package is not available")
    raise SystemExit(77)


BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
    "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8, "I16": 16, "U16": 16, "F16": 16, "BF16": 16,
    "I32": 32, "U32": 32, "F32": 32, "C64": 64, "F64": 64, "I64": 64,
    "U64": 64,
}

PYTHON_DTYPES = [
    ("BOOL", "bool", [5]),
    ("F4", "float4_e2m1fn_x2", [2, 4]),
    ("U8", "uint8", [5]),
    ("I8", "int8", [5]),
    ("F8_E5M2", "float8_e5m2", [5]),
    ("F8_E4M3", "float8_e4m3fn", [5]),
    ("F8_E8M0", "float8_e8m0fnu", [5]),
    ("F8_E4M3FNUZ", "float8_e4m3fnuz", [5]),
    ("F8_E5M2FNUZ", "float8_e5m2fnuz", [5]),
    ("I16", "int16", [2, 3]),
    ("U16", "uint16", [2, 3]),
    ("F16", "float16", [2, 3]),
    ("BF16", "bfloat16", [2, 3]),
    ("I32", "int32", [2, 2]),
    ("U32", "uint32", [2, 2]),
    ("F32", "float32", [2, 2]),
    ("C64", "complex64", [2]),
    ("F64", "float64", [2]),
    ("I64", "int64", [2]),
    ("U64", "uint64", [2]),
]


def product(shape: list[int]) -> int:
    value = 1
    for dim in shape:
        value *= dim
    return value


def tensor_bytes(shape: list[int], bits: int) -> int:
    return product(shape) * bits // 8


def run(cmd: list[str], expect_success: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, text=True, capture_output=True)
    if expect_success and result.returncode != 0:
        raise AssertionError(f"command failed ({result.returncode}): {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    return result


def split_file(raw: bytes) -> tuple[dict, bytes]:
    assert len(raw) >= 8, "file too short"
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_bytes = raw[8:8 + header_len]
    assert len(header_bytes) == header_len, "truncated header"
    return json.loads(header_bytes.decode("utf-8")), raw[8 + header_len:]


def records(raw: bytes) -> list[tuple[str, str, list[int], bytes]]:
    result = []
    for name, info in safetensors.deserialize(raw):
        result.append((name, info["dtype"], [int(x) for x in info["shape"]], bytes(info["data"])))
    return result


def metadata(raw: bytes) -> dict[str, str]:
    header, _ = split_file(raw)
    return {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}


def tensor_order(raw: bytes) -> list[str]:
    header, _ = split_file(raw)
    return [name for name in header if name != "__metadata__"]


def records_by_name(raw: bytes) -> dict[str, tuple[str, list[int], bytes]]:
    return {name: (dtype, shape, data) for name, dtype, shape, data in records(raw)}


def write_python_file(path: Path, entries: list[tuple[str, str, list[int]]], metadata_dict: dict[str, str]) -> bytes:
    buffers = []
    specs = {}
    for index, (name, python_dtype, shape) in enumerate(entries):
        if python_dtype == "float4_e2m1fn_x2":
            data_len = product(shape) * 1  # storage shape: one byte per two logical F4 values
        else:
            canonical = next(canon for canon, py, _ in PYTHON_DTYPES if py == python_dtype)
            data_len = tensor_bytes(shape, BITS[canonical])
        payload = bytes((index * 29 + offset * 7 + 3) & 0xFF for offset in range(data_len))
        buffer = (ctypes.c_ubyte * data_len)(*payload)
        buffers.append(buffer)
        specs[name] = TensorSpec(
            dtype=python_dtype,
            shape=shape,
            data_ptr=ctypes.addressof(buffer),
            data_len=data_len,
        )
    safetensors.serialize_file(specs, str(path), metadata=metadata_dict)
    return path.read_bytes()


def test_python_to_cpp(tool: Path, work: Path) -> None:
    entries = [(f"t_{canonical}", python_dtype, shape) for canonical, python_dtype, shape in PYTHON_DTYPES]
    entries.append(('weird"name\\with\tcontrol', "uint8", [3]))
    meta = {"z_last": "value", "a_unicode": "héllo ✓", "controls": "line\nfeed\ttab"}
    py_path = work / "python_all_dtypes.safetensors"
    py_raw = write_python_file(py_path, entries, meta)

    cpp_path = work / "cpp_copy.safetensors"
    run([str(tool), "copy", str(py_path), str(cpp_path)])
    cpp_raw = cpp_path.read_bytes()

    py_records = records_by_name(py_raw)
    cpp_records = records_by_name(cpp_raw)
    assert py_records == cpp_records, "Python -> C++ round trip changed tensor data, dtype, or shape"
    assert tensor_order(py_raw) == tensor_order(cpp_raw), "C++ writer tensor order differs from upstream"
    assert metadata(py_raw) == meta
    assert metadata(cpp_raw) == meta
    assert len(cpp_records) == len(entries)
    header_len = struct.unpack("<Q", cpp_raw[:8])[0]
    assert header_len % 8 == 0, "writer header is not padded to 8 bytes"
    print(f"PASS python->cpp: {len(cpp_records)} tensors, tensor data byte-identical, header order matches")


def test_f6_manual_file(tool: Path, work: Path) -> None:
    header = {
        "__metadata__": {"format": "f6-test", "unicode": "✓"},
        "m6b": {"dtype": "F6_E3M2", "shape": [4], "data_offsets": [0, 3]},
        "m6": {"dtype": "F6_E2M3", "shape": [4], "data_offsets": [3, 6]},
    }
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    while len(header_bytes) % 8 != 0:
        header_bytes += b" "
    raw = struct.pack("<Q", len(header_bytes)) + header_bytes + bytes([0, 1, 2, 3, 4, 5])
    src = work / "f6_manual.safetensors"
    src.write_bytes(raw)
    dst = work / "f6_copy.safetensors"
    run([str(tool), "copy", str(src), str(dst)])
    dst_raw = dst.read_bytes()
    assert records_by_name(raw) == records_by_name(dst_raw), "F6 tensor data changed in C++ copy"
    assert metadata(raw) == metadata(dst_raw) == {"format": "f6-test", "unicode": "✓"}
    print("PASS python->cpp: F6_E2M3/F6_E3M2 raw dtypes preserved")


def test_cpp_generated(tool: Path, work: Path) -> None:
    src = work / "cpp_gen.safetensors"
    copy = work / "cpp_gen_copy.safetensors"
    run([str(tool), "gen", str(src)])
    run([str(tool), "copy", str(src), str(copy)])
    raw = src.read_bytes()
    copy_raw = copy.read_bytes()
    assert raw == copy_raw, "C++ writer output is not deterministic when copying its own file"
    gen_records = records(raw)
    assert len(gen_records) == 24, f"expected 22 dtypes + scalar + empty, got {len(gen_records)}"
    seen_dtypes = {dtype for _, dtype, _, _ in gen_records}
    assert seen_dtypes == set(BITS), f"missing dtypes: {set(BITS) - seen_dtypes}"
    by_name = {name: (dtype, shape, data) for name, dtype, shape, data in gen_records}
    assert by_name["scalar"][0] == "F32" and by_name["scalar"][1] == [] and len(by_name["scalar"][2]) == 4
    assert by_name["empty"][0] == "U8" and by_name["empty"][1] == [0, 3] and by_name["empty"][2] == b""
    assert metadata(raw) == metadata(copy_raw) == {
        "format": "stio-test", "unicode": "héllo ✓", "controls": "line\nfeed\ttab",
    }
    for name, dtype, shape, data in gen_records:
        if name in ("scalar", "empty"):
            continue
        assert len(data) == tensor_bytes(shape, BITS[dtype]), f"bad byte size for {name}"
    header_len = struct.unpack("<Q", raw[:8])[0]
    assert header_len % 8 == 0
    print(f"PASS cpp->python: {len(gen_records)} tensors across all 22 dtypes, deterministic round trip")


def compare_sharded(input_index: Path, output_index: Path) -> None:
    assert json.loads(input_index.read_text()) == json.loads(output_index.read_text()), "shard index changed"
    input_data = json.loads(input_index.read_text())
    output_data = json.loads(output_index.read_text())
    assert input_data["metadata"]["total_size"] == output_data["metadata"]["total_size"]
    for filename in set(input_data["weight_map"].values()):
        in_raw = (input_index.parent / filename).read_bytes()
        out_raw = (output_index.parent / filename).read_bytes()
        assert records_by_name(in_raw) == records_by_name(out_raw), f"shard {filename} changed"
        assert metadata(in_raw) == metadata(out_raw), f"shard {filename} metadata changed"


def test_sharded(tool: Path, work: Path) -> None:
    py_dir = work / "py_sharded"
    py_dir.mkdir(parents=True, exist_ok=True)
    shards = [
        ("model-00001-of-00002.safetensors", [
            ("layer.weight", "float32", [2, 2]),
            ("layer.scale", "uint8", [4]),
        ]),
        ("model-00002-of-00002.safetensors", [
            ("head.bias", "int64", [2]),
            ("head.extra", "bfloat16", [2, 3]),
        ]),
    ]
    weight_map = {}
    total_size = 0
    for filename, entries in shards:
        raw = write_python_file(py_dir / filename, entries, {"format": "pt"})
        for name, dtype, shape, data in records(raw):
            weight_map[name] = filename
            total_size += len(data)
    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    py_index = py_dir / "model.safetensors.index.json"
    py_index.write_text(json.dumps(index_obj, indent=2, sort_keys=True) + "\n")

    cpp_dir = work / "cpp_sharded"
    cpp_index = cpp_dir / "model.safetensors.index.json"
    run([str(tool), "copy-sharded", str(py_index), str(cpp_index)])
    compare_sharded(py_index, cpp_index)
    print("PASS python<->cpp: sharded index and shard data byte-identical")


def test_cli(cli: Path, work: Path) -> None:
    single = work / "python_all_dtypes.safetensors"
    verify = run([str(cli), "verify", str(single)])
    assert verify.stdout.startswith("OK ") and "tensors" in verify.stdout
    inspect = run([str(cli), "inspect", str(single), "--json"])
    inspect_obj = json.loads(inspect.stdout)
    assert inspect_obj["format"] == "safetensors"
    assert inspect_obj["tensor_count"] == len(records(single.read_bytes()))
    assert inspect_obj["metadata"]["a_unicode"] == "héllo ✓"

    sharded = work / "py_sharded" / "model.safetensors.index.json"
    sharded_verify = run([str(cli), "verify", str(sharded)])
    assert "sharded safetensors" in sharded_verify.stdout
    sharded_inspect = json.loads(run([str(cli), "inspect", str(sharded), "--json"]).stdout)
    assert sharded_inspect["format"] == "sharded-safetensors"
    assert sharded_inspect["tensor_count"] == 4

    corrupt = work / "corrupt.safetensors"
    corrupt.write_bytes(single.read_bytes() + b"trailing")
    failed = run([str(cli), "verify", str(corrupt)], expect_success=False)
    assert failed.returncode != 0
    assert "error:" in failed.stderr
    print("PASS CLI: inspect/verify for single files, sharded indexes, and malformed input")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--cli", type=Path)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    test_python_to_cpp(args.tool, args.workdir)
    test_f6_manual_file(args.tool, args.workdir)
    test_cpp_generated(args.tool, args.workdir)
    test_sharded(args.tool, args.workdir)
    if args.cli is not None:
        test_cli(args.cli, args.workdir)
    print("ALL PYTHON INTEROP TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

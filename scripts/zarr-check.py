"""Cross-check values and every stored inner chunk with zarr-python 3.5.0."""
import json
from math import prod
from pathlib import Path
import subprocess
import tempfile

import google_crc32c
import numpy as np
import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, ZstdCodec


def encoded_chunks(root):
    """Read both layouts independently of the Rust index parser."""
    meta = json.loads((root / "zarr.json").read_bytes())
    cfg = meta["codecs"][0]["configuration"]
    outer = meta["chunk_grid"]["configuration"]["chunk_shape"]
    grid = tuple(s // c for s, c in zip(outer, cfg["chunk_shape"]))
    dtype = "<u8" if cfg["index_codecs"][0]["configuration"]["endian"] == "little" else ">u8"
    size = 16 * prod(grid) + 4
    chunks = {}
    for path in (root / "c").rglob("*"):
        if not path.is_file():
            continue
        shard = tuple(map(int, path.relative_to(root / "c").parts))
        raw = path.read_bytes()
        index = raw[:size] if cfg["index_location"] == "start" else raw[-size:]
        assert google_crc32c.value(index[:-4]) == int.from_bytes(index[-4:], "little")
        pairs = np.frombuffer(index[:-4], dtype=dtype).reshape((*grid, 2))
        for local in np.ndindex(grid):
            offset, length = map(int, pairs[local])
            if offset == 2**64 - 1:
                assert length == offset
                continue
            key = tuple(s * n + i for s, n, i in zip(shard, grid, local))
            chunks[key] = raw[offset:offset + length]
            assert len(chunks[key]) == length
    return chunks


def check(root):
    src = root / "src"
    codec = ShardingCodec(
        chunk_shape=(2, 3, 2),
        codecs=[BytesCodec(endian="big"), ZstdCodec(level=3)],
        index_codecs=[BytesCodec(endian="little"), Crc32cCodec()],
        index_location="end",
    )
    array = zarr.create(store=src, shape=(13, 11, 5), chunks=(4, 9, 4),
                        dtype="int16", fill_value=-17, codecs=[codec], zarr_format=3)
    values = np.arange(array.size, dtype=np.int16).reshape(array.shape)
    values[:4, :9, :4] = -17
    values[6:8, 3:6, 2:4] = -17
    array[:] = values
    expected = encoded_chunks(src)
    assert len(expected) == 71
    # Non-aligned boundaries, followed by a sparse index spanning multiple buffers.
    for name, shape, location, endian in [
        ("split", [6, 6, 6], "start", "big"),
        ("joined", [34, 33, 10], "end", "little"),
    ]:
        target = json.loads((src / "zarr.json").read_bytes())
        target["chunk_grid"]["configuration"]["chunk_shape"] = shape
        cfg = target["codecs"][0]["configuration"]
        cfg["index_location"] = location
        cfg["index_codecs"][0]["configuration"]["endian"] = endian
        spec = root / "target.json"
        spec.write_text(json.dumps(target), encoding="utf-8")
        out = root / name
        stats = json.loads(subprocess.check_output([
            "cargo", "run", "--quiet", "--locked", "-p", "transcolumn",
            "--features", "zarr", "--example", "zarr_reshard", "--", src, out, spec,
        ]))
        result = zarr.open_array(out, mode="r")
        assert result.fill_value == -17
        np.testing.assert_array_equal(result[:], values)
        assert encoded_chunks(out) == expected
        assert stats["decoded_chunks"] == 0 and stats["copied_chunks"] == len(expected)
        assert stats["copied_bytes"] == sum(map(len, expected.values()))
        print(name, stats)
        src = out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))

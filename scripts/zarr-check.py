"""Cross-check encoded chunks or benchmark local Zarr v3 rewrites on Linux."""
import argparse
import json
from math import prod
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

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


class MeteredStore(zarr.storage.LocalStore):
    """Count logical shard I/O, excluding metadata and filesystem overhead."""
    read_bytes = written_bytes = 0

    async def get(self, key, *args, **kwargs):
        data = await super().get(key, *args, **kwargs)
        if key.startswith("c/") and data is not None:
            self.read_bytes += len(data)
        return data

    async def set(self, key, value):
        await super().set(key, value)
        if key.startswith("c/"):
            self.written_bytes += len(value)


def rewrite(source, output, spec):
    # Fresh interpreter per sample. Imports and verification stay outside the timer.
    zarr.config.set({"async.concurrency": 10, "threading.max_workers": 4})
    cpu = time.process_time()
    start = time.perf_counter()
    shape = json.loads(spec.read_bytes())["chunk_grid"]["configuration"]["chunk_shape"]
    src = MeteredStore(source, read_only=True)
    output.mkdir()
    dst = MeteredStore(output)
    array = zarr.open_array(src, mode="r")
    values = array[:]
    target = zarr.create(store=dst, shape=array.shape, chunks=tuple(shape), dtype=array.dtype,
                         fill_value=array.fill_value, codecs=array.metadata.codecs, zarr_format=3)
    target[:] = values
    seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu
    peak = Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]
    # The input is dense with exactly one nonempty inner chunk per shard.
    print(json.dumps(dict(seconds=seconds, cpu_seconds=cpu_seconds, peak_rss_bytes=int(peak) * 1024,
                          copied_chunks=0, decoded_chunks=array.nchunks,
                          read_bytes=src.read_bytes + dst.read_bytes, written_bytes=dst.written_bytes)))


def direct(binary, source, output, spec):
    import resource

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = subprocess.check_output([binary, source, output, spec, "--measure"])
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = json.loads(result)
    report["cpu_seconds"] = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return report


def shard_sizes(root):
    sizes = [p.stat().st_size for p in (root / "c").glob("*/*") if p.is_file()]
    return len(sizes), sum(sizes)


def sample(method, binary, source, spec, values, chunks, shard):
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        output = Path(tmp) / "out"
        if method == "direct":
            result = direct(binary, source, output, spec)
        else:
            result = json.loads(subprocess.check_output(
                [sys.executable, __file__, "--rewrite", source, output, spec]))

        if json.loads((output / "zarr.json").read_bytes()) != json.loads(spec.read_bytes()):
            raise ValueError("unexpected target metadata")
        np.testing.assert_array_equal(zarr.open_array(output, mode="r")[:], values)
        inputs, read = shard_sizes(source)
        outputs, written = shard_sizes(output)
        if inputs != len(chunks) or outputs * shard**2 != inputs:
            raise ValueError("unexpected number of stored shards")
        if method == "direct":
            if (encoded_chunks(output) != chunks or result["copied_chunks"] != inputs
                    or result["decoded_chunks"] != 0 or result["written_shards"] != outputs):
                raise ValueError("encoded chunk transfer mismatch")
            # One (offset, length) per chunk and one CRC32C per complete index.
            payload = result.pop("copied_bytes")
            result["read_bytes"] = payload + 20 * inputs
            result["written_bytes"] = payload + 16 * inputs + 4 * outputs
        if result["read_bytes"] != read or result["written_bytes"] != written:
            raise ValueError("shard I/O does not match stored bytes")
        return dict(result, input_objects=inputs, output_objects=outputs)


def benchmark(root, binary, grid, runs):
    source = root / "src"
    side = 64
    codec = ShardingCodec(chunk_shape=(side, side),
                          codecs=[BytesCodec(endian="little"), ZstdCodec(level=3)],
                          index_codecs=[BytesCodec(endian="little"), Crc32cCodec()],
                          index_location="end")
    values = np.random.default_rng(70).integers(0, 1024, size=(side * grid,) * 2, dtype="uint16")
    array = zarr.create(store=source, shape=values.shape, dtype=values.dtype, chunks=(side, side),
                        fill_value=0, codecs=[codec], zarr_format=3)
    array[:] = values
    chunks = encoded_chunks(source)
    if len(chunks) != grid**2:
        raise ValueError("benchmark needs a dense source")
    np.testing.assert_array_equal(zarr.open_array(source, mode="r")[:], values)
    cases = {}
    for shard in (1, 4):
        target = json.loads((source / "zarr.json").read_bytes())
        target["chunk_grid"]["configuration"]["chunk_shape"] = [shard * side] * 2
        (root / f"{shard}.json").write_text(json.dumps(target), encoding="utf-8")
        for method in ("direct", "full"):
            cases[shard, method] = []
    # Warm up all four cases, then rotate which case runs first.
    order = list(cases)
    for i in range(runs + 1):
        for shard, method in order:
            row = sample(method, binary, source, root / f"{shard}.json", values, chunks, shard)
            if i:
                cases[shard, method].append(row)
        order = order[1:] + order[:1]
    for (shard, method), samples in cases.items():
        summary = {key: median(s[key] for s in samples) for key in samples[0]}
        print(json.dumps(dict(grid=grid, shard=shard, method=method, samples=samples, median=summary)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, help="benchmark repetitions per case after one warmup")
    args = parser.parse_args()
    if args.runs is None:
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory))
        return
    if sys.platform != "linux" or args.runs < 1:
        parser.error("--runs requires Linux and a positive count")
    build = subprocess.check_output([
        "cargo", "build", "--release", "--locked", "-p", "transcolumn", "--features", "zarr",
        "--example", "zarr_reshard", "--message-format=json-render-diagnostics",
    ])
    binary, = (msg["executable"] for msg in map(json.loads, build.splitlines())
               if msg.get("executable") and msg["target"]["name"] == "zarr_reshard")
    for grid in (8, 32):
        with tempfile.TemporaryDirectory() as directory:
            benchmark(Path(directory), binary, grid, args.runs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rewrite"]:
        rewrite(*map(Path, sys.argv[2:]))
    else:
        main()

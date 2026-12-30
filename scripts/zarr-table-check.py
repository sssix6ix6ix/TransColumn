"""Check local Zarr v3 ↔ Arrow IPC and Parquet with zarr-python and PyArrow."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr
from zarr.codecs import BytesCodec, ZstdCodec


def fixture(path, data, chunks, compressed):
    fill = 7 if data.dtype.kind == "u" else -7
    array = zarr.create_array(
        str(path), shape=data.shape, chunks=chunks, dtype=data.dtype, fill_value=fill,
        zarr_format=3, serializer=BytesCodec(endian="little"),
        compressors=[ZstdCodec(level=3)] if compressed else [],
    )
    if data.size:
        height, width = chunks
        data[height:2 * height, :width] = fill
        if data.dtype.kind == "f":
            data[0, :3] = [-0.0, np.nan, np.inf]
        array[:] = data
        assert not (path / "c/1/0").exists()
        last = (data.shape[0] - 1) // height, (data.shape[1] - 1) // width
        assert (path / f"c/{last[0]}/{last[1]}").is_file()
    verify_array(path, data, chunks)


def verify_array(path, data, chunks):
    array = zarr.open_array(str(path), mode="r")
    assert array.dtype == data.dtype and array.shape == data.shape and array.chunks == chunks
    assert array[:].tobytes() == data.tobytes()


def convert(binary, src, dst, measure=False, reject=False):
    args = [binary, "convert", src, dst, "--from", src.suffix[1:], "--to", dst.suffix[1:],
            "--column", "features"]
    if dst.suffix == ".zarr":
        args += ["--chunks", "1511x5"]
    if measure:
        # Collect the peak of a fresh child, excluding the parent's NumPy and Arrow allocations.
        helper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
        )
        rss = subprocess.check_output([sys.executable, "-S", "-c", helper, *args])
        print(f"{src.suffix[1:]} → {dst.suffix[1:]}: {int(rss)} KiB")
    elif reject:
        assert subprocess.run(args, capture_output=True).returncode != 0
        assert not dst.exists()
    else:
        subprocess.run(args, check=True)
        assert subprocess.run(args, capture_output=True).returncode != 0


def check(binary, root, dtype, shape, compressed, measure=False):
    print(dtype, shape, "zstd" if compressed else "raw", flush=True)
    source = root / "input.zarr"
    chunks = (1000, 17) if measure else (257, 4)
    data = (np.arange(shape[0] * shape[1]) % 113).astype(dtype).reshape(shape)
    fixture(source, data, chunks, compressed)
    for fmt in ("ipc", "parquet"):
        middle = root / f"table.{fmt}"
        output = root / f"{fmt}.zarr"
        convert(binary, source, middle, measure)
        table = (pa.ipc.open_file(middle).read_all() if fmt == "ipc"
                 else pq.ParquetFile(middle).read())
        assert table.column_names == ["features"] and len(table) == shape[0]
        col = table.column(0)
        assert pa.types.is_fixed_size_list(col.type) and col.type.list_size == shape[1]
        assert col.type.value_type == pa.from_numpy_dtype(data.dtype) and not col.null_count
        assert all(not chunk.values.null_count for chunk in col.chunks)
        assert b"".join(chunk.values.to_numpy().tobytes() for chunk in col.chunks) == data.tobytes()
        convert(binary, middle, output, measure)
        verify_array(output, data, (1511, 5))
    verify_array(source, data, chunks)


def failures(binary, root):
    source = root / "bad.zarr"
    fixture(source, np.arange(99, dtype="i4").reshape(11, 9), (4, 4), True)
    edge = source / "c/2/2"
    original = edge.read_bytes()
    for invalid in (original[:-1], original + b"extra", b""):
        edge.write_bytes(invalid)
        convert(binary, source, root / "broken.ipc", reject=True)
        assert edge.read_bytes() == invalid
    edge.write_bytes(original)
    header = source / "zarr.json"
    metadata = json.loads(header.read_text())
    metadata["codecs"].append({"name": "unknown"})
    header.write_text(json.dumps(metadata))
    convert(binary, source, root / "broken.parquet", reject=True)

    # Fail after a complete output chunk, when the next batch contains a NULL.
    bad = root / "late.ipc"
    values = pa.array(range(3200), type=pa.int32())
    first = pa.FixedSizeListArray.from_arrays(values, 2)
    schema = pa.schema([("features", first.type)])
    with pa.ipc.new_file(bad, schema) as writer:
        writer.write_batch(pa.record_batch([first], schema=schema))
        writer.write_batch(pa.record_batch([pa.array([[1, None]], first.type)], schema=schema))
    before = set(root.iterdir())
    convert(binary, bad, root / "incomplete.zarr", reject=True)
    assert set(root.iterdir()) == before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/transcolumn"))
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        failures(args.binary, Path(temp))
    for dtype in ("i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"):
        with TemporaryDirectory() as temp:
            check(args.binary, Path(temp), dtype, (8213, 9), dtype[0] != "i")
    for shape in ((0, 9), (4, 0)):
        with TemporaryDirectory() as temp:
            check(args.binary, Path(temp), "f4", shape, False)
    if args.memory:
        for rows in (32768, 262144):
            with TemporaryDirectory() as temp:
                check(args.binary, Path(temp), "f4", (rows, 32), True, True)


if __name__ == "__main__":
    main()

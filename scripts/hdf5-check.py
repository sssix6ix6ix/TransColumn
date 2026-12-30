"""Verify the selected HDF5 dataset, its layout and Arrow values with h5py and PyArrow."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
from hdf5plugin import Blosc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATASET = "/run/samples"
COLUMN = "features"
SELECT = ("--dataset", DATASET, "--column", COLUMN)


def convert(binary, source, dest, *options, reject=False):
    command = [binary, "convert", source, dest, *options]
    before = source.read_bytes()
    if not reject:
        subprocess.run(command, check=True)
        published = dest.read_bytes()
    # A successful conversion must also reject a second write.
    result = subprocess.run(command, capture_output=True)
    assert result.returncode in (1, 2) and result.stderr, result
    assert source.read_bytes() == before
    if reject:
        assert not dest.exists()
    else:
        assert dest.read_bytes() == published


def check_dataset(path, expected, **layout):
    with h5py.File(path, "r") as file:
        assert list(file) == ["run"] and list(file["run"]) == ["samples"]
        stored = file[DATASET]
        assert stored.shape == expected.shape and stored.dtype == expected.dtype
        assert stored.chunks == layout.get("chunks")
        assert stored.compression == layout.get("compression")
        assert stored.compression_opts == layout.get("compression_opts")
        assert stored.shuffle == layout.get("shuffle", False)
        assert stored.fletcher32 == layout.get("fletcher32", False)
        assert stored.fillvalue == layout.get("fillvalue", 0)
        assert stored[:].tobytes() == expected.tobytes()


def roundtrip(binary, root, dtype, **layout):
    root.mkdir()
    # Last slice has just one row, the final chunk is partial on both axes.
    data = np.arange(8193 * 3, dtype="<i8").reshape(-1, 3).astype(dtype)
    if data.dtype.kind == "f":
        data[8191] = [-0.0, np.nan, np.inf]
    else:
        limits = np.iinfo(dtype)
        data[8191] = [limits.min, 0, limits.max]
    source = root / "source.h5"
    with h5py.File(source, "w") as file:
        file["other"] = np.zeros_like(data)
        file.create_dataset(DATASET, data=data, **layout)

    for ext in ("ipc", "parquet"):
        intermediate = root / f"matrix.{ext}"
        convert(binary, source, intermediate, *SELECT)
        table = (pa.ipc.open_file(intermediate).read_all() if ext == "ipc"
                 else pq.ParquetFile(intermediate).read())
        assert table.column_names == [COLUMN] and len(table) == len(data)
        storage = json.loads(table.schema.field(COLUMN).metadata[b"transcolumn.hdf5"])
        assert storage["dataset"] == DATASET
        assert storage["chunks"] == (list(layout["chunks"]) if layout.get("chunks") else None)
        column = table[COLUMN]
        assert pa.types.is_fixed_size_list(column.type) and column.type.list_size == 3
        assert column.type.value_type == pa.from_numpy_dtype(data.dtype)
        assert not column.null_count and all(not c.values.null_count for c in column.chunks)
        assert b"".join(c.values.to_numpy().tobytes() for c in column.chunks) == data.tobytes()
        restored = root / f"from-{ext}.hdf5"
        convert(binary, intermediate, restored, *SELECT)
        check_dataset(restored, data, **layout)
        if layout.get("compression") and ext == "ipc":
            renamed = root / "renamed.h5"
            convert(binary, intermediate, renamed, "--dataset", "/result", "--column", COLUMN,
                    "--chunks", "17x3")
            with h5py.File(renamed, "r") as file:
                assert list(file) == ["result"]
                ds = file["result"]
                assert ds.chunks == (17, 3) and ds.compression == "gzip" and ds.compression_opts == 5
                assert ds.shuffle and ds.fletcher32 and ds.fillvalue == layout["fillvalue"]
                assert ds[:].tobytes() == data.tobytes()


def independent_table(binary, root):
    data = np.arange(513 * 3, dtype="<i4").reshape(-1, 3)
    matrix = pa.FixedSizeListArray.from_arrays(pa.array(data.ravel()), 3)
    table = pa.table({"values": matrix})
    source = root / "independent.arrow"
    with pa.ipc.new_file(source, table.schema) as writer:
        writer.write_table(table, max_chunksize=128)
    dest = root / "independent.h5"
    convert(binary, source, dest, "--dataset", DATASET, "--chunks", "128x2")
    check_dataset(dest, data, chunks=(128, 2))
    for shape in ("0x2", "1x4", "514x1"):
        convert(binary, source, root / "bad.h5", "--dataset", DATASET, "--chunks", shape, reject=True)
    for invalid in ("", "/", "/run/", "/run//samples"):
        convert(binary, source, root / "bad.h5", "--dataset", invalid, reject=True)


def failures(binary, root):
    source = root / "invalid.hdf5"
    data = np.arange(12, dtype="<i4").reshape(4, 3)
    with h5py.File(source, "w") as file:
        file[DATASET] = data
        file["alt"] = data + 10
        file["vector"] = data.ravel()
        file["soft"] = h5py.SoftLink(DATASET)
        file["external"] = h5py.ExternalLink("unused.h5", DATASET)
        file["bytes"] = np.full(data.shape, b"abc")
        file["endian"] = data.astype(">i4")
        file["units"] = data
        file["units"].attrs["unit"] = "m/s"
        file.create_dataset("external_filter", data=data, chunks=(2, 3), **Blosc())
    dest = root / "rejected.ipc"
    convert(binary, source, dest, reject=True)
    for path in ("/missing", "/run", "/vector", "/bytes", "/endian", "/units",
                 "/soft", "/external", "/external_filter"):
        convert(binary, source, dest, "--dataset", path, reject=True)

    values = pa.array([1] * 8192 + [None], type=pa.int32())
    table = pa.table({COLUMN: pa.FixedSizeListArray.from_arrays(values, 1)})
    inputs = root / "late-null.parquet"
    pq.write_table(table, inputs, row_group_size=8192)
    convert(binary, inputs, root / "null.h5", *SELECT, reject=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/transcolumn"))
    binary = parser.parse_args().binary
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dtype in ("i1", "<i2", "<i4", "<i8", "u1", "<u2", "<u4", "<u8", "<f4", "<f8"):
            roundtrip(binary, root / dtype, dtype)
        roundtrip(binary, root / "chunked", "<i4", chunks=(128, 2), fillvalue=-9999)
        roundtrip(binary, root / "filtered", "<f8", chunks=(128, 2),
                  shuffle=True, compression="gzip", compression_opts=5, fletcher32=True,
                  fillvalue=-3.25)
        independent_table(binary, root)
        failures(binary, root)
        print("HDF5 OK")


if __name__ == "__main__":
    main()

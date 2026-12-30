"""Check NPY ↔ IPC and Parquet with NumPy and PyArrow, optionally measure Linux RSS."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tensor_fixtures import matrix


def convert(binary, source, target, *, reject=False, memory=False):
    args = [binary, "convert", source, target, "--column", "features"]
    if memory:
        # A fresh helper keeps the reference arrays out of the child's peak.
        helper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
        )
        peak = int(subprocess.check_output([sys.executable, "-S", "-c", helper, *args]))
        print(f"{source.suffix} → {target.suffix} {peak} KiB")
    elif reject:
        result = subprocess.run(args, capture_output=True)
        assert result.returncode in (1, 2) and result.stderr and not target.exists(), result
    else:
        subprocess.run(args, check=True)
        before = target.read_bytes()
        assert subprocess.run(args, capture_output=True).returncode != 0
        assert target.read_bytes() == before


def check(binary, root, data, *, version=None, memory=False):
    root.mkdir()
    source = root / "input.npy"
    if version is None:
        np.save(source, data, allow_pickle=False)
    else:
        with source.open("wb") as stream:
            np.lib.format.write_array(stream, data, version=version, allow_pickle=False)
    with source.open("rb") as stream:
        major, minor = np.lib.format.read_magic(stream)
    print(f"{data.dtype.str} {data.shape} NPY {major}.{minor}", flush=True)
    expected = np.load(source, allow_pickle=False)
    before = source.read_bytes()
    for fmt in ("ipc", "parquet"):
        middle = root / f"table.{fmt}"
        convert(binary, source, middle, memory=memory)
        assert source.read_bytes() == before
        table = (pa.ipc.open_file(middle).read_all() if fmt == "ipc"
                 else pq.ParquetFile(middle).read())
        assert table.column_names == ["features"] and len(table) == len(expected)
        field = table.schema.field("features")
        assert pa.types.is_fixed_size_list(field.type) and field.type.list_size == expected.shape[1]
        assert field.type.value_type == pa.from_numpy_dtype(expected.dtype)
        assert field.metadata[b"transcolumn.matrix.order"] == b"C"
        assert field.metadata[b"transcolumn.matrix.byte_order"] == b"little"
        assert int(field.metadata[b"transcolumn.matrix.rows"]) == len(expected)
        col = table["features"]
        assert col.null_count == 0 and all(chunk.values.null_count == 0 for chunk in col.chunks)
        assert b"".join(chunk.values.to_numpy().tobytes() for chunk in col.chunks) == expected.tobytes()

        output = root / f"from-{fmt}.npy"
        convert(binary, middle, output, memory=memory)
        actual = np.load(output, allow_pickle=False)
        assert actual.flags.c_contiguous and actual.shape == expected.shape
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()


def export(binary, root):
    # Independent batch boundaries and no TransColumn field metadata.
    data = np.arange(8193 * 3, dtype="<i4").reshape(-1, 3)
    features = pa.FixedSizeListArray.from_arrays(pa.array(data.ravel()), 3)
    table = pa.table({"extra": pa.nulls(len(data), pa.int64()), "features": features})
    for fmt in ("ipc", "parquet"):
        source = root / f"plain.{fmt}"
        if fmt == "ipc":
            with pa.ipc.new_file(source, table.schema) as writer:
                writer.write_table(table, max_chunksize=2049)
        else:
            pq.write_table(table, source, row_group_size=2049)
        output = root / f"plain-{fmt}.npy"
        convert(binary, source, output)
        actual = np.load(output, allow_pickle=False)
        assert actual.dtype == data.dtype and actual.shape == data.shape
        assert actual.tobytes() == data.tobytes()


def failures(binary, root):
    source = root / "bad.npy"
    for data in (np.asfortranarray(matrix()), matrix().astype(">f4"), np.arange(3)):
        np.save(source, data, allow_pickle=False)
        convert(binary, source, root / "rejected.ipc", reject=True)

    # Reject an object descriptor without ever serializing a Python object.
    np.save(source, matrix(), allow_pickle=False)
    good = source.read_bytes()
    assert b"<f4" in good
    for invalid in (good[:9], good[:-1], good + b"!", good.replace(b"'<f4'", b"'|O' "),
                    good.replace(b"shape", b"other"), good.replace(b"(2, 3)", b"(-2,3)")):
        source.write_bytes(invalid)
        convert(binary, source, root / "rejected.parquet", reject=True)

    # A null appears only after a complete output batch would have been written.
    values = pa.array([3] * 8192 + [None], type=pa.int32())
    table = pa.table({"features": pa.FixedSizeListArray.from_arrays(values, 1)})
    for fmt in ("ipc", "parquet"):
        src = root / f"with-null.{fmt}"
        if fmt == "ipc":
            with pa.ipc.new_file(src, table.schema) as writer:
                writer.write_table(table, max_chunksize=8192)
        else:
            pq.write_table(table, src, row_group_size=8192)
        convert(binary, src, root / "rejected.npy", reject=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/transcolumn"))
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for major in (1, 2, 3):
            check(args.binary, root / f"v{major}", matrix(), version=(major, 0))
        for dtype in ("i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"):
            data = (np.arange(8193 * 3) % 127 - 63).astype(dtype).reshape(-1, 3)
            check(args.binary, root / dtype, data)
        for shape in ((0, 3), (4, 0), (0, 0)):
            check(args.binary, root / str(shape), np.empty(shape, dtype="<f4"))
        export(args.binary, root)
        failures(args.binary, root)
        if args.memory:
            for n in (32768, 262144):
                data = np.arange(n * 32, dtype="<f4").reshape(n, 32)
                check(args.binary, root / str(n), data, memory=True)
        print("NPY OK")


if __name__ == "__main__":
    main()

"""Check one named matrix against safetensors, NumPy and PyArrow on Linux."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.numpy import load_file, save_file


SOURCE = 'слой."W"'
TARGET = "selected"


def convert(binary, src, dst, measure):
    name = SOURCE if src.suffix == ".safetensors" else TARGET
    args = [binary, "convert", src, dst, "--from", src.suffix[1:], "--to", dst.suffix[1:],
            "--tensor", name, "--column", "features"]
    if measure:
        # Avoid inheriting the memory peak from building the reference table.
        helper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
        )
        rss = subprocess.check_output([sys.executable, "-S", "-c", helper, *args])
        print(f"{src.suffix[1:]} → {dst.suffix[1:]}: {int(rss)} KiB")
    else:
        subprocess.run(args, check=True)
        before = dst.read_bytes()
        assert subprocess.run(args, capture_output=True).returncode != 0
        assert dst.read_bytes() == before


def check_tensor(path, data):
    tensors = load_file(path)
    assert list(tensors) == [TARGET]
    actual = tensors[TARGET]
    assert actual.dtype == data.dtype and actual.shape == data.shape
    assert actual.tobytes() == data.tobytes()


def check(binary, root, data, measure=False):
    rows, width = data.shape
    print(f"{data.dtype} {rows} × {width}", flush=True)
    root.mkdir()
    src = root / "input.safetensors"
    save_file({SOURCE: data, "aux": np.array([1, 2], dtype=np.int64)}, src, metadata={"a": "b"})
    original = src.read_bytes()
    for fmt in ("ipc", "parquet"):
        middle = root / f"matrix.{fmt}"
        convert(binary, src, middle, measure)
        assert src.read_bytes() == original
        table = (pa.ipc.open_file(middle).read_all() if fmt == "ipc"
                 else pq.ParquetFile(middle).read())
        assert table.column_names == ["features"] and len(table) == rows
        column = table.column("features")
        assert pa.types.is_fixed_size_list(column.type) and column.type.list_size == width
        assert column.type.value_type == pa.from_numpy_dtype(data.dtype)
        assert column.null_count == 0
        assert all(chunk.values.null_count == 0 for chunk in column.chunks)
        assert b"".join(chunk.values.to_numpy().tobytes() for chunk in column.chunks) == data.tobytes()
        dest = root / f"{fmt}.safetensors"
        convert(binary, middle, dest, measure)
        check_tensor(dest, data)
        if measure:
            continue

        # A foreign file with an additional column and no TransColumn metadata.
        plain = root / f"plain.{fmt}"
        values = pa.array(data.ravel())
        lists = pa.Array.from_buffers(pa.list_(values.type, width), rows, [None], children=[values])
        other = pa.table({"id": np.arange(rows), "features": lists})
        if fmt == "ipc":
            with pa.ipc.new_file(plain, other.schema) as writer:
                writer.write_table(other, max_chunksize=2049)
        else:
            pq.write_table(other, plain, row_group_size=2049)
        dest = root / f"plain-{fmt}.safetensors"
        if fmt == "parquet" and rows and not width:
            # PyArrow 27 writes a list of length one here and rejects its own file.
            # The valid zero-width Parquet produced above must still round-trip.
            try:
                pq.ParquetFile(plain).read()
            except pa.ArrowInvalid as error:
                assert "size=0" in str(error)
                result = subprocess.run([binary, "convert", plain, dest, "--from", fmt,
                                         "--to", "safetensors", "--tensor", "features"],
                                        capture_output=True)
                assert result.returncode != 0 and not dest.exists()
                continue
        convert(binary, plain, dest, False)
        check_tensor(dest, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/transcolumn"))
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dtype in ("i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"):
            data = np.arange(-15, 15).astype(dtype).reshape(10, 3)
            if data.dtype.kind == "f":
                data[0] = [-0.0, np.nan, np.inf]
            check(args.binary, root / dtype, data)
        for n, w in ((0, 3), (5, 0), (0, 0), (16385, 3)):
            check(args.binary, root / f"{n}-{w}", np.arange(n * w, dtype="f4").reshape(n, w))
        if args.memory:
            for n in (32768, 262144):
                check(args.binary, root / str(n), np.arange(n * 32, dtype="f4").reshape(n, 32), True)


if __name__ == "__main__":
    main()

"""Verify standalone Lance 2.2 conversions with pylance 15 and PyArrow."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from lance.file import LanceFileReader, LanceFileWriter
import pyarrow as pa
import pyarrow.parquet as pq


FIXTURE = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures/lance-table.lance"
SCHEMA = pa.schema([
    pa.field("id", pa.int32(), False),
    pa.field("x", pa.float64()),
    pa.field("s", pa.string()),
    pa.field("raw", pa.binary()),
    pa.field("missing", pa.int64()),
    pa.field("tag", pa.uint8(), False),
])


def table(count):
    return pa.Table.from_pylist([
        {"id": i, "x": None if i % 6 == 0 else -i * 0.125,
         "s": (None, "", f"Ж🌏{i}\0")[i % 3],
         "raw": (b"", None, b"\xff\x00" + i.to_bytes(4, "little"))[i % 3],
         "missing": None, "tag": 254}
        for i in range(count)
    ], schema=SCHEMA)


def lance(path, data, batch_size):
    with LanceFileWriter(str(path), SCHEMA, version="2.2", data_cache_bytes=1) as writer:
        for batch in data.to_batches(max_chunksize=batch_size):
            writer.write_batch(batch)


def read(path):
    if path.suffix == ".lance":
        reader = LanceFileReader(str(path))
        assert (reader.metadata().major_version, reader.metadata().minor_version) == (2, 2)
        return reader.read_all().to_table()
    if path.suffix == ".ipc":
        return pa.ipc.open_file(path).read_all()
    return pq.read_table(path)


def convert(binary, source, target, measure=False):
    args = [binary, "convert", source, target,
            "--from", source.suffix[1:], "--to", target.suffix[1:]]
    if measure:
        # Launch the CLI from a fresh Python process without Arrow's high-water mark.
        helper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
        )
        return int(subprocess.check_output([sys.executable, "-S", "-c", helper, *args]))
    before = source.read_bytes()
    subprocess.run(args, check=True)
    result = target.read_bytes()
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert source.read_bytes() == before and target.read_bytes() == result


def check(binary, root, count):
    source = root / "source.lance"
    expected = table(count)
    lance(source, expected, 1025)
    assert read(source).equals(expected, check_metadata=True)
    for fmt in ("ipc", "parquet"):
        middle = root / f"middle.{fmt}"
        convert(binary, source, middle)
        assert read(middle).equals(expected, check_metadata=True)
        # Also exercise independent sources with different batch boundaries.
        plain = root / f"plain.{fmt}"
        if fmt == "ipc":
            with pa.ipc.new_file(plain, SCHEMA) as writer:
                writer.write_table(expected, max_chunksize=2049)
        else:
            pq.write_table(expected, plain, row_group_size=2049)
        for start in (middle, plain):
            output = root / f"{start.stem}-{fmt}.lance"
            convert(binary, start, output)
            assert read(output).equals(expected, check_metadata=True)
        print(f"Lance 2.2 ↔ {fmt}, {count} rows OK")


def packed(binary, root):
    # pylance packs the validity levels of the 1024-row page inline and
    # the Float32 values of the 4096-row page as unsigned IEEE 754 bits.
    for n in (1024, 4096):
        values = [None if i % 9 == 0 else (i * 7) % 63 for i in range(n)]
        expected = pa.table({"x": pa.array(values, pa.float32())})
        source = root / f"packed-{n}.lance"
        with LanceFileWriter(str(source), expected.schema, version="2.2") as writer:
            writer.write_batch(expected.to_batches()[0])
        page = LanceFileReader(str(source)).metadata().columns[0].pages[0]
        assert "InlineBitpacking" in page.encoding
        middle = root / f"packed-{n}.ipc"
        convert(binary, source, middle)
        assert read(middle).equals(expected, check_metadata=True)


def memory(binary, root, count):
    source = root / "source.lance"
    lance(source, table(count), 1024)
    for fmt in ("ipc", "parquet"):
        middle = root / f"middle.{fmt}"
        output = root / f"from-{fmt}.lance"
        forward = convert(binary, source, middle, measure=True)
        reverse = convert(binary, middle, output, measure=True)
        print(f"{count} rows, Lance → {fmt} {forward} KiB, {fmt} → Lance {reverse} KiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/transcolumn")
    parser.add_argument("--memory", action="store_true", help="measure Linux peak RSS in KiB")
    args = parser.parse_args()
    # The Rust fixture was written by lance(FIXTURE, table(1025), 1025).
    assert read(FIXTURE).equals(table(1025), check_metadata=True)
    with TemporaryDirectory() as tmp:
        packed(args.binary, Path(tmp))
    for n in (0, 1025 * 8 + 15):
        with TemporaryDirectory() as tmp:
            check(args.binary, Path(tmp), n)
    if args.memory:
        for n in (32768, 262144):
            with TemporaryDirectory() as tmp:
                memory(args.binary, Path(tmp), n)

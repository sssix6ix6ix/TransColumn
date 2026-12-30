"""Check Avro OCF conversions with fastavro and PyArrow, optionally measure Linux RSS."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fastavro
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq


SCHEMA = {
    "type": "record",
    "name": "demo.Measurement",
    "fields": [
        {"name": "i", "type": "int"},
        {"name": "n", "type": "long"},
        {"name": "f", "type": "float"},
        {"name": "x", "type": "double"},
        {"name": "flag", "type": "boolean"},
        {"name": "s", "type": ["null", "string"], "default": None},
        {"name": "raw", "type": ["bytes", "null"]},
    ],
}
ARROW = pa.schema([
    pa.field("i", pa.int32(), False),
    pa.field("n", pa.int64(), False),
    pa.field("f", pa.float32(), False),
    pa.field("x", pa.float64(), False),
    pa.field("flag", pa.bool_(), False),
    pa.field("s", pa.string()),
    pa.field("raw", pa.binary()),
])


def rows(count):
    for i in range(count):
        yield {
            "i": [-(2**31), 2**31 - 1, i][i % 3],
            "n": [2**63 - 1, -(2**63), -i][i % 3],
            "f": [-0.25, 0.0, 64.5][i % 3],
            "x": [1e300, 5e-324, -1.25][i % 3],
            "flag": bool(i % 2),
            "s": [None, "", "Ж🌏\0"][i % 3],
            "raw": [b"", None, b"\0\xff"][i % 3],
        }


def convert(binary, source, target, measure=False):
    args = [binary, "convert", source, target, "--from", source.suffix[1:], "--to", target.suffix[1:]]
    if measure:
        # Start a small, fresh parent per conversion so the sample excludes
        # previous runs and high-water marks inherited from a PyArrow process.
        helper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
        )
        return int(subprocess.check_output([sys.executable, "-S", "-c", helper, *args]))
    subprocess.run(args, check=True)
    before = target.read_bytes()
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert target.read_bytes() == before


def check(binary, root, count):
    source = root / "source.avro"
    with source.open("wb") as stream:
        fastavro.writer(stream, SCHEMA, rows(count), sync_interval=733)
    with source.open("rb") as stream:
        original = fastavro.reader(stream)
        expected_schema = original.writer_schema
        expected = pa.Table.from_pylist(list(original), schema=ARROW)
    for fmt in ("ipc", "parquet"):
        middle = root / f"middle.{fmt}"
        result = root / f"result-{fmt}.avro"
        convert(binary, source, middle)
        actual = ipc.open_file(middle).read_all() if fmt == "ipc" else pq.read_table(middle)
        assert actual.equals(expected), actual.schema
        convert(binary, middle, result)
        with result.open("rb") as stream:
            records = fastavro.reader(stream)
            assert records.codec == "null"
            assert records.writer_schema == expected_schema
            assert list(records) == list(rows(count))

        # Start with a plain Arrow schema and independent batch boundaries.
        plain = root / f"plain.{fmt}"
        if fmt == "ipc":
            with ipc.new_file(plain, ARROW) as writer:
                writer.write_table(expected, max_chunksize=301)
        else:
            pq.write_table(expected, plain, row_group_size=301)
        generated = root / f"generated-{fmt}.avro"
        convert(binary, plain, generated)
        with generated.open("rb") as stream:
            records = fastavro.reader(stream)
            types = [field["type"] for field in records.writer_schema["fields"]]
            assert types == ["int", "long", "float", "double", "boolean",
                             ["null", "string"], ["null", "bytes"]]
            assert list(records) == list(rows(count))
        print(f"Avro ↔ {fmt}: {count} rows OK")


def memory(binary, root, count):
    source = root / "source.avro"
    with source.open("wb") as stream:
        fastavro.writer(stream, SCHEMA, rows(count), sync_interval=16384)
    for fmt in ("ipc", "parquet"):
        middle = root / f"middle.{fmt}"
        output = root / f"from-{fmt}.avro"
        read = convert(binary, source, middle, measure=True)
        write = convert(binary, middle, output, measure=True)
        print(f"{count} rows, Avro → {fmt}: {read} KiB, {fmt} → Avro: {write} KiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/transcolumn")
    parser.add_argument("--memory", action="store_true", help="measure Linux peak RSS in KiB")
    args = parser.parse_args()
    for n in (0, 16385):
        with TemporaryDirectory() as tmp:
            check(args.binary, Path(tmp), n)
    if args.memory:
        for n in (32768, 262144):
            with TemporaryDirectory() as tmp:
                memory(args.binary, Path(tmp), n)

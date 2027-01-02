"""Check Parquet → IPC with PyArrow 27 and optionally compare two CLI builds on Linux."""

import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

DELTA = "DELTA_LENGTH_BYTE_ARRAY"


def command(binary, source, target):
    return [binary, "convert", source, target, "--from", "parquet", "--to", "ipc", "--timing"]


def check(binary, root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = 17_103
    schema = pa.schema([
        pa.field("id", pa.int32(), nullable=False),
        pa.field("text", pa.string(), metadata={"lang": "ru"}),
        pa.field("plain", pa.string()),
        pa.field("raw", pa.binary()),
        pa.field("required", pa.string(), nullable=False),
        pa.field("empty", pa.binary()),
        pa.field("wide", pa.large_string()),
        pa.field("dictionary", pa.string()),
    ], metadata={"fixture": "delta"})
    table = pa.Table.from_arrays([
        pa.array(range(rows), pa.int32()),
        pa.array([None if i % 11 == 0 else "" if i % 4 == 0 else f"кит🐋{i}" for i in range(rows)]),
        pa.array([f"plain{i % 13}" for i in range(rows)]),
        pa.array([None if i % 7 == 0 else b"" if i % 5 == 0 else bytes([255, 0, i % 256])
                  for i in range(rows)]),
        pa.array(["€" * (i % 9) for i in range(rows)]),
        pa.nulls(rows, pa.binary()),
        pa.array([str(i) for i in range(rows)], pa.large_string()),
        pa.array([str(i % 17) for i in range(rows)]),
    ], schema=schema)
    for version in ["1.0", "2.0"]:
        for compression in ["NONE", "snappy"]:
            source = root / "input.parquet"
            target = root / "output.ipc"
            pq.write_table(table, source, row_group_size=10_003, data_page_size=8192,
                           data_page_version=version, write_page_checksum=True,
                           compression=compression, use_dictionary=["dictionary"],
                           column_encoding={name: DELTA for name in
                                            ("text", "raw", "required", "empty", "wide")})
            meta = pq.ParquetFile(source).metadata
            assert DELTA in meta.row_group(0).column(1).encodings
            assert "PLAIN" in meta.row_group(0).column(2).encodings
            assert "RLE_DICTIONARY" in meta.row_group(0).column(7).encodings
            subprocess.run(command(binary, source, target), check=True, stdout=subprocess.DEVNULL)
            with pa.ipc.open_file(target) as reader:
                assert reader.schema.equals(schema, check_metadata=True)
                offset = 0
                for i in range(reader.num_record_batches):
                    batch = reader.get_batch(i)
                    assert 0 < batch.num_rows <= 8192
                    assert not offset < 10_003 < offset + batch.num_rows
                    offset += batch.num_rows
                assert offset == rows
                actual = reader.read_all()
                assert actual.equals(table, check_metadata=True)
                for expected, result in zip(table.columns, actual.columns):
                    assert expected.is_null().equals(result.is_null())
            target.unlink()
            print(version, compression, "ok")


def benchmark(binary, baseline, source, repeats):
    # Run outside the PyArrow process so the child's peak RSS excludes fixture generation.
    target = source.with_suffix(".ipc")
    samples = {baseline: [], binary: []}
    for i in range(repeats + 1):
        for build in list(samples)[::1 if i % 2 else -1]:
            with subprocess.Popen(command(build, source, target), stdout=subprocess.PIPE) as proc:
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                if proc.returncode:
                    raise RuntimeError(f"{build} exited with {proc.returncode}")
                if i:
                    samples[build].append((float(proc.stdout.read()) * 1000, usage.ru_maxrss))
            target.unlink()
    for build, values in samples.items():
        ms, rss = map(statistics.median, zip(*values))
        print(build.name, f"{ms:.2f} ms", f"{rss:g} KiB")


def compare(args, root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = root / "bench.parquet"
    for version, codec in [("1.0", "NONE"), ("2.0", "snappy")]:
        for size in [8, 512]:
            rows = 65_536
            expected = pa.table({"text": [str(i).zfill(size) for i in range(rows)]})
            pq.write_table(expected, source, row_group_size=8192, data_page_size=8 << 20,
                           data_page_version=version, compression=codec, use_dictionary=False,
                           column_encoding=DELTA)
            print(version, codec, size, f"{rows * size} payload bytes", flush=True)
            for build in (args.baseline, args.binary):
                output = root / "out.ipc"
                subprocess.run(command(build, source, output), check=True, stdout=subprocess.DEVNULL)
                with pa.ipc.open_file(output) as reader:
                    assert reader.read_all().equals(expected, check_metadata=True)
                output.unlink()
            subprocess.run([sys.executable, __file__, args.binary, "--baseline", args.baseline,
                            "--repeats", str(args.repeats), "--measure", source], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        benchmark(args.binary, args.baseline, args.measure, args.repeats)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.binary, Path(tmp))
            if args.baseline:
                compare(args, Path(tmp))

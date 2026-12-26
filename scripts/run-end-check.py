"""Verify joint Arrow/RLE conversion and benchmark against forced Arrow."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx


def convert(binary, source, output, force=False):
    cmd = [binary, source, output]
    if force:
        cmd.append("--arrow")
    lines = subprocess.check_output(cmd, text=True).splitlines()
    return lines[:-1], float(lines[-1].removeprefix("seconds "))


def check(output, expected):
    actual = vx.open(str(output)).scan().to_arrow().read_all()
    # Vortex exports UTF-8 as Arrow string_view. Normalize only that representation.
    schema = pa.schema([f.with_type(pa.string()) if pa.types.is_string_view(f.type) else f
                        for f in actual.schema])
    if not schema.equals(expected.schema):
        raise ValueError(f"schema mismatch: {schema} vs {expected.schema}")
    if not actual.cast(schema).equals(expected):
        raise ValueError("values, order or NULL positions changed")


def probe(binary, root):
    source, output = root / "country.parquet", root / "country.vortex"
    schema = pa.schema([pa.field("country", pa.string(), False),
                        pa.field("note", pa.string()), pa.field("id", pa.int64(), False)])
    n = 4096
    country = ["Russia"] * 2048 + ["China"] * 2048 + ["Japan"] * 2048 + ["A", "B"] * 1024
    note = [None if i % 7 == 0 else str(i) for i in range(2 * n)]
    table = pa.table([country, note, range(2 * n)], schema=schema)
    pq.write_table(table, source, row_group_size=n, compression="snappy", data_page_version="2.0")
    decisions, _ = convert(binary, source, output)
    if decisions != ["0 country RunEnd 2", "0 note Arrow nullable", "0 id Arrow non-UTF8",
                     "1 country Arrow bit-packed", "1 note Arrow nullable", "1 id Arrow non-UTF8"]:
        raise ValueError(decisions)
    check(output, pq.read_table(source))
    print(*decisions, sep="\n", flush=True)
    output.unlink()

    # Keep the original three-run experiment as a regression check.
    values = ["Russia"] * 500000 + ["China"] * 300000 + ["Japan"] * 200000
    single = pa.table([values], schema=pa.schema([schema.field(0)]))
    pq.write_table(single, source, max_rows_per_page=1000000, data_page_size=16 << 20)
    decisions, _ = convert(binary, source, output)
    if decisions != ["0 country RunEnd 3"]:
        raise ValueError(decisions)
    check(output, single)
    output.unlink()

    # Force dictionary overflow, followed by PLAIN data pages.
    pq.write_table(table.select(["country"]).set_column(
        0, schema.field(0), pa.array([str(i) for i in range(2 * n)])),
        source, dictionary_pagesize_limit=128, write_batch_size=64)
    decisions, _ = convert(binary, source, output)
    if decisions != ["0 country Arrow PLAIN"]:
        raise ValueError(decisions)
    check(output, pq.read_table(source))
    output.unlink()


def benchmark(binary, root, runs):
    source, output = root / "bench.parquet", root / "bench.vortex"
    schema = pa.schema([pa.field("country", pa.string(), False)])
    n = 65536
    for length in (16, 256, 4096):
        base = (["Russia"] * length + ["China"] * length) * (n // (2 * length))
        for fallback in (0, 2, 4):
            with pq.ParquetWriter(source, schema, compression="snappy",
                                  max_rows_per_page=n) as writer:
                for g in range(4):
                    values = base[:-128] + ["Russia", "China"] * 64 if g < fallback else base
                    writer.write_table(pa.table([values], schema=schema))
            expected = pq.read_table(source)
            samples = {"auto": [], "arrow": []}
            for i in range(runs + 1):
                for mode in list(samples)[::(-1 if i % 2 else 1)]:
                    decisions, elapsed = convert(binary, source, output, mode == "arrow")
                    if mode == "auto" and sum("Arrow" in d for d in decisions) != fallback:
                        raise ValueError(decisions)
                    check(output, expected)
                    if i:
                        samples[mode].append(elapsed)
                    output.unlink()
            medians = {k: statistics.median(v) for k, v in samples.items()}
            print(json.dumps(dict(rows=n*4, run_length=length, fallback_share=fallback/4,
                                  seconds=samples, median=medians,
                                  speedup=medians["arrow"]/medians["auto"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=0)
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("negative runs")
    cmd = ["cargo", "build", "--locked", "--example", "run_end", "--message-format=json"]
    if args.runs:
        cmd.append("--release")
    events = map(json.loads, subprocess.check_output(cmd, text=True).splitlines())
    binary = next(e["executable"] for e in events if e.get("executable")
                  and e["target"]["name"] == "run_end")
    with tempfile.TemporaryDirectory() as directory:
        probe(binary, Path(directory))
        if args.runs:
            benchmark(binary, Path(directory), args.runs)

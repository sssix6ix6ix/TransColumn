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

from parquet_fixtures import generate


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
    for name, case in generate(root).items():
        output = root / f"{name}.vortex"
        decisions, _ = convert(binary, root / f"{name}.parquet", output)
        if decisions != case["decisions"]:
            raise ValueError(f"{name}: expected {case['decisions']}, got {decisions}")
        with pa.ipc.open_file(root / f"{name}.arrow") as reference:
            check(output, reference.read_all())
        print(name, *decisions, sep="\n", flush=True)


def benchmark(binary, root, runs):
    source, output = root / "bench.parquet", root / "bench.vortex"
    schema = pa.schema([pa.field("country", pa.string(), False)])
    n = 65536
    for length in (16, 256, 4096):
        base = (["Russia"] * length + ["China"] * length) * (n // (2 * length))
        for mixed in (0, 2, 4):
            with pq.ParquetWriter(source, schema, compression="snappy",
                                  max_rows_per_page=n) as writer:
                for g in range(4):
                    values = base[:-128] + ["Russia", "China"] * 64 if g < mixed else base
                    writer.write_table(pa.table([values], schema=schema))
            expected = pq.read_table(source)
            samples = {"auto": [], "arrow": []}
            for i in range(runs + 1):
                for mode in list(samples)[::(-1 if i % 2 else 1)]:
                    decisions, elapsed = convert(binary, source, output, mode == "arrow")
                    if mode == "auto" and decisions != [
                        f"{g} country DictArray mixed RLE/bit-packed" if g < mixed
                        else f"{g} country RunEnd {n // length}" for g in range(4)
                    ]:
                        raise ValueError(decisions)
                    check(output, expected)
                    if i:
                        samples[mode].append(elapsed)
                    output.unlink()
            medians = {k: statistics.median(v) for k, v in samples.items()}
            print(json.dumps(dict(rows=n*4, run_length=length, mixed_share=mixed/4, fallback_share=0,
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

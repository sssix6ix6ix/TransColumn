"""Cross-reader checks and optional end-to-end benchmark on Unix."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from parquet_fixtures import generate, set_cpp_writer

CLI = Path(__file__).resolve().parents[1] / "target/release/transcolumn"


def check(path, expected):
    actual = pq.read_table(path, page_checksum_verification=True)
    if not actual.equals(expected, check_metadata=True):
        raise ValueError(f"PyArrow mismatch: {path}")
    with duckdb.connect(config={"threads": 1}) as db:
        reference = db.from_arrow(expected).to_arrow_table()
        result = db.read_parquet(str(path)).to_arrow_table()
        if not result.equals(reference):
            raise ValueError(f"DuckDB mismatch: {path}")


def groups(path):
    meta = pq.read_metadata(path)
    return [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]


def interoperability(root):
    for writer in ["duckdb", "pyarrow"]:
        directory = root / writer
        directory.mkdir()
        sources = []
        tables = []
        for i in range(2):
            path = directory / f"{i}.parquet"
            with duckdb.connect(config={"threads": 1}) as db:
                data = db.sql(f"""
                    select i, if(i%7=0,null,'Москва 🚂 ' || (i%13)) as city,
                        if(i%9=0,null,if(i%3=0,[],[i,null,i+1])) as items,
                        if(i%5=0,null,{{'key':i,'s':if(i%2=0,null,'text')}}) as obj
                    from range({i*25000},{(i+1)*25000}) t(i)
                """)
                if writer == "duckdb":
                    data.write_parquet(str(path), compression="snappy", row_group_size=8192)
                else:
                    table = data.to_arrow_table().replace_schema_metadata(
                        {b"custom": b"\x00\xff", b"\xfe": b"binary key"})
                    pq.write_table(table, path, compression="snappy",
                                   row_group_size=8192, data_page_version="2.0",
                                   write_page_index=True, write_page_checksum=True)
            sources.append(path)
            tables.append(pq.read_table(path))
            for codec in ["snappy", "zstd", "lz4-raw", "uncompressed"]:
                out = root / f"{writer}-{i}-{codec}.parquet"
                subprocess.run([CLI, "convert", path, out, "--compression", codec], check=True)
                check(out, tables[-1])
                if groups(out) != groups(path):
                    raise ValueError("convert changed group boundaries")

        merged = root / f"{writer}-merged.parquet"
        subprocess.run([CLI, "merge", *sources, "-o", merged], check=True)
        check(merged, pa.concat_tables(tables))
        subprocess.run([CLI, "compact", directory, "--target-file-size", "200KB"], check=True)
        parts = sorted((directory / "compacted").glob("*.parquet"))
        sizes = [n for path in sources for n in groups(path)]
        if len(parts) < 2 or groups(merged) != sizes or [n for p in parts for n in groups(p)] != sizes:
            raise ValueError("unexpected group partition")
        offset = 0
        for part in parts:
            count = sum(groups(part))
            check(part, pa.concat_tables(tables).slice(offset, count))
            offset += count
        print(writer, "OK", len(sizes), "groups,", len(parts), "parts", flush=True)


def check_legacy_writer(root, version=None, legacy="version 1.5.1"):
    directory = root / "writer-versions"
    directory.mkdir(parents=True)
    old, new = directory / "a.parquet", directory / "b.parquet"
    # This pair of raw INT32s is also a valid Snappy stream of length eight.
    values = [42, 43] if version is None else [33623048, 67175427]
    table = pa.table({"id": pa.array(values, type=pa.int32())})
    for path, page_version in [(old, "1.0"), (new, "2.0")]:
        pq.write_table(table, path, compression="snappy", store_schema=False,
                       data_page_version=page_version, use_dictionary=version is None)
    set_cpp_writer(old, legacy)
    if version is not None:
        set_cpp_writer(new, version)
    for path in (old, new):
        check(path, table)
    converted = root / "converted.parquet"
    subprocess.run([CLI, "convert", new, converted, "--compression", "zstd"], check=True)
    check(converted, table)
    for args in [["merge", old, new], ["compact", directory]]:
        out = root / f"mixed-{args[0]}"
        result = subprocess.run([CLI, *args, "-o", out], capture_output=True)
        if result.returncode == 0 or b"incompatible created_by" not in result.stderr or out.exists():
            raise ValueError(f"{args[0]} did not reject incompatible writers: {result.stderr!r}")
    print("legacy writer compatibility OK", version or "current", flush=True)


def vortex_interoperability(root):
    run_end = CLI.parent / "examples/run_end"
    generate(root)
    source = root / "mixed.vortex"
    subprocess.run([run_end, root / "mixed.parquet", source], check=True)
    with pa.ipc.open_file(root / "mixed.arrow") as reference:
        if reference.num_record_batches < 2:
            raise ValueError("expected multiple Vortex blocks")
        expected = reference.read_all()

    output = root / "restored.parquet"
    nested = root / "nested.vortex"
    pq.write_table(pa.table({"items": [[1, 2], None]}), root / "nested.parquet")
    subprocess.run([run_end, root / "nested.parquet", nested, "--arrow"], check=True)
    failure = subprocess.run([CLI, "convert", nested, output, "--compression", "snappy"],
                             capture_output=True, text=True)
    if (failure.returncode != 1 or "flat" not in failure.stderr
            or "items" not in failure.stderr or output.exists()):
        raise ValueError(f"expected a flat schema diagnostic without output: {failure}")

    for codec, stored in [("snappy", "SNAPPY"), ("zstd", "ZSTD"),
                          ("lz4-raw", "LZ4"), ("uncompressed", "UNCOMPRESSED")]:
        result = root / f"restored-{codec}.parquet"
        subprocess.run([CLI, "convert", source, result, "--compression", codec], check=True)
        check(result, expected)
        meta = pq.read_metadata(result)
        if any(meta.row_group(i).column(j).compression != stored
               for i in range(meta.num_row_groups) for j in range(meta.num_columns)):
            raise ValueError(f"unexpected compression for {codec}")
    empty = root / "empty.vortex"
    schema = pa.schema([pa.field("payload", pa.binary())])
    with pq.ParquetWriter(root / "empty.parquet", schema):
        pass
    subprocess.run([run_end, root / "empty.parquet", empty, "--arrow"], check=True)
    subprocess.run([CLI, "convert", empty, output, "--compression", "snappy"], check=True)
    check(output, schema.empty_table())

    before = output.read_bytes()
    collision = subprocess.run([CLI, "convert", source, output, "--compression", "zstd"],
                               capture_output=True, text=True)
    if collision.returncode != 1 or output.read_bytes() != before:
        raise ValueError(f"expected existing destination to be preserved: {collision}")
    print("Vortex OK", expected.num_rows, "rows, four codecs, nested schema rejected, empty file, no overwrite")


def measure(command, output):
    start = time.perf_counter()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter() - start
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        conversion = float(child.stdout.read())
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return dict(seconds=elapsed, conversion_seconds=conversion, peak_rss_bytes=rss, output_bytes=output.stat().st_size)


def benchmark(root, runs, rows):
    source = root / "source.parquet"
    with duckdb.connect(config={"threads": 1}) as db:
        db.sql(f"""select i, if(i%7=0,null,'town-'||(i%1000)) as city,
                   hash(i) as value from range({rows}) t(i)""").write_parquet(
                       str(source), compression="snappy", row_group_size=122880)
    expected = pq.read_table(source)
    output = root / "bench.parquet"
    commands = {
        "transcolumn": [CLI, "convert", source, output, "--compression", "zstd", "--timing"],
        "pyarrow": [sys.executable, "-c", """
import sys, time
import pyarrow.parquet as pq
start = time.perf_counter()
table = pq.ParquetFile(sys.argv[1]).read(use_threads=False)
pq.write_table(table, sys.argv[2], compression='zstd', compression_level=3,
               row_group_size=122880)
print(time.perf_counter() - start)
""", source, output],
    }
    results = {key: [] for key in commands}
    for i in range(runs + 1):
        for key in list(commands)[::(-1 if i % 2 else 1)]:
            sample = measure(commands[key], output)
            if not pq.read_table(output).equals(expected):
                raise ValueError(f"benchmark mismatch: {key}")
            output.unlink()
            if i:
                results[key].append(sample)
    for name, samples in results.items():
        median = {key: statistics.median(s[key] for s in samples) for key in samples[0]}
        print(json.dumps(dict(tool=name, rows=rows, input_bytes=source.stat().st_size,
                              median=median, samples=samples)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vortex", action="store_true", help="also check the run_end Vortex files")
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--rows", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.rows < 1 or args.runs < 0:
        parser.error("expected positive rows and nonnegative runs")
    print(platform.platform(), platform.python_version(), duckdb.__version__, pa.__version__)
    with tempfile.TemporaryDirectory() as tmp:
        for version in [None, "version 2", "version 2.0", "version 2.0.0", "version 2.0.0.1",
                        "(build abc)"]:
            check_legacy_writer(Path(tmp) / str(version), version)
        check_legacy_writer(Path(tmp) / "missing", "version 2.0", legacy="version (build abc)")
        interoperability(Path(tmp))
        if args.vortex:
            vortex_interoperability(Path(tmp))
        if args.runs:
            benchmark(Path(tmp), args.runs, args.rows)

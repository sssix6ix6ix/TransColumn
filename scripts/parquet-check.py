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


def unsupported_vortex_columns(root):
    import vortex as vx

    rank = pa.DictionaryArray.from_arrays(pa.array([2, 0, 2], pa.uint32()),
                                          pa.array(["low", "medium", "high"]), ordered=True)
    for index, (name, dtype, array) in enumerate([
        ("stamp", "Timestamp", pa.array([1, None], pa.timestamp("s", tz="UTC"))),
        ("clock", "Time32", pa.array([1, None], pa.time32("s"))),
        ("date", "Date64", pa.array([86_400_000, None], pa.date64())),
        ("span", "Duration", pa.array([1, None], pa.duration("us"))),
        ("rank", "Dictionary", rank),
    ]):
        source, output = root / f"invalid-{index}.vortex", root / f"invalid-{index}.parquet"
        vx.io.write(pa.table({name: array}), str(source), edition="unstable")
        result = subprocess.run([CLI, "convert", source, output, "--compression", "snappy"],
                                capture_output=True, text=True)
        diagnostic = f"cannot preserve Vortex column {name} of type {dtype}"
        if result.returncode != 1 or diagnostic not in result.stderr or output.exists():
            raise ValueError(f"{name} must be rejected before publication: {result}")


def invalid_vortex_values(root):
    from decimal import Decimal
    import vortex as vx

    def reject(name, table, old, new, diagnostic):
        source, output = root / f"{name}.vortex", root / f"{name}.parquet"
        vx.io.write(table, str(source))
        data = source.read_bytes()
        if old not in data:
            raise ValueError(f"{name}: missing fixture bytes")
        source.write_bytes(data.replace(old, new, 1))
        result = subprocess.run([CLI, "convert", source, output, "--compression", "snappy"],
                                capture_output=True, text=True)
        if result.returncode != 1 or diagnostic not in result.stderr or output.exists():
            raise ValueError(f"{name}: expected rejection without publication: {result}")

    reject("duplicate", pa.table({"fld1": [1, 2, 3], "fld2": [4, 5, 6]}),
           b"fld2", b"fld1", "duplicate Vortex column fld1")
    for dtype, bits in [(pa.decimal128(19), 72), (pa.decimal256(39), 144)]:
        # Force full-width storage. The high bit would be lost in Parquet's
        # shorter fixed-width representation for this declared precision.
        value = 95 * 10 ** (dtype.precision - 2) + 123456789
        prices = pa.array([Decimal(1), Decimal(value), Decimal(-value), None], dtype)
        reject(f"decimal{dtype.precision}", pa.table({"price": prices}),
               value.to_bytes(dtype.byte_width, "little"),
               ((1 << bits) + 1).to_bytes(dtype.byte_width, "little"), "decimal precision")


def zero_width_binary(root):
    import vortex as vx

    source, output = root / "width.vortex", root / "width.parquet"
    for data in ([b"", None, b""], []):
        vx.io.write(pa.table({"zero": pa.array(data, pa.binary(0))}), str(source), edition="preview")
        result = subprocess.run([CLI, "convert", source, output, "--compression", "snappy"],
                                capture_output=True, text=True)
        diagnostic = "cannot preserve Vortex column zero of type FixedSizeBinary(0)"
        if result.returncode != 1 or diagnostic not in result.stderr or output.exists():
            raise ValueError(f"zero-width binary must be rejected before publication: {result}")
        source.unlink()


def compact_vortex(root):
    import vortex as vx

    source, output = root / "compact.vortex", root / "compact.parquet"
    table = pa.table({"data": [("hello world 123456789" * 8 + str(i)).encode() for i in range(8192)]})
    vx.io.VortexWriteOptions.compact().write(table, str(source))
    subprocess.run([CLI, "convert", source, output, "--compression", "snappy"], check=True)
    check(output, table)


def bounded_binary_index(root):
    import vortex as vx

    # A maximum with an all-0xff prefix cannot be rounded up when truncated.
    # After dictionary fallback every page would retain the full maximum.
    source, output = root / "maxima.vortex", root / "maxima.parquet"
    value = b"\xff" * ((1 << 20) + 1)
    table = pa.table({"raw.bytes": [value] * 5, "index": range(5)})
    vx.io.write(table, str(source))
    subprocess.run([CLI, "convert", source, output, "--compression", "zstd"], check=True)
    with pq.ParquetFile(output) as result:
        group = result.metadata.row_group(0)
        if group.column(0).has_column_index or output.stat().st_size >= len(value):
            raise ValueError(f"unbounded binary page statistics: {output.stat().st_size} bytes")
        if not group.column(1).has_column_index or not result.read().equals(table):
            raise ValueError("lost numeric index or changed column data")


def bounded_group_bytes(root):
    import vortex as vx

    # A short first row underestimates the cost of the remainder of the batch.
    # Exceed the dictionary limit before repeating a long binary view.
    values = pa.array([b"x"] + [str(i).encode() + b"_" * 12288 for i in range(128)])
    codes = pa.array(list(range(129)) + [1] * (8192 - 129), pa.int32())
    table = pa.table({"value": pa.DictionaryArray.from_arrays(codes, values)})
    source, output = root / "repeats.vortex", root / "repeats.parquet"
    vx.io.write(table, str(source))
    subprocess.run([CLI, "convert", source, output, "--compression", "uncompressed"], check=True)
    with pq.ParquetFile(output) as result:
        if result.num_row_groups < 2:
            raise ValueError("uncompressed row group was not split by bytes")
        offset = 0
        for batch in result.iter_batches(batch_size=1024):
            expected = values.take(codes.slice(offset, batch.num_rows))
            if not batch.column(0).equals(expected):
                raise ValueError("repeated values changed")
            offset += batch.num_rows
        if offset != len(codes):
            raise ValueError("repeated row count changed")


def vortex_interoperability(root):
    import vortex as vx

    unsupported_vortex_columns(root)
    invalid_vortex_values(root)
    zero_width_binary(root)
    compact_vortex(root)
    bounded_group_bytes(root)
    bounded_binary_index(root)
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
    # The forward run_end experiment accepts only flat, nonempty groups.
    vx.io.write(pa.table({"items": [[1, 2], None]}), str(nested))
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
    vx.io.write(schema.empty_table(), str(empty))
    subprocess.run([CLI, "convert", empty, output, "--compression", "snappy"], check=True)
    check(output, schema.empty_table())

    before = output.read_bytes()
    collision = subprocess.run([CLI, "convert", source, output, "--compression", "zstd"],
                               capture_output=True, text=True)
    if collision.returncode != 1 or output.read_bytes() != before:
        raise ValueError(f"expected existing destination to be preserved: {collision}")
    print("Vortex OK", expected.num_rows, "rows, four codecs, nested schema rejected, empty file, no overwrite")


def measure(command, output, *, conversion_timer=False):
    start = time.perf_counter()
    with subprocess.Popen(command, stdout=subprocess.PIPE if conversion_timer else None) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter() - start
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        sample = dict(seconds=elapsed, cpu_seconds=usage.ru_utime + usage.ru_stime,
                      peak_rss_bytes=rss, output_bytes=output.stat().st_size)
        if conversion_timer:
            sample["conversion_seconds"] = float(child.stdout.read())
        return sample


# Run both PyArrow paths in fresh processes so wait4 measures each separately.
REWRITE = """
import json
import sys
import time
import pyarrow.parquet as pq

_, source, output, mode, size, options = sys.argv
start = time.perf_counter()
with pq.ParquetFile(source) as reader:
    with pq.ParquetWriter(output, reader.schema_arrow, **json.loads(options)) as writer:
        if mode == "stream":
            for batch in reader.iter_batches(batch_size=int(size), use_threads=False):
                writer.write_batch(batch)
        else:
            writer.write_table(reader.read(use_threads=False), row_group_size=int(size))
print(time.perf_counter() - start)
"""


def encodings(path, codec):
    meta = pq.read_metadata(path)
    result = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for j in range(group.num_columns):
            column = group.column(j)
            if column.compression != codec:
                raise ValueError(f"{path}: expected {codec} in group {i}, column {j}")
            result.append((i, column.path_in_schema, column.encodings, column.has_dictionary_page))
    return result


def benchmark(root, runs, rows):
    with duckdb.connect(config={"threads": 1}) as db:
        data = db.sql(f"""select i, if(i%7=0,null,'town-'||(i%1000)) as city,
                          hash(i) as value from range({rows}) t(i)""").to_arrow_table()
    for version in ["1.0", "2.0"]:
        for dictionary in [False, True]:
            benchmark_case(root, runs, data, version, dictionary)


def benchmark_case(root, runs, data, version, dictionary):
    source = root / "source.parquet"
    group_size = 122880
    options = dict(data_page_version=version, use_dictionary=["city"] if dictionary else False)
    pq.write_table(data, source, compression="snappy", row_group_size=group_size, **options)
    check(source, data)
    source_groups = groups(source)
    original = encodings(source, "SNAPPY")
    for group, column, _, has_dictionary in original:
        if has_dictionary != (dictionary and column == "city"):
            raise ValueError(f"unexpected dictionary in group {group}, column {column}")

    output = root / "bench.parquet"
    target = dict(compression="zstd", compression_level=3, **options)
    rewrite = [sys.executable, "-c", REWRITE, source, output]
    settings = [str(group_size), json.dumps(target)]
    commands = {
        "transcolumn": [CLI, "convert", source, output, "--compression", target["compression"], "--timing"],
        "pyarrow": [*rewrite, "full", *settings],
        "pyarrow_stream": [*rewrite, "stream", *settings],
    }
    results = {key: [] for key in commands}
    for i in range(runs + 1):
        for key in list(commands)[::(-1 if i % 2 else 1)]:
            sample = measure(commands[key], output, conversion_timer=True)
            check(output, data)
            if groups(output) != source_groups:
                raise ValueError(f"changed row groups: {key}")
            actual = encodings(output, "ZSTD")
            if key == "transcolumn" and actual != original:
                raise ValueError("TransColumn changed column encodings or dictionary pages")
            output.unlink()
            if i:
                results[key].append(sample)
    report(results, rows=data.num_rows, input_bytes=source.stat().st_size,
           data_page_version=version, dictionary=dictionary,
           row_group_size=group_size, compression=target["compression"],
           compression_level=target["compression_level"])


def report(results, **details):
    for name, samples in results.items():
        median = {key: statistics.median(s[key] for s in samples) for key in samples[0]}
        print(json.dumps(dict(tool=name, **details, median=median, samples=samples)), flush=True)


def check_groups(path, group_rows, expected):
    meta = pq.read_metadata(path)
    if meta.num_rows != len(expected):
        raise ValueError(f"unexpected row count: {path}")
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        if group.num_rows != group_rows:
            raise ValueError(f"unexpected group boundaries: {path}")
        if any(group.column(j).compression != "SNAPPY" for j in range(group.num_columns)):
            raise ValueError(f"unexpected codec: {path}")
    if not pq.read_table(path).equals(expected):
        raise ValueError(f"unexpected schema, values or row order: {path}")


def check_rewrite_failure(root):
    source, damaged, output = (root / name for name in ("valid.parquet", "bad.parquet", "retry.parquet"))
    table = pa.table({"id": [1, None, 3]})
    pq.write_table(table, source, use_dictionary=False)
    offset = pq.read_metadata(source).row_group(0).column(0).data_page_offset
    raw = bytearray(source.read_bytes())
    raw[offset] = 0  # End the Thrift page header before its required fields.
    damaged.write_bytes(raw)
    command = [CLI.parent / "examples/parquet_rewrite", output, source]
    failure = subprocess.run([*command, damaged], capture_output=True)
    if failure.returncode == 0 or output.exists():
        raise ValueError(f"damaged second input left a result or passed: {failure}")
    subprocess.run([*command, source], check=True)
    if not pq.read_table(output).equals(pa.concat_tables([table, table])):
        raise ValueError("invalid result after retry")
    before = output.read_bytes()
    if subprocess.run(command, capture_output=True).returncode == 0 or output.read_bytes() != before:
        raise ValueError("rewrite replaced an existing file")
    print("parquet-rs damaged second input, retry and no overwrite OK", flush=True)


def benchmark_groups(root, runs, group_rows):
    directory = root / str(group_rows)
    directory.mkdir()
    sources = [directory / f"{i}.parquet" for i in range(4)]
    rows_per_file = 262144
    with duckdb.connect(config={"threads": 1}) as db:
        data = db.sql(f"""
            select i, if(i%7=0,null,i%1000) as category, (hash(i) >> 1)::BIGINT as payload
            from range({rows_per_file * len(sources)}) t(i)
        """).to_arrow_table()
    for i, source in enumerate(sources):
        table = data.slice(i * rows_per_file, rows_per_file)
        pq.write_table(table, source, compression="snappy", row_group_size=group_rows)
        check_groups(source, group_rows, table)

    output = root / "merged.parquet"
    parts = root / "parts"
    commands = {
        "merge": [CLI, "merge", *sources, "-o", output],
        "compact": [CLI, "compact", directory, "-o", parts, "--target-file-size", "512MB"],
        "duckdb": [sys.executable, "-c", """
import sys
import duckdb
with duckdb.connect(config={"threads": 1}) as db:
    db.read_parquet(sys.argv[3:]).write_parquet(
        sys.argv[1], compression="snappy", row_group_size=int(sys.argv[2]))
""", output, str(group_rows), *sources],
        "parquet-rs": [CLI.parent / "examples/parquet_rewrite", output, *sources],
    }
    results = {key: [] for key in commands}
    order = list(commands)
    for i in range(runs + 1):
        for key in order:
            path = parts / "part-00000.parquet" if key == "compact" else output
            sample = measure(commands[key], path)
            check_groups(path, group_rows, data)
            path.unlink()
            if key == "compact":
                parts.rmdir()
            if i:
                results[key].append(sample)
        order = order[1:] + order[:1]
    report(results, rows=len(data), files=len(sources), group_rows=group_rows,
           codec="snappy", input_bytes=sum(p.stat().st_size for p in sources))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vortex", action="store_true", help="also check the run_end Vortex files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", type=int, default=0)
    mode.add_argument("--group-runs", type=int, default=0, help="benchmark whole row groups")
    parser.add_argument("--rows", type=int, help="convert benchmark rows (default 1000000)")
    args = parser.parse_args()
    if args.group_runs and args.rows is not None:
        parser.error("--group-runs uses a fixed row count")
    if args.rows is None:
        args.rows = 1_000_000
    if args.rows < 1 or min(args.runs, args.group_runs) < 0:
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
        if args.group_runs:
            check_rewrite_failure(Path(tmp))
            for size in (8192, 131072):
                benchmark_groups(Path(tmp), args.group_runs, size)
        if args.runs:
            benchmark(Path(tmp), args.runs, args.rows)

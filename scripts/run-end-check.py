"""Verify Parquet to Vortex conversion and benchmark the physical layouts."""
import argparse
import base64
from datetime import datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx

from arrow_cases import arrow_cases
from packed_cases import packed_cases
from parquet_fixtures import countries, generate, publish, set_cpp_writer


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


def expect_rejection(binary, source, error):
    output = source.with_suffix(".vortex")
    for flags in ([], ["--arrow"]):
        run = subprocess.run([binary, source, output, *flags], capture_output=True, text=True)
        if run.returncode == 0 or error not in run.stderr or output.exists():
            raise ValueError(f"{source.name} {flags}: expected {error}, got {run!r}")


def external_column(binary, root):
    # Both files place equally long chunks at the same offset. Ignoring file_path
    # would silently substitute China for Japan in the second group.
    source = root / "external.parquet"
    other = root / "other.parquet"
    for path, country in [(source, "China"), (other, "Japan")]:
        pq.write_table(pa.Table.from_batches([countries([country] * 100)]), path)
    metadata = pq.read_metadata(source)
    second = pq.read_metadata(other)
    second.set_file_path(other.name)
    metadata.append_row_groups(second)
    sink = pa.BufferOutputStream()
    metadata.write_metadata_file(sink)
    data = source.read_bytes()
    size = int.from_bytes(data[-8:-4], "little")
    source.write_bytes(data[:-8-size] + sink.getvalue().to_pybytes()[4:])
    expect_rejection(binary, source, "external column")


def int96_dates(binary, root):
    dates = pa.table({"date": [datetime(1600, 1, 1), datetime(2500, 1, 1)]})
    source = root / "int96.parquet"
    pq.write_table(dates, source, use_deprecated_int96_timestamps=True, store_schema=False)
    expect_rejection(binary, source, "INT96")


def legacy_v2(binary, root):
    source = root / "legacy-v2.parquet"
    # These bytes are also a Snappy block. Old parquet-cpp readers ignore
    # is_compressed=false and produce two different integers (ARROW-10353).
    table = pa.table({"id": pa.array([33623048, 67175427], type=pa.int32())})
    pq.write_table(table, source, compression="snappy", store_schema=False,
                   data_page_version="2.0", use_dictionary=False)
    set_cpp_writer(source, "version 1.5.1")
    if pq.read_table(source)["id"].to_pylist() != [67305985, 67305985]:
        raise ValueError("fixture does not exercise the legacy V2 workaround")
    expect_rejection(binary, source, "ARROW-10353")


def swapped_columns(binary, root):
    source = root / "swapped.parquet"
    pq.write_table(pa.table({"a": [1], "b": [2]}), source, store_schema=False)
    data = source.read_bytes()
    # Swap the two single-component paths in the column metadata only.
    prefix = bytes.fromhex("19 18 01")
    a, b, temp = (prefix + c for c in (b"a", b"b", b"_"))
    if data.count(a) != 1 or data.count(b) != 1 or temp in data:
        raise ValueError("unexpected column paths")
    source.write_bytes(data.replace(a, temp).replace(b, a).replace(temp, b))
    expect_rejection(binary, source, "does not match schema")


def dictionary_offsets(binary, root):
    source = root / "dictionary-offsets.parquet"
    table = pa.Table.from_batches([countries([s] * 100) for s in ("China", "Italy")])
    pq.write_table(table, source, row_group_size=100, store_schema=False, write_page_checksum=True)
    meta = pq.read_metadata(source)
    first, second = [meta.row_group(i).column(0) for i in range(2)]
    data = source.read_bytes()
    length = int.from_bytes(data[-8:-4], "little")
    footer = data[-8-length:-8]
    # Compact Thrift data_page_offset=120, dictionary_page_offset=89.
    offsets = bytes.fromhex("26 f0 01 26 b2 01")
    if first.total_compressed_size != second.total_compressed_size or footer.count(offsets) != 1:
        raise ValueError("unexpected dictionary geometry")
    # Point to the previous dictionary (offset 4), then move the data start by one.
    for replacement in ("26 f0 01 26 08", "26 f2 01 26 b2 01"):
        changed = footer.replace(offsets, bytes.fromhex(replacement))
        source.write_bytes(data[:-8-length] + changed + len(changed).to_bytes(4, "little") + b"PAR1")
        expect_rejection(binary, source, "first data page offset")


def json_column(binary, root):
    source = root / "json.parquet"
    table = pa.table({"doc": pa.array(['{"a":1}', None], type=pa.json_())})
    for embedded in (False, True):
        pq.write_table(table, source, store_schema=embedded)
        expect_rejection(binary, source, "JSON")


def plain_column(binary, root):
    source, output = root / "plain.parquet", root / "plain.vortex"
    table = pa.Table.from_batches([countries([str(i) for i in range(30000)])])
    pq.write_table(table, source, compression="zstd", use_dictionary=False)
    decisions, _ = convert(binary, source, output)
    if decisions != ["0 country Arrow no dictionary"]:
        raise ValueError(f"expected fallback from metadata, got {decisions}")
    check(output, table)


def overlapping_columns(binary, root):
    source = root / "overlap.parquet"
    schema = pa.schema([pa.field(name, pa.int32(), False) for name in ("a", "b")])
    table = pa.table([[3, 4], [5, 6]], schema=schema)
    pq.write_table(table, source, compression="none", use_dictionary=False,
                   data_page_version="2.0", write_statistics=False, write_page_checksum=True)
    group = pq.read_metadata(source).row_group(0)
    a, b = group.column(0), group.column(1)
    if a.total_compressed_size != b.total_compressed_size or b.data_page_offset >= 64:
        raise ValueError("unexpected chunk sizes")
    data = source.read_bytes()
    # Both offsets fit in one Compact Thrift byte. The CRC of a remains valid.
    marker = bytes([0x26, 2 * b.data_page_offset, 0x49])
    if data.count(marker) != 1:
        raise ValueError("unexpected data page offset")
    source.write_bytes(data.replace(marker, bytes([0x26, 2 * a.data_page_offset, 0x49])))
    expect_rejection(binary, source, "overlapping column chunks")


def v2_counts(binary, root):
    source = root / "v2-counts.parquet"
    table = pa.table({"id": pa.array([4, 5, 6], pa.int32())})
    pq.write_table(table, source, compression="none", use_dictionary=False,
                   data_page_version="2.0", write_statistics=False, write_page_checksum=True)
    data = source.read_bytes()
    # DataPageHeaderV2: three values, no NULLs, three rows. Change only num_rows.
    marker = bytes.fromhex("4c 15 06 15 00 15 06")
    if data.count(marker) != 1:
        raise ValueError("unexpected V2 header")
    source.write_bytes(data.replace(marker, marker[:-1] + bytes([4])))
    expect_rejection(binary, source, "invalid V2 counts")


def write_with_metadata(source, table, entries):
    with pq.ParquetWriter(source, table.schema, store_schema=False,
                          store_decimal_as_integer=True) as writer:
        writer.add_key_value_metadata(entries)
        writer.write_table(table)
    if pq.read_metadata(source).metadata != entries:
        raise ValueError("unexpected footer metadata")


def conflicting_schema(binary, root):
    for name, value, actual, hint in [
        ("zone", 0, pa.timestamp("us"), pa.timestamp("us", tz="America/New_York")),
        ("timestamp", 1_000_000_000, pa.timestamp("ns"), pa.timestamp("us")),
        ("decimal", Decimal("12.34"), pa.decimal128(9, 2), pa.decimal64(9, 0)),
        ("uuid", bytes(range(16)), pa.uuid(), pa.binary(16)),
    ]:
        source = root / f"stale-{name}.parquet"
        table = pa.table({"id": pa.array([value], actual)})
        ipc = pa.schema([("id", hint)]).serialize()
        write_with_metadata(source, table, {b"ARROW:schema": base64.b64encode(ipc)})
        expect_rejection(binary, source, "conflicting Arrow schema")


def temporal_types(binary, root):
    wall = pa.array([0, 5_000_000, None], type=pa.time64("us"))
    table = pa.table({"t": wall, "u": wall})
    check_both_modes(binary, root, "local-time", table)
    source = root / "adjusted-time.parquet"
    pq.write_table(table, source, store_schema=False)
    data = source.read_bytes()
    # Flip only TIME.isAdjustedToUTC for the second field.
    marker = bytes.fromhex("18 01 75 6c 7c 12 1c 2c")
    if data.count(marker) != 1:
        raise ValueError("unexpected TIME annotation")
    source.write_bytes(data.replace(marker, marker.replace(b"\x12", b"\x11")))
    expect_rejection(binary, source, "UTC-adjusted TIME")

    instants = pa.array([0, None], type=pa.timestamp("us", tz="America/New_York"))
    check_both_modes(binary, root, "named-zone", pa.table({"t": instants}), store_schema=True)


def virtual_index(binary, root):
    source = root / "range-index.parquet"
    table = pa.table({"n": [2, 4, 6]})
    index = dict(kind="range", name="id", start=10, stop=16, step=2)
    pandas = {b"pandas": json.dumps({"index_columns": [index]}).encode()}
    embedded = table.schema.with_metadata(pandas).serialize()
    for entries in (pandas, {b"ARROW:schema": base64.b64encode(embedded)}):
        write_with_metadata(source, table, entries)
        expect_rejection(binary, source, "RangeIndex")


def wide_group(binary, root):
    # 512 fields x 128 Arrow batches exceeds one Vortex tree's 65535-buffer limit.
    n = 1 << 20
    pattern = pa.Array.from_buffers(pa.bool_(), n, [None, pa.py_buffer(b"\x55" * (n // 8))])
    schema = pa.schema([pa.field(f"flag{i}", pa.bool_(), False) for i in range(512)])
    check_both_modes(binary, root, "wide", pa.table([pattern] * len(schema), schema=schema))


def huge_count(binary, root):
    source = root / "huge-count.parquet"
    pq.write_table(pa.table({"id": pa.array([42, 43, 44], type=pa.int32())}), source,
                   use_dictionary=False, store_schema=False)
    data = source.read_bytes()
    length = int.from_bytes(data[-8:-4], "little")
    footer = data[-8-length:-8]
    # Set file rows, group rows and column num_values to i64::MAX.
    marker = bytes.fromhex("16 06")
    if footer.count(marker) != 3:
        raise ValueError("unexpected row count fields")
    footer = footer.replace(marker, bytes.fromhex("16 fe ff ff ff ff ff ff ff ff 01"))
    source.write_bytes(data[:-8-length] + footer + len(footer).to_bytes(4, "little") + b"PAR1")
    meta = pq.read_metadata(source)
    group = meta.row_group(0)
    if not meta.num_rows == group.num_rows == group.column(0).num_values == 2**63 - 1:
        raise ValueError("invalid oversized row count fixture")
    expect_rejection(binary, source, "row count mismatch")


def check_both_modes(binary, root, name, table, *, store_schema=False):
    source = root / f"{name}.parquet"
    pq.write_table(table, source, store_schema=store_schema, max_rows_per_page=table.num_rows,
                   store_decimal_as_integer=True)
    for force in (False, True):
        output = root / f"{name}-{force}.vortex"
        convert(binary, source, output, force)
        check(output, table)


def logical_types(binary, root):
    table = pa.table({
        "id": pa.array([bytes(range(16)), None], type=pa.uuid()),
        "date": pa.array([1_000_000_000, None], type=pa.timestamp("ns")),
        "amount": pa.array([Decimal("12.34"), None], type=pa.decimal128(9, 2)),
    })
    for embedded in (False, True):
        check_both_modes(binary, root, f"types-{embedded}", table, store_schema=embedded)


def multiple_batches(binary, root):
    # Exercise full and partial Arrow batches next to a single RunEnd column.
    n = 2 * 8192 + 17
    table = pa.Table.from_batches([countries(["Japan"] * n)])
    table = table.append_column("id", pa.array(range(n)))
    table = table.append_column("note", pa.array([None if i % 3 else str(i) for i in range(n)]))
    check_both_modes(binary, root, "batches", table)


def wrong_count(binary, root):
    source = root / "wrong-count.parquet"
    pq.write_table(pa.table({"id": pa.array([42, 43, 44], type=pa.int32())}), source,
                   compression="snappy", use_dictionary=False, store_schema=False)
    data = source.read_bytes()
    # Compact Thrift path ["id"], codec SNAPPY, num_values=3. Change only the count.
    marker = bytes.fromhex("19 18 02 69 64 15 02 16 06")
    if data.count(marker) != 1:
        raise ValueError("unexpected column metadata")
    source.write_bytes(data.replace(marker, marker[:-1] + bytes([4])))
    meta = pq.read_metadata(source)
    if meta.num_rows != 3 or meta.row_group(0).column(0).num_values != 2:
        raise ValueError("invalid test fixture")
    expect_rejection(binary, source, "inconsistent value count")


def check_publication(root):
    staged, destination = root / "staged", root / "collision"
    staged.mkdir()
    (staged / "ready").touch()
    destination.mkdir()
    before = destination.stat()
    try:
        publish(staged, destination)
    except FileExistsError:
        if before.st_ino != destination.stat().st_ino or any(destination.iterdir()):
            raise ValueError("changed existing directory")
    else:
        raise ValueError("replaced existing directory")
    publish(staged, root / "published")
    if not (root / "published" / "ready").is_file():
        raise ValueError("missing fixture set")


def benchmark(binary, root, runs):
    source, output = root / "bench.parquet", root / "bench.vortex"
    schema = pa.schema([pa.field("country", pa.string(), False)])
    n = 65536
    for length in (16, 256, 4096):
        base = (["Russia"] * length + ["China"] * length) * (n // (2 * length))
        for packed in (0, 2, 4):
            with pq.ParquetWriter(source, schema, compression="snappy",
                                  max_rows_per_page=n) as writer:
                for g in range(4):
                    values = base[:-128] + ["Russia", "China"] * 64 if g < packed else base
                    writer.write_table(pa.table([values], schema=schema))
            expected = pq.read_table(source)
            samples = {"auto": [], "arrow": []}
            for i in range(runs + 1):
                for mode in list(samples)[::(-1 if i % 2 else 1)]:
                    decisions, elapsed = convert(binary, source, output, mode == "arrow")
                    if mode == "auto" and sum("BitPacked" in d for d in decisions) != packed:
                        raise ValueError(decisions)
                    check(output, expected)
                    if i:
                        samples[mode].append(elapsed)
                    output.unlink()
            medians = {k: statistics.median(v) for k, v in samples.items()}
            print(json.dumps(dict(rows=n*4, run_length=length, packed_share=packed/4,
                                  seconds=samples, median=medians,
                                  speedup=medians["arrow"]/medians["auto"])), flush=True)


def measure(command, output, decision=None):
    start = time.perf_counter()
    # Capture only the single-group packed benchmark. Larger logs can fill a pipe.
    with subprocess.Popen(command, stdout=subprocess.PIPE if decision else subprocess.DEVNULL,
                          text=True) as child:
        _, status, usage = os.wait4(child.pid, 0)
        elapsed = time.perf_counter() - start
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        if decision:
            lines = child.stdout.read().splitlines()
            if lines[:-1] != [f"0 country {decision}"]:
                raise ValueError(f"{command}: unexpected path {lines}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return dict(seconds=elapsed, peak_rss_bytes=rss, output_bytes=output.stat().st_size)


def packed_benchmark(binary, baseline, root, runs):
    source, output = root / "countries.parquet", root / "countries.vortex"
    values = ["Russia", "China"] * 500_000
    random.Random(42).shuffle(values)
    table = pa.Table.from_batches([countries(values)])
    pq.write_table(table, source, compression="snappy", max_rows_per_page=len(values))
    expected = pq.read_table(source)
    if not expected.equals(table):
        raise ValueError("benchmark input changed")
    modes = [
        ("packed", [binary, source, output], "BitPacked 1"),
        ("u32", [binary, source, output, "--u32"], "Dict u32"),
        ("baseline", [baseline, source, output], "Arrow bit-packed"),
        ("stock", [binary, source, output, "--stock"], "Arrow forced"),
    ]
    samples = {name: [] for name, *_ in modes}
    for i in range(runs + 1):
        for name, command, decision in modes:
            sample = measure(command, output, decision)
            check(output, expected)
            output.unlink()
            if i:
                samples[name].append(sample)
        modes = modes[1:] + modes[:1]
    for name, results in samples.items():
        median = {key: statistics.median(r[key] for r in results) for key in results[0]}
        print(json.dumps(dict(tool=name, rows=len(values), median=median, samples=results)))
    if max(s["output_bytes"] for s in samples["packed"]) >= min(
            s["output_bytes"] for s in samples["u32"]):
        raise ValueError("packing did not reduce the u32 file")


def compression_benchmark(binary, inspector, root, runs):
    import duckdb

    modes = {"auto": [], "flat": ["--arrow"], "stock": ["--stock"]}
    cases = {
        "table": "i, if(i%7=0,null,'town-'||(i%1000)) as city, hash(i) as value",
        "compact": "(hash(i)%2 = 0) as flag",
        "hash": "hash(i) as value",
    }
    output = root / "measured.vortex"
    for case, columns in cases.items():
        source = root / f"measured-{case}.parquet"
        with duckdb.connect(config={"threads": 1}) as db:
            relation = db.sql(f"select {columns} from range(1000000) t(i)")
            relation.write_parquet(str(source), compression="snappy", row_group_size=122880)
            expected = relation.to_arrow_table()
        if not pq.read_table(source).equals(expected):
            raise ValueError(f"{case}: input differs from DuckDB")
        samples = {mode: [] for mode in modes}
        order = list(modes)
        for iteration in range(runs + 1):
            for mode in order:
                result = measure([binary, source, output, *modes[mode]], output)
                check(output, expected)
                sizes = json.loads(subprocess.check_output([inspector, output]))
                if set(sizes) != set(expected.column_names) or sum(sizes.values()) > result["output_bytes"]:
                    raise ValueError(f"{case}: invalid segment sizes {sizes}")
                result.update({f"{name}_bytes": size for name, size in sizes.items()})
                if iteration:
                    samples[mode].append(result)
                output.unlink()
            order = order[1:] + order[:1]
        for mode, results in samples.items():
            median = {key: statistics.median(r[key] for r in results) for key in results[0]}
            print(json.dumps(dict(case=case, mode=mode, median=median, samples=results)), flush=True)
        if case == "table" and max(r["output_bytes"] for r in samples["auto"]) >= min(
                r["output_bytes"] for r in samples["flat"]):
            raise ValueError("adaptive compression did not reduce the flat file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="check an already built run_end executable without Cargo")
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--compression", action="store_true", help="benchmark Arrow compression")
    parser.add_argument("--baseline", type=Path, help="benchmark against a pre-CFF-100 run_end binary")
    args = parser.parse_args()
    if args.compression and (args.baseline or not args.runs):
        parser.error("--compression requires --runs and excludes --baseline")
    if args.baseline and not args.runs:
        parser.error("--baseline requires --runs")
    if args.runs < 0:
        parser.error("negative runs")
    if args.binary is not None:
        if args.runs:
            parser.error("--binary is only for verification without --runs")
        binary = args.binary.resolve(strict=True)
    else:
        cmd = ["cargo", "build", "--locked", "--features", "vortex", "--example", "run_end", "--message-format=json"]
        if args.runs:
            cmd.append("--release")
        if args.compression:
            cmd.extend(["--example", "vortex_bytes"])
        events = map(json.loads, subprocess.check_output(cmd, text=True).splitlines())
        binaries = {e["target"]["name"]: e["executable"] for e in events if e.get("executable")}
        binary = binaries["run_end"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        probe(binary, root)
        packed_cases(binary, root, check)
        arrow_cases(binary, root, check)
        external_column(binary, root)
        int96_dates(binary, root)
        legacy_v2(binary, root)
        swapped_columns(binary, root)
        dictionary_offsets(binary, root)
        json_column(binary, root)
        plain_column(binary, root)
        overlapping_columns(binary, root)
        v2_counts(binary, root)
        conflicting_schema(binary, root)
        temporal_types(binary, root)
        virtual_index(binary, root)
        wide_group(binary, root)
        huge_count(binary, root)
        logical_types(binary, root)
        multiple_batches(binary, root)
        wrong_count(binary, root)
        check_publication(root)
        if args.compression:
            compression_benchmark(binary, binaries["vortex_bytes"], root, args.runs)
        elif args.baseline:
            packed_benchmark(binary, args.baseline, root, args.runs)
        elif args.runs:
            benchmark(binary, root, args.runs)

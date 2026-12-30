"""Cross-reader checks and optional end-to-end benchmark on Unix."""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from ipaddress import ip_interface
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
import pyarrow.orc as orc
import pyarrow.parquet as pq

from geo_fixtures import check_geo
from nested_fixtures import check_nested, read_enum
from parquet_fixtures import generate, set_cpp_writer
from sparse_fixtures import check_sparse
from tensor_fixtures import check_tensors

CLI = Path(__file__).resolve().parents[1] / "target/release/transcolumn"
# PyArrow calls Parquet LZ4_RAW "LZ4" and writes UNCOMPRESSED as "NONE".
CODECS = {"uncompressed": "UNCOMPRESSED", "snappy": "SNAPPY", "zstd": "ZSTD",
          "lz4-raw": "LZ4", "gzip": "GZIP", "brotli": "BROTLI"}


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


def check_pg_copy(root):
    fixtures = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures"
    out = root / "copy.parquet"
    subprocess.run([CLI, "pg-copy-to-parquet", fixtures / "pg_copy.bin", out,
                    "--schema", "id:INTEGER,city:TEXT,data:BYTEA", "--batch-size", "2"],
                   check=True)
    check(out, pa.table({
        "id": pa.array([42, -7, None], type=pa.int32()),
        "city": ["Привет", "", None],
        "data": [b"\x00\xff", None, b""],
    }))

    out = root / "copy-fixed.parquet"
    with (fixtures / "pg_copy_fixed.bin").open("rb") as source:
        subprocess.run([CLI, "pg-copy-to-parquet", "-", out, "--batch-size", "3",
                        "--schema", "n:INTEGER,big:BIGINT,flag:BOOLEAN,id:UUID"],
                       stdin=source, check=True)
    # Match the PostgreSQL values in pg_copy_fixed.sql, including UUID byte order.
    check(out, pa.table({
        "n": pa.array([-(2**31), 2**31 - 1, -2, None, -4, -5, -6, -7, -8, -9], type=pa.int32()),
        "big": [2**63 - 1, -(2**63)] + [None if i == 4 else 2**32 + i for i in range(2, 10)],
        "flag": [None if i in (2, 9) else i % 2 == 0 for i in range(10)],
        "id": pa.array([bytes.fromhex("00112233445566778899aabbccddeeff")] +
                       [None if i == 5 else i.to_bytes(16, "big") for i in range(1, 10)],
                       type=pa.uuid()),
    }))
    out = root / "copy-timestamps.parquet"
    subprocess.run([CLI, "pg-copy-to-parquet", fixtures / "pg_copy_timestamps.bin", out,
                    "--schema", "wall:TIMESTAMP,instant:TIMESTAMPTZ", "--batch-size", "4"],
                   check=True)
    around_epochs = [datetime(year, 1, 1) + timedelta(microseconds=delta)
                     for year in (1970, 2000) for delta in (-1, 0, 1)]
    # New York's repeated 01:30 represents two distinct instants in UTC.
    repeated = datetime(2024, 11, 3, 1, 30, 0, 123456)
    instants = [value.replace(tzinfo=timezone.utc) for value in around_epochs]
    check(out, pa.table({
        "wall": pa.array(around_epochs + [None, repeated, repeated, None], type=pa.timestamp("us")),
        "instant": pa.array(instants + [None, datetime(2024, 11, 3, 5, 30, 0, 123456, timezone.utc),
                                        datetime(2024, 11, 3, 6, 30, 0, 123456, timezone.utc),
                                        datetime(2025, 1, 1, tzinfo=timezone.utc)],
                            type=pa.timestamp("us", tz="UTC")),
    }))
    # Check the Parquet annotations independently of the embedded Arrow schema.
    schema = pq.read_metadata(out).schema
    for i, adjusted in enumerate((False, True)):
        logical = json.loads(schema.column(i).logical_type.to_json())
        if logical["isAdjustedToUTC"] is not adjusted or logical["timeUnit"] != "microseconds":
            raise ValueError(f"wrong COPY timestamp annotation: {logical}")

    out = root / "copy-numeric.parquet"
    subprocess.run([CLI, "pg-copy-to-parquet", fixtures / "pg_copy_numeric.bin", out,
                    "--schema", "n:INTEGER, amount:NUMERIC(38, 5),exact:numeric(38,38)",
                    "--batch-size", "2"], check=True)
    # Construct exact decimal literals without going through float or rounding
    # the 38-digit coefficients to Python's default decimal context precision.
    check(out, pa.table({
        "n": pa.array(range(1, 8), type=pa.int32()),
        "amount": pa.array([Decimal(0), Decimal("-12.34"), Decimal("0.00001"),
                            Decimal(100000000), None,
                            Decimal("999999999999999999999999999999999.99999"),
                            Decimal("-999999999999999999999999999999999.99999")],
                           type=pa.decimal128(38, 5)),
        "exact": pa.array([Decimal(0), None, Decimal("-1e-38"),
                           Decimal("0.99999999999999999999999999999999999999"),
                           Decimal("0.1234"), Decimal("-0.5"), Decimal("1e-9")],
                          type=pa.decimal128(38, 38)),
    }))
    out = root / "copy-network.parquet"
    subprocess.run([CLI, "pg-copy-to-parquet", fixtures / "pg_copy_network.bin", out,
                    "--schema", "ip:INET,mac:MACADDR,raw_ip:BYTEA,raw_mac:BYTEA",
                    "--batch-size", "2"], check=True)
    # ip_interface retains the host bits even for /0 and the family of mapped IPv6.
    ips = [ip_interface(value) if value else None for value in [
        "192.0.2.129/0", "2001:db8:1234:5678::abcd/64", None, "255.255.255.255/32",
        "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff/0", "::ffff:192.0.2.129/128",
        "192.0.2.129/25", "::/128", None,
    ]]
    macs = [bytes.fromhex(value) if value else None for value in [
        "00010280feff", None, "ffffffffffff", "000000000000", "aabbccddeeff",
        "ffeeddccbbaa", "00010280feff", None, None,
    ]]
    inet = pa.struct([pa.field("family", pa.uint8(), nullable=False),
                      pa.field("prefix", pa.uint8(), nullable=False),
                      pa.field("address", pa.binary(), nullable=False)])
    schema = pa.schema([
        pa.field("ip", inet, metadata={"ARROW:extension:name": "transcolumn.postgresql.inet"}),
        pa.field("mac", pa.binary(6),
                 metadata={"ARROW:extension:name": "transcolumn.postgresql.macaddr"}),
        pa.field("raw_ip", pa.binary()), pa.field("raw_mac", pa.binary()),
    ])
    check(out, pa.table({
        "ip": [(ip.version, ip.network.prefixlen, ip.packed) if ip else None for ip in ips],
        "mac": macs,
        "raw_ip": [bytes([2 if ip.version == 4 else 3, ip.network.prefixlen, 0, len(ip.packed)])
                   + ip.packed if ip else None for ip in ips],
        "raw_mac": macs,
    }, schema=schema))
    print("PostgreSQL Binary COPY OK", "11 types, file and stdin")


def check_ipc(root):
    schema = pa.schema([
        pa.field("id", pa.uint64(), nullable=False),
        pa.field("flag", pa.bool_()),
        pa.field("amount", pa.float64()),
        pa.field("city", pa.string(), metadata={b"language": b"ru"}),
    ], metadata={b"source": b"ipc"})
    data = pa.Table.from_pydict({
        "id": [0, 2**64 - 1, 42, 13, 9],
        "flag": [True, None, False, None, True],
        "amount": [None, 1.5, -42., 0., None],
        "city": ["", None, "Москва 🚂", "a\x00b", None],
    }, schema=schema)
    empty = pa.RecordBatch.from_arrays([pa.array([], f.type) for f in schema], schema=schema)
    first, second = data.to_batches(max_chunksize=3)
    for name, batches, codec in [("multi", [first, empty, second], "zstd"),
                                 ("empty", [empty], "lz4"), ("schema", [], None)]:
        src = root / f"{name}.arrow"
        out = root / f"{name}.parquet"
        options = pa.ipc.IpcWriteOptions(compression=codec)
        with pa.ipc.new_file(str(src), schema, options=options) as writer:
            for batch in batches:
                writer.write_batch(batch)
        subprocess.run([CLI, "ipc-to-parquet", src, out], check=True)
        expected = pa.Table.from_batches(batches, schema=schema)
        check(out, expected)
        if groups(out) != [b.num_rows for b in batches if b.num_rows]:
            raise ValueError("unexpected IPC batch partition")

        # Start from an independent Parquet writer, including dictionary-only
        # and zero-byte chunks in its empty row groups.
        source = root / f"{name}-source.parquet"
        result = root / f"{name}-result.arrow"
        pq.write_table(expected, source, row_group_size=2, use_dictionary=name != "schema")
        subprocess.run([CLI, "parquet-to-ipc", source, result], check=True)
        with pa.ipc.open_file(str(result)) as reader:
            if not reader.read_all().equals(expected, check_metadata=True):
                raise ValueError(f"IPC mismatch: {result}")
    print("Arrow IPC ↔ Parquet OK", flush=True)


def check_ipc_precision(root):
    fixture = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures/precision.arrow"
    with pa.ipc.open_file(str(fixture)) as reader:
        # Only the exact intersection supported by the two file converters.
        table = reader.read_all().select([
            "decimal128(38, 6)", "timestamp[ms]", "timestamp[us]", "timestamp[ns]",
            "timestamp[ms, tz=America/New_York]", "timestamp[us, tz=America/New_York]",
            "timestamp[ns, tz=America/New_York]",
        ])
    src = root / "precision.arrow"
    out = root / "precision.parquet"
    back = root / "roundtrip.arrow"
    with pa.ipc.new_file(str(src), table.schema) as writer:
        writer.write_table(table, max_chunksize=2)
    subprocess.run([CLI, "ipc-to-parquet", src, out], check=True)
    if not pq.read_table(out).equals(table, check_metadata=True):
        raise ValueError("PyArrow precision or schema mismatch")
    # DuckDB reads local Parquet timestamps in ms as us. Widen just that
    # reference column exactly and keep the original units for both Arrow checks.
    local_ms = table["timestamp[ms]"]
    reference = table.set_column(1, "timestamp[ms]", local_ms.cast(pa.timestamp("us"), safe=True))
    with duckdb.connect(config={"threads": 1}) as db:
        actual = db.read_parquet(str(out)).to_arrow_table()
        if not actual.equals(db.from_arrow(reference).to_arrow_table()):
            raise ValueError("DuckDB precision mismatch")
    subprocess.run([CLI, "parquet-to-ipc", out, back], check=True)
    with pa.ipc.open_file(str(back)) as reader:
        if not reader.read_all().equals(table, check_metadata=True):
            raise ValueError("Decimal or timestamp changed during IPC round trip")
    print("IPC precision OK", flush=True)


def check_codecs(root):
    table = pa.table({"id": range(2048), "s": [None, "", "東京", "a\x00b"] * 512})
    for source, name in CODECS.items():
        path = root / f"source-{source}.parquet"
        pq.write_table(table, path, compression="NONE" if source == "uncompressed" else name,
                       row_group_size=1024, data_page_version="2.0", write_page_checksum=True,
                       write_page_index=True, use_dictionary=["s"])
        original = encodings(path, name)
        for target, expected in CODECS.items():
            out = root / f"{source}-to-{target}.parquet"
            subprocess.run([CLI, "convert", path, out, "--compression", target], check=True)
            check(out, table)
            if encodings(out, expected) != original or groups(out) != groups(path):
                raise ValueError(f"changed encodings or row groups: {out}")
        if source in ("gzip", "brotli"):
            result = path.with_suffix(".arrow")
            subprocess.run([CLI, "parquet-to-ipc", path, result], check=True)
            with pa.ipc.open_file(str(result)) as reader:
                if not reader.read_all().equals(table, check_metadata=True):
                    raise ValueError(f"IPC mismatch: {result}")
    print("Parquet compression matrix OK", flush=True)


def check_utf8(root):
    # Exercise a required column, a page containing only NULLs, empty strings,
    # and a string larger than the page target. Compare both external readers.
    rows = 20_005
    schema = pa.schema([pa.field("required", pa.string(), nullable=False),
                        pa.field("optional", pa.string())])
    table = pa.Table.from_arrays([
        pa.array(["x" * (2**20 + 1)] + ["東京", "", "a", "é"] * 5001),
        pa.array([None] * 20_000 + ["", "a", None, "東京", ""]),
    ], schema=schema)
    source = root / "utf8.arrow"
    result = root / "utf8.parquet"
    with pa.ipc.new_file(str(source), schema) as writer:
        writer.write_table(table)
    subprocess.run([CLI, "ipc-to-parquet", source, result], check=True)
    check(result, table)
    group = pq.read_metadata(result).row_group(0)
    for i in range(2):
        column = group.column(i)
        if ("DELTA_LENGTH_BYTE_ARRAY" not in column.encodings
                or column.has_dictionary_page or not column.has_offset_index):
            raise ValueError("expected indexed delta-length UTF-8 pages")
    stats = group.column(1).statistics
    if stats.null_count != rows - 4 or stats.min != "" or stats.max != "東京":
        raise ValueError("incorrect UTF-8 statistics")
    print("UTF-8 delta lengths OK", flush=True)


def orc_sample(source, output):
    result = subprocess.run([CLI, "--timing", "orc-to-parquet", source, output],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    stats = dict(pair.split("=") for pair in result.stderr.strip().split())
    return float(result.stdout), int(stats["reused_bytes"]), float(stats["length_seconds"])


def check_orc(root):
    root = root / "orc"
    root.mkdir()
    text = ["x" * 65535, "東京", "", None, "🙂", "z\x00a"] + [
        None if i % 13 == 0 else "д" * (i % 17) for i in range(40001)]
    table = pa.table({"text": text, "empty": [""] * len(text),
                      "missing": pa.nulls(len(text), type=pa.string())})
    for version, codec in [("0.11", "uncompressed"), ("0.12", "uncompressed"),
                           ("0.11", "zlib"), ("0.12", "zlib"),
                           ("0.12", "snappy"), ("0.12", "zstd"), ("0.12", "lz4")]:
        source = root / f"{version}-{codec}.orc"
        result = source.with_suffix(".parquet")
        orc.write_table(table, source, file_version=version, compression=codec,
                        stripe_size=131072, dictionary_key_size_threshold=0)
        stripes = orc.ORCFile(source).nstripes
        _, reused, _ = orc_sample(source, result)
        check(result, table)
        meta = pq.read_metadata(result)
        if meta.num_row_groups != stripes or (codec == "uncompressed" and stripes < 2):
            raise ValueError("unexpected ORC stripe partition")
        for i in range(stripes):
            for j in range(table.num_columns):
                if "DELTA_LENGTH_BYTE_ARRAY" not in meta.row_group(i).column(j).encodings:
                    raise ValueError("expected ORC Direct to use delta lengths")
        expected = table.column(0).chunk(0).buffers()[2].size if codec == "uncompressed" else 0
        if reused != expected:
            raise ValueError("incorrect DATA reuse count")
        print("ORC Direct OK", version, codec, stripes, "stripes", reused, "bytes")

    empty = table.slice(0, 0)
    source, result = root / "empty.orc", root / "empty.parquet"
    orc.write_table(empty, source)
    orc_sample(source, result)
    check(result, empty)
    check_orc_dictionary(root)
    source, result = root / "unsupported.orc", root / "unsupported.parquet"
    orc.write_table(pa.table({"s": ["repeat"] * 1024, "id": range(1024)}), source,
                    dictionary_key_size_threshold=1)
    rejected = subprocess.run([CLI, "orc-to-parquet", source, result], capture_output=True)
    if not rejected.returncode or b"expected flat ORC STRING column 2" not in rejected.stderr or result.exists():
        raise ValueError("unsupported ORC schema was not rejected safely")


def check_orc_dictionary(root):
    # Each stripe has its own dictionary. Keys change meaning across stripes
    # and NULLs skip a key, including across the writer's batch boundary.
    n = 40960
    values = [None if i % 7 == 1 else ["東京", "", "z\x00a", f"город {i // 1024}"][i % 4]
              for i in range(n)]
    table = pa.table({"unique": [f"row-{i}" for i in range(n)], "city": values,
                      "single": [""] * n, "missing": pa.nulls(n, type=pa.string())})
    for version, codec in [("0.11", "uncompressed"), ("0.12", "uncompressed"),
                           ("0.11", "zlib"), ("0.12", "zlib"),
                           ("0.12", "snappy"), ("0.12", "zstd"), ("0.12", "lz4")]:
        source = root / f"dict-{version}-{codec}.orc"
        output = source.with_suffix(".parquet")
        orc.write_table(table, source, file_version=version, compression=codec,
                        stripe_size=131072, dictionary_key_size_threshold=0.5)
        reader = orc.ORCFile(source)
        _, reused, _ = orc_sample(source, output)
        check(output, table)
        expected = table.column(0).chunk(0).buffers()[2].size if codec == "uncompressed" else 0
        if reused != expected:
            raise ValueError("dictionary keys or entries counted as reused string bytes")
        if codec == "uncompressed" and reader.nstripes < 2:
            raise ValueError("expected multiple ORC dictionaries")
        metadata = pq.read_metadata(output)
        if metadata.num_row_groups != reader.nstripes:
            raise ValueError("lost ORC stripe")
        for i in range(reader.nstripes):
            group = metadata.row_group(i)
            if "DELTA_LENGTH_BYTE_ARRAY" not in group.column(0).encodings:
                raise ValueError("mixed ORC stripe lost Direct encoding")
            column = group.column(1)
            if not column.has_dictionary_page or "RLE_DICTIONARY" not in column.encodings:
                raise ValueError("missing Parquet dictionary or dictionary indexes")
            stripe = reader.read_stripe(i)
            if group.num_rows != stripe.num_rows or column.statistics.null_count != stripe.column(1).null_count:
                raise ValueError("inconsistent ORC stripe boundaries or NULL count")
        print("ORC Dictionary OK", version, codec, reader.nstripes, "stripes", flush=True)

    # Force the first 4096 distinct entries past parquet-rs's default 1 MiB
    # threshold. The remaining entries must still fit in the same dictionary.
    entries = [f"key-{i}-" + "x" * 300 for i in range(5000)]
    table = pa.table({"s": entries * 4})
    source, output = root / "large-dict.orc", root / "large-dict.parquet"
    orc.write_table(table, source, dictionary_key_size_threshold=1)
    orc_sample(source, output)
    check(output, table)
    column = pq.read_metadata(output).row_group(0).column(0)
    plain_size = sum(4 + len(s.encode()) for s in entries)
    if not column.has_dictionary_page or column.data_page_offset - column.dictionary_page_offset < plain_size:
        raise ValueError("incomplete large ORC dictionary")


def benchmark_orc(root, runs, rows):
    table = pa.table({"s": [None if i % 13 == 0 else "" if i % 17 == 0
                            else f"Место {i} 東京" for i in range(rows)]},
                     schema=pa.schema([("s", pa.string())]))
    source, output = root / "bench.orc", root / "bench.parquet"
    orc.write_table(table, source, dictionary_key_size_threshold=0, compression="uncompressed")
    results = {"transcolumn": [], "pyarrow": []}
    for i in range(runs + 1):
        for tool in (list(results) if i % 2 == 0 else list(reversed(results))):
            if tool == "transcolumn":
                seconds, reused, lengths = orc_sample(source, output)
                sample = dict(conversion_seconds=seconds, reused_bytes=reused, length_seconds=lengths)
            else:
                start = time.perf_counter()
                reader = orc.ORCFile(source)
                with pq.ParquetWriter(output, reader.schema, compression="NONE", use_dictionary=False,
                                      column_encoding="DELTA_LENGTH_BYTE_ARRAY", write_page_index=True) as writer:
                    for stripe in range(reader.nstripes):
                        batch = reader.read_stripe(stripe)
                        writer.write_batch(batch, row_group_size=batch.num_rows)
                sample = dict(conversion_seconds=time.perf_counter() - start)
            check(output, table)
            sample["output_bytes"] = output.stat().st_size
            output.unlink()
            if i:
                results[tool].append(sample)
    report(results, rows=rows, input_bytes=source.stat().st_size, format="ORC Direct")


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
            for codec in CODECS:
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


def check_ipc_vortex(root):
    import vortex as vx

    # IPC files need a shared dictionary. Remap the stream keys by label
    # before conversion, then check decoded values and physical batches.
    colors = pa.Table.from_batches(read_enum())
    unified = colors.unify_dictionaries()
    src, encoded, result = root / "enum.arrow", root / "enum.vortex", root / "restored-enum.arrow"
    with pa.ipc.new_file(src, unified.schema) as writer:
        writer.write_table(unified)
    subprocess.run([CLI, "ipc-to-vortex", src, encoded], check=True)
    if vx.open(str(encoded)).to_arrow().read_all().to_pydict() != colors.to_pydict():
        raise ValueError("Vortex changed Enum labels across dictionary replacement")
    subprocess.run([CLI, "vortex-to-ipc", encoded, result], check=True)
    with pa.ipc.open_file(result) as reader:
        for i, batch in zip(range(reader.num_record_batches), unified.to_batches(), strict=True):
            if not reader.get_batch(i).equals(batch, check_metadata=True):
                raise ValueError(f"unified dictionary or codes changed in batch {i}")

    runs = pa.RunEndEncodedArray.from_arrays(pa.array([2, 3, 5, 6], type=pa.int16()),
                                              pa.array(["юг", None, "北", "北"]))
    for key_type in (pa.int8(), pa.uint16(), pa.uint32(), pa.int64()):
        src = root / f"encoded-{key_type}.arrow"
        encoded = src.with_suffix(".vortex")
        result = root / f"restored-{key_type}.arrow"
        keys = pa.array([1, 0, None, 1, 0, 0], type=key_type)
        cities = pa.DictionaryArray.from_arrays(keys, pa.array(["a", "б", "unused"]))
        missing = pa.DictionaryArray.from_arrays(pa.nulls(6, type=key_type), pa.array([], type=pa.string()))
        batch = pa.record_batch({"city": cities, "zone": runs, "empty": missing})
        options = pa.ipc.IpcWriteOptions(compression="zstd")
        with pa.ipc.new_file(src, batch.schema, options=options) as writer:
            writer.write_batch(batch)
            writer.write_batch(batch.slice(1, 3))
        with pa.ipc.open_file(src) as reader:
            expected = reader.read_all()
        subprocess.run([CLI, "ipc-to-vortex", src, encoded], check=True)
        actual = vx.open(str(encoded)).to_arrow().read_all()
        if (actual.schema != pa.schema([(name, pa.string_view()) for name in batch.schema.names])
                or actual.to_pydict() != expected.to_pydict()):
            raise ValueError(f"Vortex decoded values or schema changed for {key_type}")
        subprocess.run([CLI, "vortex-to-ipc", encoded, result], check=True)
        with pa.ipc.open_file(result) as reader:
            restored = reader.read_all()
        if not restored.equals(expected, check_metadata=True):
            raise ValueError(f"IPC round trip changed data for {key_type}")

    # The first batch is valid. Bad codes in the next one must prevent publication.
    for key in (-1, 2):
        src, output = root / "bad-code.arrow", root / "bad-code.vortex"
        domain = pa.array(["a", "b"])
        with pa.ipc.new_file(src, pa.schema([("d", pa.dictionary(pa.int8(), pa.string()))])) as writer:
            for index in (1, key):
                indices = pa.array([0, index], type=pa.int8())
                column = pa.DictionaryArray.from_arrays(indices, domain, safe=False)
                writer.write_batch(pa.record_batch({"d": column}))
        failure = subprocess.run([CLI, "ipc-to-vortex", src, output], capture_output=True, text=True)
        if failure.returncode != 1 or "batch 1" not in failure.stderr or output.exists():
            raise ValueError(f"expected invalid dictionary index diagnostic: {failure}")
    print("Arrow IPC ↔ Vortex OK")


def vortex_interoperability(root):
    import vortex as vx

    check_ipc_vortex(root)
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

    for codec, stored in CODECS.items():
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
    print("Vortex OK", expected.num_rows, f"rows, {len(CODECS)} codecs, nested schema rejected, empty file, no overwrite")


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
    check(path, expected)
    return meta


def column_stats(metadata):
    columns = {}
    for meta in metadata:
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            for j in range(group.num_columns):
                chunk = group.column(j)
                stats = columns.setdefault(chunk.path_in_schema, dict(bytes=0, encodings=set()))
                stats["bytes"] += chunk.total_compressed_size
                stats["encodings"].update(chunk.encodings)
    for stats in columns.values():
        stats["encodings"] = sorted(stats["encodings"])
    return columns


def chunk_bytes(stream, chunk):
    # total_compressed_size includes the dictionary and all page headers.
    offset = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    stream.seek(offset)
    data = stream.read(chunk.total_compressed_size)
    if len(data) != chunk.total_compressed_size:
        raise ValueError(f"truncated {chunk.path_in_schema} chunk in {stream.name}")
    return data


def check_copied(inputs, output, meta, columns):
    index = 0
    with output.open("rb") as dest:
        for path, source in inputs.items():
            with path.open("rb") as src:
                for i in range(source.num_row_groups):
                    for j in columns:
                        before = source.row_group(i).column(j)
                        after = meta.row_group(index).column(j)
                        if chunk_bytes(src, before) != chunk_bytes(dest, after):
                            raise ValueError(f"changed bytes in group {index}, {before.path_in_schema}")
                    index += 1
    if index != meta.num_row_groups:
        raise ValueError(f"changed group count in {output}")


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


# Linux wait4 can include the parent's resident set at fork, even after exec.
# Fork from a fresh, single-threaded interpreter without the Arrow data or imports.
GROUP_TIMER = """
import os, sys, time
start = time.perf_counter()
pid = os.fork()
if not pid:
    os.execv(sys.argv[1], sys.argv[1:])
_, status, usage = os.wait4(pid, 0)
elapsed = time.perf_counter() - start
if status:
    sys.exit(1)
print(elapsed, usage.ru_utime + usage.ru_stime, usage.ru_maxrss)
"""


def measure_group(command, output):
    raw = subprocess.check_output([sys.executable, "-S", "-c", GROUP_TIMER, *command], text=True)
    elapsed, cpu, rss = raw.split()
    return dict(seconds=float(elapsed), cpu_seconds=float(cpu),
                peak_rss_bytes=int(rss) * (1 if sys.platform == "darwin" else 1024),
                output_bytes=output.stat().st_size)


DUCKDB_GROUPS = """
import sys
import duckdb
_, dest, rows, options, *paths = sys.argv
with duckdb.connect(config={"threads": 1}) as db:
    db.execute(f'''COPY (SELECT * FROM read_parquet(?)) TO ?
                   (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {int(rows)}{options})''',
               [paths, dest])
"""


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
    inputs = {}
    for i, source in enumerate(sources):
        table = data.slice(i * rows_per_file, rows_per_file)
        pq.write_table(table, source, compression="snappy", row_group_size=group_rows)
        inputs[source] = check_groups(source, group_rows, table)

    output = root / "merged.parquet"
    parts = root / "parts"
    control = CLI.parent / "examples/parquet_encoding"
    duckdb_options = {
        "duckdb": "",
        "duckdb-v2": "PARQUET_VERSION 'v2'",
        "duckdb-v2-no-dict": "PARQUET_VERSION 'v2', DICTIONARY_SIZE_LIMIT 0",
    }
    control_settings = dict(data_page_version="1.0", page_row_limit=131072, statistics="chunk",
                            page_index=False, use_dictionary=False)
    delta_id = dict(encoding="DELTA_BINARY_PACKED", block_size=1024, mini_blocks=4)
    delta_category = dict(encoding="DELTA_BINARY_PACKED", block_size=128, mini_blocks=1)
    settings = {
        "merge": dict(copy=data.column_names),
        "compact": dict(copy=data.column_names, target_file_size="512MB"),
        "parquet-rs": dict(writer="default"),
        "rust-id": dict(**control_settings, i=delta_id, copy=["category", "payload"]),
        "rust-all": dict(**control_settings, i=delta_id, category=delta_category,
                         payload=dict(encoding="PLAIN")),
    }
    commands = {
        "merge": [CLI, "merge", *sources, "-o", output],
        "compact": [CLI, "compact", directory, "-o", parts, "--target-file-size", "512MB"],
        "parquet-rs": [CLI.parent / "examples/parquet_rewrite", output, *sources],
        "rust-id": [control, "id", output, *sources],
        "rust-all": [control, "all", output, *sources],
    }
    for key, options in duckdb_options.items():
        settings[key] = dict(threads=1, copy_options=options or "default")
        commands[key] = [sys.executable, "-c", DUCKDB_GROUPS, output, str(group_rows),
                         ", " + options if options else "", *sources]
    versions = dict(python=platform.python_version(), duckdb=duckdb.__version__, pyarrow=pa.__version__,
                    rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                    transcolumn=subprocess.check_output([CLI, "--version"], text=True).strip())
    results = {key: [] for key in commands}
    layouts = {}
    order = list(commands)
    for i in range(runs + 1):
        for key in order:
            path = parts / "part-00000.parquet" if key == "compact" else output
            sample = measure_group(commands[key], path)
            meta = check_groups(path, group_rows, data)
            columns = column_stats([meta])
            if columns != layouts.setdefault(key, columns):
                raise ValueError(f"column sizes or encodings changed between runs for {key}")
            if key == "parquet-rs":
                versions["parquet_rs"] = meta.created_by
            if key in ("rust-id", "rust-all"):
                subprocess.run([control, "--check", commands[key][1], path], check=True)
            if "copy" in settings[key]:
                indexes = [data.column_names.index(name) for name in settings[key]["copy"]]
                check_copied(inputs, path, meta, indexes)
            path.unlink()
            if key == "compact":
                parts.rmdir()
            if i:
                results[key].append(sample)
        order = order[1:] + order[:1]
    sizes = [p.stat().st_size for p in sources]
    source_columns = column_stats(inputs.values())
    for key, samples in results.items():
        report({key: samples}, rows=len(data), files=len(sources), rows_per_file=rows_per_file,
               group_rows=group_rows, warmup_runs=1,
               codec="snappy", input_bytes=sum(sizes), input_file_bytes=sizes,
               input_columns=source_columns, columns=layouts[key], parameters=settings[key],
               versions=versions, platform=platform.platform())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vortex", action="store_true", help="also check the run_end Vortex files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", type=int, default=0)
    mode.add_argument("--group-runs", type=int, default=0,
                      help="benchmark whole row groups and per-column encodings")
    mode.add_argument("--orc-runs", type=int, default=0, help="compare ORC Direct with Arrow rewrite")
    parser.add_argument("--rows", type=int, help="convert or ORC benchmark rows (default 1000000)")
    args = parser.parse_args()
    if args.group_runs and args.rows is not None:
        parser.error("--group-runs uses a fixed row count")
    if args.rows is None:
        args.rows = 1_000_000
    if args.rows < 1 or min(args.runs, args.group_runs, args.orc_runs) < 0:
        parser.error("expected positive rows and nonnegative runs")
    print(platform.platform(), platform.python_version(), duckdb.__version__, pa.__version__)
    with tempfile.TemporaryDirectory() as tmp:
        for version in [None, "version 2", "version 2.0", "version 2.0.0", "version 2.0.0.1",
                        "(build abc)"]:
            check_legacy_writer(Path(tmp) / str(version), version)
        check_legacy_writer(Path(tmp) / "missing", "version 2.0", legacy="version (build abc)")
        interoperability(Path(tmp))
        check_codecs(Path(tmp))
        check_pg_copy(Path(tmp))
        check_ipc(Path(tmp))
        # Isolate the Flight server and bound the entire cancellation test.
        subprocess.run([sys.executable, Path(__file__).with_name("flight_check.py")],
                       check=True, timeout=90)
        check_ipc_precision(Path(tmp))
        check_nested()
        check_tensors()
        check_sparse()
        check_geo()
        check_utf8(Path(tmp))
        check_orc(Path(tmp))
        if args.vortex:
            vortex_interoperability(Path(tmp))
        # Keep HDF5 filter registration local to the chunk transfer test.
        subprocess.run([sys.executable, Path(__file__).with_name("hdf5_zarr.py")], check=True)
        if args.orc_runs:
            benchmark_orc(Path(tmp), args.orc_runs, args.rows)
        if args.group_runs:
            check_rewrite_failure(Path(tmp))
            for size in (8192, 131072):
                benchmark_groups(Path(tmp), args.group_runs, size)
        if args.runs:
            benchmark(Path(tmp), args.runs, args.rows)

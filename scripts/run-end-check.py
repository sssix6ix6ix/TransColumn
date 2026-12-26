"""Verify joint Arrow/RLE conversion and benchmark against forced Arrow."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx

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


def check_both_modes(binary, root, name, table):
    source = root / f"{name}.parquet"
    pq.write_table(table, source, store_schema=False, max_rows_per_page=table.num_rows)
    for force in (False, True):
        output = root / f"{name}-{force}.vortex"
        convert(binary, source, output, force)
        check(output, table)


def uuid_column(binary, root):
    table = pa.table({"id": pa.array([bytes(range(16)), None], type=pa.uuid())})
    check_both_modes(binary, root, "uuid", table)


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
        root = Path(directory)
        probe(binary, root)
        external_column(binary, root)
        int96_dates(binary, root)
        legacy_v2(binary, root)
        swapped_columns(binary, root)
        dictionary_offsets(binary, root)
        json_column(binary, root)
        plain_column(binary, root)
        huge_count(binary, root)
        uuid_column(binary, root)
        multiple_batches(binary, root)
        wrong_count(binary, root)
        check_publication(root)
        if args.runs:
            benchmark(binary, Path(directory), args.runs)

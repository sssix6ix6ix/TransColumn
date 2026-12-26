"""Generate deterministic Parquet inputs and Arrow IPC references for run_end."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


COUNTRY = pa.field("country", pa.string(), nullable=False)


def set_cpp_writer(path, name):
    # These short tags have a one-byte Thrift length. Update the footer length
    # too, so no padding changes the writer name that the reader sees.
    original = pq.read_metadata(path).created_by.encode()
    tag = f"parquet-cpp {name}".encode()
    data = path.read_bytes()
    length = int.from_bytes(data[-8:-4], "little")
    footer = data[-8-length:-8]
    if max(len(original), len(tag)) >= 128 or footer.count(original) != 1:
        raise ValueError("unexpected fixture writer tag")
    footer = footer.replace(bytes([len(original)]) + original, bytes([len(tag)]) + tag)
    path.write_bytes(data[:-8-length] + footer + len(footer).to_bytes(4, "little") + b"PAR1")
    if pq.read_metadata(path).created_by.encode() != tag:
        raise ValueError("fixture writer tag did not change")


def countries(values):
    return pa.record_batch([values], schema=pa.schema([COUNTRY]))


def publish(staged, output):
    """Atomically publish a complete set without replacing even an empty directory."""
    if os.name == "nt":
        staged.rename(output)  # Windows rename already fails if output exists.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(staged), os.fsencode(output)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        result = rename(src, dst, 4)  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_char_p, ctypes.c_uint]
        result = rename(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise NotImplementedError("exclusive directory rename is unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(output))


def write_case(root, name, batches, **options):
    # Each input batch becomes one Parquet row group and one independent IPC batch.
    parquet = root / f"{name}.parquet"
    reference = root / f"{name}.arrow"
    schema = batches[0].schema
    with pq.ParquetWriter(parquet, schema, compression="snappy", **options) as writer:
        for batch in batches:
            writer.write_batch(batch, row_group_size=batch.num_rows)
    with pa.ipc.new_file(reference, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)

    with pq.ParquetFile(parquet) as source, pa.ipc.open_file(reference) as expected:
        if source.num_row_groups != len(batches) or expected.num_record_batches != len(batches):
            raise ValueError(f"{name}: group boundaries changed")
        for i, batch in enumerate(batches):
            if not expected.get_batch(i).equals(batch, check_metadata=True):
                raise ValueError(f"{name}: Arrow IPC batch {i} changed")
            original = pa.Table.from_batches([batch])
            if not source.read_row_group(i).equals(original, check_metadata=True):
                raise ValueError(f"{name}: Parquet row group {i} changed")


def generate(root):
    cases = {}

    def add_case(name, batches, decisions, **options):
        write_case(root, name, batches, **options)
        cases[name] = {"row_groups": [b.num_rows for b in batches], "decisions": decisions}

    values = ["China"] * 2048 + ["Japan"] * 1024 + ["Russia"] * 1024
    add_case("sorted", [countries(values)], ["0 country RunEnd 3"])
    add_case("legacy_dictionary", [countries(["China"] * 100 + ["Japan"] * 100)],
             ["0 country RunEnd 2"], version="1.0")
    random.Random(42).shuffle(values)
    add_case("shuffled", [countries(values)], ["0 country DictArray mixed RLE/bit-packed"])

    # Each page ends in a partial group of eight. Code 0 changes across row groups.
    packed_schema = pa.schema([COUNTRY, pa.field("id", pa.int64(), False)])
    groups = [["Japan", "China"] * 78 + ["Japan"],
              ["Россия", "Japan", "", "España", "中国"] * 31]
    add_case(
        "packed", [pa.record_batch([group, range(len(group))], schema=packed_schema)
                   for group in groups],
        ["0 country DictArray bit-packed", "0 id Arrow non-UTF8",
         "1 country DictArray bit-packed", "1 id Arrow non-UTF8"],
        max_rows_per_page=37, write_batch_size=37, data_page_version="2.0",
    )

    # A full RLE page, then RLE/packed/RLE and a padded packed tail.
    def hybrid(a, b, c):
        return countries([a] * 64 + [b] * 16 + [a, c] * 8 + [c] * 32 + [b, a] * 6 + [c])

    add_case(
        "hybrid", [hybrid("China", "Japan", "Россия"), hybrid("日本", "", "China")],
        ["0 country DictArray mixed RLE/bit-packed", "1 country DictArray mixed RLE/bit-packed"],
        max_rows_per_page=64, write_batch_size=64,
    )

    # Both groups take the direct path, but code 0 changes meaning at the boundary.
    add_case(
        "dictionary_change",
        [countries(["China"] * 1024 + ["Japan"] * 2048 + ["China"] * 1024),
         countries(["Japan"] * 2048 + ["Россия"] * 1024 + ["Japan"] * 1024)],
        ["0 country RunEnd 3", "1 country RunEnd 3"],
    )

    schema = pa.schema([COUNTRY, pa.field("note", pa.string()), pa.field("id", pa.int64(), False)])
    country = ["Russia"] * 2048 + ["China"] * 2048 + ["Japan"] * 2048 + ["A", "B"] * 1024
    note = [None if i % 7 == 0 else str(i) for i in range(len(country))]
    mixed = pa.table([country, note, range(len(country))], schema=schema)
    add_case(
        "mixed", mixed.to_batches(max_chunksize=4096),
        ["0 country RunEnd 2", "0 note Arrow nullable", "0 id Arrow non-UTF8",
         "1 country DictArray mixed RLE/bit-packed", "1 note Arrow nullable", "1 id Arrow non-UTF8"],
        data_page_version="2.0",
    )

    # Overflow the dictionary so later pages in the same column use PLAIN.
    add_case(
        "dictionary_overflow", [countries([str(i) for i in range(8192)])],
        ["0 country Arrow PLAIN"], dictionary_pagesize_limit=128, write_batch_size=64,
    )
    add_case(
        "million", [countries(["Russia"] * 500_000 + ["China"] * 300_000 + ["Japan"] * 200_000)],
        ["0 country RunEnd 3"], max_rows_per_page=1_000_000, data_page_size=16 << 20,
    )

    manifest = {"pyarrow": pa.__version__, "cases": cases}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the fixture set")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"destination already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "fixtures"
        staged.mkdir()
        generate(staged)
        publish(staged, args.output)
    print(args.output / "manifest.json")

"""Run the parquet_selective example against PyArrow 27 and DuckDB 2 inputs."""
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def fixture(path, version, first, count):
    random64 = random.Random(first)
    values = []
    for i in range(first, first + count):
        if i % 11 == 0 or i % 512 < 64:
            values.append(None)
        elif i % 512 >= 256:
            # Incompressible pages can opt out of the V2 column codec.
            values.append(random64.randrange(-(2**63), 2**63))
        else:
            values.append(i // 3)
    schema = pa.schema([
        pa.field("seq", pa.int64(), nullable=False),
        pa.field("x", pa.int64(), metadata={b"PARQUET:field_id": b"27"}),
        pa.field("label", pa.string()),
    ], metadata={b"opaque": b"\xff\x00"})
    table = pa.table([range(first, first + count), values,
                      [str(i % 7) for i in range(count)]], schema=schema)
    pq.write_table(table, path, data_page_version=version, row_group_size=512,
                   max_rows_per_page=64, write_batch_size=64, use_dictionary=["label"],
                   compression="snappy", write_page_index=True, write_page_checksum=True,
                   bloom_filter_options={"x": {"ndv": 512}})
    return table


def check_data(output, expected):
    with duckdb.connect() as db:
        db.execute("SET threads = 1")
        for filters, sql, mask in [
            (None, "", None),
            ([("x", ">=", 300)], "WHERE x >= 300", pc.greater_equal(expected["x"], 300)),
            ([("x", "=", 42)], "WHERE x = 42", pc.equal(expected["x"], 42)),
        ]:
            wanted = expected if mask is None else expected.filter(mask)
            arrow = pq.read_table(output, filters=filters, page_checksum_verification=True)
            if not wanted.equals(arrow, check_metadata=True):
                raise ValueError(f"PyArrow mismatch for {filters}")
            query = f"SELECT * FROM read_parquet(?) {sql}"
            result = db.execute(query, [str(output)])
            schema = [(name, str(dtype)) for name, dtype, *_ in result.description]
            if schema != [("seq", "BIGINT"), ("x", "BIGINT"), ("label", "VARCHAR")]:
                raise ValueError(f"DuckDB schema mismatch: {schema}")
            actual = result.fetchall()
            if actual != list(zip(*(c.to_pylist() for c in wanted.columns))):
                raise ValueError(f"DuckDB mismatch for {sql}")


def check_chunks(inputs, output):
    dest = pq.read_metadata(output)
    raw = output.read_bytes()
    index = 0
    for path in inputs:
        source = pq.read_metadata(path)
        data = path.read_bytes()
        if source.created_by != dest.created_by or not source.schema.equals(dest.schema):
            raise ValueError("writer or physical schema changed")
        for group in range(source.num_row_groups):
            for i in range(3):
                old = source.row_group(group).column(i)
                new = dest.row_group(index).column(i)
                if not (new.has_offset_index and new.has_column_index
                        and old.statistics.to_dict() == new.statistics.to_dict()
                        and old.compression == new.compression):
                    raise ValueError(f"missing index, changed statistics or codec for {index}/{i}")
                if i == 1:
                    a, b = old.bloom_filter_offset, new.bloom_filter_offset
                    n = old.bloom_filter_length
                    if not n or n != new.bloom_filter_length or data[a:a+n] != raw[b:b+n]:
                        raise ValueError(f"incorrect Bloom filter for group {index}")
                if i == 1 and index in (0, 2):
                    if "BYTE_STREAM_SPLIT" not in new.encodings or "PLAIN" in new.encodings:
                        raise ValueError(f"missing new encoding for group {index}")
                else:
                    a = old.dictionary_page_offset or old.data_page_offset
                    b = new.dictionary_page_offset or new.data_page_offset
                    if data[a:a+old.total_compressed_size] != raw[b:b+new.total_compressed_size]:
                        raise ValueError(f"changed unselected chunk {index}/{i}")
            index += 1
    if dest.num_row_groups != index:
        raise ValueError("unexpected group count")


def expect_failure(command, root, reason):
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    failed = subprocess.run(command, capture_output=True, text=True)
    if failed.returncode != 1 or reason not in failed.stderr:
        raise ValueError(f"expected {reason}: {failed}")
    if before != {p.name: p.read_bytes() for p in root.iterdir()}:
        raise ValueError("failure changed the directory")


def check(binary, version, root):
    output = root / "out.parquet"
    inputs = [root / "a.parquet", root / "b.parquet"]
    expected = pa.concat_tables([fixture(inputs[0], version, 0, 1024),
                                 fixture(inputs[1], version, 1024, 512)])
    command = [binary, output, *inputs]
    # Only the new interpreter sets limits, away from Arrow worker threads.
    limited = [sys.executable, "-c", """
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
os.execv(sys.argv[1], sys.argv[1:])
""", *command]
    expect_failure(limited, root, "File too large")
    last = inputs[-1]
    original = last.read_bytes()
    for col in (1, 2):
        chunk = pq.read_metadata(last).row_group(0).column(col)
        start = chunk.dictionary_page_offset or chunk.data_page_offset
        end = start + chunk.total_compressed_size
        damaged = bytearray(original)
        damaged[end-1] ^= 1
        last.write_bytes(damaged)
        expect_failure(command, root, "CRC mismatch")
        last.write_bytes(original)
    last.write_bytes(original[:end-1])
    expect_failure(command, root, "reading")
    last.write_bytes(original)
    subprocess.run(command, check=True)
    expect_failure(command, root, "publishing")
    check_data(output, expected)
    check_chunks(inputs, output)
    # Flip a byte in the final rewritten page to prove CRCs are still present.
    chunk = pq.read_metadata(output).row_group(2).column(1)
    damaged = bytearray(output.read_bytes())
    damaged[chunk.data_page_offset + chunk.total_compressed_size - 1] ^= 1
    try:
        pq.read_table(pa.BufferReader(damaged), page_checksum_verification=True)
    except OSError as error:
        if "checksum" not in str(error).lower():
            raise
    else:
        raise ValueError("rewritten page has no checksum")
    print(f"DataPage {version} passed full scans, filters, physical checks and failure cases")


if __name__ == "__main__":
    for page_version in ("1.0", "2.0"):
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(sys.argv[1]).resolve(), page_version, Path(tmp))

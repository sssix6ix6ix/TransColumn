"""Measure one Linux process per case and check the files outside the timer."""
import json
from pathlib import Path
import subprocess
import tempfile

import duckdb
import numpy as np
from pcodec import standalone
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PAGE = 65_536
PCO = ("classic3", "classic8", "auto8", "pco-copy")
PARQUET = ("plain", "plain-zstd", "tuned", "tuned-zstd",
           "parquet-copy", "recompress", "pco-to-parquet")


def build():
    messages = subprocess.check_output([
        "cargo", "build", "--locked", "--release", "-p", "transcolumn",
        "--example", "pcodec", "--message-format=json-render-diagnostics",
    ], cwd=ROOT)
    binary, = (m["executable"] for m in map(json.loads, messages.splitlines())
               if m.get("executable") and m["target"]["name"] == "pcodec")
    return binary


def reference(kind):
    i = np.arange(2 * PAGE, dtype=np.int64)
    if kind == "i64":
        values = 1000 * i + i % 11
        values.reshape(2, PAGE)[:, :5] = [-(2**63), 2**63 - 1, -1, 0, 1]
    else:
        values = (i % 10_007 - 5003) / 100.0
        values.view(np.uint64).reshape(2, PAGE)[:, :9] = [
            1 << 63, 0, 0xFFF0000000000000, 0x7FF0000000000000, 1,
            0xFFEFFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF,
            0x7FF8000000000042, 0xFFF8000000001234,
        ]
    return values


def verify(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def check_parquet(path, mode, tuned, expected, db):
    with pq.ParquetFile(path) as file:
        assert file.num_row_groups == 1
        col = file.metadata.row_group(0).column(0)
        encoding = "PLAIN" if mode.startswith("plain") else tuned
        assert encoding in col.encodings and not col.has_dictionary_page
        assert col.compression == ("UNCOMPRESSED" if mode in ("plain", "tuned") else "ZSTD")
        for table in (file.read(), db.read_parquet(str(path)).to_arrow_table()):
            assert table.column_names == ["x"] and table["x"].null_count == 0
            verify(table["x"].combine_chunks().to_numpy(), expected)
        start = col.data_page_offset
        return path.read_bytes()[start:start + col.total_compressed_size]


def main():
    binary = build()
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect(config={"threads": 1}) as db:
        for kind, tuned in (("i64", "DELTA_BINARY_PACKED"), ("f64", "BYTE_STREAM_SPLIT")):
            expected = reference(kind)
            chunks = {}
            for mode in PCO + PARQUET:
                path = Path(tmp) / f"{kind}-{mode}"
                stats = subprocess.check_output([binary, kind, mode, path], text=True)
                if mode in PCO:
                    verify(standalone.simple_decompress(path.read_bytes()), expected)
                else:
                    chunks[mode] = check_parquet(path, mode, tuned, expected, db)
                print(stats, end="", flush=True)
            assert chunks["parquet-copy"] == chunks["tuned-zstd"]


if __name__ == "__main__":
    main()

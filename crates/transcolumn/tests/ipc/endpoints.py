"""Read both files from the independent Rust writers."""

import sys

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

schema = pa.schema([
    pa.field("city", pa.string(), metadata={b"language": b"ru"}),
    pa.field("payload", pa.binary()),
], metadata={b"source": b"external"})
expected = pa.Table.from_pydict({
    "city": ["Москва", None, "", "a\x00b"],
    "payload": [None, b"", b"\xff\x00", b"abc"],
}, schema=schema)
if sys.argv[1] == "empty":
    expected = expected.slice(0, 0)

with pa.ipc.open_file("out.arrow") as reader:
    assert reader.read_all().equals(expected, check_metadata=True)
assert pq.read_table("out.parquet").equals(expected, check_metadata=True)
with duckdb.connect(config={"threads": 1}) as db:
    assert db.read_parquet("out.parquet").to_arrow_table().equals(expected)

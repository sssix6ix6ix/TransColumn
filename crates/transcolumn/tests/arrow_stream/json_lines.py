"""Cross-check both JSON Lines directions with Python's json and PyArrow."""

from decimal import Decimal
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


rows = read_json("input.jsonl")
assert rows[0]["id"] == 2**53 + 1
assert rows[1]["id"] == 2**64 - 1
assert [r["text"] for r in rows] == ["東京\nОмск 😄", "", None]
for path, table in [
    ("rows.parquet", pq.read_table("rows.parquet")),
    ("rows.arrow", pa.ipc.open_file("rows.arrow").read_all()),
]:
    assert table.schema.field("id").type == pa.uint64()
    assert table.schema.field("price").type == pa.decimal128(38, 2)
    assert table.schema.field("at").type == pa.timestamp("ns", "UTC")
    for key in rows[0]:
        column = table[key]
        expected = [row[key] for row in rows]
        if key == "at":
            column = column.cast(pa.int64())
        if key == "price":
            expected = [Decimal(v) if v is not None else None for v in expected]
        assert column.to_pylist() == expected, (path, key)
    exported = read_json(path + ".jsonl")
    assert exported == rows
    assert all(type(row["id"]) is int and type(row["n"]) is int for row in exported)

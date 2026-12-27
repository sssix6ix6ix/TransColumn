"""Read a TransColumn sidecar as part of a temporary, single-file Delta table."""

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from deltalake import DeltaTable, QueryBuilder


def identity(data):
    return {
        "uri": data.as_uri(),
        "version": hashlib.sha256(data.read_bytes()).hexdigest(),
        "rows": pq.read_metadata(data).num_rows,
    }


def verify(data, descriptor):
    root = data.parent
    log = root / "_delta_log"
    log.mkdir()
    schema = {
        "type": "struct",
        "fields": [{"name": "id", "type": "long", "nullable": True, "metadata": {}}],
    }
    protocol = {
        "minReaderVersion": 3,
        "minWriterVersion": 7,
        "readerFeatures": ["deletionVectors"],
        "writerFeatures": ["deletionVectors"],
    }
    metadata = {
        "id": "00000000-0000-4000-8000-000000000058",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": json.dumps(schema),
        "partitionColumns": [],
        "configuration": {"delta.enableDeletionVectors": "true"},
    }
    add = {
        "path": data.name,
        "partitionValues": {},
        "size": data.stat().st_size,
        "modificationTime": data.stat().st_mtime_ns // 1_000_000,
        "dataChange": True,
        "stats": json.dumps({"numRecords": 136, "tightBounds": False}),
        "deletionVector": descriptor,
    }
    with (log / "00000000000000000000.json").open("x", encoding="utf-8") as out:
        for entry in [{"protocol": protocol}, {"metaData": metadata}, {"add": add}]:
            print(json.dumps(entry), file=out)

    table = DeltaTable(str(root))
    [vector] = pa.table(table.deletion_vectors()).to_pylist()
    if vector["filepath"] != data.as_uri():
        raise AssertionError("Unexpected data file")
    deleted = [i for i, keep in enumerate(vector["selection_vector"]) if not keep]
    if deleted != list(range(100, 132)) or len(deleted) != descriptor["cardinality"]:
        raise AssertionError(f"Unexpected deleted positions: {deleted}")
    query = QueryBuilder().register("sample", table)
    rows = pa.table(query.execute("SELECT id FROM sample ORDER BY id"))
    if rows.column("id").to_pylist() != [*range(100), *range(132, 136)]:
        raise AssertionError("Unexpected visible rows")
    print(f"Delta OK: {len(deleted)} deleted, {len(rows)} visible")


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve() / "2.parquet"
    if len(sys.argv) == 2:
        with path.open("xb") as out:
            pq.write_table(pa.table({"id": range(136)}), out, row_group_size=60)
        print(json.dumps(identity(path)))
    else:
        if identity(path) != json.loads(sys.argv[2]):
            raise AssertionError("Parquet file changed during transfer")
        verify(path, json.loads(sys.argv[3]))

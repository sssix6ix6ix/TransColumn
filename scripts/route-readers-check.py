"""Check table conversions with readers independent of the Rust adapters.

Use PyArrow 27.0.0, pylance 15.0.0, vortex-data 0.99.0 and fastavro 1.15.0.
The Rust route tests cover registration, rejected pairs and publication.
"""

import argparse
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import fastavro
from lance.file import LanceFileReader, LanceFileWriter
import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx


AVRO_SCHEMA = {
    "name": "Row",
    "type": "record",
    "fields": [{"name": "id", "type": ["null", "int"]}],
}


def convert(binary, source, target):
    args = [binary, "convert", source, target,
            "--from", source.suffix[1:], "--to", target.suffix[1:]]
    if source.suffix == ".pg-copy":
        args.extend(["--schema", "id:INTEGER", "--batch-size", "2048"])
    subprocess.run(args, check=True)


def inputs(binary, root, table):
    ipc = root / "in.ipc"
    with pa.ipc.new_file(ipc, table.schema) as writer:
        writer.write_table(table, max_chunksize=1023)
    yield ipc

    parquet = root / "in.parquet"
    pq.write_table(table, parquet, row_group_size=2049)
    yield parquet

    vortex = root / "in.vortex"
    vx.io.write(table, str(vortex))
    yield vortex

    lance = root / "in.lance"
    with LanceFileWriter(str(lance), table.schema, version="2.2", data_cache_bytes=1) as writer:
        for batch in table.to_batches(max_chunksize=1025):
            writer.write_batch(batch)
    yield lance

    copy = root / "in.pg-copy"
    with copy.open("wb") as stream:
        stream.write(b"PGCOPY\n\xff\r\n\0" + bytes(8))
        for value in table["id"].to_pylist():
            stream.write(struct.pack(">hi", 1, -1) if value is None
                         else struct.pack(">hii", 1, 4, value))
        stream.write(struct.pack(">h", -1))
    yield copy

    # Use the canonical Avro record. Arbitrary writer schemas add Arrow
    # metadata which not all destinations can preserve. Always compare with
    # the original array, never a round trip through the same adapter.
    for fmt in ("avro", "clickhouse-native"):
        source = root / f"in.{fmt}"
        convert(binary, ipc, source)
        yield source


def read(path):
    if path.suffix == ".vortex":
        return vx.open(str(path)).to_arrow().read_all()
    if path.suffix == ".lance":
        return LanceFileReader(str(path)).read_all().to_table()
    with path.open("rb") as stream:
        reader = fastavro.reader(stream)
        assert reader.writer_schema == AVRO_SCHEMA, (path, reader.writer_schema)
        return pa.Table.from_pylist(list(reader), schema=pa.schema([("id", pa.int32())]))


def check(binary, root):
    # Nonzero offset and a partial final batch. Nulls near batch boundaries
    # expose readers that reset the validity bitmap or skip its first bit.
    ids = pa.array([None if i % 11 == 0 else 13 * i - 40000 for i in range(8200)], pa.int32())
    expected = pa.table({"id": ids.slice(5, 8193)})
    for source in inputs(binary, root, expected):
        for fmt in ("vortex", "lance", "avro"):
            target = root / f"from-{source.suffix[1:]}.{fmt}"
            convert(binary, source, target)
            actual = read(target)
            assert actual.equals(expected, check_metadata=True), (target, actual.schema)
        print(f"{source.suffix[1:]} → Vortex, Lance and Avro OK, {len(expected)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/transcolumn")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(args.binary, Path(tmp))

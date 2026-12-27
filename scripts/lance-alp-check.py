"""Check codec selection and exact Float64 bits with pylance 15.0.0."""
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory

import pyarrow as pa
from lance.file import LanceFileReader, LanceFileWriter


def check(path, rows, expected_codec):
    schema = pa.schema([pa.field("x", pa.float64(), nullable=False,
                                 metadata={b"lance-encoding:alp": b"on"})])
    values = [i / 4 for i in range(rows)]
    values[0] = unpack("<d", pack("<Q", 0x7FF8000000000042))[0]
    values[1] = -0.0
    values[1023] = float("-inf")
    values[1024] = float("inf")
    values[1025] = unpack("<d", pack("<Q", 1))[0]
    values[-1] = unpack("<d", pack("<Q", 0xFFF8000000000055))[0]
    with LanceFileWriter(str(path), schema, version="2.3") as writer:
        writer.write_batch(pa.record_batch([pa.array(values)], schema=schema))

    reader = LanceFileReader(str(path))
    page, = reader.metadata().columns[0].pages
    assert f"{expected_codec}(" in page.encoding, page.encoding
    column = reader.read_all().to_table().column(0)
    assert column.type == pa.float64() and column.null_count == 0
    assert len(column) == rows
    for i, (src, dst) in enumerate(zip(values, column.to_pylist())):
        assert pack("<d", src) == pack("<d", dst), i
    print(f"Float64 {expected_codec} {rows} rows OK")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp) / "blocks.lance", 2048, "Alp")
        check(Path(tmp) / "tail.lance", 2049, "Flat")

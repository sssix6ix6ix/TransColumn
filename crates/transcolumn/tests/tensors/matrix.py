"""Read the Rust matrix writer's files independently, including both empty axes."""

import struct

import pyarrow as pa
import pyarrow.parquet as pq


pattern = struct.pack("<6I", 0x80000000, 0x3FC00000, 0x7FC12345,
                      0xC0100000, 0x42290000, 1)
for rows, width in [(5, 3), (0, 3), (5, 0), (0, 0)]:
    stem = f"{rows}x{width}"
    for table in [
        pa.ipc.open_file(stem + ".arrow").read_all(),
        pq.ParquetFile(stem + ".parquet").read(),
    ]:
        field = table.schema.field("embedding")
        assert pa.types.is_fixed_size_list(field.type)
        assert field.type.value_type == pa.float32()
        assert (table.num_rows, field.type.list_size) == (rows, width)
        assert field.metadata[b"transcolumn.matrix.rows"] == str(rows).encode()
        assert field.metadata[b"transcolumn.matrix.order"] == b"C"
        assert field.metadata[b"transcolumn.matrix.byte_order"] == b"little"
        column = table["embedding"]
        assert not column.null_count
        assert all(not chunk.values.null_count for chunk in column.chunks)
        data = b"".join(chunk.values.to_numpy().tobytes() for chunk in column.chunks)
        assert data == (pattern * 3)[:4 * rows * width]

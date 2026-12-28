"""Round-trip canonical rank-one COO vectors through an Arrow IPC table."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa


FIXTURE = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures/sparse.arrow"
SCHEMA = pa.schema([
    pa.field("size", pa.int64(), nullable=False),
    pa.field("indices", pa.list_(pa.field("item", pa.int64(), nullable=False)), nullable=False),
    pa.field("values", pa.list_(pa.field("item", pa.float32(), nullable=False)), nullable=False),
])
# Logical length and the number of stored coordinates are independent.
CASES = [
    (0, [], []),
    (9, [], []),
    (9, [2], [0.0]),
    (9, [0, 2, 5, 8], [1.5, 0.0, -0.0, -2.25]),
    (2**40 + 1, [1, 2**40], [-3.5, 0.25]),
]


def as_coo(size, indices, values):
    if not 0 <= size <= 2**63 - 1:
        raise ValueError("invalid vector size")
    if indices.dtype != np.int64 or values.dtype != np.float32:
        raise ValueError("expected Int64 indices and Float32 values")
    if indices.ndim != 1 or indices.shape != values.shape:
        raise ValueError("expected one value per coordinate")
    if np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("coordinate out of bounds")
    if np.any(indices[1:] <= indices[:-1]):
        raise ValueError("coordinates must be strictly increasing")
    # PyArrow reads the value buffer as contiguous even for a strided view.
    # Pack only the stored entries. Rank one needs a single coordinate column.
    entries = np.ascontiguousarray(values)
    coords = np.ascontiguousarray(indices).reshape(-1, 1)
    return pa.SparseCOOTensor.from_numpy(entries, coords, (size,))


def encode():
    sizes, indices, values = [], [], []
    for size, coords, data in CASES:
        vector = as_coo(size, np.array(coords, np.int64), np.array(data, np.float32))
        # to_numpy returns just the stored entries and their coordinates.
        entries, positions = vector.to_numpy()
        sizes.append(vector.shape[0])
        indices.append(positions[:, 0])
        values.append(entries[:, 0])
    batch = pa.record_batch([sizes, indices, values], schema=SCHEMA)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, SCHEMA) as writer:
        writer.write_batch(batch)
    return sink.getvalue()


def check_ipc(source):
    with pa.ipc.open_file(source) as reader:
        if reader.schema != SCHEMA or reader.num_record_batches != 1:
            raise ValueError("unexpected sparse vector schema or batch count")
        batch = reader.get_batch(0)
        batch.validate(full=True)
        for row, (size, coords, data) in zip(range(batch.num_rows), CASES, strict=True):
            length, indices, values = (column[row] for column in batch.columns)
            if not (length.is_valid and indices.is_valid and values.is_valid):
                raise ValueError("NULL vector component")
            if indices.values.null_count or values.values.null_count:
                raise ValueError("NULL coordinate or value")
            vector = as_coo(length.as_py(), indices.values.to_numpy(), values.values.to_numpy())
            entries, positions = vector.to_numpy()
            if (vector.shape != (size,) or positions.shape != (len(coords), 1)
                    or not np.array_equal(positions[:, 0], coords)
                    or entries.tobytes() != np.array(data, np.float32).tobytes()):
                raise ValueError(f"sparse vector changed in row {row}")


def check_sparse():
    check_ipc(encode())
    check_ipc(str(FIXTURE))

    # Non-contiguous views must keep each value paired with its coordinate.
    coords = np.arange(5, dtype=np.int64)[::2]
    data = np.array([1.5, 99, -0.0, 99, -2.25], np.float32)[::2]
    entries, positions = as_coo(5, coords, data).to_numpy()
    if not np.array_equal(positions[:, 0], coords) or entries.tobytes() != data.tobytes():
        raise ValueError("strided COO input changed")

    for size, indices, values in [
        (-1, [], []), (0, [0], [1]), (3, [-1], [1]), (3, [3], [1]),
        (3, [1, 1], [1, -1]), (3, [2, 0], [0, 1]), (3, [1], []),
    ]:
        try:
            as_coo(size, np.array(indices, np.int64), np.array(values, np.float32))
        except ValueError:
            continue
        raise ValueError(f"accepted invalid sparse vector: {size}, {indices}, {values}")
    print("Sparse COO and Arrow IPC OK", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write the IPC reference to stdout")
    if parser.parse_args().emit:
        sys.stdout.buffer.write(encode())
    else:
        check_sparse()

"""Exercise one dense float32 matrix through the native format readers."""
import argparse
from io import BytesIO
import sys

import numpy as np
import pyarrow as pa
from safetensors import SafetensorError
from safetensors.numpy import load, save


def matrix():
    # Non-square, with -0.0, a NaN payload and the smallest positive subnormal.
    return np.array([[0x80000000, 0x3FC00000, 0x7FC12345],
                     [0xC0100000, 0x42290000, 0x00000001]], dtype="<u4").view("<f4")


def check_layout(array):
    if array.ndim != 2 or array.dtype.str != "<f4":
        raise ValueError("expected a two-dimensional little-endian float32 array")
    # Empty arrays have no addressable elements. NumPy and Arrow can assign
    # different strides to them without changing either axis.
    if array.size and array.strides != (array.shape[1] * 4, 4):
        raise ValueError("expected packed row-major strides")


def compare(actual, expected):
    check_layout(actual)
    if actual.shape != expected.shape or actual.tobytes() != expected.tobytes():
        raise ValueError("tensor shape or float32 bits changed")


def npy_bytes(array):
    out = BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def round_trip(source):
    check_layout(source)
    npy = npy_bytes(source)
    values = np.load(BytesIO(npy), allow_pickle=False)
    compare(values, source)

    # Put another tensor first so data_offsets for the matrix start at 4.
    safe = save({"aux": np.array([12], dtype="<f4"), "embedding": values})
    selected = load(safe)["embedding"]
    compare(selected, source)

    sink = pa.BufferOutputStream()
    pa.ipc.write_tensor(pa.Tensor.from_numpy(selected), sink)
    tensor = sink.getvalue()
    restored = pa.ipc.read_tensor(tensor).to_numpy()
    compare(restored, source)

    rows, width = restored.shape
    # With width zero the length cannot be inferred from the child buffer.
    flat = pa.array(restored.reshape(-1), type=pa.float32(), from_pandas=False)
    lists = pa.Array.from_buffers(pa.list_(pa.float32(), width), rows, [None], children=[flat])
    batch = pa.record_batch({"embedding": lists})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, batch.schema) as writer:
        writer.write_batch(batch)
    table = sink.getvalue()
    with pa.ipc.open_file(table) as reader:
        column = reader.get_batch(0)["embedding"]
        if column.null_count or column.values.null_count:
            raise ValueError("NULL cannot be represented in a dense tensor")
        result = column.values.to_numpy().reshape(len(column), column.type.list_size)
        compare(result, source)
        compare(np.load(BytesIO(npy_bytes(result)), allow_pickle=False), source)
    return {"npy": npy, "safetensors": safe, "tensor": tensor, "arrow": table}


def check_tensors():
    values = matrix()
    encoded = round_trip(values)
    for shape in [(0, 3), (2, 0), (0, 0)]:
        round_trip(np.empty(shape, dtype="<f4"))

    for invalid in [values.T, np.asfortranarray(values), values[:, ::2], values[::-1],
                    values.astype(">f4"), values.astype("<f8"), values.ravel()]:
        try:
            round_trip(invalid)
        except ValueError:
            continue
        raise ValueError(f"accepted {invalid.dtype}, {invalid.shape}, {invalid.strides}")

    for kind, read, error in [
        ("npy", lambda b: np.load(BytesIO(b), allow_pickle=False), ValueError),
        ("safetensors", load, SafetensorError),
        ("tensor", pa.ipc.read_tensor, OSError),
        ("arrow", pa.ipc.open_file, pa.ArrowInvalid),
    ]:
        try:
            read(encoded[kind][:-1])
        except error:
            continue
        raise ValueError(f"accepted truncated {kind}")
    print("NPY, SafeTensors, Arrow Tensor and FixedSizeList OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", choices=["npy", "safetensors", "tensor", "arrow"],
                        help="write a single reference to stdout")
    kind = parser.parse_args().emit
    if kind:
        sys.stdout.buffer.write(round_trip(matrix())[kind])
    else:
        check_tensors()

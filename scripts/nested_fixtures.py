"""Generate or verify the two Arrow IPC references with PyArrow 27.0.0."""
import argparse
from pathlib import Path
import sys

import pyarrow as pa


FIXTURES = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures"


def enum_batches():
    # Same keys, different meanings. The second dictionary replaces the first.
    keys = pa.array([0, None, 2, 1], pa.int8())
    for labels in [["red", "blue", ""], ["blue", "green", "red"]]:
        colors = pa.DictionaryArray.from_arrays(keys, pa.array(labels))
        yield pa.record_batch({"color": colors})


def unions(tags, numbers, texts):
    # Keep the tag even for a null payload. Sparse children use row offsets,
    # dense children store just the values selected by that tag.
    codes = pa.array(tags, pa.int8())
    fields = dict(field_names=["number", "text"], type_codes=[3, 7])
    children = [pa.array(numbers, pa.int32()), pa.array(texts, pa.string())]
    sparse = pa.UnionArray.from_sparse(codes, children, **fields)
    counts = dict.fromkeys(fields["type_codes"], 0)
    offsets = []
    for tag in tags:
        offsets.append(counts[tag])
        counts[tag] += 1
    compact = [child.filter(pa.array([t == code for t in tags]))
               for child, code in zip(children, fields["type_codes"], strict=True)]
    dense = pa.UnionArray.from_dense(codes, pa.array(offsets, pa.int32()), compact, **fields)
    return {"dense": dense, "sparse": sparse}


def nested_batches():
    items = pa.list_(pa.int32())
    attrs = pa.map_(pa.string(), pa.int32())
    yield pa.record_batch({
        "items": pa.array([None, [], [5, None, -2], [None]], items),
        # A null parent masks even non-null child values.
        "pair": pa.StructArray.from_arrays(
            [pa.array([99, None, 0, 1], pa.int32()), pa.array(["hidden", None, "", None])],
            names=["n", "s"], mask=pa.array([True, False, False, False])),
        "empty": pa.array([{}, None, {}, {}], pa.struct([])),
        "attrs": pa.array([None, [], [("z", 2), ("a", None)], [("k", None)]], attrs),
        **unions([3, 7, 3, 7], [-1, None, 0, None], [None, "", None, None]),
    })
    yield pa.record_batch({
        "items": pa.array([[], [0], [None, 2], None], items),
        "pair": pa.array([None, {"n": None, "s": "x"}, {"n": -1, "s": ""}, {}],
                         pa.struct([("n", pa.int32()), ("s", pa.string())])),
        "empty": pa.array([None, {}, {}, None], pa.struct([])),
        "attrs": pa.array([[], [("", 0)], [("k", -3)], None], attrs),
        **unions([3, 7, 7, 3], [None, None, None, 7], [None, "x", "", None]),
    })


def read_enum():
    with pa.ipc.open_stream(str(FIXTURES / "enum.arrows")) as stream:
        return list(stream)


def check_nested():
    for batch, expected in zip(read_enum(), enum_batches(), strict=True):
        batch.validate(full=True)
        if not batch.equals(expected, check_metadata=True):
            raise ValueError("Enum keys or dictionary changed")
    with pa.ipc.open_file(str(FIXTURES / "nested.arrow")) as reader:
        for i, expected in zip(range(reader.num_record_batches), nested_batches(), strict=True):
            batch = reader.get_batch(i)
            batch.validate(full=True)
            if not batch.equals(expected, check_metadata=True):
                raise ValueError(f"nested Arrow batch {i} changed")
    print("Arrow Enum and nested types OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", choices=["enum", "nested"], help="write IPC bytes to stdout")
    mode = parser.parse_args().emit
    if mode is None:
        check_nested()
    else:
        writer, batches = ((pa.ipc.new_stream, enum_batches) if mode == "enum"
                           else (pa.ipc.new_file, nested_batches))
        first, second = batches()
        with writer(sys.stdout.buffer, first.schema) as out:
            out.write_batch(first)
            out.write_batch(second)

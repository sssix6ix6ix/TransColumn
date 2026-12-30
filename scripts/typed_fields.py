"""Compare native document readers with direct extraction into Arrow buffers."""
from statistics import median
from struct import pack
from time import process_time

import bson
import cbor2
import msgpack
import pyarrow as pa


SCHEMA = pa.schema([
    pa.field("id", pa.int32(), nullable=False),
    pa.field("name", pa.string(), nullable=False),
    pa.field("data", pa.binary()),
    pa.field("data_present", pa.bool_(), nullable=False),
])
ROWS = (
    {"id": -(1 << 31), "name": "лёд"},
    {"name": "", "data": None, "id": (1 << 31) - 1},
    {"id": 0, "name": "cat", "data": b""},
    {"data": b"\x00\xffA", "id": 42, "name": "a\0b"},
)


class Reader:
    def __init__(self, document):
        self.raw = document
        self.pos = 0

    def take(self, size):
        end = self.pos + size
        if size < 0 or end > len(self.raw):
            raise ValueError("invalid length or truncated document")
        value = self.raw[self.pos:end]
        self.pos = end
        return value

    def byte(self):
        return self.take(1)[0]

    def number(self, size, signed=False, order="big"):
        return int.from_bytes(self.take(size), order, signed=signed)


def bson_fields(reader):
    def integer(size=4):
        return reader.number(size, signed=True, order="little")

    if integer() != len(reader.raw):
        raise ValueError("wrong BSON length")
    while tag := reader.byte():
        end = reader.raw.index(b"\0", reader.pos)
        key = reader.take(end - reader.pos + 1)[:-1]
        if tag in (0x10, 0x12):
            yield key, "int", integer(4 if tag == 0x10 else 8)
        elif tag == 0x02:
            text = reader.take(integer() - 1)
            if reader.byte() != 0:
                raise ValueError("unterminated BSON string")
            yield key, "text", text
        elif tag == 0x05:
            size = integer()
            if reader.byte() != 0:
                raise ValueError("expected BSON generic binary")
            yield key, "binary", reader.take(size)
        elif tag == 0x0A:
            yield key, "null", None
        else:
            raise ValueError("unsupported BSON type")


def msgpack_fields(reader):
    def value():
        tag = reader.byte()
        if tag < 0x80 or tag >= 0xE0:
            return "int", tag if tag < 0x80 else tag - 256
        if 0xCC <= tag <= 0xD3:
            return "int", reader.number(1 << (tag & 3), signed=tag >= 0xD0)
        if 0xA0 <= tag <= 0xBF:
            return "text", reader.take(tag & 31)
        if 0xD9 <= tag <= 0xDB:
            return "text", reader.take(reader.number(1 << (tag - 0xD9)))
        if 0xC4 <= tag <= 0xC6:
            return "binary", reader.take(reader.number(1 << (tag - 0xC4)))
        if tag == 0xC0:
            return "null", None
        raise ValueError("unsupported MessagePack type")

    tag = reader.byte()
    if 0x80 <= tag <= 0x8F:
        count = tag & 15
    elif tag in (0xDE, 0xDF):
        count = reader.number(2 if tag == 0xDE else 4)
    else:
        raise ValueError("expected MessagePack map")
    for _ in range(count):
        kind, key = value()
        if kind != "text":
            raise ValueError("expected MessagePack text key")
        yield key, *value()


def cbor_fields(reader):
    def header():
        major, info = divmod(reader.byte(), 32)
        if info < 24:
            return major, info
        if info > 27 or major == 7:
            raise ValueError("unsupported CBOR length or simple value")
        return major, reader.number(1 << (info - 24))

    major, count = header()
    if major != 5:
        raise ValueError("expected CBOR map")
    for _ in range(count):
        major, size = header()
        if major != 3:
            raise ValueError("expected CBOR text key")
        key = reader.take(size)
        major, arg = header()
        if major in (0, 1):
            yield key, "int", arg if major == 0 else -1 - arg
        elif major in (2, 3):
            yield key, "binary" if major == 2 else "text", reader.take(arg)
        elif (major, arg) == (7, 22):
            yield key, "null", None
        else:
            raise ValueError("unsupported CBOR type")


def direct(fields, documents):
    def append(buffer, value):
        if len(buffer) + len(value) >= 1 << 31:
            raise ValueError("offset outside Int32")
        buffer.extend(value)

    size = len(documents)
    ids, names, data = bytearray(), bytearray(), bytearray()
    name_offsets, data_offsets = bytearray(4), bytearray(4)
    present, valid = bytearray((size + 7) // 8), bytearray((size + 7) // 8)
    for index, document in enumerate(documents):
        reader = Reader(document)
        seen = set()
        for key, kind, value in fields(reader):
            if key in seen:
                raise ValueError(f"duplicate key {key!r}")
            seen.add(key)
            if key == b"id" and kind == "int":
                if not -(1 << 31) <= value < 1 << 31:
                    raise ValueError("id outside Int32")
                ids.extend(pack("<i", value))
            elif key == b"name" and kind == "text":
                append(names, value)
            elif key == b"data" and kind in ("binary", "null"):
                byte, bit = divmod(index, 8)
                present[byte] |= 1 << bit
                if kind == "binary":
                    valid[byte] |= 1 << bit
                    append(data, value)
            else:
                raise ValueError(f"unexpected field {key!r} of type {kind}")
        if reader.pos != len(document):
            raise ValueError("trailing bytes")
        if not {b"id", b"name"} <= seen:
            raise ValueError("missing required field")
        name_offsets.extend(pack("<i", len(names)))
        data_offsets.extend(pack("<i", len(data)))

    def array(dtype, *buffers):
        return pa.Array.from_buffers(dtype, size, [
            None if buf is None else pa.py_buffer(buf) for buf in buffers
        ])

    batch = pa.record_batch([
        array(pa.int32(), None, ids),
        array(pa.string(), None, name_offsets, names),
        array(pa.binary(), valid, data_offsets, data),
        array(pa.bool_(), None, present),
    ], schema=SCHEMA)
    batch.validate(full=True)  # Includes UTF-8 validation for name.
    return batch


FORMATS = {
    "BSON": (bson.encode, bson.decode, bson_fields),
    "MessagePack": (msgpack.packb, msgpack.unpackb, msgpack_fields),
    "CBOR": (cbor2.dumps, cbor2.loads, cbor_fields),
}


def baseline(decode, documents):
    rows = []
    for document in documents:
        row = decode(document)
        row["data_present"] = "data" in row
        rows.append(row)
    batch = pa.RecordBatch.from_pylist(rows, schema=SCHEMA)
    batch.validate(full=True)
    return batch


def measure(convert, reader, documents, expected):
    elapsed = []
    for _ in range(6):
        start = process_time()
        batch = convert(reader, documents)
        elapsed.append(process_time() - start)
        if not batch.equals(expected):
            raise ValueError("Arrow schema or values changed")
        del batch
    return round(1000 * median(elapsed[1:]), 2)


def main():
    repeats = 4096
    expected = pa.record_batch([
        [row["id"] for row in ROWS] * repeats,
        [row["name"] for row in ROWS] * repeats,
        [row.get("data") for row in ROWS] * repeats,
        [False, True, True, True] * repeats,
    ], schema=SCHEMA)
    for name, (encode, decode, fields) in FORMATS.items():
        sample = tuple(map(encode, ROWS))
        if tuple(map(decode, sample)) != ROWS:
            raise ValueError(f"{name} reference did not round-trip")
        documents = sample * repeats
        control = measure(baseline, decode, documents, expected)
        raw = measure(direct, fields, documents, expected)
        print(name, len(documents), "rows", sum(map(len, documents)), "bytes",
              control, "ms CPU via dict,", raw, "ms CPU direct")


if __name__ == "__main__":
    main()

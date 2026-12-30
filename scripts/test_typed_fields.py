"""Verify typed extraction against independent readers and malformed inputs."""
import unittest

import bson
import cbor2
import msgpack

from typed_fields import FORMATS, ROWS, SCHEMA, baseline, direct


class TypedFields(unittest.TestCase):
    def test_reference(self):
        for name, (encode, decode, fields) in FORMATS.items():
            with self.subTest(format=name):
                rows = ROWS * 2 + ROWS[:3]  # Cross the bitmap byte boundary.
                docs = list(map(encode, rows))
                self.assertEqual(tuple(map(decode, docs)), rows)
                batch = direct(fields, docs)
                self.assertEqual(batch.schema, SCHEMA)
                self.assertTrue(batch.equals(baseline(decode, docs)))
                self.assertEqual(batch["data"].to_pylist(), [row.get("data") for row in rows])
                self.assertEqual(batch["data_present"].to_pylist(), ["data" in row for row in rows])
                empty = direct(fields, [])
                self.assertEqual(empty.schema, SCHEMA)
                self.assertEqual(empty.num_rows, 0)

    def test_length_and_integer_widths(self):
        rows = [
            {"id": number, "name": "x" * size, "data": b"\xff" * size}
            for number, size in zip((-1, -129, 128, 256, 65536), (23, 24, 32, 256, 65536))
        ]
        for name, (encode, decode, fields) in FORMATS.items():
            with self.subTest(format=name):
                docs = list(map(encode, rows))
                self.assertTrue(direct(fields, docs).equals(baseline(decode, docs)))

    def test_overflow(self):
        for name, (encode, decode, fields) in FORMATS.items():
            for number in (-(1 << 31) - 1, 1 << 31):
                with self.subTest(format=name, number=number):
                    doc = encode({"id": number, "name": ""})
                    self.assertEqual(decode(doc)["id"], number)
                    with self.assertRaisesRegex(ValueError, "outside Int32"):
                        direct(fields, [doc])

    def test_wide_integers(self):
        encode, _, fields = FORMATS["BSON"]
        doc = encode({"id": bson.Int64(-42), "name": "x"})
        self.assertEqual(direct(fields, [doc])["id"].to_pylist(), [-42])
        for name in ("MessagePack", "CBOR"):
            encode, _, fields = FORMATS[name]
            doc = encode({"id": (1 << 64) - 1, "name": "x"})
            with self.subTest(format=name), self.assertRaisesRegex(ValueError, "outside Int32"):
                direct(fields, [doc])

    def test_duplicate_id(self):
        # Encoded pairs id=1, id=2, name="x". A dict already lost the first id.
        for name, raw in {
            "BSON": "21000000 1069640001000000 1069640002000000 026e616d6500020000007800 00",
            "MessagePack": "83 a2696401 a2696402 a46e616d65a178",
            "CBOR": "a3 62696401 62696402 646e616d656178",
        }.items():
            with self.subTest(format=name):
                _, decode, fields = FORMATS[name]
                doc = bytes.fromhex(raw)
                self.assertEqual(decode(doc), {"id": 2, "name": "x"})
                with self.assertRaisesRegex(ValueError, "duplicate key"):
                    direct(fields, [doc])

    def test_incompatible_schema(self):
        valid = {"id": 1, "name": "x"}
        for name, (encode, _, fields) in FORMATS.items():
            for row in (
                {"id": 1}, {"name": "x"}, dict(valid, unknown=1),
                dict(valid, id=None), dict(valid, id=True), dict(valid, id=1.0),
                dict(valid, name=b"x"), dict(valid, data="x"),
                dict(valid, data={"key": 1}), dict(valid, data=[1]),
            ):
                with self.subTest(format=name, row=row), self.assertRaises(ValueError):
                    direct(fields, [encode(valid), encode(row)])

    def test_extensions(self):
        for name, value in {
            "BSON": bson.Binary(b"x", subtype=128),
            "MessagePack": msgpack.ExtType(1, b"x"),
            "CBOR": cbor2.CBORTag(42, b"x"),
        }.items():
            encode, _, fields = FORMATS[name]
            with self.subTest(format=name), self.assertRaises(ValueError):
                direct(fields, [encode({"id": 1, "name": "", "data": value})])

    def test_malformed(self):
        for name, (encode, _, fields) in FORMATS.items():
            doc = encode({"name": "abc", "id": 1, "data": b"\xff"})
            for bad in [doc[:n] for n in range(len(doc))] + [
                doc + b"\0", doc.replace(b"abc", b"ab\xff")
            ]:
                with self.subTest(format=name, raw=bad), self.assertRaises(ValueError):
                    direct(fields, [bad])


if __name__ == "__main__":
    unittest.main()

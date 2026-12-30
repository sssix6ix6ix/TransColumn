"""Exercise raw LZ4 block boundaries with independent Arrow decoders."""
from random import Random
import unittest

import pyarrow as pa

from lz_sequences import transfer


class LzSequences(unittest.TestCase):
    def check_block(self, block, expected):
        size = len(expected)
        self.assertEqual(pa.decompress(block, size, "lz4_raw", asbytes=True), expected)
        result = transfer(block, size)
        self.assertEqual(pa.decompress(result, size, "snappy", asbytes=True), expected)
        return result

    def test_minimal_match_with_overlap(self):
        block = bytes.fromhex("13 61 01 00 50 61 61 61 61 61")
        result = self.check_block(block, b"a" * 13)
        self.assertEqual(result, bytes.fromhex("0d 00 61 1a 01 00 10 61 61 61 61 61"))

    def test_literals_and_size_prefix(self):
        for size in (0, 14, 15, 60, 61, 127, 128, 256, 257, 270, 16383, 16384, 65536, 65537):
            with self.subTest(size=size):
                data = Random(42).randbytes(size)
                block = pa.compress(data, "lz4_raw", asbytes=True)
                self.check_block(block, data)

    def test_match_lengths(self):
        for length in (4, 18, 19, 63, 64, 65, 128, 274, 529):
            with self.subTest(length=length):
                # One literal, a match at distance 1, then eight final literals.
                token = 0x10 | min(length - 4, 15)
                extra = b""
                if length >= 19:
                    runs, rest = divmod(length - 19, 255)
                    extra = b"\xff" * runs + bytes([rest])
                block = bytes([token]) + b"x\x01\x00" + extra + b"\x80abcdefgh"
                self.check_block(block, b"x" * (length + 1) + b"abcdefgh")

    def test_adjacent_matches(self):
        block = b"\x40abcd\x04\x00\x00\x08\x00\x80ABCDEFGH"
        self.check_block(block, b"abcdabcdabcdABCDEFGH")

    def test_full_history(self):
        # 15 + 256 * 255 + 240 = 65535 literals before a match at offset 65535.
        data = b"1234567" + bytes(65535 - 7)
        block = b"\xf3" + b"\xff" * 256 + b"\xf0" + data + b"\xff\xff\x50tail!"
        self.check_block(block, data + b"1234567tail!")

    def test_invalid_blocks(self):
        for block, size in (
            (b"", 0), (b"\x00", -1), (b"\x00", (1 << 20) + 1),
            (b"\xf0\xff", 270), (b"\x20x", 2),  # Missing length or literal.
            (b"\x13x\x01", 13), (b"\x1fx\x01\x00\xff", 280),
            (b"\x13x\x00\x00\x50tail!", 13),  # Zero offset.
            (b"\x13x\x02\x00\x50tail!", 13),  # External history.
            (b"\x13x\x01\x00", 13),  # No final literals.
            (b"\x14x\x01\x00\x40tail", 13),  # Fewer than five.
            (b"\x12x\x01\x00\x50tail!", 12),  # Match starts too late.
            (b"\x10x", 0), (b"\x10x", 2),
        ):
            with self.subTest(block=block, size=size), self.assertRaises(ValueError):
                transfer(block, size)


if __name__ == "__main__":
    unittest.main()

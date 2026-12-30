"""Repack one independent raw LZ4 block as raw Snappy without expanding matches."""
import lzma
from random import Random
from statistics import median
from time import perf_counter_ns

import pyarrow as pa


def read_length(block, pos, nibble):
    length = nibble
    if nibble == 15:
        while True:
            if pos == len(block):
                raise ValueError("truncated LZ4 length")
            extension = block[pos]
            pos += 1
            length += extension
            if extension < 255:
                break
    return length, pos


def transfer(block, size):
    """The caller supplies the uncompressed size, absent from raw LZ4."""
    if not 0 <= size <= 1 << 20:
        raise ValueError("expected a block of at most 1 MiB")
    output = bytearray()
    prefix = size
    while prefix >= 128:
        output.append((prefix & 127) | 128)
        prefix >>= 7
    output.append(prefix)

    pos = produced = 0
    while pos < len(block):
        token = block[pos]
        length, pos = read_length(block, pos + 1, token >> 4)
        if pos + length > len(block) or produced + length > size:
            raise ValueError("invalid LZ4 literal length")
        if length:
            # Snappy stores length - 1 inline or in 1..4 little-endian bytes.
            if length <= 60:
                output.append((length - 1) << 2)
            else:
                width = ((length - 1).bit_length() + 7) // 8
                output.append((59 + width) << 2)
                output.extend((length - 1).to_bytes(width, "little"))
            output.extend(block[pos:pos + length])
            pos += length
            produced += length
        if pos == len(block):
            if produced != size:
                raise ValueError("wrong uncompressed size")
            return bytes(output)

        offset = block[pos:pos + 2]
        if len(offset) != 2 or not 1 <= int.from_bytes(offset, "little") <= produced:
            raise ValueError("invalid or unavailable LZ4 offset")
        length, pos = read_length(block, pos + 2, token & 15)
        length += 4
        # LZ4's last match starts at least 12 bytes before the end,
        # and the last five bytes must be literals.
        if produced + 12 > size or produced + length + 5 > size:
            raise ValueError("invalid LZ4 match near the end of the block")
        # COPY_2 supports overlap. Splitting keeps the same relative offset.
        runs, rest = divmod(length, 64)
        if runs:
            output.extend((b"\xfe" + offset) * runs)
        if rest:
            output.append(((rest - 1) << 2) | 2)
            output.extend(offset)
        produced += length
    raise ValueError("missing final LZ4 literals")


def benchmark():
    lz4 = pa.Codec("lz4_raw")
    snappy = pa.Codec("snappy")
    size = 65536

    def full(block, size):
        return snappy.compress(lz4.decompress(block, size), asbytes=True)

    def archive(block, size):
        return lzma.compress(lz4.decompress(block, size), format=lzma.FORMAT_ALONE, preset=6)

    for name, data in (
        ("repeat", b"abcd" * (size // 4)),
        ("codes", bytes(Random(42).choices(range(16), k=size))),
        ("random", Random(42).randbytes(size)),
    ):
        block = lz4.compress(data, asbytes=True)
        for convert, count in ((full, 32), (transfer, 32), (archive, 1)):
            samples = []
            for _ in range(8):  # Discard the first batch as warm-up.
                start = perf_counter_ns()
                for _ in range(count):
                    encoded = convert(block, size)
                samples.append((perf_counter_ns() - start) / count / 1000)
                if convert is archive:
                    decoded = lzma.decompress(encoded, format=lzma.FORMAT_ALONE)
                else:
                    decoded = snappy.decompress(encoded, size, asbytes=True)
                if decoded != data:
                    raise AssertionError(f"{name} {convert.__name__} changed the input")
            print(f"{name} {convert.__name__} lz4={len(block)} output={len(encoded)} "
                  f"median_us={median(samples[1:]):.2f}")


if __name__ == "__main__":
    benchmark()

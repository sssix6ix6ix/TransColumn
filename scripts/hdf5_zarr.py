"""Check HDF5 → Zarr v3 on a generated Int32 matrix with partial edge chunks."""
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import h5py
from hdf5plugin import Bitshuffle, Blosc
import numcodecs
import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec


SHAPE = (53, 37)
CHUNKS = (32, 24)
DTYPE = np.dtype("<i4")
FILL = -9999
CHUNK_BYTES = prod(CHUNKS) * DTYPE.itemsize
MODES = {Blosc.NOSHUFFLE: "noshuffle", Blosc.SHUFFLE: "shuffle", Blosc.BITSHUFFLE: "bitshuffle"}


def matrix():
    row, col = np.indices(SHAPE, dtype=DTYPE)
    return 100 * row - 3 * (col % 9) - 2145


def filters(dataset):
    properties = dataset.id.get_create_plist()
    pipeline = []
    for index in range(properties.get_nfilters()):
        filter_id, _, params, _ = properties.get_filter(index)
        pipeline.append((filter_id, params))
    return pipeline


def transfer_frame(mask, data, mode, external_shuffle):
    # Blosc1 header followed by the sole block offset. Accept exactly LZ4
    # (0x20) and the requested shuffle bits, excluding MEMCPY (0x02).
    if mask:
        raise ValueError("HDF5 skipped a filter")
    flags = 0x20 | {Blosc.NOSHUFFLE: 0, Blosc.SHUFFLE: 1, Blosc.BITSHUFFLE: 4}[mode]
    header = struct.pack("<BBBBIIII", 2, 1, flags, DTYPE.itemsize, CHUNK_BYTES,
                         CHUNK_BYTES, len(data), 20)
    if not data.startswith(header):
        raise ValueError("expected one complete compressed Blosc1 block")
    # The accepted flags also require a split block, one stream per byte.
    pos = len(header)
    for _ in range(DTYPE.itemsize):
        if pos + 4 > len(data):
            raise ValueError("missing Blosc block stream")
        size = struct.unpack_from("<I", data, pos)[0]
        if not 0 < size <= CHUNK_BYTES // DTYPE.itemsize:
            raise ValueError("invalid Blosc block stream size")
        pos += 4 + size
    if pos != len(data):
        raise ValueError("Blosc block length mismatch")
    if external_shuffle:
        # HDF5 transposed the entire chunk. Blosc transposes each block.
        # They coincide only because this block covers the entire chunk.
        if mode != Blosc.NOSHUFFLE:
            raise ValueError("expected exactly one byte shuffle")
        return data[:2] + bytes([flags | 1]) + data[3:]
    return data


class Hdf5Zarr(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.expected = matrix()
        path = self.root / "source.h5"
        with h5py.File(path, "x") as file:
            for mode, name in MODES.items():
                file.create_dataset(name, data=self.expected, chunks=CHUNKS, fillvalue=FILL,
                                    compression=Blosc(cname="lz4", shuffle=mode))
            file.create_dataset("external_byte", data=self.expected, chunks=CHUNKS,
                                fillvalue=FILL, shuffle=True,
                                compression=Blosc(cname="lz4", shuffle=Blosc.NOSHUFFLE))
            file.create_dataset("external_bit", data=self.expected, chunks=CHUNKS,
                                fillvalue=FILL, compression=Bitshuffle(cname="lz4"))
        self.source = self.enterContext(h5py.File(path, "r"))

    def create_target(self, path, mode, chunks=CHUNKS):
        codec = BloscCodec(cname="lz4", typesize=DTYPE.itemsize, shuffle=MODES[mode])
        return zarr.create_array(path, zarr_format=3, shape=SHAPE, chunks=chunks, dtype=DTYPE,
                                 fill_value=FILL, serializer=BytesCodec(endian="little"),
                                 compressors=[codec])

    def check_readers(self, dataset, path, shuffle, chunks=CHUNKS):
        result = zarr.open_array(path, mode="r")
        # A Blosc frame is self-describing. Reading it successfully alone
        # would not catch incorrect metadata for future Zarr writers.
        self.assertEqual(result.metadata.codecs, (
            BytesCodec(endian="little"),
            BloscCodec(cname="lz4", clevel=5, typesize=4, shuffle=shuffle),
        ))
        self.assertEqual(dataset.chunks, CHUNKS)
        self.assertEqual(result.chunks, chunks)
        self.assertEqual(dataset.fillvalue, FILL)
        self.assertEqual(result.fill_value, FILL)
        self.assertEqual(result.nchunks_initialized, result.nchunks)
        self.assertEqual(dataset.id.get_num_chunks(), 4)
        for i in range(dataset.id.get_num_chunks()):
            self.assertEqual(dataset.id.get_chunk_info(i).filter_mask, 0)
        for reader in (dataset, result):
            np.testing.assert_array_equal(reader[:], self.expected, strict=True)

    def check_transfer(self, mode, external_shuffle=False):
        name = "external_byte" if external_shuffle else MODES[mode]
        dataset = self.source[name]
        # Filter 32001 parameters in the pinned plugin: revision, format,
        # typesize, chunk bytes, level, shuffle, compressor (1 = LZ4).
        pipeline = [(Blosc.filter_id, (2, 2, DTYPE.itemsize, CHUNK_BYTES, 5, mode, 1))]
        if external_shuffle:
            pipeline.insert(0, (h5py.h5z.FILTER_SHUFFLE, (DTYPE.itemsize,)))
        self.assertEqual(filters(dataset), pipeline)
        path = self.root / name
        target = self.create_target(path, Blosc.SHUFFLE if external_shuffle else mode)
        self.assertEqual(dataset.shape, target.shape)
        self.assertEqual(dataset.dtype, target.dtype)
        self.assertEqual(dataset.chunks, target.chunks)
        for row, col in np.ndindex(target.cdata_shape):
            offset = (row * CHUNKS[0], col * CHUNKS[1])
            mask, raw = dataset.id.read_direct_chunk(offset)
            frame = transfer_frame(mask, raw, mode, external_shuffle)
            key = path / "c" / str(row) / str(col)
            key.parent.mkdir(parents=True, exist_ok=True)
            with key.open("xb") as out:
                out.write(frame)
            stored = key.read_bytes()
            if external_shuffle:
                self.assertEqual(raw[2] ^ stored[2], 1)
                self.assertEqual(raw[:2] + raw[3:], stored[:2] + stored[3:])
                self.assertEqual(self.source["shuffle"].id.read_direct_chunk(offset), (0, stored))
            else:
                self.assertEqual(stored, raw)

            # Both array APIs trim the edges, so inspect the padding separately.
            i, j = offset
            values = self.expected[i:i + CHUNKS[0], j:j + CHUNKS[1]]
            padded = np.full(CHUNKS, FILL, dtype=DTYPE)
            padded[:values.shape[0], :values.shape[1]] = values
            self.assertEqual(numcodecs.blosc.decompress(stored), padded.tobytes())
        self.check_readers(dataset, path, "shuffle" if external_shuffle else name)

    def test_copy_blosc(self):
        for mode, name in MODES.items():
            with self.subTest(mode=name):
                self.check_transfer(mode)

    def test_repack_external_byte_shuffle(self):
        self.check_transfer(Blosc.NOSHUFFLE, external_shuffle=True)

    def test_decode_external_bitshuffle(self):
        dataset = self.source["external_bit"]
        self.assertEqual(filters(dataset), [(Bitshuffle.filter_id, (0, 4, 4, 0, 2))])
        path = self.root / "external_bit"
        target = self.create_target(path, Blosc.BITSHUFFLE)
        target[:] = dataset[:]
        self.check_readers(dataset, path, "bitshuffle")

    def test_decode_new_grid(self):
        dataset = self.source["shuffle"]
        path = self.root / "rechunked"
        target = self.create_target(path, Blosc.SHUFFLE, (24, 16))
        target[:] = dataset[:]
        self.check_readers(dataset, path, "shuffle", (24, 16))

    def test_reject_unsafe_repack(self):
        mask, raw = self.source["external_byte"].id.read_direct_chunk((0, 0))
        self.assertEqual(mask, 0)
        for skipped in (1, 2, 3):
            with self.assertRaisesRegex(ValueError, "skipped"):
                transfer_frame(skipped, raw, Blosc.NOSHUFFLE, True)
        # MEMCPY, typesize, decoded size, block size, stored size, offset, stream size.
        for index, bit in [(2, 2), (3, 1), (4, 1), (9, 8), (12, 1), (16, 1), (23, 1)]:
            altered = bytearray(raw)
            altered[index] ^= bit
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "block"):
                transfer_frame(0, altered, Blosc.NOSHUFFLE, True)
        for truncated in (raw[:8], raw[:-1]):
            with self.assertRaisesRegex(ValueError, "block"):
                transfer_frame(0, truncated, Blosc.NOSHUFFLE, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

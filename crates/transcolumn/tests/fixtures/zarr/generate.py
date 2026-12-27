"""Regenerate the two arrays in a fresh directory with zarr 3.5.0."""
from pathlib import Path
import sys

import numpy as np
import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, ZstdCodec

root = Path(sys.argv[1])
root.mkdir()
for location, data, index in [
    ("start", [BytesCodec(endian="little")], [BytesCodec(endian="big")]),
    ("end", [BytesCodec(endian="big"), ZstdCodec(level=3)],
     [BytesCodec(endian="little"), Crc32cCodec()]),
]:
    codec = ShardingCodec(chunk_shape=(2, 2), codecs=data, index_codecs=index,
                          index_location=location)
    path = root / location
    a = zarr.create(shape=(7, 3), chunks=(4, 6), dtype="int16", fill_value=-1,
                    codecs=[codec], store=path, zarr_format=3)
    values = np.array([[1, 2, -1], [3, 4, -1], [5, 6, 7]], dtype="int16")
    a[4:, :] = values
    np.testing.assert_array_equal(zarr.open_array(path, mode="r")[4:, :], values)

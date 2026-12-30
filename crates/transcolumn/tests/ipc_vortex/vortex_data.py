import math
import struct

import pyarrow as pa
import vortex as vx


for name, n in [("data", 8), ("empty", 0)]:
    reader = vx.open(name + ".vortex").to_arrow()
    assert reader.schema == pa.schema([
        pa.field("id", pa.int32(), False),
        ("city", pa.string_view()), ("bytes", pa.binary_view()), ("value", pa.float64()),
    ])
    actual = reader.read_all().to_pydict()
    assert actual["id"] == list(range(n))
    assert actual["city"] == ["東京\0Омск", None, "", "north"] * (n // 4)
    assert actual["bytes"] == [b"\xff\0", b"", None, b"long binary value"] * (n // 4)
    for start in range(0, n, 4):
        zero, missing, value, nan = actual["value"][start:start + 4]
        assert zero == 0 and math.copysign(1, zero) == -1 and missing is None and value == 1.25
        assert struct.unpack("Q", struct.pack("d", nan))[0] == 0x7FF8_0000_0000_1234

for name, n in [("native", 160000), ("native_empty", 0)]:
    cities = pa.array((["北", None, ""] * (n // 3 + 1))[:n], pa.string())
    payload = pa.array(([None, b"\xff\0", b""] * (n // 3 + 1))[:n], pa.binary())
    vx.io.write(pa.table({"city": cities, "bytes": payload}), name + ".vortex")

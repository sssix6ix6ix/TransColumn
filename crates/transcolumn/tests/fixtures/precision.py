"""Generate precision.arrow on stdout with PyArrow 27.0.0."""
from decimal import Decimal
import sys

import pyarrow as pa


# Within each group of four, every column represents the same logical values.
columns = {}
for dtype in [pa.decimal32(9, -2), pa.decimal64(18, 0),
              pa.decimal128(38, 6), pa.decimal256(76, 51)]:
    columns[str(dtype)] = pa.array([Decimal(x) if x is not None else None
                                    for x in (-123400, None, 0, 100, 987654300)], dtype)

for kind in [lambda unit: pa.timestamp(unit),
             lambda unit: pa.timestamp(unit, tz="America/New_York"), pa.duration]:
    for unit, factor in [("s", 1), ("ms", 1000), ("us", 10**6), ("ns", 10**9)]:
        dtype = kind(unit)
        columns[str(dtype)] = pa.array([-factor, None, 0, 1_730_611_800 * factor,
                                        1_730_615_400 * factor], dtype)

table = pa.table(columns)
with pa.ipc.new_file(sys.stdout.buffer, table.schema) as writer:
    writer.write_table(table)

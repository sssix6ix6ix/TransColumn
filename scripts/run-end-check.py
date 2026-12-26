"""Generate the v0.2 fixture and independently read the saved Vortex file."""
from pathlib import Path
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx


def probe(root, values, supported):
    source = root / "country.parquet"
    output = root / "country.vortex"
    schema = pa.schema([pa.field("country", pa.string(), nullable=False)])
    table = pa.table([values], schema=schema)
    pq.write_table(table, source, compression="snappy", data_page_size=16 << 20,
                   max_rows_per_page=1_000_000)
    result = subprocess.run(
        ["cargo", "run", "--locked", "-p", "transcolumn", "--example", "run_end",
         "--", source, output], capture_output=True, text=True
    )
    if not supported:
        if result.returncode == 0 or "bit-packed block" not in result.stderr or output.exists():
            raise RuntimeError(f"expected rejection of bit-packed data: {result.stderr}")
        print("bit-packed page rejected")
        return
    if result.returncode or "1000000 rows, 3 runs," not in result.stdout:
        raise RuntimeError(result.stderr + result.stdout)
    actual = vx.open(str(output)).scan().to_arrow_array().cast(pa.string())
    if not actual.equals(pq.read_table(source).column(0)):
        raise ValueError("on-disk Vortex values differ from PyArrow")
    print(result.stdout.strip())
    output.unlink()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        probe(Path(directory), ["Russia"] * 500000 + ["China"] * 300000 + ["Japan"] * 200000, True)
        probe(Path(directory), ["Russia", "Japan"] * 512, False)

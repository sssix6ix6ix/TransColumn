"""Check adaptive Arrow compression alongside direct Parquet transfers."""
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx


def arrow_cases(binary, root, check):
    source, output = root / "adaptive.parquet", root / "adaptive.vortex"
    n = 32768
    schema = pa.schema([
        pa.field("runs", pa.string(), False),
        pa.field("city", pa.string()),
        pa.field("packed", pa.string(), False),
        pa.field("changing", pa.string(), False),
    ])
    table = pa.table([
        ["a"] * n + ["b"] * n,
        [None if i % 7 == 0 else f"town-{i % 53}" for i in range(2 * n)],
        ["x", "y"] * n,
        ["z"] * n + [str(i) for i in range(n)],
    ], schema=schema)
    pq.write_table(table, source, row_group_size=n, use_dictionary=["runs", "packed", "changing"],
                   dictionary_pagesize_limit=128, write_batch_size=64, max_rows_per_page=n)
    command = [binary, source, output]
    before = set(root.iterdir())
    # Set the limit in a new interpreter, away from PyArrow worker threads.
    limited = [sys.executable, "-c", """
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
os.execv(sys.argv[1], sys.argv[1:])
""", *command]
    failed = subprocess.run(limited, capture_output=True, text=True)
    if failed.returncode == 0 or "writing staged Vortex file" not in failed.stderr or set(root.iterdir()) != before:
        raise ValueError(f"expected a clean staged write failure: {failed!r}")

    paths = subprocess.check_output(command, text=True).splitlines()[:-1]
    expected = []
    for group, changing in enumerate(["RunEnd 1", "Arrow PLAIN"]):
        expected.extend([f"{group} runs RunEnd 1", f"{group} city Arrow nullable",
                         f"{group} packed BitPacked 1", f"{group} changing {changing}"])
    if paths != expected:
        raise ValueError(f"unexpected mixed paths: {paths}")
    check(output, table)
    file = vx.open(str(output))
    for name, encoding in [("runs", "vortex.runend"), ("city", "vortex.dict"),
                           ("packed", "vortex.dict")]:
        ids = [array.id for array in file.scan(projection=vx.expr.column(name))]
        if ids != [encoding, encoding]:
            raise ValueError(f"{name}: expected {encoding} in both groups, got {ids}")
    original = output.read_bytes()
    collision = subprocess.run(command, capture_output=True)
    if collision.returncode == 0 or output.read_bytes() != original:
        raise ValueError("replaced existing Vortex file")

    # One row group crosses the compression block boundary with a short tail.
    rows = (1 << 20) + 17
    large = pa.table({"id": pa.array(range(rows), type=pa.int64())})
    source = root / "blocks.parquet"
    output = root / "blocks.vortex"
    pq.write_table(large, source, row_group_size=rows, use_dictionary=False)
    paths = subprocess.check_output([binary, source, output], text=True).splitlines()[:-1]
    if paths != ["0 id Arrow nullable"]:
        raise ValueError(f"expected a single decoded group: {paths}")
    check(output, large)

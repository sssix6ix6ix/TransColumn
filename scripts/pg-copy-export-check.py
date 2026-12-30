"""Load Arrow IPC and Parquet exports into an isolated local PostgreSQL cluster."""

import argparse
import json
import shlex
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq


@contextmanager
def postgres(root):
    data = root / "cluster"
    subprocess.run(
        ["initdb", "-D", data, "--encoding=UTF8", "--no-locale", "--no-sync",
         "--auth-local=trust", "--auth-host=reject", "-U", "postgres"],
        check=True, stdout=subprocess.DEVNULL,
    )
    # Only a Unix socket inside the private temporary directory, no TCP listener.
    server = ["pg_ctl", "-D", data, "-w", "-s"]
    options = shlex.join(["-k", str(root), "-h", ""])
    subprocess.run(
        [*server, "-l", root / "server.log", "-o", options, "start"], check=True,
    )
    try:
        yield ["psql", "-XqAtw", "-h", root, "-U", "postgres", "-d", "postgres",
               "-v", "ON_ERROR_STOP=1"]
    finally:
        subprocess.run([*server, "-m", "fast", "stop"], check=True)


def fixture():
    return pa.table({
        "id": pa.array([-(2**31), 2**31 - 1, None, 0, -1], type=pa.int32()),
        "amount": pa.array([2**63 - 1, -(2**63), None, 0, 2**53 + 1], type=pa.int64()),
        "active": [True, False, None, False, True],
        "key": pa.array([bytes(range(16)), bytes(16), None, b"\xff" * 16, b"1" * 16],
                        type=pa.uuid()),
        "city": ["Тула", "", None, "東京", "line\n🌍"],
        "payload": [b"\x00\xff", b"", None, b"x", bytes(range(256))],
    })


def load(psql, export):
    create = """CREATE TEMP TABLE t (
        pos bigint GENERATED ALWAYS AS IDENTITY, id integer, amount bigint, active boolean,
        key uuid, city text, payload bytea)"""
    copy = "COPY t(id, amount, active, key, city, payload) FROM STDIN (FORMAT BINARY)"
    select = """SELECT json_build_array(id, amount, active, key, city, encode(payload, 'hex'))
                FROM t ORDER BY pos"""
    with export.open("rb") as stream:
        result = subprocess.check_output(
            [*psql, "-c", create, "-c", copy, "-c", select], stdin=stream,
        )
    return [json.loads(row) for row in result.splitlines()]


def check(binary, root, psql):
    table = fixture()
    for data in [table, table.slice(0, 0)]:
        expected = []
        for row in data.to_pylist():
            key, payload = row["key"], row["payload"]
            expected.append([
                row["id"], row["amount"], row["active"],
                str(key) if key is not None else None, row["city"],
                payload.hex() if payload is not None else None,
            ])
        for fmt in ("ipc", "parquet"):
            source = root / f"input.{fmt}"
            if fmt == "ipc":
                with ipc.new_file(str(source), data.schema) as writer:
                    writer.write_table(data, max_chunksize=2)
            else:
                pq.write_table(data, source, row_group_size=2, compression="NONE")
            dest = root / f"{fmt}-{len(data)}.copy"
            subprocess.run([binary, fmt, source, dest], check=True)
            rows = load(psql, dest)
            assert rows == expected, (fmt, rows, expected)
            print(f"{fmt} → PostgreSQL COPY OK, {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, postgres(Path(tmp)) as connection:
        check(args.binary, Path(tmp), connection)

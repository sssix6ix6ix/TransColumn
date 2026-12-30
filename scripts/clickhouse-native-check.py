"""Verify both Native round trips against ClickHouse and PyArrow."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.ipc as ipc
import pyarrow.parquet as pq


FIXTURES = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures/clickhouse"


def read_native(clickhouse, path):
    with path.open("rb") as source:
        data = subprocess.check_output(
            [
                clickhouse, "local", "--input-format", "Native", "--max_threads=1",
                "--output_format_arrow_string_as_string=0",
                "--query", "SELECT * FROM table FORMAT ArrowStream",
            ],
            stdin=source,
        )
    return ipc.open_stream(data).read_all()


def check(binary, clickhouse, root):
    native = FIXTURES / "two.native"
    expected = ipc.open_stream(str(FIXTURES / "reference.arrow")).read_all()
    assert read_native(clickhouse, native).equals(expected)
    assert expected["big"][0].as_py() == 2**64 - 1
    assert expected["raw"][2].as_py() == b"\x00\xff"
    assert expected["label"].to_pylist()[:2] == [b"", None]

    for fmt in ("parquet", "ipc"):
        middle = root / f"middle.{fmt}"
        output = root / f"from-{fmt}.native"
        subprocess.run(
            [binary, "convert", native, middle, "--from", "clickhouse-native", "--to", fmt],
            check=True,
        )
        if fmt == "ipc":
            actual = ipc.open_file(str(middle)).read_all()
        else:
            actual = pq.read_table(middle)
        assert actual.equals(expected), (actual.schema, expected.schema)
        subprocess.run(
            [binary, "convert", middle, output, "--from", fmt, "--to", "clickhouse-native",
             "--native-revision", "0"],
            check=True,
        )
        assert read_native(clickhouse, output).equals(expected)
        print(f"Native → {fmt} → Native OK, {len(expected)} rows")

    # Repartition the same rows into 2 + 2 + 1, independent of the 3 + 2 fixture.
    source = root / "regrouped.parquet"
    pq.write_table(expected, source, row_group_size=2, compression="NONE")
    dest = root / "regrouped.native"
    subprocess.run(
        [binary, "convert", source, dest, "--from", "parquet", "--to", "clickhouse-native"],
        check=True,
    )
    assert read_native(clickhouse, dest).equals(expected)
    print("Regrouped Parquet → Native OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/transcolumn")
    parser.add_argument("--clickhouse", default="clickhouse")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(args.binary, args.clickhouse, Path(tmp))

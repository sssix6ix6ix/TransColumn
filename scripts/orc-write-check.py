"""Compare write_orc output with independent PyArrow ORC reads."""

import argparse
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.orc as orc
import pyarrow.parquet as pq


def fixture():
    def column(dtype, values):
        # A whole stripe of NULLs in the middle, then a short final stripe.
        return pa.array(values[:3] + [None] * 3 + values[3:], type=dtype)

    fields = {}
    for width in (8, 16, 32, 64):
        top = 1 << (width - 1)
        fields[f"i{width}"] = column(
            pa.type_for_alias(f"int{width}"), [-top, None, top - 1, 0, -1]
        )
    limit = "9" * 32 + ".999999"
    fields.update({
        "flag": column(pa.bool_(), [True, None, False, False, True]),
        "float": column(pa.float32(), [-1.25, None, 0.0, 3.4e38, -4.0]),
        "double": column(pa.float64(), [1.25, None, -1.7e308, 0.0, 1e-300]),
        "город": column(pa.string(), ["Москва", "", None, "🌏", "a\0b\n"]),
        "payload": column(pa.binary(), [b"", None, b"\0\xff", bytes(range(256)), b"x"]),
        "date": column(pa.date32(), [-1, None, 0, 19000, 1]),
        "amount": column(pa.decimal128(38, 6), [
            Decimal(limit), Decimal("-" + limit), None, Decimal("0"), Decimal("-0.000001"),
        ]),
        "local": column(pa.timestamp("ns"), [-(2**63), -1, 0, 2**63 - 1, None]),
        "instant": column(pa.timestamp("ns", "UTC"), [-1, None, 0, -1000000001, 2345678901]),
        "micros": column(pa.timestamp("us"), [None, -1234567, 0, -1, 1234567]),
    })
    return pa.table(fields)


def check(binary, root, fmt, table, rows):
    source = root / f"input.{fmt}"
    dest = root / f"{fmt}-{len(table)}-{rows}.orc"
    if fmt == "ipc":
        with ipc.new_file(str(source), table.schema) as writer:
            writer.write_table(table, max_chunksize=5)
    else:
        pq.write_table(table, source, row_group_size=5, compression="NONE")
    args = [binary, fmt, source, dest, str(rows)]
    subprocess.run(args, check=True)
    expected = table.cast(pa.schema([
        pa.field(f.name, pa.timestamp("ns", f.type.tz)) if pa.types.is_timestamp(f.type)
        else f for f in table.schema
    ]))
    result = orc.ORCFile(dest)
    assert result.schema.equals(expected.schema), result.schema
    assert result.nstripes == (len(table) + rows - 1) // rows
    for i in range(result.nstripes):
        stripe = result.read_stripe(i)
        assert pa.Table.from_batches([stripe]).equals(expected.slice(i * rows, rows)), i
    assert result.read().equals(expected)
    before = dest.read_bytes()
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert dest.read_bytes() == before


def check_calendar(binary, root, jar):
    # Java ORC interprets missing calendar metadata as the hybrid calendar.
    source = root / "calendar.arrow"
    dest = root / "calendar.orc"
    table = pa.table({"day": pa.array([date(1500, 1, 1)], type=pa.date32())})
    with ipc.new_file(str(source), table.schema) as writer:
        writer.write_table(table)
    subprocess.run([binary, "ipc", source, dest, "1"], check=True)
    assert orc.ORCFile(dest).read().equals(table)
    test = Path(__file__).with_name("OrcCalendarCheck.java")
    subprocess.run(["java", "-cp", jar, test, dest], check=True)
    print("Apache ORC Java OK, proleptic Gregorian date 1500-01-01")


def main(binary, jar):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if jar:
            check_calendar(binary, root, jar)
        table = fixture()
        for fmt in ("ipc", "parquet"):
            check(binary, root, fmt, table.slice(0, 0), 3)
            check(binary, root, fmt, table, 3)
            check(binary, root, fmt, pa.concat_tables([table] * 131).combine_chunks(), 259)
            print(f"{fmt} → ORC OK, empty schema-bearing file and multiple stripes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--orc-tools", help="Apache ORC tools uber jar for the Java check")
    args = parser.parse_args()
    main(args.binary, args.orc_tools)

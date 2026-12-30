"""Cross-check the general ORC source against the independent Arrow C++ reader."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import subprocess

import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq


def mixed_table():
    rows = 5137

    def column(dtype, value):
        return pa.array([None if 1024 <= i < 3072 or i % 13 == 0 else value(i)
                         for i in range(rows)], type=dtype)

    times = [-1420070400123456789, -1500000000, -1, 0, 1, 123456700, 1700000000000000000]
    return pa.table({
        "row": range(rows),
        "flag": column(pa.bool_(), lambda i: bool(i % 3)),
        "byte": column(pa.int8(), lambda i: i % 256 - 128),
        "short": column(pa.int16(), lambda i: 200 - i),
        "int": column(pa.int32(), lambda i: i * (-1)**i),
        "long": column(pa.int64(), lambda i: [-(2**63), 2**63 - 1, 0][i % 3]),
        "float": column(pa.float32(), lambda i: (i - 17) / 10),
        "double": column(pa.float64(), lambda i: 1 / (i + 1)),
        "text": column(pa.string(), lambda i: ["", "東京", f"слово-{i // 1024}"][i % 3]),
        "bytes": column(pa.binary(), lambda i: [b"", b"\xff\x00"][i % 2]),
        "day": column(pa.date32(), lambda i: i - 2500),
        "amount": column(pa.decimal128(38, 4), lambda i: Decimal(f"{(-1)**i * 10**32}.{i:04}")),
        "local": column(pa.timestamp("ns"), lambda i: times[i % len(times)]),
        "instant": column(pa.timestamp("ns", "UTC"), lambda i: times[-i % len(times)]),
    })


def rejected(cli, source, message):
    for suffix in [".arrow", ".parquet"]:
        output = source.with_suffix(suffix)
        run = subprocess.run([cli, "convert", source, output], capture_output=True)
        if not run.returncode or message not in run.stderr or output.exists():
            raise ValueError(f"unsafe ORC rejection for {source}: {run.stderr!r}")


def check_orc_calendar(cli, root):
    # Apache ORC Java 1.4.4, UTC, struct<day:date>, compression NONE.
    # java.sql.Date.valueOf("1500-01-01") is epoch day -171655 in the hybrid
    # calendar. The footer contains neither a writer ID nor a calendar flag.
    fixtures = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures"
    source = root / "legacy.orc"
    source.write_bytes((fixtures / "java-legacy-date.orc").read_bytes())
    rejected(cli, source, b"ambiguous ORC DATE")

    # ORC C++ also omits the flag but PyArrow writes proleptic Gregorian days.
    gregorian = root / "gregorian.orc"
    table = pa.table({"day": [date(1500, 1, 1), None, date(1582, 10, 14), date(1582, 10, 15)]})
    orc.write_table(table, gregorian)
    # Java 1.5.4, same writer options, writer ID 0, no calendar flag.
    # The first Gregorian day is unambiguous, as is a missing value.
    cutover = fixtures / "java-cutover.orc"
    for path, expected in [(gregorian, table), (cutover, pa.table({"day": [date(1582, 10, 15), None]}))]:
        for suffix in [".arrow", ".parquet"]:
            output = root / (path.stem + suffix)
            subprocess.run([cli, "convert", path, output], check=True)
            actual = pa.ipc.open_file(output).read_all() if suffix == ".arrow" else pq.read_table(output)
            if not actual.equals(expected):
                raise ValueError(f"ORC calendar mismatch in {output}")


def check_orc_reader(cli, root):
    check_orc_calendar(cli, root)
    table = mixed_table()
    for version, codec, threshold in [
        ("0.11", "uncompressed", 1), ("0.12", "zlib", 1), ("0.12", "zstd", 1), ("0.12", "uncompressed", 0)
    ]:
        source = root / f"mixed-{version}-{codec}.orc"
        orc.write_table(table, source, file_version=version, compression=codec,
                        stripe_size=1024, batch_size=1024, dictionary_key_size_threshold=threshold)
        reader = orc.ORCFile(source)
        expected = reader.read()
        if reader.nstripes < 2 or (codec == "uncompressed" and not any(
            (col := reader.read_stripe(i).column("text")).null_count == len(col)
            for i in range(reader.nstripes)
        )):
            raise ValueError("expected a full stripe of null strings")
        for suffix in [".arrow", ".parquet"]:
            output = source.with_suffix(suffix)
            subprocess.run([cli, "convert", source, output], check=True)
            if suffix == ".arrow":
                ipc = pa.ipc.open_file(output)
                if ipc.num_record_batches != reader.nstripes:
                    raise ValueError("lost ORC stripe boundary")
                actual = ipc.read_all()
            else:
                actual = pq.read_table(output)
            if not actual.equals(expected):
                bad = [k for k in expected.column_names if not expected[k].equals(actual[k])]
                raise ValueError(f"ORC mismatch in {output}: {bad}, {actual.schema}")
        print("ORC mixed OK", version, codec, reader.nstripes, "stripes")

    source = root / "invalid.orc"
    raw = (root / "mixed-0.11-uncompressed.orc").read_bytes()
    source.write_bytes(raw.replace(b"GMT", b"PST"))
    rejected(cli, source, b"ambiguous ORC TIMESTAMP")
    orc.write_table(pa.table({"nested": [[1]]}), source)
    rejected(cli, source, b"flat ORC")
    # Each 1024-row stripe has a single dictionary entry. The unsigned RLEv1
    # runs repeat index zero 130 times. Corrupt only the final stripe.
    orc.write_table(pa.table({"id": range(3072), "s": ["only"] * 3072}), source,
                    file_version="0.11", stripe_size=1024, batch_size=1024,
                    dictionary_key_size_threshold=1)
    data = source.read_bytes()
    marker = b"\x7f\0\0" * 7
    if data.count(marker) != 3:
        raise ValueError("expected one dictionary index stream per stripe")
    pos = data.rindex(marker) + 2
    source.write_bytes(data[:pos] + b"\x01" + data[pos + 1:])
    rejected(cli, source, b"dictionary index")
    # Keep the footer and postscript intact so failure occurs after two batches.
    source.write_bytes(data[:pos] + data[pos + 1:])
    rejected(cli, source, b"ORC stripe outside content")

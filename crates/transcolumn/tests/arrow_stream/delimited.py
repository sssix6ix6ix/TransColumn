"""Read CSV/TSV with Python csv and PyArrow, including quote-sensitive NULLs."""

import csv
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq


expected = pa.table({
    "id": ["0001", "0020", "0003", "0400"],
    "text": ["", None, r"\N", '東京,\t"Омск" 😄\r\nline\nend'],
    "count": pa.array([2**53 + 1, 2**64 - 1, 0, 42], type=pa.uint64()),
    "price": pa.array([Decimal("-0.01"), Decimal("9" * 36 + ".99"), None,
                       Decimal("2.00")], type=pa.decimal128(38, 2)),
    "ok": [True, False, None, True],
})
convert = pc.ConvertOptions(column_types=expected.schema, null_values=[r"\N"],
                            strings_can_be_null=True, quoted_strings_can_be_null=False)
for ext, sep in [("csv", ","), ("tsv", "\t")]:
    for table in (pq.read_table(f"{ext}.parquet"), pa.ipc.open_file(f"{ext}.arrow").read_all()):
        assert table.column_names == expected.column_names
        for key in expected.column_names:
            assert table[key].equals(expected[key]), (ext, key, table[key])
    for prefix in ["input", "parquet", "arrow"]:
        path = Path(f"{prefix}.{ext}")
        parse = pc.ParseOptions(delimiter=sep, newlines_in_values=True)
        table = pc.read_csv(path, parse_options=parse, convert_options=convert)
        assert table.equals(expected), (path, table)
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=sep, strict=True))
        assert [row["id"] for row in rows] == expected["id"].to_pylist()
        assert [row["text"] for row in rows] == ["", r"\N", r"\N", expected["text"][3].as_py()]
        # csv strips quotes, so check the physical spelling as well.
        raw = path.read_bytes()
        for row, value in [("0001", '""'), ("0020", r"\N"), ("0003", r'"\N"')]:
            assert f"{row}{sep}{value}{sep}".encode() in raw

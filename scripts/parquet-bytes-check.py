"""Verify BYTE_ARRAY choices with PyArrow and DuckDB, including arbitrary binary data."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from parquet_groups import check


def data(rows, high):
    rng = random.Random(179)
    labels = []
    raw = []
    for i in range(rows):
        key = i if high else i % 13
        label = f"каталог/🌏/раздел/{key:08d}" + "я" * (key % 7)
        blob = b"\xff\x80\x00" + (rng.randbytes(11 + i % 31) if high else bytes([key]) * key)
        labels.append(None if i % 17 == 0 else "" if i % 31 == 0 else label)
        raw.append(None if i % 23 == 0 else b"" if i % 41 == 0 else blob)
    return pa.table({"label": pa.array(labels, pa.string()), "blob": pa.array(raw, pa.binary())})


def run(binary, mode, source, result):
    # The small launcher separates the child's peak RSS from the Arrow process.
    helper = (
        "import json, resource, subprocess, sys\n"
        "report = json.loads(subprocess.check_output(sys.argv[1:]))\n"
        "usage = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "report['cpu_ms'] = round(1000 * (usage.ru_utime + usage.ru_stime), 2)\n"
        "report['rss_kib'] = usage.ru_maxrss\n"
        "print(json.dumps(report))"
    )
    return json.loads(subprocess.check_output(
        [sys.executable, "-S", "-c", helper, binary, mode, source, result]
    ))


def verify(source, result, expected, report):
    check(result, expected)
    old = pq.read_metadata(source)
    new = pq.read_metadata(result)
    assert old.schema.equals(new.schema) and old.num_row_groups == new.num_row_groups
    assert report["written"] == result.stat().st_size <= report["baseline"]
    assert len(report["choices"]) == new.num_row_groups * 2
    for choice in report["choices"]:
        i, j = choice["group"], choice["column"]
        before, after = old.row_group(i), new.row_group(i)
        assert before.num_rows == after.num_rows
        a, b = before.column(j), after.column(j)
        assert a.compression == b.compression
        assert a.has_column_index == b.has_column_index and a.has_offset_index == b.has_offset_index
        assert a.statistics.to_dict() == b.statistics.to_dict()
        if choice["chosen"] != "baseline":
            assert choice["chosen"] in b.encodings
    # Exercise page indexes and bounds with a predicate crossing page boundaries.
    bound = "каталог/🌏/раздел/00000007"
    selected = pq.read_table(result, filters=[("label", ">=", bound)], page_checksum_verification=True)
    assert selected.equals(expected.filter(pa.compute.greater_equal(expected["label"], bound)))


def compare(binary, root, case, table, version, codec, encoding, modes):
    src = root / f"{case}.parquet"
    dictionary = encoding == "dictionary"
    pq.write_table(table, src, data_page_version=version, compression=codec,
                   use_dictionary=dictionary, column_encoding=None if dictionary else encoding,
                   row_group_size=65536, dictionary_pagesize_limit=1024, write_batch_size=127,
                   data_page_size=4096, write_page_checksum=True, write_page_index=True)
    original = src.read_bytes()
    baseline = None
    for mode in modes:
        dst = root / f"{case}-{mode}.parquet"
        report = run(binary, mode, src, dst)
        verify(src, dst, table, report)
        assert src.read_bytes() == original
        if baseline is None:
            baseline = report["baseline"]
        assert report["baseline"] == baseline
        print(json.dumps(dict(case=case, mode=mode, **report)), flush=True)
        if case in ("low", "high") and mode == "smallest":
            for choice in report["choices"]:
                trials = dict(choice["trials"])
                assert set(trials) == {"PLAIN", "RLE_DICTIONARY", "DELTA_LENGTH_BYTE_ARRAY",
                                       "DELTA_BYTE_ARRAY"}, choice
                if case == "high":
                    assert trials["RLE_DICTIONARY"] is None
                else:
                    assert trials["RLE_DICTIONARY"] is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/parquet_bytes"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for case in ("low", "high"):
            compare(args.binary, root, case, data(65536, case == "high"), "2.0", "snappy",
                    "PLAIN", ("fast", "balanced", "smallest"))
        mixed = pa.concat_tables([data(4093, True), data(4093, False)])
        for version in ("1.0", "2.0"):
            for encoding in ("dictionary", "DELTA_BYTE_ARRAY", "DELTA_LENGTH_BYTE_ARRAY"):
                compare(args.binary, root, f"{version}-{encoding}", mixed, version, "zstd",
                        encoding, ("smallest",))


if __name__ == "__main__":
    main()

"""Check IPC Dictionary → Parquet with PyArrow and DuckDB, compare to expansion on Linux."""
import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def fixture(rows, count):
    # Keep code 0 unused and use both empty values and non-UTF8 bytes.
    strings = ["" if i == 1 else f"город-{i:08}-abcdefgh" for i in range(count)]
    payloads = [b"\xff\x00" + s.encode() if s else b"" for s in strings]
    keys = pa.array([
        None if not count or i % 13 == 0 else 1 + (7919 * i) % (count - 1)
        for i in range(rows)
    ], type=pa.int32())
    return pa.record_batch({
        "text": pa.DictionaryArray.from_arrays(keys, pa.array(strings, type=pa.string())),
        "bytes": pa.DictionaryArray.from_arrays(keys, pa.array(payloads, type=pa.binary())),
    })


def verify(path, expected, direct):
    file = pq.ParquetFile(path)
    if file.num_row_groups != 2:
        raise ValueError("unexpected row groups")
    if direct:
        for i in range(2):
            for j in range(2):
                chunk = file.metadata.row_group(i).column(j)
                if not chunk.has_dictionary_page or "RLE_DICTIONARY" not in chunk.encodings:
                    raise ValueError("missing dictionary encoding")
    arrow = file.read()
    if direct:
        arrow = pa.table({name: pc.dictionary_decode(column)
                          for name, column in zip(arrow.schema.names, arrow.columns, strict=True)})
    with duckdb.connect(config={"threads": 1}) as db:
        sql = db.read_parquet(str(path)).to_arrow_table()
    for name, actual in [("PyArrow", arrow), ("DuckDB", sql)]:
        if not actual.equals(expected):
            raise ValueError(f"{name} changed values, NULLs, types or order in {path}")


def compare(exe, rows, count, runs):
    batch = fixture(rows, count)
    expected = pa.table({name: col.dictionary_decode()
                         for name, col in zip(batch.schema.names, batch.columns, strict=True)})
    modes = ["direct", "expanded"]
    samples = {mode: [] for mode in modes}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.arrow"
        with pa.ipc.new_file(str(source), batch.schema) as writer:
            writer.write_batch(batch.slice(0, rows // 2))
            writer.write_batch(batch.slice(rows // 2))
        for n in range(runs + 1):
            for mode in modes:
                path = Path(folder) / f"{mode}.parquet"
                output = subprocess.check_output([exe, mode, source, path], text=True)
                seconds, kib = map(float, output.split())
                verify(path, expected, mode == "direct")
                if n:
                    samples[mode].append(dict(ms=seconds * 1000, peak_kib=int(kib),
                                              bytes=path.stat().st_size))
                path.unlink()
            modes.reverse()
    for mode, results in samples.items():
        if results:
            median = {key: statistics.median(s[key] for s in results) for key in results[0]}
            print(json.dumps(dict(rows=rows, entries=count, mode=mode, samples=results,
                                  median=median)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("target/debug/examples/ipc_dictionary"))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(dict(pyarrow=pa.__version__, duckdb=duckdb.__version__)))
    compare(args.exe, 20, 0, 0)
    for entries in [16, 4096, 65536]:
        compare(args.exe, 262144, entries, args.runs)

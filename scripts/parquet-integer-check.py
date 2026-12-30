"""Compare per-chunk integer encodings on CFF-130 inputs and integer edge cases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from parquet_groups import benchmark_data, check_copied, check_groups, column_stats


def measure(root, binary, cli, data, identifier):
    group_rows = 131072
    sources = {}
    for i in range(4):
        source = root / f"{i}.parquet"
        pq.write_table(data.slice(i * 262144, 262144), source, compression="snappy",
                       row_group_size=group_rows)
        sources[source] = pq.read_metadata(source)
    groups = sum(meta.num_row_groups for meta in sources.values())
    if len(sources) != 4 or groups != 8:
        raise ValueError("expected four input files with two row groups each")
    just_id = ",".join(f"{i}:{identifier}" for i in range(groups))
    sizes = {}
    layouts = {}
    for mode in ("merge", "id", "all"):
        output = root / f"{mode}.parquet"
        if mode == "merge":
            cmd = [cli, "merge", *sources, "-o", output]
        else:
            cmd = [binary, output, just_id if mode == "id" else "all", *sources]
        subprocess.run(cmd, check=True, stdout=sys.stderr)
        meta = check_groups(output, group_rows, data)
        if meta.num_row_groups != groups:
            raise ValueError("group count changed")
        if mode != "all":
            copied = [i for i in range(3) if mode == "merge" or i != identifier]
            check_copied(sources, output, meta, copied)
        columns = column_stats([meta])
        layouts[mode] = [columns[name] for name in data.column_names]
        total = output.stat().st_size
        sizes[mode] = total
        print(json.dumps(dict(case=root.name, mode=mode, file_bytes=total, columns=columns,
                              other_bytes=total - sum(c["bytes"] for c in columns.values()),
                              pyarrow=pa.__version__, duckdb=duckdb.__version__)), flush=True)
    if not sizes["all"] < sizes["id"] < sizes["merge"]:
        raise ValueError(f"unexpected sizes on the control data: {sizes}")
    return layouts


def edge_table(n):
    # One column changes from monotonic to low-cardinality to unpredictable.
    i = list(range(n * 3))
    return pa.table({
        "mixed": pa.concat_arrays([
            pa.array(range(n), pa.int64()),
            pa.array([None if j % 17 == 0 else j % 3 for j in range(n)], pa.int64()),
            benchmark_data(n)["payload"].combine_chunks(),
        ]),
        "backwards": pa.array([-j for j in i], pa.int32()),
        "empty": pa.nulls(len(i), pa.int32()),
        "constant": pa.array([7] * len(i), pa.int64()),
        "extreme": pa.array([[-2**63, 2**63-1, None, j][j % 4] for j in i], pa.int64()),
        "jump": pa.array([[2**31-1, -2**31, j][j % 3] for j in i], pa.int32()),
        "utc": pa.array([j - n for j in i], pa.timestamp("us", tz="UTC")),
        "local": pa.array([j - n for j in i], pa.timestamp("ms")),
        "time": pa.array(i, pa.time32("ms")),
    })


def edge_cases(root, binary):
    n = 4103
    table = edge_table(n)
    for version in ("1.0", "2.0"):
        source = root / f"edge-{version}.parquet"
        output = root / f"out-{version}.parquet"
        pq.write_table(table, source, row_group_size=n, data_page_version=version,
                       use_dictionary=["mixed", "backwards", "constant"],
                       dictionary_pagesize_limit=1024, write_batch_size=128,
                       data_page_size=4096, write_page_checksum=True, write_page_index=True)
        subprocess.run([binary, output, "all", source], check=True, stdout=sys.stderr)
        if not pq.read_table(output, page_checksum_verification=True).equals(
                table, check_metadata=True):
            raise ValueError("PyArrow round trip failed")
        # DuckDB reads local Parquet timestamps in microseconds even if their
        # annotation is milliseconds. Compare both files with the same reader.
        with duckdb.connect(config={"threads": 1}) as db:
            original = db.read_parquet(str(source)).to_arrow_table()
            if not db.read_parquet(str(output)).to_arrow_table().equals(original):
                raise ValueError("DuckDB round trip failed")
        meta = pq.read_metadata(output)
        if not meta.schema.equals(pq.read_metadata(source).schema):
            raise ValueError("the physical or logical schema changed")
        if meta.num_row_groups != 3 or any(meta.row_group(j).num_rows != n for j in range(3)):
            raise ValueError("unexpected group boundaries")
        if len({meta.row_group(j).column(0).encodings for j in range(3)}) < 2:
            raise ValueError("expected different encoding choices in adjacent groups")
        wanted = table.filter(pc.less(table["utc"].cast(pa.int64()), 0))
        actual = pq.read_table(output, filters=[("utc", "<", pa.scalar(0, type=table["utc"].type))],
                               page_checksum_verification=True)
        if not wanted.equals(actual, check_metadata=True):
            raise ValueError("unexpected filtered timestamps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    release = Path(__file__).resolve().parents[1] / "target/release"
    parser.add_argument("--binary", type=Path, default=release / "examples/parquet_integers")
    parser.add_argument("--cli", type=Path, default=release / "transcolumn")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        edge_cases(root, args.binary)
        data = benchmark_data(1048576)
        original = root / "original"
        renamed = root / "renamed"
        original.mkdir()
        renamed.mkdir()
        first = measure(original, args.binary, args.cli, data, 0)
        order = [2, 0, 1]
        other = data.select(order).rename_columns(["a", "b", "c"])
        second = measure(renamed, args.binary, args.cli, other, order.index(0))
        for mode, columns in first.items():
            if [columns[i] for i in order] != second[mode]:
                raise ValueError(f"{mode} changed encodings or sizes after renaming and reordering")


if __name__ == "__main__":
    main()

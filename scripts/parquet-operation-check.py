"""Check complete Parquet sizes against the ordinary CLI and measure I/O on Linux."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from parquet_groups import benchmark_data, check


def parts(path):
    return sorted(path.iterdir()) if path.is_dir() else [path]


def snapshot(path):
    return [part.read_bytes() for part in parts(path)]


def groups(paths):
    for path in paths:
        meta = pq.read_metadata(path)
        for i in range(meta.num_row_groups):
            yield meta.row_group(i)


def verify(paths, sources, data, convert):
    source_groups = list(groups(sources))
    output_groups = list(groups(paths))
    assert len(output_groups) == len(source_groups)
    for before, after in zip(source_groups, output_groups, strict=True):
        assert before.num_rows == after.num_rows and before.num_columns == after.num_columns
        for i in range(before.num_columns):
            codec = "ZSTD" if convert else before.column(i).compression
            assert after.column(i).compression == codec
    start = 0
    for path in paths:
        count = pq.read_metadata(path).num_rows
        check(path, data.slice(start, count))
        start += count
    assert start == len(data)


def compare(args, root, operation, table, sources, target):
    baseline = root / f"{operation}-cli"
    if operation == "convert":
        inputs = sources
        cmd = ["convert", *inputs, baseline, "--compression", "zstd"]
    elif operation == "merge":
        inputs = sources
        cmd = ["merge", *inputs, "-o", baseline]
    else:
        inputs = [sources[0].parent]
        cmd = ["compact", *inputs, "-o", baseline, "--target-file-size", str(target)]
    subprocess.run([args.cli, *cmd], check=True)
    expected = snapshot(baseline)
    baseline_size = sum(map(len, expected))
    for mode in ("fast", "balanced", "smallest", "zero"):
        dest = root / f"{operation}-{mode}"
        command = [args.binary, operation]
        if operation == "compact":
            command.append(str(target))
        command.extend([mode, dest, *inputs])
        report = json.loads(subprocess.check_output(command))
        print(json.dumps(dict(rows=len(table), operation=operation, mode=mode, **report)), flush=True)
        published = parts(dest)
        size = sum(path.stat().st_size for path in published)
        assert report["baseline_bytes"] == baseline_size and report["baseline_parts"] == len(expected)
        assert report["written_bytes"] == size <= baseline_size
        assert report["written_parts"] == len(published)
        if size < baseline_size:
            assert mode in ("balanced", "smallest") and report["outcome"] == "Smaller"
            assert size == report["candidate_bytes"] and len(published) == report["candidate_parts"]
        else:
            assert snapshot(dest) == expected and report["outcome"] != "Smaller"
        if mode == "fast":
            assert report["outcome"] == "Fast" and report["candidate_bytes"] is None
        else:
            assert size == min(baseline_size, report["candidate_bytes"])
        if mode == "zero":
            assert report["outcome"] == "Budget"
        verify(published, sources, table, operation == "convert")
        if len(table) <= 4:
            before = snapshot(dest)
            assert subprocess.run(command, capture_output=True).returncode != 0
            assert snapshot(dest) == before


def run(args, root, rows):
    data = benchmark_data(rows)
    source = root / "inputs"
    source.mkdir()
    paths = [source / f"{n}.parquet" for n in range(2)]
    halves = [data.slice(0, rows // 2), data.slice(rows // 2)]
    for path, table, codec in zip(paths, halves, ("snappy", "gzip"), strict=True):
        pq.write_table(table, path, compression=codec, row_group_size=max(1, rows // 4),
                       write_page_index=codec == "snappy", write_page_checksum=True)
    originals = snapshot(source)
    largest = max(sum(g.column(i).total_compressed_size for i in range(g.num_columns))
                  for g in groups(paths))
    target = largest * 5 // 4
    compare(args, root, "convert", halves[0], paths[:1], target)
    compare(args, root, "merge", pa.concat_tables(halves[::-1]), paths[::-1], target)
    compare(args, root, "compact", data, paths, target)
    assert snapshot(source) == originals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    release = Path(__file__).resolve().parents[1] / "target/release"
    parser.add_argument("--binary", type=Path, default=release / "examples/parquet_operation")
    parser.add_argument("--cli", type=Path, default=release / "transcolumn")
    args = parser.parse_args()
    for rows in (4, 65536, 262144):
        with TemporaryDirectory() as temp:
            run(args, Path(temp), rows)


if __name__ == "__main__":
    main()

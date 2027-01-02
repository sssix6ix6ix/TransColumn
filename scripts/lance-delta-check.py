"""Check Lance -> Parquet delta interoperability and optionally measure both paths."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates/transcolumn/tests/fixtures"
MIN, MAX = -(2**31), 2**31 - 1


def read(path):
    from lance.file import LanceFileReader

    return LanceFileReader(str(path)).read_all().to_table()


def full(source, output):
    import pyarrow.parquet as pq

    table = read(source).combine_chunks()
    with open(output, "xb") as stream:
        pq.write_table(table, stream, row_group_size=2**24, use_dictionary=False,
                       compression="NONE", data_page_version="2.0", write_page_index=True,
                       column_encoding="DELTA_BINARY_PACKED", max_rows_per_page=8192,
                       write_batch_size=1024)


def measure(method, binary, source, output):
    # Fresh process per sample. Keep Python imports out of the full read/write
    # timer and the heavy Python runtime out of the Rust child's RSS.
    if method == "full":
        import lance.file
        import pyarrow.parquet

    who = resource.RUSAGE_SELF if method == "full" else resource.RUSAGE_CHILDREN
    before = resource.getrusage(who)
    start = time.perf_counter()
    if method == "full":
        full(source, output)
    else:
        rss = subprocess.check_output([binary, source, output, "--measure"], text=True)
    elapsed = time.perf_counter() - start
    after = resource.getrusage(who)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    # ru_maxrss can include the parent's memory at fork, before exec.
    if method == "full":
        rss = Path("/proc/self/status").read_text().split("VmHWM:")[1]
    print(elapsed * 1000, cpu * 1000, int(rss.split()[0]) / 1024)


def values(n):
    for i in range(n):
        # Include signed wrap in both directions and a 32-bit residual.
        yield (MIN, MAX, MIN, 0, -1)[i % 257] if i % 257 < 5 else -20 - i


def write(source, version, nullable, sizes, metadata=None, field_metadata=None):
    from lance.file import LanceFileWriter
    import pyarrow as pa

    field = pa.field("дельта", pa.int32(), nullable=nullable, metadata=field_metadata)
    schema = pa.schema([field], metadata)
    chunks = [pa.array(values(n), pa.int32()) for n in sizes]
    with LanceFileWriter(str(source), schema, version=version, data_cache_bytes=1) as writer:
        for chunk in chunks:
            writer.write_batch(pa.record_batch([chunk], schema=schema))
    expected = pa.table([pa.chunked_array(chunks, type=pa.int32())], schema=schema)
    assert read(source).equals(expected, check_metadata=True)


def verify(path, expected):
    import duckdb
    import pyarrow.parquet as pq

    assert pq.ParquetFile(path).read().equals(expected, check_metadata=True)
    assert duckdb.read_parquet(str(path)).to_arrow_table().equals(
        duckdb.from_arrow(expected).to_arrow_table())
    if len(expected):
        column = pq.ParquetFile(path).metadata.row_group(0).column(0)
        assert column.compression == "UNCOMPRESSED"
        assert "DELTA_BINARY_PACKED" in column.encodings and not column.has_dictionary_page


def check(binary, source, tmp, direct=True):
    expected = read(source)
    path = tmp / "direct.parquet"
    result = subprocess.run([binary, source, path], capture_output=True, text=True)
    if direct:
        assert result.returncode == 0, result.stderr
        verify(path, expected)
        path.unlink()
    else:
        assert result.returncode != 0 and not path.exists(), result.stderr
    path = tmp / "full.parquet"
    full(source, path)
    verify(path, expected)
    path.unlink()
    print(source.name, len(expected), "rows,", "direct + full" if direct else "full only")


def benchmark(binary, tmp, runs):
    source = tmp / "bench.lance"
    write(source, "2.2", False, [2**20])
    expected = read(source)
    samples = {"direct": [], "full": []}
    for i in range(runs + 1):
        for method in (reversed(samples) if i % 2 else samples):
            output = tmp / f"{method}.parquet"
            report = subprocess.check_output(
                [sys.executable, __file__, "--measure", method, binary, source, output], text=True)
            verify(output, expected)
            if i:
                samples[method].append([*map(float, report.split()), output.stat().st_size])
            output.unlink()
    print(source.stat().st_size, "input bytes,", runs, "runs, median wall ms / CPU ms / RSS MiB / output bytes")
    for method, data in samples.items():
        print(method, *(round(statistics.median(c), 2) for c in zip(*data)))
        measurements = [dict(conversion_seconds=wall / 1000, cpu_seconds=cpu / 1000,
                             peak_rss_bytes=int(rss * 2**20), output_bytes=size)
                        for wall, cpu, rss, size in data]
        print(json.dumps(dict(tool=method, rows=len(expected), input_bytes=source.stat().st_size,
                              samples=measurements)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=0, help="benchmark release build on Linux")
    args = parser.parse_args()
    if args.runs < 0 or (args.runs and sys.platform != "linux"):
        parser.error("--runs requires Linux and a positive sample count")
    flags = ["--release", "--features", "lance-delta"] if args.runs else ["--all-features"]
    subprocess.run(["cargo", "build", "--locked", "-p", "transcolumn",
                    "--example", "lance_delta", *flags], cwd=ROOT, check=True)
    binary = ROOT / "target" / ("release" if args.runs else "debug") / "examples/lance_delta"
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        check(binary, FIXTURES / "delta.lance", tmp)
        check(binary, FIXTURES / "int32.lance", tmp, direct=False)
        for version in ("2.1", "2.2"):
            for size in (0, 32, 33, 128, 129, 130, 1025, 8193):
                path = tmp / f"{version}-{size}.lance"
                write(path, version, size % 2 == 0, [size] if size else [])
                check(binary, path, tmp)
            path = tmp / f"{version}-multi.lance"
            write(path, version, True, [33, 129, 8193])
            check(binary, path, tmp)
        # A constant second page must abort an already started Flat conversion.
        path = tmp / "late-constant.lance"
        write(path, "2.2", True, [129, 1])
        check(binary, path, tmp, direct=False)
        for key in ("metadata", "field_metadata"):
            path = tmp / f"{key}.lance"
            write(path, "2.2", True, [129], **{key: {b"unit": b"cm"}})
            check(binary, path, tmp, direct=False)
        if args.runs:
            benchmark(binary, tmp, args.runs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        measure(*sys.argv[2:])
    else:
        main()

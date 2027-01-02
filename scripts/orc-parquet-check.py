"""Проверка смешанных полос ORC в PyArrow и DuckDB, замеры двух версий CLI."""

import argparse
from decimal import Decimal
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.orc as orc
import pyarrow.parquet as pq

from parquet_groups import check


def source_file(path, version, codec, batch, rows, cardinality):
    def text(i):
        if i % 11 == 0:
            return None
        if i % 23 == 0:
            return ""
        return f"полоса-{i // batch}-{i % cardinality:0240}"

    table = pa.table({
        "direct": [None if i % 13 == 0 else f"id-{i}" for i in range(rows)],
        "number": pa.array([None if i % 17 == 0 else i - 5000 for i in range(rows)], pa.int32()),
        "dictionary": [text(i) for i in range(rows)],
        "amount": pa.array([None if i % 7 == 0 else Decimal(i - 9000).scaleb(-2)
                            for i in range(rows)], pa.decimal128(18, 2)),
    })
    orc.write_table(table, path, file_version=version, compression=codec, batch_size=batch,
                    stripe_size=1024, dictionary_key_size_threshold=0.5)
    reader = orc.ORCFile(path)
    assert reader.nstripes > 1 and reader.read().equals(table)
    return reader


def verify(cli, source, reader, output, codec):
    run = subprocess.run([cli, "--timing", "orc-to-parquet", source, output],
                         capture_output=True, text=True, check=True)
    stats = dict(pair.split("=") for pair in run.stderr.split())
    assert int(stats["stripes_read"]) == reader.nstripes
    # Индексы строк входят в content_length, но не нужны для чтения полос.
    assert 0 < int(stats["stripe_bytes_read"]) <= reader.content_length
    expected = reader.read()
    check(output, expected)
    direct = pc.sum(pc.binary_length(expected["direct"])).as_py()
    assert int(stats["reused_bytes"]) == (direct if codec == "uncompressed" else 0)
    metadata = pq.read_metadata(output)
    assert metadata.num_row_groups == reader.nstripes
    dictionary_bytes = 0
    for i in range(reader.nstripes):
        stripe = reader.read_stripe(i)
        group = metadata.row_group(i)
        assert group.num_rows == stripe.num_rows
        assert "DELTA_LENGTH_BYTE_ARRAY" in group.column(0).encodings
        assert group.column(2).has_dictionary_page
        assert "RLE_DICTIONARY" in group.column(2).encodings
        dictionary_bytes += pc.sum(pc.binary_length(pc.unique(stripe.column(2)))).as_py()
    assert int(stats["dictionary_bytes"]) == dictionary_bytes
    output.unlink()
    subprocess.run([cli, "convert", source, output], check=True)
    check(output, expected)
    assert pq.read_metadata(output).equals(metadata)
    output.unlink()
    print(source.name, "content_bytes=", reader.content_length, run.stderr.strip(), flush=True)


def measure(binary, source, output):
    # Маленький родитель исключает память процесса с таблицей PyArrow из ru_maxrss.
    helper = (
        "import resource, subprocess, sys\n"
        "subprocess.run(sys.argv[1:], check=True)\n"
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
    )
    args = [binary, "--timing", "convert", source, output]
    seconds, rss = subprocess.check_output([sys.executable, "-S", "-c", helper, *args]).split()
    return float(seconds), int(rss), output.stat().st_size


def benchmark(cli, baseline, root):
    if sys.platform != "linux":
        raise RuntimeError("Замеры RSS в КиБ рассчитаны на Linux")
    for cardinality in (8, 4096):
        source = root / f"benchmark-{cardinality}.orc"
        output = source.with_suffix(".parquet")
        reader = source_file(source, "0.12", "uncompressed", 65_536, 131_072, cardinality)
        verify(cli, source, reader, output, "uncompressed")
        routes = [("Arrow", baseline), ("ORC", cli)]
        samples = {name: [] for name, _ in routes}
        for run in range(6):
            for name, binary in routes:
                result = measure(binary, source, output)
                if run:
                    samples[name].append(result)
                else:
                    check(output, reader.read())
                output.unlink()
            routes.reverse()
        for name, results in samples.items():
            seconds, rss, size = map(median, zip(*results))
            print(f"{cardinality:4} {name:5} {seconds:.6f} s {rss} KiB {size} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--baseline", type=Path, help="CLI с обычным путём через Arrow")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for version, codec, batch in [
            ("0.11", "uncompressed", 1024), ("0.12", "uncompressed", 8193),
            ("0.12", "zstd", 10_001),
        ]:
            source = root / f"mixed-{version}-{codec}.orc"
            reader = source_file(source, version, codec, batch, 3 * batch + 501, 8)
            verify(args.cli.resolve(), source, reader, source.with_suffix(".parquet"), codec)
        if args.baseline:
            benchmark(args.cli.resolve(), args.baseline.resolve(), root)

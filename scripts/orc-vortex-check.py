"""Check ORC → Vortex with PyArrow 27.0.0 and vortex-data 0.99.0."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.orc as orc
import vortex as vx

from orc_fixtures import mixed_table


def compare(source, output, dictionary):
    reader = orc.ORCFile(source)
    expected = reader.read()
    file = vx.open(str(output))
    actual = file.to_arrow().read_all()
    # vortex-data exposes native UTF-8 and binary columns as Arrow views.
    views = {pa.string(): pa.string_view(), pa.binary(): pa.binary_view()}
    schema = pa.schema([field.with_type(views.get(field.type, field.type))
                        for field in expected.schema])
    assert actual.schema.equals(schema), (actual.schema, schema)
    assert actual.cast(expected.schema).equals(expected), output
    if dictionary:
        size = len(expected) if reader.nstripes == 1 else None
        blocks = [block.field("text") for block in file.scan(batch_size=size)]
        assert len(blocks) == reader.nstripes
        assert all(isinstance(block, vx.DictArray) for block in blocks), blocks


def check(cli, root):
    table = mixed_table().drop(["day", "amount", "local", "instant"])
    for version, codec, threshold in [
        ("0.11", "uncompressed", 1), ("0.12", "zstd", 1), ("0.12", "uncompressed", 0)
    ]:
        source = root / f"mixed-{version}-{codec}.orc"
        output = source.with_suffix(".vortex")
        orc.write_table(table, source, file_version=version, compression=codec,
                        stripe_size=1024, batch_size=1024, dictionary_key_size_threshold=threshold)
        subprocess.run([cli, "convert", source, output], check=True)
        compare(source, output, threshold)
        print(version, codec, orc.ORCFile(source).nstripes, "stripes OK")
    source = root / "invalid.orc"
    output = source.with_suffix(".vortex")
    orc.write_table(mixed_table(), source)
    result = subprocess.run([cli, "convert", source, output], capture_output=True)
    assert result.returncode and b"Date32" in result.stderr and not output.exists(), result


def measure(binary, source, output):
    # Use a fresh, small parent so the reference table is not counted in peak RSS.
    helper = (
        "import resource, subprocess, sys\n"
        "subprocess.run(sys.argv[1:], check=True)\n"
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
    )
    args = [binary, "--timing", "convert", source, output]
    result = subprocess.check_output([sys.executable, "-S", "-c", helper, *args])
    seconds, rss = result.split()
    return float(seconds), output.stat().st_size, int(rss)


def benchmark(cli, baseline, root):
    if sys.platform != "linux":
        raise RuntimeError("Peak RSS is reported in KiB on Linux")
    for cardinality in (8, 118_000):
        source = root / f"{cardinality}.orc"
        values = [f"item-{i % cardinality:027d}" for i in range(131_072)]
        orc.write_table(pa.table({"text": values}), source, file_version="0.12",
                        compression="uncompressed", dictionary_key_size_threshold=1)
        assert orc.ORCFile(source).nstripes == 1
        routes = [("arrow", baseline), ("dictionary", cli)]
        samples = {name: [] for name, _ in routes}
        for run in range(6):
            for name, binary in routes:
                output = root / f"{name}.vortex"
                result = measure(binary, source, output)
                if run:
                    samples[name].append(result)
                else:
                    compare(source, output, name == "dictionary")
                output.unlink()
            routes.reverse()
        for name, results in samples.items():
            seconds, size, rss = map(median, zip(*results))
            print(f"{cardinality:6} {name:10} {seconds:.6f} s {size} bytes {rss} KiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--baseline", type=Path, help="also benchmark against this pre-change CLI")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        check(args.cli.resolve(), Path(directory))
        if args.baseline:
            benchmark(args.cli.resolve(), args.baseline.resolve(), Path(directory))

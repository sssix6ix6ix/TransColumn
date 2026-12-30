"""Compare compressed Parquet representations while preserving IEEE 754 payloads."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def values(width, count, random, nullable):
    rows = np.arange(count)
    uint = np.dtype(f"<u{width}")
    if random:
        bits = np.frombuffer(np.random.default_rng(180 + width).bytes(width * count),
                             dtype=uint).copy()
    else:
        bits = ((rows % 10007 - 5003) / 100).astype(f"<f{width}").view(uint)
    sign = 1 << (width * 8 - 1)
    inf = 0x7f800000 if width == 4 else 0x7ff0000000000000
    nan = inf | (1 << (22 if width == 4 else 51))
    specials = [0, sign, inf, sign | inf, 1, sign | 1, inf - 1, sign | (inf - 1),
                nan | 0x42, sign | nan | 0x55]
    for offset in (0, 1019, count - len(specials)):
        bits[offset:offset + len(specials)] = specials
    mask = None
    if nullable:
        mask = (rows % 19 == 11) | ((rows >= 4096) & (rows < 8192))
    return pa.array(bits.view(f"<f{width}"), mask=mask)


def check_bits(expected, actual):
    assert actual.column_names == expected.column_names
    assert actual.num_rows == expected.num_rows
    for a, b in zip(expected, actual, strict=True):
        assert a.type == b.type
        a, b = a.combine_chunks(), b.combine_chunks()
        valid = a.is_valid().to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(valid, b.is_valid().to_numpy(zero_copy_only=False))
        # Comparing floating values would lose the sign of zero and the NaN payload.
        def bits(col):
            dtype = f"<u{col.type.byte_width}"
            return np.frombuffer(col.buffers()[1], dtype=dtype, count=len(col))[valid]

        np.testing.assert_array_equal(bits(a), bits(b))


def arrow_read(path):
    return pq.read_table(path, page_checksum_verification=True)


def duck_read(path):
    with duckdb.connect(config={"threads": 1}) as db:
        return db.read_parquet(str(path)).to_arrow_table()


def alp_probe(root, binary, width):
    source = root / f"probe{width}.parquet"
    target = root / f"alp{width}.parquet"
    table = pa.table({"x": values(width, 2049, False, False)})
    pq.write_table(table, source, use_dictionary=False)
    # A separate experimental file, checked on write by parquet-rs.
    subprocess.run([binary, "alp", source, target], check=True)
    preserved = root / f"preserved{width}.parquet"
    report = json.loads(subprocess.check_output([binary, "snappy", target, preserved, "smallest"]))
    choice, = report["choices"]
    assert not choice["trials"] and choice["encoding"] is None and choice["alp_exclusion"]
    assert report["fast"] == report["written"]
    for reader in (arrow_read, duck_read):
        try:
            result = reader(target)
        except (pa.ArrowNotImplementedError, pa.ArrowInvalid, OSError, duckdb.Error) as err:
            if reader is arrow_read and pa.__version__ == "27.0.0":
                raise
            print("ALP", width * 8, reader.__name__, "rejected", str(err).splitlines()[0])
        else:
            check_bits(table, result)
            check_bits(table, reader(preserved))
            print("ALP", width * 8, reader.__name__, "exact")


def compare(root, binary, case, version, encoding):
    count = 65536
    random = case == "random"
    table = pa.table({f"f{w * 8}": values(w, count, random, not random) for w in (4, 8)})
    src = root / f"{case}.parquet"
    pq.write_table(table, src, compression="NONE", use_dictionary=encoding is None,
                   column_encoding=encoding, dictionary_pagesize_limit=2048,
                   data_page_version=version, data_page_size=4096, write_batch_size=256,
                   row_group_size=32768, write_page_checksum=True, write_page_index=True)
    original = src.read_bytes()
    check_bits(table, arrow_read(src))
    for codec in ("snappy", "zstd"):
        for mode in ("fast", "balanced", "smallest"):
            dst = root / f"{case}-{codec}-{mode}.parquet"
            report = json.loads(subprocess.check_output([binary, codec, src, dst, mode]))
            assert src.read_bytes() == original
            if mode == "fast":
                baseline = dst.stat().st_size
            assert report["fast"] == baseline
            assert report["written"] == dst.stat().st_size <= baseline
            assert (report["outcome"] == "Smaller") == (report["written"] < baseline)
            if mode == "smallest" and case in ("regular", "random"):
                assert report["outcome"] == ("Smaller" if case == "regular" else "NoSavings")
            check_bits(table, arrow_read(dst))
            check_bits(table, duck_read(dst))
            meta = pq.read_metadata(dst)
            assert meta.num_row_groups == 2 and len(report["choices"]) == 4
            for choice in report["choices"]:
                group = meta.row_group(choice["group"])
                assert group.num_rows == 32768
                column = group.column(choice["column"])
                assert column.compression == codec.upper()
                assert column.has_column_index and column.has_offset_index
                assert "ALP" not in column.encodings and choice["alp_exclusion"]
                if choice["encoding"]:
                    assert choice["encoding"] in column.encodings
                if mode == "smallest":
                    trials = dict(choice["trials"])
                    assert set(trials) == {"PLAIN", "BYTE_STREAM_SPLIT"}, choice
                    assert all(n > 0 for n in trials.values())
            print(json.dumps(dict(case=case, codec=codec, mode=mode, **report)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/parquet_floats"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for width in (4, 8):
            alp_probe(root, args.binary, width)
        compare(root, args.binary, "regular", "2.0", "PLAIN")
        compare(root, args.binary, "random", "1.0", "PLAIN")
        compare(root, args.binary, "split", "1.0", "BYTE_STREAM_SPLIT")
        compare(root, args.binary, "dictionary", "2.0", None)


if __name__ == "__main__":
    main()

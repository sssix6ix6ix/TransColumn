"""Disk round trips for dictionary indices in the run_end experiment."""
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import vortex as vx

from parquet_fixtures import COUNTRY, countries


def check_index_block(reader, data, group, payload):
    chunk = reader.metadata.row_group(group).column(0)
    end = chunk.dictionary_page_offset + chunk.total_compressed_size
    if not data[chunk.data_page_offset:end].endswith(bytes.fromhex(payload)):
        raise ValueError(f"group {group}: unexpected Parquet index blocks")
    return end


def packed_cases(binary, root, check):
    source = root / "packed.parquet"
    output = root / "packed.vortex"
    groups = [(["Russia", "China"], [0, 1] * 5)]
    # Cross both a FastLanes block and a byte boundary in the index width.
    for size in (3, 4, 5, 7, 8, 9, 255, 256, 257):
        dictionary = [f"{size}/{i}" for i in range(size)]
        groups.append((dictionary, [i % size for i in range(1031)]))
    mixed = [0] * 16 + [1, 2, 0, 1, 0, 1, 0, 1] + [2] * 16 + [1, 0, 1, 2, 1]
    groups.append((["China", "Россия", "Japan"], mixed))

    with pq.ParquetWriter(source, pa.schema([COUNTRY]), compression=None,
                          write_statistics=False, data_page_version="2.0") as writer:
        for dictionary, codes in groups:
            writer.write_batch(countries([dictionary[i] for i in codes]))

    expected = []
    decisions = []
    with pq.ParquetFile(source, read_dictionary=["country"]) as reader:
        for g, (dictionary, codes) in enumerate(groups):
            column = reader.read_row_group(g).column(0).chunk(0)
            if column.dictionary.to_pylist() != dictionary or column.indices.to_pylist() != codes:
                raise ValueError(f"group {g}: unexpected Parquet dictionary or codes")
            expected.append(column)
            decisions.append(f"{g} country BitPacked {max(codes).bit_length()}")
        data = source.read_bytes()
        # Required strings have no level bytes. Pin the pure packed and
        # RLE/packed/RLE/packed page bodies before mutating the last group.
        check_index_block(reader, data, 0, "01 05 aa 02")
        end = check_index_block(reader, data, len(groups) - 1, "02 20 00 03 49 44 20 02 03 91 01")

    plain = [f"{i} country Dict u32" for i in range(len(groups))]
    for flags, paths in [([], decisions), (["--u32"], plain)]:
        paths[-1] += " mixed RLE/bit-packed"
        lines = subprocess.check_output([binary, source, output, *flags], text=True).splitlines()
        if lines[:-1] != paths:
            raise ValueError(f"expected {paths}, got {lines}")
        check(output, pq.read_table(source))
        columns = vx.open(str(output)).scan(projection=vx.expr.column("country"))
        for g, (column, reference) in enumerate(zip(columns, expected, strict=True)):
            if column.id != "vortex.dict":
                raise ValueError(f"group {g}: lost dictionary")
            actual = column.to_arrow_array(arrow_type=pa.dictionary(pa.uint32(), pa.string()))
            if not (actual.dictionary.equals(reference.dictionary)
                    and actual.indices.equals(reference.indices.cast(pa.uint32()))):
                raise ValueError(f"group {g}: changed dictionary or indices")
        output.unlink()

    # Code 3 fits in two bits but exceeds the final dictionary. Corrupt
    # the second run, then the last actual index before the padding.
    for offset, error in [(4, "invalid dictionary code"), (1, "invalid packed dictionary code")]:
        broken = root / f"bad-code-{offset}.parquet"
        destination = broken.with_suffix(".vortex")
        damaged = bytearray(data)
        damaged[end - offset] = 3
        broken.write_bytes(damaged)
        run = subprocess.run([binary, broken, destination], text=True, capture_output=True)
        if run.returncode == 0 or error not in run.stderr or destination.exists():
            raise ValueError(f"{broken.name}: expected rejection before publication, got {run!r}")

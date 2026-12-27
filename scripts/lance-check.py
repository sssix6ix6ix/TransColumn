"""Cross-check TransColumn's Int32 block ranges with the official Lance reader."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from lance.file import LanceFileReader, LanceFileWriter
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "target/debug/examples/lance_blocks"
FIXTURE = ROOT / "crates/transcolumn/tests/fixtures/int32.lance"


def write(path, version, pages):
    schema = pa.schema([("n", pa.int32())])
    with LanceFileWriter(str(path), schema, version=version, data_cache_bytes=1) as writer:
        for page in pages:
            writer.write_batch(pa.record_batch([pa.array(page, pa.int32())], schema=schema))


def unpack(data, bits, count):
    # FastLanes packs 32 lanes of 32 Int32s. Reassemble each lane as a
    # Python integer, then undo the row permutation and discard tail padding.
    assert len(data) == bits * 128
    words = struct.unpack(f"<{bits * 32}I", data)
    values = [None] * 1024
    for lane in range(32):
        stream = sum(w << (32 * i) for i, w in enumerate(words[lane::32]))
        for row in range(32):
            index = (0, 64, 32, 96)[row // 8] + 128 * (row % 8) + lane
            value = (stream >> (row * bits)) & ((1 << bits) - 1)
            values[index] = value if value < 2**31 else value - 2**32
    return values[:count]


def check(path, pages):
    reader = LanceFileReader(str(path))
    reference = reader.read_all().to_table().column(0).to_pylist()
    assert reference == [n for page in pages for n in page]
    metadata = reader.metadata().columns[0].pages
    assert len(metadata) == len(pages)
    raw = path.read_bytes()
    output = subprocess.check_output([EXAMPLE, path], text=True)
    blocks = [json.loads(line) for line in output.splitlines()]
    assert sum(b["stored_bytes"] for b in blocks) == reader.file_statistics().columns[0].size_bytes
    seen = set()
    row = 0
    for page_number, page in enumerate(pages):
        group = [b for b in blocks if b["page"] == page_number]
        buffers = metadata[page_number].buffers
        assert sum(b["stored_bytes"] for b in group) == sum(buf.size for buf in buffers)
        page_end = row + len(page)
        for block in group:
            end = block["rows"]["end"]
            assert block["rows"]["start"] == row < end <= page_end
            count = end - row
            enc = block["encoding"]
            if "read_values" in enc:
                values = reader.read_range(row, count).to_table().column(0).to_pylist()
                seen.add(enc["read_values"])
            elif "constant" in enc:
                values = [enc["constant"]] * count
                seen.add("null" if enc["constant"] is None else "constant")
            else:
                kind = "flat" if "flat" in enc else "packed"
                start, stop = enc[kind]["start"], enc[kind]["end"]
                buf = buffers[1]
                assert buf.position <= start <= stop <= buf.position + buf.size
                data = raw[start:stop]
                values = (list(struct.unpack(f"<{count}i", data)) if kind == "flat"
                          else unpack(data, enc["bits"], count))
                seen.add(kind)
            assert values == reference[row:end], block
            if block["null_count"] is not None:
                assert block["null_count"] == values.count(None)
            row = end
        assert row == page_end
    assert row == len(reference) and raw == path.read_bytes()
    print(path.name, row, "rows,", len(blocks), "blocks", sorted(seen))
    return seen


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "--locked", "-p", "transcolumn", "--all-features",
                    "--example", "lance_blocks"], cwd=ROOT, check=True)
    # The checked-in Rust fixture was generated with write(FIXTURE, "2.2", mixed).
    mixed = [range(1025), [-2**31, 123456, 2**31 - 1, -7] * 6, [None] * 4,
             [5] * 55, [None, 4, 5, 1] * 64, [0, 1, 2, 3] * 600 + [None]]
    seen = check(FIXTURE, mixed)
    with tempfile.TemporaryDirectory() as tmp:
        for version in ["2.1", "2.2"]:
            path = Path(tmp) / f"{version}.lance"
            pages = mixed + [[(i * 71) % 503 for i in range(4097)]]
            write(path, version, pages)
            seen.update(check(path, pages))
            empty = Path(tmp) / f"empty-{version}.lance"
            write(empty, version, [])
            check(empty, [])
    assert {"flat", "packed", "null", "constant", "DefinitionLevels", "Rle"} <= seen

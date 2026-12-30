"""Check the published Parquet optimizer CLI and compare whole merge jobs on Linux."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from parquet_groups import benchmark_data, check_copied

MODES = ("fast", "balanced", "smallest")
SEED = 181
CASES = {"control": (131072, 1048576), "mixed": (32768, 262144), "optimized": (32768, 262144)}
CODECS = ("snappy", "zstd")
DUCKDB = {
    "duckdb": "",
    "v2": ", PARQUET_VERSION 'v2'",
    "v2-no-dict": ", PARQUET_VERSION 'v2', DICTIONARY_SIZE_LIMIT 0",
}


def mixed(rows):
    rng = np.random.default_rng(SEED)
    seq = np.arange(rows, dtype=np.int64)
    # Each quarter becomes a row group, alternating low and high cardinality.
    even = (seq // (rows // 4)) % 2 == 0
    value = np.where(even, seq % 13, rng.integers(0, 2**63, size=rows))
    return pa.table({
        "i": rng.permutation(seq),
        "event": pa.array(1735689600000000 + seq * 100 + seq // 347 * 863000000,
                          type=pa.timestamp("us")),
        "label": pa.array([f"item-{v:x}" for v in value], mask=seq % 17 == 0),
        "x": pa.array(value, mask=seq % 11 == 0),
        "noise": rng.standard_normal(rows),
    })


def indexed(table, path, codec, size):
    pq.write_table(table, path, compression=codec, row_group_size=size, use_dictionary=False,
                   max_rows_per_page=1024, write_page_index=True, write_page_checksum=True,
                   bloom_filter_options={"i": {"ndv": size}})


def read_back(path, expected):
    start = time.perf_counter_ns()
    actual = pq.read_table(path, use_threads=False, page_checksum_verification=True)
    elapsed = time.perf_counter_ns() - start
    # Equality probes the Bloom filter, the range covers a sorted column.
    ordered = "event" if "event" in expected.column_names else "i"
    pivot = expected[ordered][len(expected) // 2].as_py()
    with duckdb.connect(config={"threads": 1}) as db:
        for column, op, value in [(None, None, None), ("i", "=", 42), (ordered, ">=", pivot)]:
            wanted = expected
            sql = "SELECT * FROM read_parquet(?)"
            params = [str(path)]
            if op:
                mask = pc.equal if op == "=" else pc.greater_equal
                wanted = expected.filter(mask(expected[column], value))
                actual = pq.read_table(path, filters=[(column, op, value)],
                                       page_checksum_verification=True)
                sql += f' WHERE "{column}" {op} ?'
                params.append(value)
            if not wanted.equals(actual, check_metadata=True):
                raise ValueError(f"PyArrow schema or rows differ for {column} {op} {value}")
            if not db.sql(sql, params=params).to_arrow_table().equals(wanted):
                raise ValueError(f"DuckDB schema or rows differ for {column} {op} {value}")
    return elapsed


def bloom(path, col):
    if col.bloom_filter_offset is None:
        return None
    with path.open("rb") as stream:
        stream.seek(col.bloom_filter_offset)
        data = stream.read(col.bloom_filter_length)
    if not data or len(data) != col.bloom_filter_length:
        raise ValueError("truncated Bloom filter")
    return data


def verify(paths, sources, table, codec, preserve=True):
    originals = []
    for source in sources:
        meta = pq.read_metadata(source)
        originals.extend((source, meta, meta.row_group(i)) for i in range(meta.num_row_groups))
    group = start = elapsed = 0
    for path in paths:
        meta = pq.read_metadata(path)
        if not meta.num_rows or start + meta.num_rows > len(table):
            raise ValueError("unexpected output row count")
        elapsed += read_back(path, table.slice(start, meta.num_rows))
        start += meta.num_rows
        for i in range(meta.num_row_groups):
            if group >= len(originals):
                raise ValueError("extra row group")
            source, before, old = originals[group]
            new = meta.row_group(i)
            if new.num_rows != old.num_rows:
                raise ValueError(f"row group boundary changed at {group}")
            if preserve and (not meta.schema.equals(before.schema)
                             or meta.metadata != before.metadata
                             or meta.created_by != before.created_by):
                raise ValueError("changed physical schema or file metadata")
            for j in range(new.num_columns):
                a, b = old.column(j), new.column(j)
                if b.compression != codec.upper():
                    raise ValueError(f"unexpected codec {group}/{j}")
                stats = b.statistics.to_dict() if b.is_stats_set else {}
                for key, value in a.statistics.to_dict().items():
                    if value is not None and stats.get(key) != value:
                        raise ValueError(f"changed {key} for {group}/{j}")
                if preserve and (a.has_offset_index != b.has_offset_index
                                 or a.has_column_index != b.has_column_index
                                 or bloom(source, a) != bloom(path, b)):
                    raise ValueError(f"changed index {group}/{j}")
            group += 1
    if start != len(table) or group != len(originals):
        raise ValueError("incomplete output")
    return elapsed


def check_optimizer(cli, root):
    """Deterministic CI checks. No timing or RSS thresholds."""
    inputs = root / "optimizer-inputs"
    inputs.mkdir()
    table = mixed(8192).replace_schema_metadata({b"opaque": b"\xff\x00"})
    field = table.schema.field("i").with_metadata({b"PARQUET:field_id": b"27"})
    table = table.set_column(0, field, table["i"])
    paths = [inputs / f"{i}.parquet" for i in range(2)]
    for i, path in enumerate(paths):
        indexed(table.slice(i * 4096, 4096), path, "snappy", 2048)
    originals = [p.read_bytes() for p in paths]
    for op in ("convert", "merge", "compact"):
        sources = paths[:1] if op == "convert" else paths
        expected = table.slice(0, 4096) if op == "convert" else table
        for mode in MODES:
            out = root / f"optimizer-{op}-{mode}.parquet"
            args = {
                "convert": [paths[0], out, "--compression", "zstd"],
                "merge": [*paths, "-o", out],
                "compact": [inputs, "-o", out, "--target-file-size", "1KB"],
            }
            command = [cli, op, *args[op], "--optimize", mode]
            subprocess.run(command, check=True)
            parts = sorted(out.iterdir()) if op == "compact" else [out]
            if op == "compact" and len(parts) < 2:
                raise ValueError("compact did not exercise multiple output files")
            verify(parts, sources, expected, "zstd" if op == "convert" else "snappy")
            size = sum(p.stat().st_size for p in parts)
            if mode == "fast":
                baseline = size
                if op == "merge":
                    check_copied({p: pq.read_metadata(p) for p in paths}, out,
                                 pq.read_metadata(out), range(table.num_columns))
            elif size > baseline:
                raise ValueError(f"{op} {mode} larger than fast")
            elif op == "merge" and size == baseline:
                raise ValueError(f"{mode} did not shrink the compressible fixture")
            # Apply the no-overwrite contract of the file route tests to each mode.
            snapshot = [p.read_bytes() for p in parts]
            retry = subprocess.run(command, capture_output=True)
            after = sorted(out.iterdir()) if op == "compact" else [out]
            if not retry.returncode or parts != after or snapshot != [p.read_bytes() for p in after]:
                raise ValueError(f"{op} {mode} overwrote published files")
    if originals != [p.read_bytes() for p in paths]:
        raise ValueError("source changed")


# Fork in a fresh interpreter to keep the input table out of the RSS baseline.
# Linux adds the reaped child's counters to /proc/self/io on wait4.
TIMER = """
import os, sys, time
def written():
    with open("/proc/self/io") as f:
        return int(dict(line.split() for line in f)["wchar:"])
before = written()
start = time.perf_counter_ns()
pid = os.fork()
if not pid:
    os.execv(sys.argv[1], sys.argv[1:])
_, status, usage = os.wait4(pid, 0)
elapsed = time.perf_counter_ns() - start
if status:
    sys.exit(1)
print(elapsed, round((usage.ru_utime + usage.ru_stime) * 1e6), usage.ru_maxrss, written() - before)
"""

COPY = """
import sys, time
import duckdb
_, dest, rows, codec, options, *paths = sys.argv
if codec == "zstd":
    options += ", COMPRESSION_LEVEL 3"
with duckdb.connect(config={"threads": 1}) as db:
    start = time.perf_counter()
    db.execute(f'''COPY (SELECT * FROM read_parquet(?)) TO ?
                   (FORMAT PARQUET, COMPRESSION {codec}, ROW_GROUP_SIZE {int(rows)}{options})''',
               [paths, dest])
    print(time.perf_counter() - start)
"""


def prepare(cli, root, case, rows, codec):
    group_rows = rows // (8 if case == "control" else 4)
    data = benchmark_data(rows) if case == "control" else mixed(rows)
    sources = [root / f"{i}.parquet" for i in range(4)]
    for i, path in enumerate(sources):
        part = data.slice(i * (rows // 4), rows // 4)
        # Use common inputs without optional indexes for DuckDB COPY.
        # Their preservation is exercised separately in check_optimizer.
        pq.write_table(part, path, compression=codec, row_group_size=group_rows,
                       compression_level=3 if codec == "zstd" else None,
                       use_dictionary=case == "control")
        if case == "optimized":
            output = root / "optimized.parquet"
            subprocess.run([cli, "convert", path, output, "--optimize", "smallest"],
                           check=True, stderr=subprocess.PIPE)
            verify([output], [path], part, codec)
            if output.stat().st_size >= path.stat().st_size:
                raise ValueError("fixture did not shrink")
            output.replace(path)
    baseline = root / "baseline.parquet"
    subprocess.run([cli, "merge", *sources, "-o", baseline], check=True)
    verify([baseline], sources, data, codec)
    check_copied({p: pq.read_metadata(p) for p in sources}, baseline,
                 pq.read_metadata(baseline), range(data.num_columns))
    return data, sources, baseline, group_rows


def measure(cli, method, data, sources, baseline, group_rows, codec):
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.parquet"
        if method in MODES:
            cmd = [cli, "merge", *sources, "-o", out, "--optimize", method, "--timing"]
        else:
            cmd = [sys.executable, "-B", "-c", COPY, out, str(group_rows), codec,
                   DUCKDB[method], *sources]
        result = subprocess.run([sys.executable, "-S", "-c", TIMER, *cmd], cwd=tmp,
                                env=dict(os.environ, TMPDIR=tmp), capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.decode())
        seconds, counters = result.stdout.splitlines(keepends=True)
        ns, us, rss, written = map(int, counters.split())
        size = out.stat().st_size
        # Additional logical writes (trials, replacements), not peak disk usage.
        extra = written - size - len(result.stderr) - len(seconds)
        if extra < 0:
            raise ValueError("unavailable write counters")
        read = verify([out], sources, data, codec, preserve=method in MODES)
        if method in MODES:
            if size > baseline.stat().st_size:
                raise ValueError("larger than fast")
            if method == "fast" and baseline.read_bytes() != out.read_bytes():
                raise ValueError("fast differs from ordinary merge")
        if method == "v2-no-dict":
            meta = pq.read_metadata(out)
            for i in range(meta.num_row_groups):
                if any(meta.row_group(i).column(j).has_dictionary_page
                       for j in range(meta.num_columns)):
                    raise ValueError("DuckDB V2 wrote a dictionary despite DICTIONARY_SIZE_LIMIT 0")
        return dict(write_ns=round(float(seconds) * 1e9), process_ns=ns, cpu_us=us,
                    rss_kib=rss, read_ns=read, extra_bytes=extra, output_bytes=size)


def run_case(cli, case, rows, codec, runs):
    print(case, rows, codec, file=sys.stderr, flush=True)
    with TemporaryDirectory() as tmp:
        inputs = prepare(cli, Path(tmp), case, rows, codec)
        info = dict(case=case, rows=rows, codec=codec, group_rows=inputs[-1],
                    input_bytes=sum(p.stat().st_size for p in inputs[1]))
        methods = [*MODES, *DUCKDB]
        for run in range(runs + 1):
            for method in methods:
                try:
                    sample = measure(cli, method, *inputs, codec)
                except (ValueError, OSError, duckdb.Error) as exc:
                    print(f"excluded {method}: {exc}", file=sys.stderr)
                    sample = dict(excluded=str(exc))
                print(json.dumps(dict(**info, method=method, run=run, **sample)), flush=True)
            methods = methods[1:] + methods[:1]


def environment(cli, runs):
    def version(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    def limit(name):
        path = Path("/sys/fs/cgroup") / name
        return path.read_text().strip() if path.exists() else None

    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    with TemporaryDirectory() as tmp:
        filesystem = version("stat", "-f", "-c", "%T", tmp)
    return dict(platform=platform.platform(), cpu=cpu, cpus=len(os.sched_getaffinity(0)),
                filesystem=filesystem,
                cpu_max=limit("cpu.max"), memory_max=limit("memory.max"),
                rustc=version("rustc", "--version"), cli=version(cli, "--version"),
                python=platform.python_version(), pyarrow=pa.__version__, numpy=np.__version__,
                duckdb=duckdb.__version__, duckdb_threads=1, zstd_level=3, seed=SEED, files=4,
                runs=runs, warmup=1)


def summarize(path):
    with path.open() as stream:
        config = json.loads(next(stream))
        cases = {(case, rows, codec): {} for case, sizes in CASES.items()
                 for rows in sizes for codec in CODECS}
        for line in stream:
            row = json.loads(line)
            key = row["case"], row["rows"], row["codec"]
            cases[key].setdefault(row["method"], []).append(row)
    print("# Медианы замеров Parquet\n")
    print(f'{config["platform"]}, {config["cpu"]}, {config["filesystem"]}. '
          f'Квота CPU `{config["cpu_max"]}`, лимит памяти в байтах `{config["memory_max"]}`.\n')
    print(f'{config["cli"]}, {config["rustc"]}, Python {config["python"]}, '
          f'PyArrow {config["pyarrow"]}, NumPy {config["numpy"]}, DuckDB {config["duckdb"]}.\n')
    print(f'После прогрева число повторов на метод — {config["runs"]}. '
          'Δ — разница медиан времени записи относительно fast. '
          'CPU и RSS относятся ко всему процессу. '
          'Дополнительная запись — прирост `wchar` за вычетом размера результата и вывода '
          'в stdout и stderr. Эта оценка включает временные записи и не показывает пиковую '
          'занятость диска.\n')
    print("| Набор | Строки | Кодек | Метод | Запись, мс | Δ, мс | Процесс, мс | "
          "CPU, мс | RSS, КиБ | Чтение, мс | Доп. запись, Б | Файл, Б |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    excluded = []
    for key, methods in cases.items():
        case = " | ".join(map(str, key))
        fast = None
        for method in (*MODES, *DUCKDB):
            rows = methods.get(method, [])
            reasons = {r["excluded"] for r in rows if "excluded" in r}
            if [r["run"] for r in rows] != list(range(config["runs"] + 1)):
                reasons.add("неполная серия")
            if reasons:
                excluded.append(f"{key} {method} — {', '.join(sorted(reasons))}")
                continue

            def median(metric):
                return statistics.median(r[metric] for r in rows[1:])

            write = median("write_ns") / 1e6
            if method == "fast":
                fast = write
            delta = "—" if fast is None else f"{write - fast:+.2f}"
            print(f"| {case} | {method} | {write:.2f} | {delta} | "
                  f'{median("process_ns") / 1e6:.2f} | {median("cpu_us") / 1e3:.2f} | '
                  f'{median("rss_kib")} | {median("read_ns") / 1e6:.2f} | '
                  f'{median("extra_bytes")} | {median("output_bytes")} |')
    print("\n## Исключённые серии\n")
    print("\n".join(excluded) or "Нет.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    binary = Path(__file__).resolve().parents[1] / "target/release/transcolumn"
    parser.add_argument("--cli", type=Path, default=binary)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--summary", type=Path, help="read JSONL and print median table")
    args = parser.parse_args()
    if args.summary:
        summarize(args.summary)
    elif args.runs < 1 or sys.platform != "linux":
        parser.error("benchmark requires a positive run count and Linux")
    else:
        cli = args.cli.resolve()
        print(json.dumps(environment(cli, args.runs)), flush=True)
        for case, sizes in CASES.items():
            for rows in sizes:
                for codec in CODECS:
                    run_case(cli, case, rows, codec, args.runs)

"""Verified comparisons on identical inputs. Timed workers never prepare or verify data."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq

from benchmark_timer import measure
from parquet_groups import benchmark_data, check

CLI = Path(__file__).resolve().parents[1] / "target/release/transcolumn"
# PyArrow calls Parquet LZ4_RAW "LZ4" and writes UNCOMPRESSED as "NONE".
CODECS = {"uncompressed": "UNCOMPRESSED", "snappy": "SNAPPY", "zstd": "ZSTD",
          "lz4-raw": "LZ4", "gzip": "GZIP", "brotli": "BROTLI"}


def groups(path):
    meta = pq.read_metadata(path)
    return [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]


def encodings(path, codec):
    meta = pq.read_metadata(path)
    result = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for j in range(group.num_columns):
            column = group.column(j)
            if codec and column.compression != codec:
                raise ValueError(f"{path}: expected {codec} in group {i}, column {j}")
            result.append((i, column.path_in_schema, column.encodings, column.has_dictionary_page))
    return result


WORKER = Path(__file__).with_name('benchmark_worker.py')
ENGINES = ('pyarrow', 'duckdb', 'polars', 'datafusion', 'parquet-rs')
SIZE = 122880


def commands(suite, sources, output, size, codec, options):
    if suite == 'groups':
        paths = {'merge': [CLI, '--timing', 'merge', *sources, '-o', output],
                 'compact': [CLI, '--timing', 'compact', sources[0].parent, '-o', output.parent / 'parts']}
    elif suite == 'to_vortex':
        paths = {'transcolumn': [CLI.parent / 'examples/run_end', *sources, output]}
    elif suite in ('convert', 'streaming', 'from_vortex'):
        paths = {'transcolumn': [CLI, '--timing', 'convert', *sources, output, '--compression', codec]}
    else:
        operation = {'orc': 'orc-to-parquet', 'to_ipc': 'parquet-to-ipc', 'from_ipc': 'ipc-to-parquet'}[suite]
        paths = {'transcolumn': [CLI, '--timing', operation, *sources, output]}
    engines = {'convert': ('pyarrow', 'pyarrow_stream', *ENGINES[1:]), 'orc': ('pyarrow',),
               'streaming': ('pyarrow_stream', 'parquet-rs'),
               'to_vortex': ('vortex',), 'from_vortex': ('vortex',)}.get(suite, ENGINES)
    for tool in engines:
        if tool == 'parquet-rs':
            paths[tool] = [CLI.parent / 'examples/arrow_rewrite', output, str(size), codec, *sources]
        else:
            paths[tool] = [sys.executable, WORKER, tool, output, str(size), codec, json.dumps(options), *sources]
    return paths


def verify(path, tool, table, codec, partition, original):
    if path.suffix == '.arrow':
        with pa.ipc.open_file(path) as reader:
            if not reader.read_all().equals(table, check_metadata=True):
                raise ValueError(f'{tool}: IPC schema, order or values changed')
    elif path.suffix == '.vortex':
        import vortex as vx
        result = vx.open(str(path)).scan().to_arrow().read_all()
        schema = pa.schema([f.with_type(pa.string()) if pa.types.is_string_view(f.type) else f for f in result.schema])
        if not result.cast(schema).equals(table):
            raise ValueError(f'{tool}: Vortex schema, order or values changed')
    else:
        # Polars stores the same Parquet UTF8 as LargeUtf8 in ARROW:schema.
        if tool == 'polars':
            schema = pa.schema([f.with_type(pa.large_string()) if pa.types.is_string(f.type) else f for f in table.schema])
            table = table.cast(schema)
        check(path, table)
        actual = encodings(path, CODECS[codec])
        if partition and groups(path) != partition:
            raise ValueError(f'{tool}: row groups changed: {groups(path)} vs {partition}')
        if original and tool in ('transcolumn', 'merge', 'compact') and actual != original:
            raise ValueError(f'{tool}: encodings or dictionary pages changed')


def sample_paths(paths, runs, output, verify_result):
    samples = {tool: [] for tool in paths}
    order = list(paths)
    for repeat in range(runs + 1):
        for tool in order:
            path = output.parent / 'parts/part-00000.parquet' if tool == 'compact' else output
            sample = measure(paths[tool], path, conversion_timer=True)
            verify_result(path, tool)
            path.unlink()
            if tool == 'compact':
                path.parent.rmdir()  # Extra files are an error, not another sample.
            if repeat:
                samples[tool].append(sample)
        order = order[1:] + order[:1]
    return samples


def run_case(suite, title, runs, table, sources, *, size=SIZE, codec='uncompressed',
             options=None, partition=None, original=None, **details):
    print(f'Measuring {suite}: {title}', flush=True)
    suffix = {'to_ipc': '.arrow', 'to_vortex': '.vortex'}.get(suite, '.parquet')
    output = sources[0].parent / ('result' + suffix)
    paths = commands(suite, sources, output, size, codec, options or {})
    samples = sample_paths(paths, runs, output, lambda path, tool: verify(path, tool, table, codec, partition, original))
    params = dict(rows=len(table), input_bytes=sum(p.stat().st_size for p in sources), files=len(sources),
                  group_rows=size, **details)
    if suffix == '.parquet':
        params.update(compression=codec, compression_level=3 if codec == 'zstd' else None)
    return suite, title, params, samples


def generate(columns, rows):
    with duckdb.connect(config={'threads': 1}) as db:
        return db.sql(f'select {columns} from range({rows}) t(i)').to_arrow_table()


def convert_case(root, runs, table, version, dictionary, source_codec='snappy', label='', target='zstd'):
    source = root / 'source.parquet'
    options = dict(data_page_version=version, use_dictionary=['city'] if dictionary else False)
    compression = {'uncompressed': 'NONE', 'lz4-raw': 'lz4'}.get(source_codec, source_codec)
    pq.write_table(table, source, compression=compression, row_group_size=SIZE, **options)
    check(source, table)
    original = encodings(source, CODECS[source_codec])
    if any(has_dict != (dictionary and column == 'city') for _, column, _, has_dict in original):
        raise ValueError('unexpected input dictionary')
    title = label or (f'V{version[0]} · ' + ('со словарём' if dictionary else 'без словаря'))
    return run_case('convert', title, runs, table, [source], codec=target, options=options,
                    partition=groups(source), original=original, data_page_version=version,
                    dictionary=dictionary, source_codec=source_codec)


def matrix(profile, runs, datasets=()):
    quick = profile == 'smoke'
    rows = 32769 if quick else 1_000_000
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        table = generate("i, if(i%7=0,null,'town-'||(i%1000)) as city, hash(i) as value", rows)
        for version in (['2.0'] if quick else ['1.0', '2.0']):
            for dictionary in ([True] if quick else [False, True]):
                yield convert_case(root, runs, table, version, dictionary)
        for size in ([8192] if quick else [8192, 131072]):
            directory = root / str(size)
            directory.mkdir()
            files = [directory / f'{i}.parquet' for i in range(4)]
            count = 16384 if quick else 262144
            data = benchmark_data(4 * count)
            for i, source in enumerate(files):
                pq.write_table(data.slice(i * count, count), source, compression='snappy', row_group_size=size)
            yield run_case('groups', f'{size:,} строк в группе'.replace(',', ' '), runs, data, files,
                           size=size, codec='snappy', partition=[size] * (len(data)//size),
                           original=[(i * (count // size) + group, *fields)
                                     for i, path in enumerate(files)
                                     for group, *fields in encodings(path, 'SNAPPY')])
        for name, data in [('UTF-8 · NULL', table), ('Числа', generate('i, hash(i) as value', rows))][:1 if quick else 2]:
            source = root / 'input.parquet'
            pq.write_table(data, source, row_group_size=SIZE, compression='snappy')
            yield run_case('to_ipc', name, runs, data, [source])
            ipc = root / 'input.arrow'
            with pa.ipc.new_file(str(ipc), data.schema) as writer:
                writer.write_table(data.combine_chunks(), max_chunksize=SIZE)
            yield run_case('from_ipc', name, runs, data, [ipc], partition=groups(source))
        for dictionary in ([False] if quick else [False, True]):
            source = root / 'strings.orc'
            data = (table.select(['city']) if dictionary else
                    generate("if(i%13=0,null,if(i%17=0,'','Место '||i||' 東京')) as s", rows))
            orc.write_table(data, source, dictionary_key_size_threshold=int(dictionary), compression='uncompressed')
            reader = orc.ORCFile(source)
            options = dict(use_dictionary=dictionary, write_page_index=True)
            if not dictionary:
                options.update(column_encoding='DELTA_LENGTH_BYTE_ARRAY')
            yield run_case('orc', ('Dictionary' if dictionary else 'Direct') + ' · UTF-8', runs, data, [source],
                           options=options, partition=[reader.read_stripe(i).num_rows for i in range(reader.nstripes)],
                           dictionary=dictionary)
        if not quick:
            import vortex as vx
            source = root / 'input.parquet'
            pq.write_table(table, source, row_group_size=SIZE, use_dictionary=['city'])
            yield run_case('to_vortex', 'Города · UTF-8', runs, table, [source])
            source = root / 'input.vortex'
            data = table.select(['i', 'value'])
            vx.io.write(data, str(source))
            yield run_case('from_vortex', 'Числа · ZSTD 3', runs, data, [source], codec='zstd')
        if profile in ('extended', 'release'):
            yield from extended(root, runs, profile == 'release')
        for path in datasets:
            yield streaming(root, runs, path.resolve(), path.name)


def verify_stream(source, output, tool, codec):
    actual = encodings(output, CODECS[codec])
    if tool == 'transcolumn' and (groups(source) != groups(output) or encodings(source, None) != actual):
        raise ValueError(f'{tool}: changed input partition or encoding')
    with (pq.ParquetFile(source, page_checksum_verification=True) as src,
          pq.ParquetFile(output, page_checksum_verification=True) as dst):
        if not src.schema_arrow.equals(dst.schema_arrow, check_metadata=True):
            raise ValueError(f'{tool}: changed schema')
        for i, (left, right) in enumerate(zip(src.iter_batches(), dst.iter_batches(), strict=True)):
            if not left.equals(right):
                raise ValueError(f'{tool}: changed order or values in batch {i}')


def streaming(root, runs, source, title, expected_digest=None):
    print(f'Measuring streaming: {title}', flush=True)
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if expected_digest and digest != expected_digest:
        raise ValueError(f'Unexpected SHA-256 for {title}')
    meta = pq.read_metadata(source)
    if not meta.num_rows:
        raise ValueError('Benchmark requires a nonempty dataset')
    codecs = sorted({meta.row_group(i).column(j).compression
                     for i in range(meta.num_row_groups) for j in range(meta.num_columns)})
    codec = 'snappy' if 'ZSTD' in codecs else 'zstd'
    params = dict(rows=meta.num_rows, input_bytes=source.stat().st_size, sha256=digest,
                  source_codecs=codecs, compression=codec, compression_level=3 if codec == 'zstd' else None)
    # Never use the source's parent for staging outputs of user-supplied datasets.
    output = root / 'streamed.parquet'
    paths = commands('streaming', [source], output, SIZE, codec, {})
    samples = sample_paths(paths, runs, output, lambda path, tool: verify_stream(source, path, tool, codec))
    return 'streaming', title, params, samples


def large_file(root, runs, mb):
    # Two 64-bit columns; the nominal size is uncompressed value bytes, not file size.
    total = mb * 1_000_000
    if shutil.disk_usage(root).free < 2 * total + 2_000_000_000:
        raise OSError(f'Not enough temporary space for {mb} MB input and output')
    path = root / 'large.parquet'
    rows = total // 16
    with duckdb.connect(config={'threads': 1}) as db:
        db.execute(f"""COPY (SELECT i, hash(i) AS payload FROM range({rows}) t(i)) TO ?
                      (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {SIZE})""", [str(path)])
    if pq.read_metadata(path).num_rows != rows:
        raise ValueError('Incomplete large fixture')
    title = f'{mb//1000} ГБ' if mb >= 1000 else f'{mb} МБ'
    result = streaming(root, runs, path, f'{title} · числа')
    path.unlink()
    return result


def extended(root, runs, release):
    for codec, target, label, expr in [
        ('gzip', 'zstd', 'GZIP → ZSTD · 90% NULL', "if(i%10=0,'City-'||i,null)"),
        ('lz4-raw', 'zstd', 'LZ4 → ZSTD · уникальные строки', "'Место '||i"),
        ('uncompressed', 'zstd', 'Без сжатия → ZSTD · длинные строки', "repeat('abc', 40)||i%1000"),
        ('zstd', 'snappy', 'ZSTD → Snappy · 8 городов', "'town-'||(i%8)"),
    ]:
        table = generate(f'i, {expr} as city, hash(i) as value', 262145)
        yield convert_case(root, runs, table, '2.0', False, codec, label, target)
    path = root / 'nested.parquet'
    data = generate('i, if(i%9=0,null,if(i%3=0,[],[i,null,i+1])) as items', 262145)
    pq.write_table(data, path, compression='snappy', row_group_size=SIZE)
    yield streaming(root, runs, path, 'Вложенные списки · NULL')
    # Generate only test data; this is not a TPC-H query benchmark.
    path = root / 'lineitem.parquet'
    with duckdb.connect(config={'threads': 1, 'extension_directory': str(CLI.parents[1] / 'bench-extensions')}) as db:
        db.execute('INSTALL tpch; LOAD tpch; CALL dbgen(sf=0.1)')
        db.execute(f"COPY lineitem TO ? (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {SIZE})", [str(path)])
    yield streaming(root, runs, path, 'TPC-H · lineitem SF 0.1')
    for title, url, digest in PUBLIC_DATA:
        path = root / url.rsplit('/', 1)[1]
        subprocess.run(['curl', '--fail', '--silent', '--show-error', '--max-time', '300', '--retry', '2',
                        '--output', path, url], check=True)
        yield streaming(root, runs, path, title, digest)
        path.unlink()
    for mb in ([100, 1000, 10000, 100000] if release else [100, 1000]):
        yield large_file(root, runs, mb)


PUBLIC_DATA = [
    ('NYC Taxi · январь 2024', 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet',
     'c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510'),
    ('ClickBench · hits_0', 'https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_0.parquet',
     'fa134fe101e68324e0de851146fda69624f5cbb707d387141d1c2a88a219a16d'),
]

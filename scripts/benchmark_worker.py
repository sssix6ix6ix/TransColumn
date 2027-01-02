"""One external file-to-file conversion. Only import the selected engine before timing."""
import json
import os
import sys
import time


def write_ipc(output, batches):
    import pyarrow as pa

    with pa.ipc.new_file(output, batches.schema) as writer:
        for batch in batches:
            writer.write_batch(batch)


def arrow(tool, sources, output, size, codec, options):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if sources[0].endswith('.orc'):
        import pyarrow.orc as orc
    if tool == 'vortex':
        import vortex as vx
    params = dict(compression='NONE' if codec == 'uncompressed' else codec, **options)
    if codec == 'zstd':
        params['compression_level'] = 3
    start = time.perf_counter()
    if output.endswith('.vortex'):
        with pq.ParquetFile(sources[0]) as reader:
            batches = reader.iter_batches(batch_size=size, use_threads=False)
            vx.io.write(pa.RecordBatchReader.from_batches(reader.schema_arrow, batches), output)
    elif tool == 'vortex':
        reader = vx.open(sources[0]).scan().to_arrow()
        with pq.ParquetWriter(output, reader.schema, **params) as writer:
            for batch in reader:
                writer.write_batch(batch, row_group_size=size)
    elif output.endswith('.arrow'):
        with pq.ParquetFile(sources[0]) as reader:
            batches = reader.iter_batches(batch_size=8192, use_threads=False)
            write_ipc(output, pa.RecordBatchReader.from_batches(reader.schema_arrow, batches))
    elif sources[0].endswith('.arrow'):
        with pa.ipc.open_file(sources[0]) as reader, pq.ParquetWriter(output, reader.schema, **params) as writer:
            for i in range(reader.num_record_batches):
                writer.write_batch(reader.get_batch(i), row_group_size=size)
    elif sources[0].endswith('.orc'):
        reader = orc.ORCFile(sources[0])
        with pq.ParquetWriter(output, reader.schema, **params) as writer:
            for i in range(reader.nstripes):
                batch = reader.read_stripe(i)
                writer.write_batch(batch, row_group_size=batch.num_rows)
    elif tool == 'pyarrow_stream':
        with pq.ParquetFile(sources[0]) as reader, pq.ParquetWriter(output, reader.schema_arrow, **params) as writer:
            for batch in reader.iter_batches(batch_size=size, use_threads=False):
                writer.write_batch(batch, row_group_size=size)
    else:
        table = pa.concat_tables([pq.ParquetFile(path).read(use_threads=False) for path in sources])
        pq.write_table(table, output, row_group_size=size, **params)
    return start


def duck(sources, output, size, codec):
    import duckdb
    import pyarrow as pa

    compression = {'zstd': 'ZSTD, COMPRESSION_LEVEL 3', 'snappy': 'SNAPPY', 'uncompressed': 'UNCOMPRESSED'}[codec]
    start = time.perf_counter()
    with duckdb.connect(config={'threads': 1}) as db:
        # Otherwise COPY may make optional columns required from Parquet min/max stats.
        db.execute("SET disabled_optimizers='statistics_propagation'")
        if sources[0].endswith('.arrow'):
            reader = pa.ipc.open_file(sources[0])
            batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
            frame = db.from_arrow(pa.RecordBatchReader.from_batches(reader.schema, batches))
        else:
            frame = db.read_parquet(sources)
        if output.endswith('.arrow'):
            write_ipc(output, frame.to_arrow_reader(8192))
        else:
            frame.create_view('input_table')
            db.execute(f'COPY input_table TO ? (FORMAT PARQUET, COMPRESSION {compression}, ROW_GROUP_SIZE {size})',
                       [output])
    return start


def polars(sources, output, size, codec):
    os.environ['POLARS_MAX_THREADS'] = '1'
    import polars as pl

    if output.endswith('.arrow'):
        import pyarrow as pa
    start = time.perf_counter()
    frame = pl.scan_ipc(sources[0]) if sources[0].endswith('.arrow') else pl.scan_parquet(sources)
    if output.endswith('.arrow'):
        # Polars' IPC sink emits LargeUtf8. Match the input's exact Utf8 contract.
        table = frame.collect().to_arrow(compat_level=pl.CompatLevel.oldest())
        schema = pa.schema([f.with_type(pa.string()) if pa.types.is_large_string(f.type) else f for f in table.schema])
        write_ipc(output, table.cast(schema).to_reader(max_chunksize=8192))
    else:
        frame.sink_parquet(output, compression=codec, compression_level=3 if codec == 'zstd' else None,
                           row_group_size=size, maintain_order=True)
    return start


def fusion(sources, output, size, codec):
    import datafusion as df
    import pyarrow as pa

    config = df.SessionConfig({'datafusion.execution.parquet.schema_force_view_types': 'false'}).with_target_partitions(1)
    options = df.ParquetWriterOptions(compression='zstd(3)' if codec == 'zstd' else codec,
                                      max_row_group_size=size, allow_single_file_parallelism=False)
    start = time.perf_counter()
    ctx = df.SessionContext(config)
    if sources[0].endswith('.arrow'):
        frame = ctx.read_arrow(sources[0])
    elif len(sources) > 1:
        # UNION plans may interleave files. Supply exactly one ordered partition.
        batches = [batch for source in sources for batch in ctx.read_parquet(source).collect()]
        frame = ctx.create_dataframe([batches])
    else:
        frame = ctx.read_parquet(sources[0])
    if output.endswith('.arrow'):
        write_ipc(output, pa.RecordBatchReader.from_stream(frame))
    else:
        frame.write_parquet(output, options, write_options=df.DataFrameWriteOptions(single_file_output=True))
    return start


if __name__ == '__main__':
    _, tool, output, group_size, codec, options, *sources = sys.argv
    size = int(group_size)
    if os.path.lexists(output):
        raise FileExistsError(output)
    if tool in ('pyarrow', 'pyarrow_stream', 'vortex'):
        start = arrow(tool, sources, output, size, codec, json.loads(options))
    else:
        start = {'duckdb': duck, 'polars': polars, 'datafusion': fusion}[tool](sources, output, size, codec)
    print(time.perf_counter() - start)

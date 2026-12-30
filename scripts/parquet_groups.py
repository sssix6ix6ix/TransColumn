"""Shared inputs, physical accounting and cross-reader checks for Parquet groups."""
import duckdb
import pyarrow.parquet as pq


def benchmark_data(rows):
    with duckdb.connect(config={"threads": 1}) as db:
        return db.sql(f"""
            select i, if(i%7=0,null,i%1000) as category, (hash(i) >> 1)::BIGINT as payload
            from range({rows}) t(i)
        """).to_arrow_table()


def check(path, expected):
    actual = pq.read_table(path, page_checksum_verification=True)
    if not actual.equals(expected, check_metadata=True):
        raise ValueError(f"PyArrow mismatch: {path}")
    with duckdb.connect(config={"threads": 1}) as db:
        reference = db.from_arrow(expected).to_arrow_table()
        result = db.read_parquet(str(path)).to_arrow_table()
        if not result.equals(reference):
            raise ValueError(f"DuckDB mismatch: {path}")


def check_groups(path, group_rows, expected):
    meta = pq.read_metadata(path)
    if meta.num_rows != len(expected):
        raise ValueError(f"unexpected row count: {path}")
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        if group.num_rows != group_rows:
            raise ValueError(f"unexpected group boundaries: {path}")
        if any(group.column(j).compression != "SNAPPY" for j in range(group.num_columns)):
            raise ValueError(f"unexpected codec: {path}")
    check(path, expected)
    return meta


def column_stats(metadata):
    columns = {}
    for meta in metadata:
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            for j in range(group.num_columns):
                chunk = group.column(j)
                stats = columns.setdefault(chunk.path_in_schema, dict(bytes=0, encodings=set()))
                stats["bytes"] += chunk.total_compressed_size
                stats["encodings"].update(chunk.encodings)
    for stats in columns.values():
        stats["encodings"] = sorted(stats["encodings"])
    return columns


def chunk_bytes(stream, chunk):
    # total_compressed_size includes the dictionary and all page headers.
    offset = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    stream.seek(offset)
    data = stream.read(chunk.total_compressed_size)
    if len(data) != chunk.total_compressed_size:
        raise ValueError(f"truncated {chunk.path_in_schema} chunk in {stream.name}")
    return data


def check_copied(inputs, output, meta, columns):
    index = 0
    with output.open("rb") as dest:
        for path, source in inputs.items():
            with path.open("rb") as src:
                for i in range(source.num_row_groups):
                    for j in columns:
                        before = source.row_group(i).column(j)
                        after = meta.row_group(index).column(j)
                        if chunk_bytes(src, before) != chunk_bytes(dest, after):
                            raise ValueError(f"changed bytes in group {index}, {before.path_in_schema}")
                    index += 1
    if index != meta.num_row_groups:
        raise ValueError(f"changed group count in {output}")

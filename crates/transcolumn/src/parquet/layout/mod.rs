mod bloom_filter;
mod page_index;

use std::fs::File;
use std::io::Seek;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::OffsetIndex;

use super::format::{ColumnChunk, RowGroup};
use super::input::Input;
use super::{Compression, pages};
pub(super) use page_index::finish_indexes;

pub(super) fn compressed_size_bytes(group: &RowGroup) -> Result<u64> {
    group.columns.iter().try_fold(0u64, |sum, c| {
        let size = c
            .meta_data
            .as_ref()
            .context("missing column metadata")?
            .total_compressed_size;
        sum.checked_add(u64::try_from(size)?)
            .context("group size overflow")
    })
}

pub(super) fn write_group(
    input: &mut Input,
    out: &mut File,
    indexes: &mut tempfile::SpooledTempFile,
    group: &mut RowGroup,
    compression: Option<Compression>,
) -> Result<()> {
    group.file_offset = Some(out.stream_position()?.try_into()?);
    group.total_byte_size = 0;
    for (i, column) in group.columns.iter_mut().enumerate() {
        let index = write_chunk(input, out, column, compression, group.num_rows)
            .with_context(|| format!("column {i}"))?;
        let size = column.meta_data.as_ref().unwrap().total_uncompressed_size;
        group.total_byte_size = group
            .total_byte_size
            .checked_add(size)
            .context("group size overflow")?;
        if let Some(index) = index {
            page_index::stage(input, indexes, column, index)?;
        }
    }
    group.total_compressed_size = Some(compressed_size_bytes(group)?.try_into()?);
    // Keep each group's chunks contiguous, followed by its Bloom filters.
    for column in &mut group.columns {
        let meta = column.meta_data.as_mut().unwrap();
        bloom_filter::copy_bloom_filter(input, out, meta)?;
    }
    Ok(())
}

fn write_chunk(
    input: &mut Input,
    out: &mut File,
    column: &mut ColumnChunk,
    compression: Option<Compression>,
    rows: i64,
) -> Result<Option<OffsetIndex>> {
    ensure!(
        column.file_path.is_none()
            && column.crypto_metadata.is_none()
            && column.encrypted_column_metadata.is_none(),
        "external or encrypted column"
    );
    let mut index = page_index::read_index(input, column, rows)?;
    let meta = column
        .meta_data
        .as_mut()
        .context("missing column metadata")?;
    ensure!(
        meta.index_page_offset.is_none() && meta.total_uncompressed_size >= 0,
        "unsupported index page or invalid size"
    );
    let dest = i64::try_from(out.stream_position()?)?;
    column.file_offset = 0; // Deprecated pointer to separately serialized metadata.
    if meta.total_compressed_size == 0 {
        ensure!(
            meta.total_uncompressed_size == 0
                && meta.num_values == 0
                && meta.dictionary_page_offset.is_none()
                && index
                    .as_ref()
                    .is_none_or(|idx| idx.page_locations.is_empty())
                && (meta.data_page_offset == 0
                    || (4..=i64::try_from(input.data_end())?).contains(&meta.data_page_offset)),
            "inconsistent empty column chunk"
        );
        meta.data_page_offset = dest;
        if let Some(codec) = compression {
            meta.codec = codec.id();
        }
        return Ok(index);
    }
    let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
    let legacy_v2 = input.writer().legacy_v2;
    let mut data = input.range(start, meta.total_compressed_size)?;
    let target = compression.filter(|codec| codec.id() != meta.codec);
    pages::transfer(
        &mut data,
        out,
        meta,
        index.as_mut(),
        target,
        legacy_v2,
        rows,
    )?;
    meta.dictionary_page_offset = meta.dictionary_page_offset.map(|_| dest);
    Ok(index)
}

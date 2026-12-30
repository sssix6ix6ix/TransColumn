mod bloom_filter;
mod page_index;

use std::fs::File;
use std::io::{BufWriter, Seek};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::OffsetIndex;

use super::format::{ColumnChunk, ColumnMetaData, RowGroup};
use super::input::Input;
use super::{
    Compression,
    pages::{self, Change},
    transform::GroupWrite,
};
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
    mut write: GroupWrite<'_>,
) -> Result<()> {
    group.file_offset = Some(out.stream_position()?.try_into()?);
    group.total_byte_size = 0;
    for (i, column) in group.columns.iter_mut().enumerate() {
        let mut pages = None;
        let change = match &write {
            GroupWrite::Trials(requests, _) => {
                pages = pages::TrialPages::for_request(&requests[i], column)?;
                requests[i].change
            }
            GroupWrite::Standard(target) => {
                let meta = column
                    .meta_data
                    .as_ref()
                    .context("missing column metadata")?;
                recompression(meta, *target).map_or(Change::Copy, Change::Recompress)
            }
            GroupWrite::Packed { .. } => Change::Copy,
            GroupWrite::Selective(changes) => changes[i],
        };
        let mut index = write_chunk(input, out, column, change, group.num_rows, pages.as_mut())
            .with_context(|| format!("column {i}"))?;
        if let GroupWrite::Trials(requests, report) = &mut write
            && let Some(decision) = requests[i].decision
        {
            // Older writers only record the filter length in its header.
            let meta = column.meta_data.as_mut().unwrap();
            if meta.bloom_filter_offset.is_some() && meta.bloom_filter_length.is_none() {
                bloom_filter::process(input, None, meta)?;
            }
            let recompressed = matches!(change, Change::Recompress(_) | Change::Verify(Some(_)));
            let choice = pages::choose(out, column, &mut index, decision, recompressed, pages)
                .with_context(|| format!("column {i}"))?;
            report.insert(requests[i].key, choice);
        }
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
        bloom_filter::process(input, Some(out), meta)?;
    }
    Ok(())
}

fn write_chunk(
    input: &mut Input,
    out: &mut File,
    column: &mut ColumnChunk,
    change: Change,
    rows: i64,
    trials: Option<&mut pages::TrialPages>,
) -> Result<Option<OffsetIndex>> {
    let mut index = check_chunk(input, column, rows)?;
    let meta = column.meta_data.as_mut().unwrap();
    let dest = i64::try_from(out.stream_position()?)?;
    column.file_offset = 0; // Deprecated pointer to separately serialized metadata.
    if meta.total_compressed_size == 0 {
        meta.data_page_offset = dest;
        if let Change::Recompress(codec) | Change::Verify(Some(codec)) = change {
            meta.codec = codec.id();
        }
        if change.selective() && index.is_none() {
            index = Some(OffsetIndex::new(Vec::new(), None));
        }
        return Ok(index);
    }
    let action = pages::Action::Write(BufWriter::new(out), change, trials);
    let pages = transfer(input, action, meta, &mut index, rows)?;
    meta.dictionary_page_offset = meta.dictionary_page_offset.map(|_| dest);
    if change.selective() && index.is_none() {
        page_index::process_column_index(input, None, column, pages)?;
    }
    Ok(index)
}

fn transfer(
    input: &mut Input,
    action: pages::Action<'_>,
    meta: &mut ColumnMetaData,
    index: &mut Option<OffsetIndex>,
    rows: i64,
) -> Result<usize> {
    let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
    let legacy_v2 = input.writer().legacy_v2;
    let mut data = input.range(start, meta.total_compressed_size)?;
    pages::transfer(&mut data, action, meta, index, legacy_v2, rows)
}

pub(super) fn recompression(
    meta: &ColumnMetaData,
    compression: Option<Compression>,
) -> Option<Compression> {
    compression.filter(|codec| codec.id() != meta.codec)
}

pub(super) fn inspect_chunk(
    input: &mut Input,
    column: &mut ColumnChunk,
    rows: i64,
    verify: bool,
) -> Result<()> {
    let mut index = check_chunk(input, column, rows)?;
    let meta = column.meta_data.as_mut().unwrap();
    let pages = if meta.total_compressed_size == 0 {
        0
    } else {
        transfer(
            input,
            pages::Action::Inspect { verify },
            meta,
            &mut index,
            rows,
        )?
    };
    bloom_filter::process(input, None, meta)?;
    page_index::process_column_index(input, None, column, pages)
}

fn check_chunk(input: &mut Input, column: &ColumnChunk, rows: i64) -> Result<Option<OffsetIndex>> {
    ensure!(
        column.file_path.is_none()
            && column.crypto_metadata.is_none()
            && column.encrypted_column_metadata.is_none(),
        "external or encrypted column"
    );
    let index = page_index::read_index(input, column, rows)?;
    let meta = column
        .meta_data
        .as_ref()
        .context("missing column metadata")?;
    ensure!(
        meta.index_page_offset.is_none() && meta.total_uncompressed_size >= 0,
        "unsupported index page or invalid size"
    );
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
    }
    Ok(index)
}

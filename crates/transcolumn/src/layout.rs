use std::fs::File;
use std::io::{self, BufWriter, Seek, Write};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{
    BloomFilterHeader, OffsetIndex,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};

use crate::{
    Compression, Input,
    format::{ColumnChunk, RowGroup},
    pages,
};

pub(super) fn compressed_size(group: &RowGroup) -> Result<u64> {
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
            column.offset_index_offset = Some(indexes.stream_position()?.try_into()?);
            column.offset_index_length = Some(write_offset_index(&index, indexes)?);
        }
        relocate(
            input,
            indexes,
            &mut column.column_index_offset,
            column.column_index_length,
        )?;
    }
    group.total_compressed_size = Some(compressed_size(group)?.try_into()?);
    // Keep each group's chunks contiguous, followed by its Bloom filters.
    for column in &mut group.columns {
        let meta = column.meta_data.as_mut().unwrap();
        if let (Some(offset), None) = (meta.bloom_filter_offset, meta.bloom_filter_length) {
            // Older writers store the bitset length only in the filter header.
            let available = i64::try_from(input.end)?
                .checked_sub(offset)
                .context("invalid Bloom filter offset")?;
            let mut range = input.range(offset, available)?;
            let header = BloomFilterHeader::read_from_in_protocol(
                &mut TCompactInputProtocol::new(&mut range, 1 << 20),
            )?;
            ensure!(header.num_bytes >= 0, "invalid Bloom filter length");
            let header_len = available - range.limit() as i64;
            meta.bloom_filter_length = Some((header_len + i64::from(header.num_bytes)).try_into()?);
        }
        relocate(
            input,
            out,
            &mut meta.bloom_filter_offset,
            meta.bloom_filter_length,
        )?;
    }
    Ok(())
}

fn write_offset_index(index: &OffsetIndex, out: &mut impl Write) -> Result<i32> {
    // Thrift emits individual fields. Batch writes when the spool spills to disk.
    let mut buffer = BufWriter::new(out);
    let len = index.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut buffer))?;
    buffer.flush()?;
    Ok(len.try_into()?)
}

// Readers may fetch all page indexes with one range read. Store their offsets
// relative to the spool until we know the final position after the last group.
pub(super) fn finish_indexes(
    indexes: &mut tempfile::SpooledTempFile,
    out: &mut File,
    groups: &mut [RowGroup],
) -> Result<()> {
    let complete = groups
        .iter()
        .flat_map(|group| &group.columns)
        .all(|column| column.offset_index_offset.is_some());
    let base = i64::try_from(out.stream_position()?)?;
    for column in groups.iter_mut().flat_map(|group| &mut group.columns) {
        if !complete {
            // Some readers require an OffsetIndex on every chunk if any are present.
            column.offset_index_offset = None;
            column.offset_index_length = None;
            column.column_index_offset = None;
            column.column_index_length = None;
            continue;
        }
        for offset in [
            &mut column.offset_index_offset,
            &mut column.column_index_offset,
        ]
        .into_iter()
        .flatten()
        {
            *offset = base.checked_add(*offset).context("index offset overflow")?;
        }
    }
    if complete {
        let len = indexes.stream_position()?;
        indexes.rewind()?;
        ensure!(io::copy(indexes, out)? == len, "truncated page indexes");
    }
    Ok(())
}

fn relocate(
    input: &mut Input,
    out: &mut (impl Write + Seek),
    offset: &mut Option<i64>,
    len: Option<i32>,
) -> Result<()> {
    ensure!(
        offset.is_some() == len.is_some(),
        "incomplete auxiliary range"
    );
    if let (Some(start), Some(len)) = (offset, len) {
        let mut data = input.range(*start, len.into())?;
        *start = out.stream_position()?.try_into()?;
        ensure!(
            io::copy(&mut data, out)? == len as u64,
            "truncated auxiliary data"
        );
    }
    Ok(())
}

fn read_index(input: &mut Input, column: &ColumnChunk, rows: i64) -> Result<Option<OffsetIndex>> {
    ensure!(
        column.offset_index_offset.is_some() == column.offset_index_length.is_some(),
        "incomplete offset index"
    );
    let Some(offset) = column.offset_index_offset else {
        return Ok(None);
    };
    let mut bytes = input.range(offset, column.offset_index_length.unwrap().into())?;
    let index =
        OffsetIndex::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut bytes, 128 << 20))?;
    ensure!(bytes.limit() == 0, "invalid offset index size");
    // V1 headers lack row counts, so verify the ordering and group bounds here.
    let locations = &index.page_locations;
    ensure!(
        locations
            .windows(2)
            .all(|pair| pair[0].first_row_index < pair[1].first_row_index)
            && locations
                .last()
                .is_none_or(|page| page.first_row_index < rows.max(1)),
        "invalid page index row range"
    );
    Ok(Some(index))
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
    let mut index = read_index(input, column, rows)?;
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
                    || (4..=i64::try_from(input.end)?).contains(&meta.data_page_offset)),
            "inconsistent empty column chunk"
        );
        meta.data_page_offset = dest;
        if let Some(codec) = compression {
            meta.codec = codec.id();
        }
        return Ok(index);
    }
    let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
    let legacy_v2 = input.writer.legacy_v2;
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

#[cfg(test)]
mod tests {
    use super::*;
    use polars_parquet_format::PageLocation;

    #[derive(Default)]
    struct WriteCounter {
        calls: usize,
        bytes: Vec<u8>,
    }

    impl Write for WriteCounter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            Write::write(&mut self.bytes, data)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn offset_index_writes_are_batched_and_complete() -> Result<()> {
        let locations = (0..10_000)
            .map(|i| PageLocation::new(4 + i * 32, 32, i))
            .collect();
        let index = OffsetIndex::new(locations, None);
        let mut output = WriteCounter::default();
        let length = write_offset_index(&index, &mut output)?;
        assert_eq!(length as usize, output.bytes.len());
        assert!(
            output.calls < 100,
            "{} writes for {length} bytes",
            output.calls
        );
        let mut reader = TCompactInputProtocol::new(output.bytes.as_slice(), 1 << 20);
        assert_eq!(OffsetIndex::read_from_in_protocol(&mut reader)?, index);
        Ok(())
    }
}

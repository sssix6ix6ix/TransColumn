use std::fs::File;
use std::io::{self, BufWriter, Seek, Write};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{
    OffsetIndex,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};

use crate::parquet::format::{ColumnChunk, RecordingReader, RowGroup, check_column_index};
use crate::parquet::input::Input;

pub(super) fn stage(
    input: &mut Input,
    indexes: &mut tempfile::SpooledTempFile,
    column: &mut ColumnChunk,
    index: OffsetIndex,
) -> Result<()> {
    column.offset_index_offset = Some(indexes.stream_position()?.try_into()?);
    column.offset_index_length = Some(write_offset_index(&index, indexes)?);
    let pages = index.page_locations.len();
    drop(index);
    process_column_index(input, Some(indexes), column, pages)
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
pub(in crate::parquet) fn finish_indexes(
    indexes: &mut tempfile::SpooledTempFile,
    out: &mut File,
    groups: &mut [RowGroup],
    keep: bool,
) -> Result<()> {
    let complete = keep
        && groups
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

pub(super) fn process_column_index(
    input: &mut Input,
    out: Option<&mut tempfile::SpooledTempFile>,
    column: &mut ColumnChunk,
    pages: usize,
) -> Result<()> {
    ensure!(
        column.column_index_offset.is_some() == column.column_index_length.is_some(),
        "incomplete column index"
    );
    let Some(offset) = column.column_index_offset else {
        return Ok(());
    };
    let mut range = input.range(offset, column.column_index_length.unwrap().into())?;
    if let Some(out) = out {
        column.column_index_offset = Some(out.stream_position()?.try_into()?);
        let mut buffer = BufWriter::new(out);
        let reader = RecordingReader {
            input: &mut range,
            bytes: &mut buffer,
        };
        check_column_index(&mut TCompactInputProtocol::new(reader, 128 << 20), pages)?;
        buffer.flush()?;
    } else {
        check_column_index(
            &mut TCompactInputProtocol::new(&mut range, 128 << 20),
            pages,
        )?;
    }
    ensure!(range.limit() == 0, "invalid column index length");
    Ok(())
}

pub(super) fn read_index(
    input: &mut Input,
    column: &ColumnChunk,
    rows: i64,
) -> Result<Option<OffsetIndex>> {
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

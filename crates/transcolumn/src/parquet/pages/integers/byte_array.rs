use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{Encoding, OffsetIndex};

use super::{delta, dictionary};
use crate::parquet::{format::ColumnMetaData, optimization::SkipReason, writer::Writer};

// Dictionary entries and page values share one buffer. Each occurrence of a
// dictionary entry costs just a pair of offsets, but counts in full against
// the expansion limit because a PLAIN trial would materialize every copy.
pub(super) struct ByteArrays {
    pub data: Vec<u8>,
    pub ranges: Vec<Range<u32>>,
    dictionary: Option<Vec<Range<u32>>>,
    limit: u64,
    total: u64,
    page_sizes: Vec<(i64, i64)>,
    writer: Writer,
}

impl ByteArrays {
    pub(super) fn new(limit: u64, writer: Writer) -> Self {
        Self {
            data: Vec::new(),
            ranges: Vec::new(),
            dictionary: None,
            limit,
            total: 0,
            page_sizes: Vec::new(),
            writer,
        }
    }

    pub(super) fn dictionary(&mut self, data: &[u8], count: usize) -> Result<()> {
        let mut entries = Vec::new();
        plain(data, count, &mut self.data, &mut entries)?;
        self.dictionary = Some(entries);
        Ok(())
    }

    pub(super) fn decode(&mut self, data: &[u8], count: usize, encoding: Encoding) -> Result<()> {
        let before = self.total;
        let mut omitted = 0;
        let start = self.ranges.len();
        match encoding {
            Encoding::PLAIN => {
                let offset = self.data.len();
                plain(data, count, &mut self.data, &mut self.ranges)?;
                self.total += (self.data.len() - offset) as u64;
            }
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                let dict = self
                    .dictionary
                    .as_deref()
                    .context("missing BYTE_ARRAY dictionary")?;
                dictionary::decode(data, count, dict, &mut self.ranges)?;
                for range in &self.ranges[start..] {
                    self.total += range.len() as u64;
                }
            }
            Encoding::DELTA_LENGTH_BYTE_ARRAY => {
                self.delta(data, count, false)?;
            }
            Encoding::DELTA_BYTE_ARRAY => {
                ensure!(
                    self.writer.modern_java,
                    "unexpected legacy DELTA_BYTE_ARRAY page"
                );
                omitted = self.delta(data, count, true)?;
            }
            other => bail!("invalid BYTE_ARRAY encoding {other:?}"),
        }
        let size = i64::try_from(self.total - before)?;
        self.page_sizes.push((size, size - omitted));
        Ok(())
    }

    fn delta(&mut self, mut data: &[u8], count: usize, prefix_encoded: bool) -> Result<i64> {
        let mut omitted = 0;
        let mut prefixes = Vec::new();
        if prefix_encoded {
            delta::decode_stream(&mut data, count, 4, &mut prefixes)?;
        }
        let mut lengths = Vec::new();
        delta::decode_stream(&mut data, count, 4, &mut lengths)?;
        let mut previous = 0usize;
        for (i, length) in lengths.into_iter().enumerate() {
            let prefix = usize::try_from(prefixes.get(i).copied().unwrap_or(0))?;
            ensure!(prefix <= previous, "invalid BYTE_ARRAY prefix");
            let length = usize::try_from(length)?;
            let suffix = data
                .split_off(..length)
                .context("truncated BYTE_ARRAY suffix")?;
            if length == 0 {
                omitted += prefix as i64;
            }
            let prior_length = previous;
            previous = prefix + length;
            ensure!(
                i32::try_from(previous).is_ok(),
                "BYTE_ARRAY length overflow"
            );
            self.total = self
                .total
                .checked_add(previous as u64)
                .context("BYTE_ARRAY size overflow")?;
            let start = self.data.len();
            // Once expansion crosses the budget, continue validating lengths,
            // indices and counts without ever copying another repeated prefix.
            if self.total <= self.limit {
                let from = start - prior_length;
                self.data.extend_from_within(from..from + prefix);
                self.data.extend_from_slice(suffix);
            }
            self.ranges
                .push(u32::try_from(start)?..self.data.len().try_into()?);
        }
        ensure!(data.is_empty(), "trailing BYTE_ARRAY data");
        Ok(omitted)
    }

    pub(super) fn finish(
        &mut self,
        meta: &ColumnMetaData,
        index: Option<&OffsetIndex>,
    ) -> Result<Option<SkipReason>> {
        self.dictionary = None;
        let size = meta
            .size_statistics
            .as_ref()
            .and_then(|s| s.unencoded_byte_array_data_bytes);
        let sizes = index.and_then(|idx| idx.unencoded_byte_array_data_bytes.as_ref());
        let total = i64::try_from(self.total)?;
        if size.is_none_or(|s| s == total)
            && sizes.is_none_or(|v| v.iter().copied().eq(self.page_sizes.iter().map(|p| p.0)))
        {
            return Ok((self.total > self.limit).then_some(SkipReason::ByteLimit));
        }
        // Arrow C++ can count a value with an empty encoded suffix as
        // zero bytes. Accept only that exact discrepancy on every page.
        // Keep the original encoding so these hints never migrate to a
        // different representation. Budgeting always uses the actual size.
        ensure!(
            self.writer.arrow_delta_sizes
                && size.is_none_or(|s| s == self.page_sizes.iter().map(|p| p.1).sum::<i64>())
                && sizes.is_none_or(|v| v.iter().copied().eq(self.page_sizes.iter().map(|p| p.1))),
            "incorrect BYTE_ARRAY size statistics or page sizes"
        );
        Ok(Some(SkipReason::IncompatibleWriter))
    }
}

fn plain(
    mut data: &[u8],
    count: usize,
    buffer: &mut Vec<u8>,
    ranges: &mut Vec<Range<u32>>,
) -> Result<()> {
    for _ in 0..count {
        let len = data.split_off(..4).context("missing BYTE_ARRAY length")?;
        let len = usize::try_from(i32::from_le_bytes(len.try_into()?))?;
        let value = data
            .split_off(..len)
            .context("truncated PLAIN BYTE_ARRAY")?;
        let start = buffer.len();
        buffer.extend_from_slice(value);
        ranges.push(u32::try_from(start)?..buffer.len().try_into()?);
    }
    ensure!(data.is_empty(), "trailing PLAIN BYTE_ARRAY data");
    Ok(())
}

pub(super) fn slices<'a>(
    data: &'a [u8],
    ranges: &'a [Range<u32>],
) -> impl Iterator<Item = &'a [u8]> + Clone {
    ranges
        .iter()
        .map(|r| &data[r.start as usize..r.end as usize])
}

pub(super) fn put_plain(value: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(value.len() as i32).to_le_bytes());
    out.extend_from_slice(value);
}

pub(super) fn encode(data: &[u8], ranges: &[Range<u32>], encoding: Encoding, out: &mut Vec<u8>) {
    let values = slices(data, ranges);
    if encoding == Encoding::PLAIN {
        for value in values {
            put_plain(value, out);
        }
        return;
    }
    // As for the IPC writer, batch non-NULL lengths as INT32 for one page.
    // Prefixes refer only to the preceding non-NULL value in this page.
    let mut prefixes = Vec::new();
    if encoding == Encoding::DELTA_BYTE_ARRAY {
        let mut previous: &[u8] = &[];
        for value in values.clone() {
            let common = previous
                .iter()
                .zip(value)
                .take_while(|(a, b)| a == b)
                .count();
            prefixes.push(common as i64);
            previous = value;
        }
        delta::encode(&prefixes, 4, 128, 4, out);
    }
    let suffixes = values
        .enumerate()
        .map(|(i, v)| &v[prefixes.get(i).copied().unwrap_or(0) as usize..]);
    let lengths: Vec<_> = suffixes.clone().map(|s| s.len() as i64).collect();
    delta::encode(&lengths, 4, 128, 4, out);
    for suffix in suffixes {
        out.extend_from_slice(suffix);
    }
}

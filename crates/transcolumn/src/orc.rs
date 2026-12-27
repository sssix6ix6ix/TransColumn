//! Flat ORC Direct STRING streams to Parquet DELTA_LENGTH_BYTE_ARRAY.
mod blocks;
mod proto;
mod rle;

use std::{
    collections::HashSet,
    fs::File,
    ops::Range,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::ipc::{staged, utf8};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::StringArray;
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema};
use blocks::Streams;
use parquet::{
    arrow::ArrowWriter, file::writer::SerializedRowGroupWriter, schema::types::ColumnDescPtr,
};
use prost::Message;
use proto::{Footer, PostScript, Stripe, StripeFooter};

// Bound allocations even for inconsistent row counts or compressed metadata.
const MAX_METADATA: usize = 64 << 20;
const MAX_STREAM: usize = 512 << 20;
const MAX_ROWS: usize = 1 << 26;

/// Per-conversion measurements, excluding command startup.
#[derive(Debug, Default)]
pub struct OrcStats {
    /// Uncompressed DATA bytes used directly by the Parquet page writer.
    pub reused_bytes: u64,
    /// RLE decoding, offset construction and delta encoding, excluding I/O.
    pub length_time: Duration,
}

fn footer(file: &mut File) -> Result<(Footer, Streams, u64)> {
    let size = file.metadata()?.len();
    ensure!(
        size >= 4 && blocks::read(file, 0..3, 3)? == b"ORC",
        "missing ORC header"
    );
    let len = blocks::read(file, size - 1..size, 1)?[0];
    let end = (size - 1)
        .checked_sub(u64::from(len))
        .context("invalid ORC postscript size")?;
    let ps = PostScript::decode(&*blocks::read(file, end..size - 1, 255)?)?;
    ensure!(
        ps.magic.as_deref().is_none_or(|s| s == "ORC"),
        "invalid ORC magic"
    );
    ensure!(
        matches!(ps.version.as_slice(), [] | [0, 11] | [0, 12]),
        "unsupported ORC version"
    );
    let streams = Streams::new(&ps)?;
    let start = end
        .checked_sub(ps.footer_length.context("missing ORC footer length")?)
        .context("invalid ORC footer size")?;
    let content_end = start
        .checked_sub(ps.metadata_length)
        .filter(|&v| v >= 3)
        .context("invalid ORC metadata size")?;
    let footer = Footer::decode(&*streams.load(file, start..end, MAX_METADATA)?)?;
    ensure!(footer.encryption.is_none(), "encrypted ORC is unsupported");
    Ok((footer, streams, content_end))
}

fn schema(file: &Footer) -> Result<Schema> {
    let (root, fields) = file.types.split_first().context("missing ORC schema")?;
    ensure!(
        root.kind == Some(12)
            && !fields.is_empty()
            && fields.len() == root.names.len()
            && root.subtypes.len() == fields.len(),
        "expected a flat ORC STRUCT"
    );
    let mut names = HashSet::new();
    let mut columns = Vec::new();
    for (i, field) in fields.iter().enumerate() {
        ensure!(
            root.subtypes[i] as usize == i + 1
                && field.kind == Some(7)
                && field.subtypes.is_empty(),
            "expected flat ORC STRING column {}",
            i + 1
        );
        let name = &root.names[i];
        ensure!(names.insert(name), "duplicate ORC column {name}");
        columns.push(Field::new(name, DataType::Utf8, true));
    }
    Ok(Schema::new(columns))
}

#[derive(Default)]
struct Column {
    present: Option<Range<u64>>,
    data: Option<Range<u64>>,
    length: Option<Range<u64>>,
    v2: bool,
}

impl Column {
    fn new(encoding: Option<i32>) -> Result<Self> {
        let v2 = match encoding {
            Some(0) => false,
            Some(2) => true,
            _ => bail!("expected ORC DIRECT or DIRECT_V2 encoding"),
        };
        Ok(Self {
            v2,
            ..Self::default()
        })
    }

    fn add(&mut self, kind: i32, range: Range<u64>) -> Result<()> {
        let slot = match kind {
            0 => &mut self.present,
            1 => &mut self.data,
            2 => &mut self.length,
            _ => bail!("unexpected ORC Direct stream {kind}"),
        };
        ensure!(slot.replace(range).is_none(), "duplicate ORC stream {kind}");
        Ok(())
    }

    fn strings(
        self,
        file: &mut File,
        streams: &Streams,
        rows: usize,
        stats: &mut OrcStats,
    ) -> Result<StringArray> {
        let valid = self
            .present
            .map(|range| rle::present(&streams.load(file, range, MAX_STREAM)?, rows))
            .transpose()?;
        let bytes = streams.load(file, self.length.unwrap_or_default(), MAX_STREAM)?;
        let start = Instant::now();
        let offsets =
            rle::offsets(&bytes, self.v2, rows, valid.as_ref()).context("invalid ORC LENGTH")?;
        stats.length_time += start.elapsed();
        drop(bytes);
        let data = streams.load(file, self.data.unwrap_or_default(), MAX_STREAM)?;
        if streams.uncompressed() {
            stats.reused_bytes += data.len() as u64;
        }
        string_view(data, offsets, valid)
    }
}

// Equal offsets at NULLs allow all the values to share one DATA allocation.
fn string_view(
    data: Vec<u8>,
    offsets: OffsetBuffer<i32>,
    valid: Option<NullBuffer>,
) -> Result<StringArray> {
    ensure!(
        offsets.last() == i32::try_from(data.len())?,
        "ORC LENGTH sum differs from DATA size"
    );
    Ok(StringArray::try_new(offsets, data.into(), valid)?)
}

fn columns(stripe: &Stripe, footer: StripeFooter, count: usize, end: u64) -> Result<Vec<Column>> {
    ensure!(
        footer.columns.len() == count + 1 && footer.encryption.is_empty(),
        "unexpected ORC stripe schema"
    );
    let mut columns = footer.columns[1..]
        .iter()
        .map(|c| Column::new(c.encoding))
        .collect::<Result<Vec<_>>>()?;
    let mut offset = stripe.offset;
    let data_start = offset + stripe.index_length; // checked by stripe_range
    for stream in footer.streams {
        let kind = stream.kind.context("missing ORC stream kind")?;
        let len = stream.length.context("missing ORC stream length")?;
        let next = offset
            .checked_add(len)
            .filter(|&v| v <= end)
            .context("ORC stream outside stripe")?;
        if matches!(kind, 6..=8) {
            ensure!(next <= data_start, "ORC index overlaps data");
        } else {
            ensure!(
                offset >= data_start && stream.column > 0,
                "invalid ORC data stream"
            );
            columns
                .get_mut(stream.column as usize - 1)
                .context("unknown ORC column")?
                .add(kind, offset..next)?;
        }
        offset = next;
    }
    ensure!(offset == end, "ORC stream sizes do not cover stripe");
    Ok(columns)
}

fn stripe_range(stripe: &Stripe, previous: u64, limit: u64) -> Result<Range<u64>> {
    ensure!(stripe.offset >= previous, "overlapping ORC stripes");
    let start = stripe
        .offset
        .checked_add(stripe.index_length)
        .and_then(|v| v.checked_add(stripe.data_length))
        .context("invalid ORC stripe size")?;
    let end = start
        .checked_add(stripe.footer_length)
        .filter(|&v| v <= limit)
        .context("ORC stripe outside content")?;
    Ok(start..end)
}

fn write_columns(
    file: &mut File,
    streams: &Streams,
    rows: usize,
    columns: Vec<Column>,
    descriptors: &[ColumnDescPtr],
    group: &mut SerializedRowGroupWriter<'_, &mut File>,
    stats: &mut OrcStats,
) -> Result<()> {
    for (i, (column, desc)) in columns.into_iter().zip(descriptors).enumerate() {
        let strings = column
            .strings(file, streams, rows, stats)
            .with_context(|| format!("ORC column {}", i + 1))?;
        let chunk = utf8::try_encode(&strings, desc.clone())?.context("non-contiguous ORC DATA")?;
        stats.length_time += chunk.length_time;
        chunk.append(group)?;
    }
    Ok(())
}

/// Convert flat ORC Direct STRING columns, one row group per nonempty stripe.
/// Refuse unsupported encodings and preserve any existing destination.
pub fn orc_to_parquet(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<OrcStats> {
    let mut file = File::open(input)?;
    let (footer, streams, limit) = footer(&mut file)?;
    let schema = Arc::new(schema(&footer)?);
    let mut stats = OrcStats::default();
    staged(output.as_ref(), |out| {
        let (mut writer, _) = ArrowWriter::try_new(out, schema, None)?.into_serialized_writer()?;
        let descriptors = writer.schema_descr().columns().to_vec();
        let mut previous = 3;
        let mut total = 0u64;
        for (i, stripe) in footer.stripes.iter().enumerate() {
            let range = stripe_range(stripe, previous, limit)?;
            previous = range.end;
            let stripe_footer =
                StripeFooter::decode(&*streams.load(&mut file, range.clone(), MAX_METADATA)?)?;
            let rows = stripe.rows.context("missing ORC stripe row count")?;
            ensure!(
                rows <= MAX_ROWS as u64,
                "ORC stripe exceeds {MAX_ROWS} rows"
            );
            total = total.checked_add(rows).context("ORC row count overflow")?;
            let fields = columns(stripe, stripe_footer, descriptors.len(), range.start)?;
            if rows > 0 {
                let mut group = writer.next_row_group()?;
                write_columns(
                    &mut file,
                    &streams,
                    rows as usize,
                    fields,
                    &descriptors,
                    &mut group,
                    &mut stats,
                )
                .with_context(|| format!("ORC stripe {i}"))?;
                group.close()?;
            }
        }
        ensure!(footer.rows == Some(total), "inconsistent ORC row count");
        writer.close()?;
        Ok(())
    })?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_strings_share_data_and_check_utf8_boundaries() -> Result<()> {
        let data = "Москва".as_bytes().to_vec();
        let ptr = data.as_ptr();
        let map = rle::present(&[255, 0xa0], 3)?;
        let offsets = rle::offsets(&[254, 0, 12], false, 3, Some(&map))?;
        let strings = string_view(data, offsets, Some(map))?;
        assert_eq!(strings.value(2).as_ptr(), ptr);
        assert_eq!(
            strings.iter().collect::<Vec<_>>(),
            [Some(""), None, Some("Москва")]
        );
        let bad = OffsetBuffer::new(vec![0, 1, 2].into());
        assert!(string_view("é".as_bytes().to_vec(), bad.clone(), None).is_err());
        assert!(string_view(b"abc".to_vec(), bad, None).is_err());
        Ok(())
    }

    #[test]
    fn reject_overlapping_or_overflowing_stripes() {
        let mut stripe = Stripe {
            offset: 4,
            index_length: 1,
            data_length: 2,
            footer_length: 3,
            rows: Some(1),
        };
        assert!(stripe_range(&stripe, 5, 100).is_err());
        assert!(stripe_range(&stripe, 3, 9).is_err());
        stripe.data_length = u64::MAX;
        assert!(stripe_range(&stripe, 3, u64::MAX).is_err());
    }
}

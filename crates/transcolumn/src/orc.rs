//! Flat Arrow and ORC conversion, plus specialized ORC STRING to Parquet conversion.
mod blocks;
mod dictionary;
#[cfg(test)]
mod parquet_tests;
mod proto;
mod reader;
mod rle;
#[cfg(all(test, feature = "vortex"))]
mod vortex_tests;
mod writer;

pub use reader::{OrcReader, open_orc};
pub use writer::{OrcWriteOptions, write_orc};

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
use arrow_array::{ArrayRef, StringArray};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema};
use blocks::Streams;
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_writer::{ArrowRowGroupWriterFactory, compute_leaves},
    },
    file::{properties::WriterProperties, writer::SerializedFileWriter},
    schema::types::ColumnDescPtr,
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
    /// Stripe footers read, including empty stripes.
    pub stripes_read: usize,
    /// Bytes read from stripe footers and streams on disk, excluding indexes.
    pub stripe_bytes_read: u64,
    /// Uncompressed Direct DATA bytes used directly by the Parquet page writer.
    pub reused_bytes: u64,
    /// Decoded DICTIONARY_DATA bytes shared across key batches, counted once per dictionary.
    pub dictionary_bytes: u64,
    /// LENGTH decoding, offset construction and Direct delta encoding, excluding I/O.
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
    let mut streams = Streams::new(&ps)?;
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
            root.subtypes[i] as usize == i + 1 && field.subtypes.is_empty(),
            "expected flat ORC column {}",
            i + 1
        );
        let name = &root.names[i];
        ensure!(names.insert(name), "duplicate ORC column {name}");
        let ty = reader::data_type(field, file.calendar)
            .with_context(|| format!("ORC column {name:?}"))?;
        columns.push(Field::new(name, ty, true));
    }
    Ok(Schema::new(columns))
}

#[derive(Default)]
struct Column {
    present: Option<Range<u64>>,
    data: Option<Range<u64>>,
    length: Option<Range<u64>>,
    secondary: Option<Range<u64>>,
    dictionary_data: Option<Range<u64>>,
    dictionary_size: Option<usize>,
    v2: bool,
}

enum Values {
    Direct(StringArray),
    Dictionary(dictionary::Dictionary),
    Arrow(ArrayRef),
}

impl Column {
    fn new(column: &proto::Column, ty: &DataType) -> Result<Self> {
        let kind = column.encoding.context("missing ORC column encoding")?;
        let dictionary_size = match kind {
            0 | 2 => {
                ensure!(
                    column.dictionary_size.unwrap_or_default() == 0,
                    "dictionary size on ORC Direct column"
                );
                None
            }
            1 | 3 if ty == &DataType::Utf8 => {
                let size = column
                    .dictionary_size
                    .context("missing ORC dictionary size")? as usize;
                ensure!(
                    size <= MAX_ROWS,
                    "ORC dictionary exceeds {MAX_ROWS} entries"
                );
                Some(size)
            }
            _ if ty == &DataType::Utf8 => bail!("unsupported ORC STRING encoding {kind}"),
            _ => bail!("unsupported ORC encoding {kind} for {ty}"),
        };
        Ok(Self {
            v2: matches!(kind, 2 | 3),
            dictionary_size,
            ..Self::default()
        })
    }

    fn add(&mut self, kind: i32, range: Range<u64>) -> Result<()> {
        let slot = match kind {
            0 => &mut self.present,
            1 => &mut self.data,
            2 => &mut self.length,
            3 if self.dictionary_size.is_some() => &mut self.dictionary_data,
            5 => &mut self.secondary,
            _ => bail!("unexpected ORC stream {kind}"),
        };
        ensure!(slot.replace(range).is_none(), "duplicate ORC stream {kind}");
        Ok(())
    }

    fn validity(
        &mut self,
        file: &mut File,
        streams: &mut Streams,
        rows: usize,
    ) -> Result<Option<NullBuffer>> {
        self.present
            .take()
            .map(|range| rle::present(&streams.load(file, range, MAX_STREAM)?, rows))
            .transpose()
    }

    fn read(
        mut self,
        file: &mut File,
        streams: &mut Streams,
        rows: usize,
        stats: &mut OrcStats,
    ) -> Result<Values> {
        ensure!(self.secondary.is_none(), "unexpected ORC STRING SECONDARY");
        let valid = self.validity(file, streams, rows)?;
        let bytes = streams.load(file, self.length.unwrap_or_default(), MAX_STREAM)?;
        let start = Instant::now();
        // Dictionary LENGTH describes the entries, independently of the row
        // bitmap. Only the row index stream skips NULLs in this encoding.
        let offsets = match self.dictionary_size {
            Some(size) => rle::offsets(&bytes, self.v2, size, None),
            None => rle::offsets(&bytes, self.v2, rows, valid.as_ref()),
        }
        .context("invalid ORC LENGTH")?;
        stats.length_time += start.elapsed();
        drop(bytes);
        if self.dictionary_size.is_some() {
            let payload =
                streams.load(file, self.dictionary_data.unwrap_or_default(), MAX_STREAM)?;
            stats.dictionary_bytes = stats
                .dictionary_bytes
                .checked_add(payload.len() as u64)
                .context("ORC dictionary byte count overflow")?;
            let entries =
                string_view(payload, offsets, None).context("invalid ORC DICTIONARY_DATA")?;
            let data = streams.load(file, self.data.unwrap_or_default(), MAX_STREAM)?;
            return Ok(Values::Dictionary(dictionary::Dictionary {
                entries,
                data,
                valid,
                v2: self.v2,
            }));
        }
        let data = streams.load(file, self.data.unwrap_or_default(), MAX_STREAM)?;
        if streams.uncompressed() {
            stats.reused_bytes += data.len() as u64;
        }
        string_view(data, offsets, valid).map(Values::Direct)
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

fn columns(
    stripe: &Stripe,
    footer: StripeFooter,
    schema: &Schema,
    end: u64,
) -> Result<Vec<Column>> {
    ensure!(
        footer.columns.len() == schema.fields().len() + 1 && footer.encryption.is_empty(),
        "unexpected ORC stripe schema"
    );
    let mut columns = footer.columns[1..]
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| Column::new(column, field.data_type()))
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

struct ParquetOutput<'a> {
    writer: SerializedFileWriter<&'a mut File>,
    factory: ArrowRowGroupWriterFactory,
    descriptors: Vec<ColumnDescPtr>,
}

impl<'a> ParquetOutput<'a> {
    fn new(out: &'a mut File, schema: Arc<Schema>) -> Result<Self> {
        // A PLAIN dictionary adds one 4-byte length per entry. Keep a complete
        // stripe dictionary even when it exceeds the default 1 MiB threshold.
        let mut props = WriterProperties::builder();
        for field in schema.fields() {
            if field.data_type() == &DataType::Utf8 {
                props = props.set_column_dictionary_page_size_limit(
                    field.name().as_str().into(),
                    MAX_STREAM + 4 * MAX_ROWS + 1,
                );
            }
        }
        let (writer, factory) =
            ArrowWriter::try_new(out, schema, Some(props.build()))?.into_serialized_writer()?;
        let descriptors = writer.schema_descr().columns().to_vec();
        Ok(Self {
            writer,
            factory,
            descriptors,
        })
    }

    fn write_columns(
        &mut self,
        reader: &mut OrcReader,
        rows: usize,
        columns: Vec<Column>,
        stats: &mut OrcStats,
    ) -> Result<()> {
        let needs_writers = columns
            .iter()
            .zip(reader.schema.fields())
            .any(|(column, field)| {
                column.dictionary_size.is_some() || field.data_type() != &DataType::Utf8
            });
        let mut writers = if needs_writers {
            self.factory
                .create_column_writers(self.writer.flushed_row_groups().len())?
        } else {
            Vec::new()
        }
        .into_iter();
        let mut group = self.writer.next_row_group()?;
        for (i, (column, desc)) in columns.into_iter().zip(&self.descriptors).enumerate() {
            let column_writer = writers.next();
            let context = || format!("ORC column {:?}", desc.name());
            match reader
                .read_column(column, rows, i, stats)
                .with_context(context)?
            {
                Values::Direct(strings) => {
                    let chunk = utf8::try_encode(&strings, desc.clone())?
                        .context("non-contiguous ORC DATA")?;
                    stats.length_time += chunk.length_time;
                    chunk.append(&mut group)?;
                }
                Values::Dictionary(dict) => {
                    let column_writer = column_writer.context("missing Parquet column writer")?;
                    dict.encode(column_writer, desc.name(), rows)
                        .with_context(context)?
                        .append_to_row_group(&mut group)?;
                }
                Values::Arrow(array) => {
                    let mut writer = column_writer.context("missing Parquet column writer")?;
                    for leaf in compute_leaves(reader.schema.field(i), &array)? {
                        writer.write(&leaf)?;
                    }
                    writer.close()?.append_to_row_group(&mut group)?;
                }
            }
        }
        group.close()?;
        Ok(())
    }
}

/// Convert a flat ORC table, one row group per nonempty stripe. STRING columns
/// retain Direct buffers or dictionaries. Other columns use the Arrow writer.
/// Refuse unsupported encodings and preserve any existing destination.
pub fn orc_to_parquet(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<OrcStats> {
    open_orc(input)?.write_parquet(output.as_ref())
}

impl OrcReader {
    pub(crate) fn write_parquet(mut self, output: &Path) -> Result<OrcStats> {
        crate::arrow_stream::Target::Parquet.check_schema(&self.schema)?;
        let before = self.streams.bytes_read;
        let mut stats = OrcStats::default();
        staged(output, |out| {
            {
                let mut output = ParquetOutput::new(out, self.schema.clone())?;
                while let Some((rows, fields)) = self.next_stripe()? {
                    output
                        .write_columns(&mut self, rows, fields, &mut stats)
                        .with_context(|| format!("ORC stripe {}", self.index - 1))?;
                }
                output.writer.close()?;
            }
            out.sync_all().context("syncing staged Parquet file")
        })?;
        stats.stripes_read = self.index;
        stats.stripe_bytes_read = self.streams.bytes_read - before;
        Ok(stats)
    }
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

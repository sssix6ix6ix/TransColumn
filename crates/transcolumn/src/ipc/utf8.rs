//! Splice the relevant Arrow value ranges into uncompressed Parquet pages.
//! Keep page headers, levels and delta-encoded lengths separate from the data.
use std::{
    io::{self, Read},
    ops::Range,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use arrow_array::{Array, StringArray};
use bytes::Bytes;
use parquet::{
    basic::{Encoding, PageType, Type},
    column::writer::ColumnCloseResult,
    data_type::{ByteArray, Int32Type},
    encodings::{
        encoding::{DeltaBitPackEncoder, Encoder},
        levels::LevelEncoder,
    },
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{
            ColumnChunkMetaData, ColumnIndexBuilder, OffsetIndexBuilder, PageEncodingStats,
        },
        properties::{
            DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT, DEFAULT_PAGE_SIZE,
            DEFAULT_STATISTICS_TRUNCATE_LENGTH,
        },
        reader::{ChunkReader, Length},
        statistics::Statistics,
    },
    schema::types::ColumnDescPtr,
};
use polars_parquet_format::{
    DataPageHeader, Encoding as WireEncoding, PageHeader, PageType as WirePageType,
    thrift::protocol::TCompactOutputProtocol,
};

// A NULL with a nonempty range leaves a hole in the values buffer. Let
// Arrow's regular writer gather the valid values for that column instead.
fn compatible(strings: &StringArray) -> bool {
    strings.null_count() == 0
        || strings
            .value_offsets()
            .windows(2)
            .enumerate()
            .all(|(i, pair)| pair[0] == pair[1] || strings.is_valid(i))
}

/// The serialized writer calls get_read(0) and streams the fragments in
/// order. The Bytes slices retain the Arrow buffer only until append returns.
struct Fragments<'a>(&'a [Bytes]);

impl Length for Fragments<'_> {
    fn len(&self) -> u64 {
        self.0.iter().map(|part| part.len() as u64).sum()
    }
}

struct Reader<'a> {
    parts: &'a [Bytes],
    offset: usize,
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while let Some((part, rest)) = self.parts.split_first() {
            if self.offset < part.len() {
                let n = (&part[self.offset..]).read(buf)?;
                self.offset += n;
                return Ok(n);
            }
            self.offset -= part.len();
            self.parts = rest;
        }
        Ok(0)
    }
}

impl<'a> ChunkReader for Fragments<'a> {
    type T = Reader<'a>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        if start > self.len() {
            return Err(ParquetError::EOF("offset outside UTF-8 chunk".into()));
        }
        Ok(Reader {
            parts: self.0,
            offset: usize::try_from(start)?,
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let mut reader = self.get_read(start)?;
        if length as u64 > self.len() - start {
            return Err(ParquetError::EOF("range outside UTF-8 chunk".into()));
        }
        let mut buf = vec![0; length];
        reader.read_exact(&mut buf)?;
        Ok(buf.into())
    }
}

fn header(rows: usize, body: usize) -> Result<Bytes> {
    let size = i32::try_from(body)?;
    let data = DataPageHeader::new(
        rows.try_into()?,
        WireEncoding::DELTA_LENGTH_BYTE_ARRAY,
        WireEncoding::RLE,
        WireEncoding::RLE,
        None,
    );
    let page = PageHeader::new(
        WirePageType::DATA_PAGE,
        size,
        size,
        None,
        data,
        None,
        None,
        None,
    );
    let mut bytes = Vec::new();
    page.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
    Ok(bytes.into())
}

#[derive(Default)]
struct Bounds<'a> {
    min: Option<&'a [u8]>,
    max: Option<&'a [u8]>,
}

impl<'a> Bounds<'a> {
    fn add(&mut self, value: &'a [u8]) {
        self.min = Some(self.min.map_or(value, |m| m.min(value)));
        self.max = Some(self.max.map_or(value, |m| m.max(value)));
    }

    // Do not pin a whole IPC batch in footer metadata or duplicate huge strings.
    fn fits(&self) -> bool {
        let limit = DEFAULT_STATISTICS_TRUNCATE_LENGTH.unwrap_or(usize::MAX);
        self.min.is_none_or(|v| v.len() <= limit) && self.max.is_none_or(|v| v.len() <= limit)
    }
}

struct Page<'a> {
    prefix: [Bytes; 3],
    payload: Bytes,
    bounds: Bounds<'a>,
    nulls: i64,
}

// Batch the non-null lengths so timing the delta encoder needs one clock
// interval per page and excludes statistics, levels and payload I/O.
struct Lengths {
    pending: Vec<i32>,
    encoder: DeltaBitPackEncoder<Int32Type>,
    elapsed: Duration,
}

impl Lengths {
    fn encode(&mut self) -> Result<Bytes> {
        let start = Instant::now();
        self.encoder.put(&self.pending)?;
        let encoded = self.encoder.flush_buffer()?;
        self.elapsed += start.elapsed();
        self.pending.clear();
        Ok(encoded)
    }
}

fn encode_page<'a>(
    strings: &'a StringArray,
    values: &Bytes,
    rows: Range<usize>,
    optional: bool,
    lengths: &mut Lengths,
) -> Result<Page<'a>> {
    let offsets = strings.value_offsets();
    let payload = values.slice(offsets[rows.start] as usize..offsets[rows.end] as usize);
    let mut levels = optional.then(|| LevelEncoder::v1_streaming(1));
    let no_nulls = strings.null_count() == 0;
    if no_nulls && let Some(levels) = &mut levels {
        levels.put_n_with_observer(1, rows.len(), |_, _| {});
    }
    let mut bounds = Bounds::default();
    let mut nulls = 0;
    for i in rows.clone() {
        let valid = strings.is_valid(i);
        if !no_nulls && let Some(levels) = &mut levels {
            levels.put_with_observer(&[i16::from(valid)], |_, _| {});
        }
        if valid {
            lengths.pending.push(offsets[i + 1] - offsets[i]);
            bounds.add(strings.value(i).as_bytes());
        } else {
            nulls += 1;
        }
    }
    let levels = levels.map(LevelEncoder::consume).unwrap_or_default();
    let sizes = lengths.encode()?;
    let header = header(rows.len(), levels.len() + sizes.len() + payload.len())?;
    Ok(Page {
        prefix: [header, levels.into(), sizes],
        payload,
        bounds,
        nulls,
    })
}

pub(crate) struct Chunk {
    parts: Vec<Bytes>,
    close: ColumnCloseResult,
    #[cfg(feature = "orc")]
    pub(crate) length_time: Duration,
}

impl Chunk {
    pub(crate) fn append(
        self,
        group: &mut parquet::file::writer::SerializedRowGroupWriter<'_, impl io::Write + Send>,
    ) -> Result<()> {
        group.append_column(&Fragments(&self.parts), self.close)?;
        Ok(())
    }
}

pub(crate) fn try_encode(strings: &StringArray, desc: ColumnDescPtr) -> Result<Option<Chunk>> {
    if !compatible(strings) {
        return Ok(None);
    }
    let optional = desc.max_def_level() == 1;
    ensure!(
        optional || strings.null_count() == 0,
        "NULL in required UTF-8 column"
    );
    let offsets = strings.value_offsets();
    let values = Bytes::from(strings.values().clone());
    let mut parts = Vec::new();
    let mut offset_index = OffsetIndexBuilder::new();
    let mut column_index = ColumnIndexBuilder::new(Type::BYTE_ARRAY);
    let mut bounds = Bounds::default();
    let mut total = 0i64;
    let mut start = 0;
    let mut lengths = Lengths {
        pending: Vec::with_capacity(strings.len().min(DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT)),
        encoder: DeltaBitPackEncoder::new(),
        elapsed: Duration::ZERO,
    };
    while start < strings.len() {
        let mut end = start + 1;
        // Never split a value, even if a single string exceeds the byte target.
        while end < strings.len()
            && end - start < DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT
            && (offsets[end + 1] - offsets[start]) as usize <= DEFAULT_PAGE_SIZE
        {
            end += 1;
        }
        let page = encode_page(strings, &values, start..end, optional, &mut lengths)?;
        let size = i32::try_from(Fragments(&page.prefix).len() + page.payload.len() as u64)?;
        offset_index.append_row_count((end - start) as i64);
        offset_index.append_offset_and_size(total, size);
        offset_index.append_unencoded_byte_array_data_bytes(Some(page.payload.len() as i64));
        total += i64::from(size);
        for value in [page.bounds.min, page.bounds.max].into_iter().flatten() {
            bounds.add(value);
        }
        if page.bounds.fits() {
            column_index.append(
                page.bounds.min.is_none(),
                page.bounds.min.unwrap_or_default().to_vec(),
                page.bounds.max.unwrap_or_default().to_vec(),
                page.nulls,
                None,
            );
        } else {
            column_index.to_invalid();
        }
        parts.extend(page.prefix);
        parts.push(page.payload);
        start = end;
    }

    let offset_index = offset_index.build();
    let mut encodings = vec![Encoding::DELTA_LENGTH_BYTE_ARRAY];
    if optional {
        encodings.push(Encoding::RLE);
    }
    if !bounds.fits() {
        bounds = Bounds::default();
    }
    let stats = Statistics::byte_array(
        bounds.min.map(|s| ByteArray::from(s.to_vec())),
        bounds.max.map(|s| ByteArray::from(s.to_vec())),
        None,
        Some(strings.null_count() as u64),
        false,
    );
    let metadata = ColumnChunkMetaData::builder(desc)
        .set_num_values(strings.len() as i64)
        .set_total_compressed_size(total)
        .set_total_uncompressed_size(total)
        .set_data_page_offset(0)
        .set_encodings(encodings)
        .set_page_encoding_stats(vec![PageEncodingStats {
            page_type: PageType::DATA_PAGE,
            encoding: Encoding::DELTA_LENGTH_BYTE_ARRAY,
            count: offset_index.page_locations().len().try_into()?,
        }])
        .set_statistics(stats)
        .set_unencoded_byte_array_data_bytes(Some(i64::from(offsets[strings.len()] - offsets[0])))
        .build()?;
    Ok(Some(Chunk {
        parts,
        #[cfg(feature = "orc")]
        length_time: lengths.elapsed,
        close: ColumnCloseResult {
            metadata,
            bytes_written: total as u64,
            rows_written: strings.len() as u64,
            offset_index: Some(offset_index),
            column_index: column_index
                .valid()
                .then(|| column_index.build())
                .transpose()?,
            bloom_filter: None,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowSchemaConverter;

    #[test]
    fn nonzero_offset_borrows_only_the_visible_bytes() -> Result<()> {
        let source = StringArray::from(vec![
            Some("prefix"),
            Some(""),
            None,
            Some("東京"),
            Some("suffix"),
        ]);
        let strings = source.slice(1, 3);
        assert!(compatible(&strings));
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let desc = ArrowSchemaConverter::new().convert(&schema)?.column(0);
        let Chunk { parts, close, .. } = try_encode(&strings, desc)?.unwrap();
        let payload = parts.last().unwrap();
        assert_eq!(payload.as_ref(), "東京".as_bytes());
        assert_eq!(payload.as_ptr(), source.value(3).as_ptr());
        assert_eq!(close.metadata.unencoded_byte_array_data_bytes(), Some(6));
        assert_eq!(
            close.metadata.statistics().unwrap().null_count_opt(),
            Some(1)
        );
        let fragments = Fragments(&parts);
        let mut stream = Vec::new();
        fragments.get_read(0)?.read_to_end(&mut stream)?;
        assert_eq!(stream.len() as u64, close.bytes_written);
        let boundary = stream.len() - payload.len() - 1;
        assert_eq!(
            fragments.get_bytes(boundary as u64, 4)?,
            &stream[boundary..boundary + 4]
        );
        assert!(fragments.get_bytes(close.bytes_written, 1).is_err());
        Ok(())
    }

    #[test]
    fn null_ranges_are_checked_only_within_the_slice() {
        let data = StringArray::from(vec!["hidden", "x", "", "reserved", "y"]);
        let strings = StringArray::new(
            data.offsets().clone(),
            data.values().clone(),
            Some(vec![false, true, false, false, true].into()),
        );
        assert!(compatible(&strings.slice(1, 2)));
        assert!(!compatible(&strings.slice(1, 4)));
    }
}

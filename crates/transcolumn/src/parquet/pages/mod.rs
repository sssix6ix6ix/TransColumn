mod compression;
#[cfg(feature = "ipc")]
mod delta_length;
#[cfg(feature = "ipc")]
pub(crate) use delta_length::delta_length_array;
mod integers;
mod split;
pub(super) use integers::{TrialPages, choose, chunk_bytes};

pub use compression::Compression;
use compression::decode;
use split::Split;

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{
    CompressionCodec as Codec, OffsetIndex, PageLocation, PageType,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Take, Write};

use super::format::{ColumnMetaData, PageHeader, RecordingReader, ThriftValue};

// The Arrow reader uses the chunk start and num_values. Check the first data
// offset and flat page counts independently, skipping compressed bodies.
pub(super) fn check_flat_pages(
    reader: &mut io::BufReader<&mut File>,
    start: u64,
    limit: u64,
    chunk: &ColumnMetaData,
    required: bool,
) -> Result<()> {
    reader.seek(SeekFrom::Start(start))?;
    let mut position = start;
    let mut counts = Counts {
        one_value_per_row: true,
        ..Default::default()
    };
    while position < limit {
        let mut input = (&mut *reader).take(limit - position);
        let header = PageHeader::read(&mut TCompactInputProtocol::new(&mut input, 16 << 20))?;
        let size = u64::try_from(header.compressed_page_size)?;
        ensure!(
            size <= input.limit() && header.uncompressed_page_size >= 0,
            "invalid page length"
        );
        let next = limit - (input.limit() - size);
        if position == start && chunk.dictionary_page_offset.is_some() {
            ensure!(
                header.type_ == PageType::DICTIONARY_PAGE
                    && header
                        .dictionary_page_header
                        .as_ref()
                        .is_some_and(|d| d.num_values >= 0)
                    && (next == chunk.data_page_offset as u64
                        // PyArrow writes a dictionary alone for an empty group.
                        || (chunk.num_values == 0 && chunk.data_page_offset == 0 && next == limit)),
                "invalid first data page offset"
            );
        } else {
            level_length(&header)?;
            if let Some(v2) = &header.data_page_header_v2 {
                ensure!(
                    v2.num_rows == v2.num_values
                        && v2.repetition_levels_byte_length == 0
                        && (!required
                            || (v2.num_nulls == 0 && v2.definition_levels_byte_length == 0)),
                    "invalid V2 counts or levels"
                );
            }
            counts.add_data_page(&header)?;
        }
        position = next;
        if position < limit {
            reader.seek_relative(i64::from(header.compressed_page_size))?;
        }
    }
    ensure!(counts.values == chunk.num_values, "page row count mismatch");
    Ok(())
}

struct Body<'a> {
    levels: &'a [u8],
    values: Vec<u8>,
}

impl Body<'_> {
    fn write_to(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(self.levels)?;
        out.write_all(&self.values)?;
        Ok(())
    }
}

fn check_crc(header: &PageHeader, bytes: &[u8]) -> Result<()> {
    if let Some(crc) = header.crc {
        ensure!(crc32fast::hash(bytes) == crc as u32, "page CRC mismatch");
    }
    Ok(())
}

fn decode_payload<'a>(
    header: &PageHeader,
    bytes: &'a [u8],
    mut source: Codec,
) -> Result<(&'a [u8], Cow<'a, [u8]>)> {
    check_crc(header, bytes)?;
    let size = usize::try_from(header.uncompressed_page_size)?;
    let prefix = level_length(header)?;
    if let Some(v2) = &header.data_page_header_v2
        && !v2.is_compressed.unwrap_or(true)
    {
        source = Codec::UNCOMPRESSED;
    }
    let (levels, encoded) = bytes
        .split_at_checked(prefix)
        .context("invalid V2 prefix")?;
    Ok((levels, decode(source, encoded, size - prefix)?))
}

fn encode_payload<'a>(
    header: &mut PageHeader,
    levels: &'a [u8],
    mut values: Cow<'_, [u8]>,
    mut target: Compression,
    split: Option<&mut Split>,
) -> Result<Body<'a>> {
    if let Some(split) = split {
        values = Cow::Owned(split.transpose(header, levels, &values)?);
        // A V2 page can opt out of the column codec independently.
        if header
            .data_page_header_v2
            .as_ref()
            .is_some_and(|p| p.is_compressed == Some(false))
        {
            target = Compression::Uncompressed;
        }
    } else if let Some(v2) = &mut header.data_page_header_v2 {
        v2.is_compressed = Some(target.id() != Codec::UNCOMPRESSED);
    }
    let values = target.encode(values)?;
    header.compressed_page_size = (levels.len() + values.len()).try_into()?;
    if let Some(crc) = &mut header.crc {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(levels);
        hasher.update(&values);
        *crc = hasher.finalize() as i32;
    }
    Ok(Body { levels, values })
}

fn level_length(header: &PageHeader) -> Result<usize> {
    let Some(v2) = &header.data_page_header_v2 else {
        return Ok(0);
    };
    let prefix = usize::try_from(v2.repetition_levels_byte_length)?
        + usize::try_from(v2.definition_levels_byte_length)?;
    ensure!(
        prefix <= usize::try_from(header.compressed_page_size)?
            && prefix <= usize::try_from(header.uncompressed_page_size)?,
        "invalid V2 level lengths"
    );
    Ok(prefix)
}

#[derive(Default)]
struct Counts {
    values: i64,
    rows: Option<i64>,
    one_value_per_row: bool,
    pages: usize,
    dictionary: bool,
}

impl Counts {
    fn check_page<'a>(
        &mut self,
        header: &PageHeader,
        index: Option<&'a mut OffsetIndex>,
        meta: &mut ColumnMetaData,
        source: i64,
        size: i64,
        position: i64,
    ) -> Result<Option<&'a mut PageLocation>> {
        if header.type_ == PageType::DICTIONARY_PAGE {
            ensure!(
                self.pages == 0
                    && !self.dictionary
                    && header
                        .dictionary_page_header
                        .as_ref()
                        .is_some_and(|d| d.num_values >= 0)
                    && meta.dictionary_page_offset == Some(source),
                "invalid dictionary page"
            );
            self.dictionary = true;
            return Ok(None);
        }
        if self.pages == 0 {
            ensure!(
                meta.data_page_offset == source,
                "invalid first data page offset"
            );
            meta.data_page_offset = position;
        }
        let mut location = None;
        if let Some(idx) = index {
            let page = idx
                .page_locations
                .get_mut(self.pages)
                .context("short offset index")?;
            ensure!(
                page.offset == source && i64::from(page.compressed_page_size) == size,
                "indexed page does not match page header"
            );
            if let Some(first_row) = self.rows {
                ensure!(
                    page.first_row_index == first_row,
                    "incorrect first row in page index"
                );
            }
            location = Some(page);
        }
        self.add_data_page(header)?;
        Ok(location)
    }

    fn add_data_page(&mut self, header: &PageHeader) -> Result<()> {
        let (count, page_rows) = match header.type_ {
            PageType::DATA_PAGE => {
                let values = header
                    .data_page_header
                    .as_ref()
                    .context("missing V1 header")?
                    .num_values;
                // V1 counts NULLs too. Only repeated values can make the
                // number of rows unknowable without decoding levels.
                (values, self.one_value_per_row.then_some(values))
            }
            PageType::DATA_PAGE_V2 => {
                let v2 = header
                    .data_page_header_v2
                    .as_ref()
                    .context("missing V2 header")?;
                ensure!(
                    (0..=v2.num_values).contains(&v2.num_nulls)
                        && (0..=v2.num_values).contains(&v2.num_rows),
                    "invalid V2 counts"
                );
                (v2.num_values, Some(v2.num_rows))
            }
            _ => bail!("unsupported page type {:?}", header.type_),
        };
        ensure!(count >= 0, "negative page value count");
        self.rows = match (self.rows, page_rows) {
            (Some(rows), Some(n)) => Some(
                rows.checked_add(n.into())
                    .context("page row count overflow")?,
            ),
            _ => None,
        };
        self.values = self
            .values
            .checked_add(count.into())
            .context("value count overflow")?;
        self.pages += 1;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum Change {
    Copy,
    CheckedCopy,
    Verify(Option<Compression>),
    Recompress(Compression),
    Split(Compression, Split),
}

impl Change {
    pub(super) fn split(codec: Compression, optional: bool) -> Self {
        Self::Split(codec, Split::new(optional))
    }

    pub(super) fn selective(self) -> bool {
        matches!(self, Self::Split(..) | Self::CheckedCopy | Self::Verify(_))
    }
}

pub(super) enum Action<'a> {
    Write(BufWriter<&'a mut File>, Change, Option<&'a mut TrialPages>),
    Inspect { verify: bool },
}

impl Action<'_> {
    fn process_page(
        &mut self,
        data: &mut Take<&mut io::BufReader<File>>,
        header: &mut PageHeader,
        buf: &mut Vec<u8>,
        bytes: &mut Vec<u8>,
        source: Codec,
        legacy_v2: bool,
    ) -> Result<()> {
        let len = u64::try_from(header.compressed_page_size)?;
        match self {
            Self::Write(out, change, _)
                if matches!(change, Change::Copy)
                    || matches!(change, Change::CheckedCopy) && header.crc.is_none() =>
            {
                level_length(header)?;
                out.write_all(buf)?;
                ensure!(
                    io::copy(&mut (&mut *data).take(len), out)? == len,
                    "truncated page"
                );
                return Ok(());
            }
            Self::Inspect { verify: false } => {
                level_length(header)?;
                data.get_mut()
                    .seek_relative(i64::from(header.compressed_page_size))?;
                data.set_limit(data.limit() - len);
                return Ok(());
            }
            _ => {}
        }
        bytes.clear();
        (&mut *data).take(len).read_to_end(bytes)?;
        ensure!(bytes.len() as u64 == len, "short page");
        if legacy_v2 && let Some(v2) = &mut header.data_page_header_v2 {
            // ARROW-10353: old parquet-cpp wrote false even for compressed pages.
            v2.is_compressed = Some(true);
        }
        if let Self::Write(out, Change::Copy | Change::CheckedCopy, _) = self {
            level_length(header)?;
            check_crc(header, bytes)?;
            out.write_all(buf)?;
            out.write_all(bytes)?;
            return Ok(());
        }
        let (levels, values) = decode_payload(header, bytes, source)?;
        let Self::Write(out, change, trials) = self else {
            return Ok(());
        };
        if let Some(pages) = trials {
            pages.collect(header, levels, &values)?;
        }
        let (target, split) = match change {
            Change::Recompress(codec) | Change::Verify(Some(codec)) => (*codec, None),
            Change::Split(codec, split) => (*codec, Some(split)),
            Change::Verify(None) => {
                out.write_all(buf)?;
                out.write_all(bytes)?;
                return Ok(());
            }
            Change::Copy | Change::CheckedCopy => unreachable!(),
        };
        let body = encode_payload(header, levels, values, target, split)?;
        buf.clear();
        header.write(&mut TCompactOutputProtocol::new(&mut *buf))?;
        out.write_all(buf)?;
        body.write_to(out)?;
        Ok(())
    }
}

// Reconstruct missing offsets while writing, so a second, unindexed input
// does not force us to discard the first file's page indexes. Never invent
// row boundaries for repeated V1 columns or empty data pages.
fn derive_location(
    derived: &mut Option<OffsetIndex>,
    first: Option<i64>,
    next: Option<i64>,
    offset: i64,
    len: i64,
) -> Result<()> {
    if let Some(index) = derived {
        if let (Some(first), Some(next)) = (first, next)
            && next > first
        {
            index
                .page_locations
                .push(PageLocation::new(offset, len.try_into()?, first));
        } else {
            *derived = None;
        }
    }
    Ok(())
}

// Planning follows the same page, offset index and count checks as writing.
// In a plan the source positions stay unchanged and no bytes are emitted.
pub(super) fn transfer(
    data: &mut Take<&mut io::BufReader<File>>,
    mut action: Action<'_>,
    meta: &mut ColumnMetaData,
    index: &mut Option<OffsetIndex>,
    legacy_v2: bool,
    rows: i64,
) -> Result<usize> {
    let mut source = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
    let start = match &mut action {
        Action::Write(out, _, _) => i64::try_from(out.stream_position()?)?,
        Action::Inspect { .. } => source,
    };
    let selective = matches!(action, Action::Write(_, change, _) if change.selective());
    let check_size = selective || matches!(action, Action::Inspect { .. });
    let mut derived = (selective && index.is_none()).then(|| OffsetIndex::new(Vec::new(), None));
    let mut original_size = 0i64;
    let mut position = start;
    let mut counts = Counts {
        rows: Some(0),
        one_value_per_row: meta.num_values == rows,
        ..Default::default()
    };
    let mut raw_size = 0i64;
    let mut buf = Vec::new();
    let mut bytes = Vec::new();
    while data.limit() > 0 {
        buf.clear();
        let reader = RecordingReader {
            input: &mut *data,
            bytes: &mut buf,
        };
        let mut header = PageHeader::read(&mut TCompactInputProtocol::new(reader, 16 << 20))?;
        let len = u64::try_from(header.compressed_page_size)?;
        ensure!(
            len <= data.limit() && header.uncompressed_page_size >= 0,
            "invalid page length"
        );
        let header_size = i64::try_from(buf.len())?;
        original_size = original_size
            .checked_add(header_size + i64::from(header.uncompressed_page_size))
            .context("uncompressed column size overflow")?;
        ensure!(
            !check_size || original_size <= meta.total_uncompressed_size,
            "incorrect uncompressed column size"
        );
        let first_row = counts.rows;
        let size = header_size + i64::from(header.compressed_page_size);
        let location = counts.check_page(&header, index.as_mut(), meta, source, size, position)?;
        source = source
            .checked_add(size)
            .context("source page offset overflow")?;
        action.process_page(
            data,
            &mut header,
            &mut buf,
            &mut bytes,
            meta.codec,
            legacy_v2,
        )?;
        let header_len = i64::try_from(buf.len())?;
        let written = header_len + i64::from(header.compressed_page_size);
        if let Some(page) = location {
            page.offset = position;
            page.compressed_page_size = written.try_into()?;
        } else if header.type_ != PageType::DICTIONARY_PAGE {
            derive_location(&mut derived, first_row, counts.rows, position, written)?;
        }
        position = position
            .checked_add(written)
            .context("page offset overflow")?;
        raw_size = raw_size
            .checked_add(header_len + i64::from(header.uncompressed_page_size))
            .context("uncompressed column size overflow")?;
    }
    ensure!(
        counts.dictionary == meta.dictionary_page_offset.is_some()
            && counts.values == meta.num_values
            && counts.rows.is_none_or(|n| n == rows),
        "inconsistent column pages"
    );
    ensure!(
        index
            .as_ref()
            .is_none_or(|idx| idx.page_locations.len() == counts.pages),
        "incorrect page index length"
    );
    if counts.pages == 0 {
        // Older writers use zero when a dictionary has no following data pages.
        ensure!(
            meta.data_page_offset == 0 || meta.data_page_offset == source,
            "invalid dictionary-only data offset"
        );
        meta.data_page_offset = position;
    }
    *index = index.take().or(derived);
    ensure!(
        !check_size || original_size == meta.total_uncompressed_size,
        "incorrect uncompressed column size"
    );
    if let Action::Write(mut out, target, _) = action {
        match target {
            Change::Recompress(codec) | Change::Verify(Some(codec)) => meta.codec = codec.id(),
            Change::Split(_, split) => split.finish(meta)?,
            Change::Copy | Change::CheckedCopy | Change::Verify(None) => {}
        }
        meta.total_compressed_size = position - start;
        meta.total_uncompressed_size = raw_size;
        out.flush()?;
    }
    Ok(counts.pages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parquet::format::DataPageHeaderV2;
    use polars_parquet_format::Encoding;

    fn encoded_body(
        header: &mut PageHeader,
        data: &[u8],
        source: Codec,
        target: Compression,
    ) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        let (levels, values) = decode_payload(header, data, source)?;
        encode_payload(header, levels, values, target, None)?.write_to(&mut bytes)?;
        Ok(bytes)
    }

    #[test]
    fn v2_uncompressed_values_in_compressed_chunk_and_crc() -> Result<()> {
        let bytes = [2, 0, 2, 1, 42, 0, 0, 0];
        let mut header = PageHeader {
            type_: PageType::DATA_PAGE_V2,
            uncompressed_page_size: 8,
            compressed_page_size: 8,
            crc: Some(crc32fast::hash(&bytes) as i32),
            data_page_header: None,
            index_page_header: None,
            dictionary_page_header: None,
            data_page_header_v2: Some(DataPageHeaderV2 {
                num_values: 1,
                num_nulls: 0,
                num_rows: 1,
                encoding: Encoding::PLAIN,
                definition_levels_byte_length: 2,
                repetition_levels_byte_length: 2,
                is_compressed: Some(false),
                statistics: None,
            }),
        };
        let encoded = encoded_body(&mut header, &bytes, Codec::ZSTD, Compression::Snappy)?;
        assert_eq!(&encoded[..4], &bytes[..4]);
        assert_eq!(header.crc, Some(crc32fast::hash(&encoded) as i32));
        assert_eq!(
            header.data_page_header_v2.as_ref().unwrap().is_compressed,
            Some(true)
        );
        let mut damaged = encoded.clone();
        damaged[0] ^= 1;
        assert!(
            encoded_body(
                &mut header,
                &damaged,
                Codec::SNAPPY,
                Compression::Uncompressed
            )
            .is_err()
        );
        assert_eq!(
            encoded_body(
                &mut header,
                &encoded,
                Codec::SNAPPY,
                Compression::Uncompressed
            )?,
            bytes
        );
        assert_eq!(
            header.data_page_header_v2.unwrap().is_compressed,
            Some(false)
        );
        Ok(())
    }
}

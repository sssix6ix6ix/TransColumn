use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::FieldRepetitionType;
use polars_parquet_format::thrift::protocol::TCompactInputProtocol;

use super::format::{FileMetaData, RecordingReader, RowGroup, ThriftValue};
use super::writer::Writer;
use super::{metadata, pages};

fn read_footer(
    reader: &mut (impl Read + Seek),
    mut copy: impl Write,
) -> Result<(u64, FileMetaData, Writer)> {
    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;
    ensure!(&magic == b"PAR1", "expected unencrypted Parquet");
    let trailer = reader.seek(SeekFrom::End(-8))?;
    let mut size = [0; 4];
    reader.read_exact(&mut size)?;
    reader.read_exact(&mut magic)?;
    let len = u64::from(u32::from_le_bytes(size));
    ensure!(
        &magic == b"PAR1" && trailer >= len + 4,
        "invalid Parquet trailer"
    );
    let end = trailer - len;
    reader.seek(SeekFrom::Start(end))?;
    let mut footer = RecordingReader {
        input: reader,
        bytes: &mut copy,
    }
    .take(len);
    let meta = FileMetaData::read(&mut TCompactInputProtocol::new(&mut footer, 256 << 20))?;
    ensure!(
        footer.limit() == 0
            && meta.encryption_algorithm.is_none()
            && meta.footer_signing_key_metadata.is_none(),
        "unsupported signed or encrypted footer"
    );
    let rows = meta.row_groups.iter().try_fold(0i64, |sum, g| {
        sum.checked_add(g.num_rows).filter(|_| g.num_rows >= 0)
    });
    ensure!(rows == Some(meta.num_rows), "invalid row count");
    metadata::check_columns(&meta)?;
    let writer = Writer::parse(meta.created_by.as_deref());
    writer.check_dictionary_sizes(&meta)?;
    Ok((end, meta, writer))
}

/// Read the raw footer for conversion of flat, local Parquet data through Arrow.
/// Validate paths, types, chunk boundaries and page counts before decoding.
/// Reject virtual pandas indexes and ambiguous legacy parquet-cpp compression.
/// The file position after reading is unspecified.
pub fn read_parquet_footer_for_arrow(file: &mut File) -> Result<Vec<u8>> {
    file.rewind()?;
    let mut bytes = Vec::new();
    let (end, meta, writer) = read_footer(&mut BufReader::new(&mut *file), &mut bytes)?;
    metadata::check_no_virtual_index(meta.key_value_metadata.as_deref())?;
    let fields = &meta.schema[1..];
    ensure!(
        fields.iter().all(|field| field.type_.is_some()
            && matches!(
                field.repetition_type,
                Some(FieldRepetitionType::REQUIRED | FieldRepetitionType::OPTIONAL)
            )),
        "expected flat columns"
    );
    let mut chunks = Vec::new();
    for (column, field) in meta
        .row_groups
        .iter()
        .flat_map(|group| group.columns.iter().zip(fields))
    {
        ensure!(column.file_path.is_none(), "external column not supported");
        ensure!(
            column.crypto_metadata.is_none() && column.encrypted_column_metadata.is_none(),
            "encrypted column not supported"
        );
        let chunk = column
            .meta_data
            .as_ref()
            .context("missing column metadata")?;
        ensure!(
            !writer.legacy_v2
                || chunk.codec == polars_parquet_format::CompressionCodec::UNCOMPRESSED,
            "ambiguous compression from legacy parquet-cpp (ARROW-10353)"
        );
        let start = chunk
            .dictionary_page_offset
            .unwrap_or(chunk.data_page_offset);
        let size = chunk.total_compressed_size;
        // An empty group may have neither a dictionary nor a data page.
        if chunk.num_values == 0 && size == 0 && chunk.dictionary_page_offset.is_none() {
            continue;
        }
        ensure!(
            start >= 4 && size > 0 && start as u64 + size as u64 <= end,
            "invalid column byte range"
        );
        let limit = start as u64 + size as u64;
        ensure!(
            (chunk.data_page_offset >= start && (chunk.data_page_offset as u64) < limit)
                || (chunk.num_values == 0
                    && chunk.data_page_offset == 0
                    && chunk.dictionary_page_offset.is_some()),
            "invalid first data page offset"
        );
        let required = field.repetition_type == Some(FieldRepetitionType::REQUIRED);
        chunks.push((start as u64, limit, chunk, required));
    }
    chunks.sort_unstable_by_key(|&(start, ..)| start);
    let mut headers = BufReader::with_capacity(256, file);
    let mut previous_end = 4;
    for (start, limit, chunk, required) in chunks {
        ensure!(start >= previous_end, "overlapping column chunks");
        pages::check_flat_pages(&mut headers, start, limit, chunk, required)?;
        previous_end = limit;
    }
    Ok(bytes)
}

pub(super) struct Input {
    reader: BufReader<File>,
    end: u64,
    writer: Writer,
    template: FileMetaData,
}

impl Input {
    pub(super) fn open(path: &Path) -> Result<(Self, Vec<RowGroup>)> {
        let mut reader = BufReader::new(File::open(path)?);
        let (end, mut meta, writer) = read_footer(&mut reader, std::io::sink())?;

        // A part can reuse the file metadata, but must only list groups it has written.
        let groups = std::mem::take(&mut meta.row_groups);
        Ok((
            Self {
                reader,
                end,
                writer,
                template: meta,
            },
            groups,
        ))
    }

    // A private, fully encoded row group with its footer still in memory.
    pub(super) fn staged(file: File, template: FileMetaData) -> Result<Self> {
        Ok(Self {
            end: file.metadata()?.len(),
            reader: BufReader::new(file),
            writer: Writer::parse(template.created_by.as_deref()),
            template,
        })
    }

    pub(super) fn template(&self) -> &FileMetaData {
        &self.template
    }

    pub(super) fn writer(&self) -> &Writer {
        &self.writer
    }

    pub(super) fn data_end(&self) -> u64 {
        self.end
    }

    pub(super) fn range(
        &mut self,
        offset: i64,
        length: i64,
    ) -> Result<std::io::Take<&mut BufReader<File>>> {
        ensure!(
            offset >= 4 && length >= 0 && offset as u64 + length as u64 <= self.end,
            "invalid Parquet byte range {offset}+{length}"
        );
        self.reader.seek(SeekFrom::Start(offset as u64))?;
        Ok((&mut self.reader).take(length as u64))
    }
}

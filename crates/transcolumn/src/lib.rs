//! Physical Parquet transformations and Vortex to Parquet conversion.
mod format;
mod layout;
mod metadata;
mod pages;
mod vortex_input;
mod writer;

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use format::{FileMetaData, KeyValue, RowGroup, ThriftValue};
use polars_parquet_format::FieldRepetitionType;
use polars_parquet_format::thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol};
use tempfile::NamedTempFile;

pub use pages::Compression;

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Write Parquet with the selected compression. Flat Vortex inputs are decoded
/// through Arrow. Parquet inputs retain their page encodings.
pub fn convert(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    compression: Compression,
) -> Result<()> {
    let input = input.as_ref();
    let mut magic = [0; 4];
    File::open(input)
        .and_then(|mut file| file.read_exact(&mut magic))
        .with_context(|| format!("reading {}", input.display()))?;
    if magic == vortex::file::MAGIC_BYTES {
        return vortex_input::convert(input, output.as_ref(), compression)
            .with_context(|| format!("converting Vortex file {}", input.display()));
    }
    transform(&[input], output.as_ref(), Some(compression), None)
}

/// Copy whole row groups in input order, retaining each column's codec.
pub fn merge(inputs: &[impl AsRef<Path>], output: impl AsRef<Path>) -> Result<()> {
    transform(inputs, output.as_ref(), None, None)
}

/// Pack sorted .parquet files into a new directory. The target counts compressed
/// chunk bytes, excluding indexes and footers. A large group stays intact.
pub fn compact(input: impl AsRef<Path>, output: impl AsRef<Path>, target: u64) -> Result<()> {
    ensure!(target > 0, "target file size must be positive");
    let mut files = Vec::new();
    for entry in fs::read_dir(input)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("parquet"))
        {
            files.push(entry.path());
        }
    }
    files.sort();
    compact_files(&files, output.as_ref(), target)
}

fn compact_files(files: &[impl AsRef<Path>], output: &Path, target: u64) -> Result<()> {
    let parent = output.parent().context("missing output directory name")?;
    let stage = tempfile::tempdir_in(parent)?;
    let parts = stage.path().join("parts");
    fs::create_dir(&parts)?;
    transform(files, &parts, None, Some(target))?;
    renamore::rename_exclusive(&parts, output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

fn read_footer(
    reader: &mut (impl Read + Seek),
    mut copy: impl Write,
) -> Result<(u64, FileMetaData, writer::Writer)> {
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
    let mut footer = format::RecordingReader {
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
    let writer = writer::Writer::parse(meta.created_by.as_deref());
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
        ensure!(
            start >= 4 && size > 0 && start as u64 + size as u64 <= end,
            "invalid column byte range"
        );
        let limit = start as u64 + size as u64;
        ensure!(
            chunk.data_page_offset >= start && (chunk.data_page_offset as u64) < limit,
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

struct Input {
    reader: BufReader<File>,
    end: u64,
    writer: writer::Writer,
}

impl Input {
    fn open(path: &Path) -> Result<(Self, FileMetaData)> {
        let mut reader = BufReader::new(File::open(path)?);
        let (end, meta, writer) = read_footer(&mut reader, std::io::sink())?;
        Ok((
            Self {
                reader,
                end,
                writer,
            },
            meta,
        ))
    }

    fn range(&mut self, offset: i64, length: i64) -> Result<std::io::Take<&mut BufReader<File>>> {
        ensure!(
            offset >= 4 && length >= 0 && offset as u64 + length as u64 <= self.end,
            "invalid Parquet byte range {offset}+{length}"
        );
        self.reader.seek(SeekFrom::Start(offset as u64))?;
        Ok((&mut self.reader).take(length as u64))
    }
}

struct Part {
    file: NamedTempFile,
    indexes: tempfile::SpooledTempFile,
    footer: FileMetaData,
    source_rows: i64,
    bytes: u64,
}

impl Part {
    fn new(parent: &Path, template: &FileMetaData) -> Result<Self> {
        let mut file = NamedTempFile::new_in(parent)?;
        file.write_all(b"PAR1")?;
        let mut footer = template.clone();
        footer.num_rows = 0;
        Ok(Self {
            file,
            indexes: tempfile::spooled_tempfile_in(8 << 20, parent),
            footer,
            source_rows: template.num_rows,
            bytes: 0,
        })
    }

    fn finish(mut self) -> Result<tempfile::TempPath> {
        if self.footer.num_rows != self.source_rows {
            metadata::check_no_virtual_index(self.footer.key_value_metadata.as_deref())?;
        }
        // Arrow can reconstruct missing ordinals only if the entire file omits them.
        let groups = &mut self.footer.row_groups;
        let ordinals_fit = groups.len() <= i16::MAX as usize + 1;
        for (i, group) in groups.iter_mut().enumerate() {
            group.ordinal = ordinals_fit.then_some(i as i16);
        }
        layout::finish_indexes(
            &mut self.indexes,
            self.file.as_file_mut(),
            &mut self.footer.row_groups,
        )?;
        let mut footer = Vec::new();
        self.footer
            .write(&mut TCompactOutputProtocol::new(&mut footer))?;
        self.file.write_all(&footer)?;
        self.file
            .write_all(&u32::try_from(footer.len())?.to_le_bytes())?;
        self.file.write_all(b"PAR1")?;
        self.file.flush()?;
        Ok(self.file.into_temp_path())
    }

    fn append(
        &mut self,
        input: &mut Input,
        mut group: RowGroup,
        created_by: Option<&str>,
        compression: Option<Compression>,
    ) -> Result<()> {
        if self.footer.row_groups.is_empty() {
            self.footer.created_by = created_by.map(str::to_owned);
        } else if self.footer.created_by.as_deref() != created_by {
            ensure!(
                input.writer.compatible_with(&self.footer, &group),
                "incompatible created_by for this row group: {:?} and {:?}",
                self.footer.created_by,
                created_by
            );
        }
        layout::write_group(
            input,
            self.file.as_file_mut(),
            &mut self.indexes,
            &mut group,
            compression,
        )?;
        self.bytes += group.total_compressed_size.context("missing group size")? as u64;
        self.footer.num_rows = self
            .footer
            .num_rows
            .checked_add(group.num_rows)
            .context("row count overflow")?;
        self.footer.row_groups.push(group);
        Ok(())
    }
}

fn same_key_value_metadata(left: Option<&[KeyValue]>, right: Option<&[KeyValue]>) -> bool {
    let left = left.unwrap_or_default();
    let right = right.unwrap_or_default();
    if left == right {
        return true;
    }
    if left.len() != right.len() {
        return false;
    }
    // Keep the relative order of repeated keys for readers that use their last value.
    let mut left: Vec<_> = left.iter().collect();
    let mut right: Vec<_> = right.iter().collect();
    left.sort_by(|a, b| a.key.cmp(&b.key));
    right.sort_by(|a, b| a.key.cmp(&b.key));
    left == right
}

fn transform(
    paths: &[impl AsRef<Path>],
    output: &Path,
    compression: Option<Compression>,
    target: Option<u64>,
) -> Result<()> {
    ensure!(!paths.is_empty(), "no Parquet inputs");
    let parent = if target.is_some() {
        output
    } else {
        output.parent().context("missing output filename")?
    };
    let mut staged = Vec::new();
    let mut current: Option<Part> = None;
    for path in paths {
        let path = path.as_ref();
        let (mut input, mut template) =
            Input::open(path).with_context(|| format!("reading {}", path.display()))?;
        let groups = std::mem::take(&mut template.row_groups);
        if current.is_none() {
            current = Some(Part::new(parent, &template)?);
        }
        let part = current.as_mut().unwrap();
        ensure!(
            part.footer.schema == template.schema
                && part.footer.column_orders == template.column_orders
                && same_key_value_metadata(
                    part.footer.key_value_metadata.as_deref(),
                    template.key_value_metadata.as_deref(),
                ),
            "incompatible schema or metadata in {}",
            path.display()
        );
        for group in groups {
            let size = layout::compressed_size(&group)?;
            if !part.footer.row_groups.is_empty()
                && target.is_some_and(|limit| part.bytes.saturating_add(size) > limit)
            {
                let previous = std::mem::replace(part, Part::new(parent, &template)?);
                staged.push(previous.finish()?);
            }
            part.append(
                &mut input,
                group,
                template.created_by.as_deref(),
                compression,
            )
            .with_context(|| format!("processing {}", path.display()))?;
        }
    }
    staged.push(current.context("missing input")?.finish()?);
    let count = staged.len();
    for (i, file) in staged.into_iter().enumerate() {
        let path: PathBuf = if target.is_some() {
            output.join(part_name(i, count))
        } else {
            output.into()
        };
        file.persist_noclobber(&path)
            .with_context(|| format!("publishing {}", path.display()))?;
    }
    Ok(())
}

fn part_name(i: usize, count: usize) -> String {
    // compact reads its own output in lexicographic order.
    let width = ((count - 1).checked_ilog10().unwrap_or(0) as usize + 1).max(5);
    format!("part-{i:0width$}.parquet")
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::{
        data_type::Int32Type, file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };

    #[test]
    fn compact_part_names_sort_in_row_order_across_digit_boundaries() {
        assert_eq!(part_name(0, 100_000), "part-00000.parquet");
        for count in [100_001, 1_000_001] {
            let names = [0, 10_000, 10_001, 99_999, count - 1].map(|i| part_name(i, count));
            assert!(names.is_sorted(), "{names:?}");
        }
    }

    #[test]
    fn compact_collision_leaves_no_partial_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.parquet");
        let output = dir.path().join("output");
        let schema = parse_message_type("message test { REQUIRED INT32 id; }")?;
        let mut writer =
            SerializedFileWriter::new(File::create(&input)?, schema.into(), Default::default())?;
        for value in [1, 2] {
            let mut group = writer.next_row_group()?;
            let mut column = group.next_column()?.unwrap();
            column
                .typed::<Int32Type>()
                .write_batch(&[value], None, None)?;
            column.close()?;
            group.close()?;
        }
        writer.close()?;

        fs::create_dir(&output)?;
        let collision = output.join("part-00001.parquet");
        fs::write(&collision, b"other writer")?;
        assert!(compact_files(&[&input], &output, 1).is_err());
        assert_eq!(fs::read(collision)?, b"other writer");
        assert_eq!(fs::read_dir(&output)?.count(), 1);
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);

        fs::remove_file(output.join("part-00001.parquet"))?;
        assert!(compact_files(&[&input], &output, 1).is_err());
        assert_eq!(fs::read_dir(&output)?.count(), 0);
        Ok(())
    }
}

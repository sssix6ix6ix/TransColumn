//! Physical Parquet transformations without decoding column values.
mod format;
mod layout;
mod pages;

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use format::{FileMetaData, RowGroup, ThriftValue};
use polars_parquet_format::{
    Encoding, KeyValue, Type,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};
use tempfile::NamedTempFile;

pub use pages::Compression;

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Change page compression, copying already compatible chunks verbatim.
pub fn convert(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    compression: Compression,
) -> Result<()> {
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

struct Input {
    reader: BufReader<File>,
    end: u64,
}

impl Input {
    fn open(path: &Path) -> Result<(Self, FileMetaData)> {
        let mut reader = BufReader::new(File::open(path)?);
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
        let mut footer = (&mut reader).take(len);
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
        Ok((Self { reader, end }, meta))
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
    footer: FileMetaData,
    bytes: u64,
}

impl Part {
    fn new(parent: &Path, template: &FileMetaData) -> Result<Self> {
        let mut file = NamedTempFile::new_in(parent)?;
        file.write_all(b"PAR1")?;
        Ok(Self {
            file,
            footer: template.clone(),
            bytes: 0,
        })
    }

    fn finish(mut self) -> Result<tempfile::TempPath> {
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
        } else if self.footer.created_by.as_deref() != created_by && writer_sensitive(&group) {
            ensure!(
                modern_writer(self.footer.created_by.as_deref()) && modern_writer(created_by),
                "incompatible created_by for binary data: {:?} and {:?}",
                self.footer.created_by,
                created_by
            );
        }
        layout::write_group(input, self.file.as_file_mut(), &mut group, compression)?;
        group.ordinal = i16::try_from(self.footer.row_groups.len()).ok();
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

// Java readers use the file-level writer to decide whether to carry prefixes
// between DELTA_BYTE_ARRAY pages (PARQUET-246) and trust binary bounds (PARQUET-251).
fn writer_sensitive(group: &RowGroup) -> bool {
    group
        .columns
        .iter()
        .filter_map(|column| column.meta_data.as_ref())
        .any(|meta| {
            meta.encodings.contains(&Encoding::DELTA_BYTE_ARRAY)
                || meta.encoding_stats.as_ref().is_some_and(|pages| {
                    pages
                        .iter()
                        .any(|page| page.encoding == Encoding::DELTA_BYTE_ARRAY)
                })
                || (matches!(meta.type_, Type::BYTE_ARRAY | Type::FIXED_LEN_BYTE_ARRAY)
                    && meta
                        .statistics
                        .as_ref()
                        .is_some_and(|s| s.min.is_some() || s.max.is_some()))
        })
}

fn modern_writer(created_by: Option<&str>) -> bool {
    let Some(name) = created_by else {
        return false;
    };
    let name = name
        .strip_suffix(')')
        .and_then(|s| s.split_once(" (build "))
        .filter(|(_, build)| !build.contains(')'))
        .map_or(name, |(prefix, _)| prefix);
    let Some((app, version)) = name.split_once(" version ") else {
        return false;
    };
    if app.trim().is_empty() || name.contains(['(', ')', '\n', '\r']) {
        return false;
    }
    if app.trim() != "parquet-mr" {
        return !app.starts_with("parquet-mr");
    }
    // Unknown versions and prereleases must retain their original writer tag.
    if !version.bytes().all(|c| c.is_ascii_digit() || c == b'.') {
        return false;
    }
    let mut parts = version.split('.').map(str::parse::<i32>);
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(Ok(major)), Some(Ok(minor)), Some(Ok(patch)), None)
            if (major, minor, patch) >= (1, 8, 0)
    )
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
        template.num_rows = 0;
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
        let columns = template.schema.iter().filter(|s| s.type_.is_some()).count();
        for group in groups {
            ensure!(group.columns.len() == columns, "invalid column count");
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
    for (i, file) in staged.into_iter().enumerate() {
        let path: PathBuf = if target.is_some() {
            output.join(format!("part-{i:05}.parquet"))
        } else {
            output.into()
        };
        file.persist_noclobber(&path)
            .with_context(|| format!("publishing {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::{
        data_type::Int32Type, file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };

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

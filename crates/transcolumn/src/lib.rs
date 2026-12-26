//! Physical Parquet transformations without decoding column values.
mod layout;
mod pages;

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{
    FileMetaData, RowGroup,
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
    let output = output.as_ref();
    fs::create_dir(output).with_context(|| format!("creating {}", output.display()))?;
    let result = transform(&files, output, None, Some(target));
    if result.is_err() {
        let _ = fs::remove_dir(output);
    }
    result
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
        let meta = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
            &mut footer,
            256 << 20,
        ))?;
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
            .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut footer))?;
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
        compression: Option<Compression>,
    ) -> Result<()> {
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
                && part.footer.key_value_metadata == template.key_value_metadata,
            "incompatible schema or metadata in {}",
            path.display()
        );
        let columns = template.schema.iter().filter(|s| s.type_.is_some()).count();
        for group in groups {
            ensure!(group.columns.len() == columns, "invalid column count");
            let size = layout::compressed_size(&group)?;
            if target.is_some_and(|limit| part.bytes > 0 && part.bytes.saturating_add(size) > limit)
            {
                let previous = std::mem::replace(part, Part::new(parent, &template)?);
                staged.push(previous.finish()?);
            }
            part.append(&mut input, group, compression)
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

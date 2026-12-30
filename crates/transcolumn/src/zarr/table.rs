//! A local, unsharded Zarr v3 array as one numeric FixedSizeList column.
//! Pass the directory of the selected array. Axis 0 is the row index and
//! axis 1 the list index. Attributes and dimension names are not transferred.
//!
//! Reads accept regular C-order chunks with default slash-separated keys,
//! little-endian bytes and optional Zstandard compression. Writes create
//! uncompressed chunks with zero fill in a new directory.

mod metadata;

use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatchReader, RecordBatchWriter};
use tempfile::SpooledTempFile;

use crate::{
    ipc,
    matrix::{self, Layout},
};

/// Stream a selected array in batches of at most `batch_rows` rows. Keep
/// only one horizontal stripe of chunks, spilling stripes over 8 MiB to
/// temporary disk so each chunk is decoded once even across batch boundaries.
pub fn open(
    input: impl AsRef<Path>,
    column: &str,
    batch_rows: usize,
) -> Result<matrix::Reader<impl Read + 'static>> {
    ensure!(!column.is_empty(), "empty matrix column name");
    let (layout, input) = metadata::read(input.as_ref())?;
    matrix::Reader::try_new(input, column, layout, batch_rows)
}

fn open_for_export(
    input: impl AsRef<Path>,
    output: &Path,
    column: &str,
    batch_rows: usize,
) -> Result<matrix::Reader<impl Read + 'static>> {
    super::separate_parent(input.as_ref(), output)?;
    open(input, column, batch_rows)
}

/// Write an IPC file outside the input array directory.
pub fn to_ipc(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    column: &str,
    batch_rows: usize,
) -> Result<()> {
    crate::write_ipc(
        open_for_export(input, output.as_ref(), column, batch_rows)?,
        &output,
    )
}

/// Write Parquet LIST with embedded Arrow width outside the input array.
pub fn to_parquet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    column: &str,
    batch_rows: usize,
) -> Result<()> {
    open_for_export(input, output.as_ref(), column, batch_rows)?.write_parquet(&output)
}

struct ChunkGrid {
    rows: usize,
    row_bytes: usize,
    height: usize,
    stride: usize,
    chunk_bytes: usize,
}

impl ChunkGrid {
    fn new(layout: &Layout, [height, width]: [usize; 2]) -> Result<Self> {
        ensure!(
            height > 0 && width > 0,
            "expected positive Zarr chunk dimensions"
        );
        let [rows, cols] = layout.shape();
        let size = layout
            .element()
            .primitive_width()
            .context("unknown Zarr element width")?;
        let row_bytes = cols.checked_mul(size).context("Zarr row size overflow")?;
        let stride = width
            .checked_mul(size)
            .context("Zarr chunk row size overflow")?;
        let chunk_bytes = height
            .checked_mul(stride)
            .context("Zarr chunk size overflow")?;
        i64::try_from(chunk_bytes).context("Zarr chunk exceeds file offset limit")?;
        Ok(Self {
            rows,
            row_bytes,
            height,
            stride,
            chunk_bytes,
        })
    }

    fn columns(&self) -> impl Iterator<Item = (usize, usize, usize)> {
        (0..self.row_bytes)
            .step_by(self.stride)
            .enumerate()
            .map(|(index, start)| (index, start, (self.row_bytes - start).min(self.stride)))
    }
}

#[derive(Clone, Copy)]
enum Compression {
    None,
    Zstd { checksum: bool },
}

struct Input {
    root: PathBuf,
    grid: ChunkGrid,
    fill: Vec<u8>,
    compression: Compression,
    stripe: SpooledTempFile,
    row: usize,
    buffer: Vec<u8>,
}

// Only an absent object means fill. A broken link, a directory at a chunk
// key or a non-directory in its prefix must not look like missing data.
fn present(path: &Path, directory: bool) -> Result<bool> {
    let metadata = match path.symlink_metadata() {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    ensure!(
        if directory {
            metadata.is_dir()
        } else {
            metadata.is_file()
        },
        "unexpected Zarr object at {}",
        path.display()
    );
    Ok(true)
}

impl Input {
    fn new(
        root: PathBuf,
        grid: ChunkGrid,
        fill: Vec<u8>,
        compression: Compression,
    ) -> Result<Self> {
        present(&root, true)?;
        Ok(Self {
            root,
            grid,
            fill,
            compression,
            stripe: tempfile::spooled_tempfile(8 << 20),
            row: 0,
            buffer: Vec::new(),
        })
    }

    fn load(&mut self) -> Result<()> {
        let grid = &self.grid;
        let rows = grid.height.min(grid.rows - self.row);
        let dir = self.root.join((self.row / grid.height).to_string());
        present(&dir, true)?;
        self.stripe.set_len((rows * grid.row_bytes) as u64)?;
        for (index, start, width) in grid.columns() {
            let path = dir.join(index.to_string());
            self.buffer.resize(width, 0);
            let copy = |mut source: Option<&mut dyn Read>| -> Result<()> {
                if source.is_none() {
                    for entry in self.buffer.chunks_exact_mut(self.fill.len()) {
                        entry.copy_from_slice(&self.fill);
                    }
                }
                for row in 0..rows {
                    if let Some(reader) = source.as_mut() {
                        reader.read_exact(&mut self.buffer)?;
                        discard(*reader, grid.stride - width)?;
                    }
                    self.stripe
                        .seek(SeekFrom::Start((row * grid.row_bytes + start) as u64))?;
                    self.stripe.write_all(&self.buffer)?;
                }
                if let Some(reader) = source {
                    discard(reader, grid.chunk_bytes - rows * grid.stride)?;
                    ensure!(reader.read(&mut [0])? == 0, "oversized Zarr chunk");
                }
                Ok(())
            };
            read_chunk(&path, self.compression, copy)
                .with_context(|| format!("reading Zarr chunk {}", path.display()))?;
        }
        self.stripe.rewind()?;
        self.row += rows;
        Ok(())
    }
}

fn read_chunk(
    path: &Path,
    compression: Compression,
    copy: impl FnOnce(Option<&mut dyn Read>) -> Result<()>,
) -> Result<()> {
    if !present(path, false)? {
        return copy(None);
    }
    let file = File::open(path)?;
    if let Compression::Zstd { checksum } = compression {
        let mut decoder = zstd::Decoder::new(file)?.single_frame();
        if checksum {
            // RFC 8878, section 3.1.1.1. The decoder verifies the checksum
            // when present, but accepts frames without one by default.
            let header = decoder.get_mut().fill_buf()?;
            ensure!(
                header.get(4).is_some_and(|flags| flags & 4 != 0),
                "missing Zarr zstd checksum"
            );
        }
        copy(Some(&mut decoder))?;
        ensure!(
            decoder.finish().read(&mut [0])? == 0,
            "trailing bytes after Zarr zstd frame"
        );
        Ok(())
    } else {
        copy(Some(&mut BufReader::new(file)))
    }
}

fn discard(reader: &mut dyn Read, bytes: usize) -> Result<()> {
    if bytes != 0 {
        let copied = io::copy(&mut reader.take(bytes as u64), &mut io::sink())?;
        ensure!(copied == bytes as u64, "truncated Zarr chunk padding");
    }
    Ok(())
}

impl Read for Input {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let count = self.stripe.read(buf)?;
        if count > 0 || buf.is_empty() || self.row == self.grid.rows || self.grid.row_bytes == 0 {
            return Ok(count);
        }
        self.load().map_err(io::Error::other)?;
        self.stripe.read(buf)
    }
}

struct Output {
    root: PathBuf,
    grid: ChunkGrid,
    row: usize,
}

impl Write for Output {
    // matrix::Writer hands off whole rows. Each call appends at most the
    // remaining rows of a chunk, reopening a partial chunk on the next batch.
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let grid = &self.grid;
        let offset = self.row % grid.height;
        let count = (buf.len() / grid.row_bytes).min(grid.height - offset);
        let len = count * grid.row_bytes;
        let dir = self.root.join((self.row / grid.height).to_string());
        if offset == 0 {
            fs::create_dir(&dir)?;
        }
        for (index, start, width) in grid.columns() {
            let path = dir.join(index.to_string());
            let mut file = if offset == 0 {
                let file = File::create_new(path)?;
                // The unused suffixes of edge chunks contain the zero fill.
                file.set_len(grid.chunk_bytes as u64)?;
                file
            } else {
                File::options().write(true).open(path)?
            };
            file.seek(SeekFrom::Start((offset * grid.stride) as u64))?;
            let mut out = BufWriter::new(file);
            for row in buf[..len].chunks_exact(grid.row_bytes) {
                out.write_all(&row[start..start + width])?;
                if width < grid.stride {
                    out.seek(SeekFrom::Current((grid.stride - width) as i64))?;
                }
            }
            out.flush()?;
        }
        self.row += count;
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Export one selected column to a new array. Supply the row count when the
/// field lacks matrix metadata. Publish only after validation of all batches.
pub fn write(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    column: &str,
    chunks: [usize; 2],
    rows: Option<usize>,
) -> Result<()> {
    ensure!(!column.is_empty(), "empty matrix column name");
    let output = output.as_ref();
    ensure!(
        !output.try_exists()?,
        "destination already exists: {}",
        output.display()
    );
    let stage = tempfile::tempdir_in(super::output_parent(output)?)?;
    let root = stage.path().join("array");
    let schema = source.schema();
    let mut writer = matrix::Writer::try_open(schema.clone(), column, rows, |layout| {
        let grid = ChunkGrid::new(layout, chunks)?;
        fs::create_dir(&root)?;
        fs::write(root.join("zarr.json"), metadata::encode(layout, chunks)?)?;
        let root = root.join("c");
        fs::create_dir(&root)?;
        Ok(Output { root, grid, row: 0 })
    })?;
    for (index, batch) in source.enumerate() {
        let batch = batch.with_context(|| format!("reading Arrow batch {index}"))?;
        ensure!(
            batch.schema_ref() == &schema,
            "Arrow batch {index} differs from the source schema"
        );
        writer
            .write(&batch)
            .with_context(|| format!("writing Arrow batch {index}"))?;
    }
    writer.close()?;
    renamore::rename_exclusive(&root, output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

/// Export an IPC file using the row count from its indexed batch headers.
pub fn from_ipc(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    column: &str,
    chunks: [usize; 2],
) -> Result<()> {
    let mut rows = 0;
    let source = ipc::open_ipc_file(input.as_ref(), Some(&mut rows))?;
    write(source, output, column, chunks, Some(rows))
}

/// Export a Parquet LIST whose embedded Arrow schema preserves its fixed width.
pub fn from_parquet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    column: &str,
    chunks: [usize; 2],
    batch_rows: usize,
) -> Result<()> {
    let (source, rows) = matrix::open_parquet(input.as_ref(), column, batch_rows)?;
    write(source, output, column, chunks, Some(rows))
}

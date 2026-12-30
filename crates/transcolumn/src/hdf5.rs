//! Stream one explicitly named two-dimensional HDF5 dataset as a FixedSizeList.
//! Only fixed-size numeric datasets with local storage and no attributes qualify.
//! The field carries the original path, layout, filters and fill value. Writing
//! always creates a new file and uses the caller's explicit destination path.
mod storage;

use std::{
    io::{self, Read, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{RecordBatchReader, RecordBatchWriter};
use arrow_schema::DataType;
use bytemuck::Pod;
use hdf5::{Dataset, File, H5Type, LinkType};
use ndarray::ArrayView2;

use crate::{
    ipc,
    matrix::{self, ByteOrder, Layout, Order},
};
use storage::Storage;

const LIMIT: usize = 64 << 20;

pub(crate) fn check_path(path: &str) -> Result<()> {
    ensure!(
        !path.contains('\0')
            && path
                .strip_prefix('/')
                .is_some_and(|s| { s.split('/').all(|part| !matches!(part, "" | "." | "..")) }),
        "expected an absolute HDF5 dataset path, for example /group/data"
    );
    Ok(())
}

fn select(file: &File, path: &str) -> Result<Dataset> {
    // Check each component before traversing it, including intermediate groups.
    let mut group = file.group("/")?;
    let mut parts = path[1..].split('/').peekable();
    while let Some(name) = parts.next() {
        let link = group
            .link_info(name)
            .with_context(|| format!("missing HDF5 dataset {path}"))?;
        ensure!(
            link.link_type == LinkType::Hard,
            "expected a hard link at {name}"
        );
        if parts.peek().is_none() {
            let data = group
                .dataset(name)
                .with_context(|| format!("{path} is not an HDF5 dataset"))?;
            ensure!(
                data.attr_names()?.is_empty(),
                "HDF5 dataset attributes are unsupported"
            );
            return Ok(data);
        }
        group = group.group(name)?;
    }
    bail!("missing HDF5 dataset path")
}

// Share a single dispatch table. Never let HDF5 convert precision, sign,
// endianness, enums or compound fields to an approximate Arrow type.
macro_rules! numeric {
    ($($kind:ident => $t:ty),*) => {
        fn element(data: &Dataset) -> Result<DataType> {
            let ty = data.dtype()?;
            $(if ty.is::<$t>() { return Ok(DataType::$kind); })*
            bail!("expected an HDF5 little-endian integer or Float32/Float64")
        }

        fn reader(data: Dataset, layout: &Layout, path: &str) -> Result<(Input, Storage)> {
            match layout.element() {
                $(DataType::$kind => Ok((
                    Input { load: load::<$t>, row: 0, data: Some(data.clone()), layout: layout.clone() },
                    Storage::read::<$t>(&data, path, layout)?,
                )),)*
                other => bail!("unsupported HDF5 type {other}"),
            }
        }

        fn writer(file: &File, layout: &Layout, path: &str, storage: &Storage) -> Result<Output> {
            match layout.element() {
                $(DataType::$kind => Ok(Output {
                    store: store::<$t>, row: 0, layout: layout.clone(),
                    data: storage.create::<$t>(file, path, layout.shape())?,
                }),)*
                other => bail!("unsupported HDF5 type {other}"),
            }
        }
    };
}
numeric!(
    Int8 => i8, Int16 => i16, Int32 => i32, Int64 => i64,
    UInt8 => u8, UInt16 => u16, UInt32 => u32, UInt64 => u64,
    Float32 => f32, Float64 => f64
);

fn row_size(layout: &Layout) -> Result<usize> {
    let width = layout.shape()[1];
    let size = layout
        .element()
        .primitive_width()
        .context("unknown element size")?;
    let row = width.checked_mul(size).context("HDF5 row size overflow")?;
    ensure!(row <= LIMIT, "HDF5 row exceeds 64 MiB");
    Ok(row)
}

/// Read at most `batch_rows` rows and 64 MiB of decoded elements per slice.
/// `dataset` must be an absolute path. Links to other files are not followed.
pub fn open(
    input: impl AsRef<Path>,
    dataset: &str,
    column: &str,
    batch_rows: usize,
) -> Result<matrix::Reader<impl Read + 'static>> {
    check_path(dataset)?;
    ensure!(!column.is_empty(), "empty matrix column name");
    let file = File::open(input)?;
    let data = select(&file, dataset)?;
    let space = data.space()?.extents()?;
    let shape: [usize; 2] = space
        .dims()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected a two-dimensional HDF5 dataset"))?;
    ensure!(
        space.maxdims() == shape.map(Some),
        "resizable HDF5 datasets are unsupported"
    );
    let layout = Layout::try_new(element(&data)?, shape, Order::RowMajor, ByteOrder::Little)?;
    let batch_rows = batch_rows.min(LIMIT / row_size(&layout)?.max(1));
    let (input, storage) = reader(data, &layout, dataset)?;
    Ok(matrix::Reader::try_new(input, column, layout, batch_rows)?
        .with_metadata(storage::KEY, serde_json::to_string(&storage)?))
}

struct Input {
    data: Option<Dataset>,
    layout: Layout,
    row: usize,
    load: fn(&Dataset, std::ops::Range<usize>, &mut [u8]) -> Result<()>,
}

fn load<T: Pod + H5Type>(
    data: &Dataset,
    rows: std::ops::Range<usize>,
    bytes: &mut [u8],
) -> Result<()> {
    let array = data.read_slice_2d::<T, _>((rows, ..))?;
    let values = array.as_slice().context("expected packed HDF5 rows")?;
    let source = bytemuck::cast_slice(values);
    ensure!(bytes.len() == source.len(), "invalid HDF5 slice size");
    bytes.copy_from_slice(source);
    Ok(())
}

impl Read for Input {
    // matrix::Reader asks for whole rows, then probes for EOF.
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let [rows, width] = self.layout.shape();
        if self.row == rows || width == 0 {
            if let Some(data) = self.data.take() {
                let file = data.file().map_err(io::Error::other)?;
                drop(data);
                file.close().map_err(io::Error::other)?;
            }
            return Ok(0);
        }
        let stride = row_size(&self.layout).map_err(io::Error::other)?;
        let count = (bytes.len() / stride).min(rows - self.row);
        let len = count * stride;
        if count > 0 {
            let end = self.row + count;
            (self.load)(
                self.data.as_ref().unwrap(),
                self.row..end,
                &mut bytes[..len],
            )
            .map_err(io::Error::other)?;
            self.row = end;
        }
        Ok(len)
    }
}

struct Output {
    data: Dataset,
    layout: Layout,
    row: usize,
    store: fn(&Dataset, std::ops::Range<usize>, usize, &[u8]) -> Result<()>,
}

fn store<T: Pod + H5Type>(
    data: &Dataset,
    rows: std::ops::Range<usize>,
    width: usize,
    bytes: &[u8],
) -> Result<()> {
    let values = bytemuck::try_cast_slice::<_, T>(bytes)
        .map_err(|_| anyhow::anyhow!("misaligned HDF5 slice"))?;
    data.write_slice(
        ArrayView2::from_shape((rows.len(), width), values)?,
        (rows, ..),
    )?;
    Ok(())
}

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let stride = row_size(&self.layout).map_err(io::Error::other)?;
        if stride == 0 || bytes.is_empty() {
            return Ok(0);
        }
        let count = bytes.len().min(LIMIT) / stride;
        let end = self.row + count;
        let len = count * stride;
        (self.store)(
            &self.data,
            self.row..end,
            self.layout.shape()[1],
            &bytes[..len],
        )
        .map_err(io::Error::other)?;
        self.row = end;
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.data.flush().map_err(io::Error::other)
    }
}

fn staged(
    output: &Path,
    write: impl FnOnce(&File) -> Result<()>,
    close: impl FnOnce(File) -> Result<()>,
) -> Result<()> {
    ensure!(
        !output.try_exists()?,
        "destination already exists: {}",
        output.display()
    );
    let stage = tempfile::tempdir_in(output.parent().context("missing output name")?)?;
    let path = stage.path().join("array.h5");
    let file = File::create_excl(&path)?;
    write(&file)?;
    file.flush()?;
    close(file).context("closing HDF5 file")?;
    std::fs::File::open(&path)?.sync_all()?;
    renamore::rename_exclusive(&path, output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

/// Export the selected FixedSizeList column. Supply `rows` if field metadata
/// does not declare it. Explicit `chunks` override the original chunk shape.
/// Without HDF5 metadata the result is contiguous unless chunks are requested.
pub fn write(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    dataset: &str,
    column: &str,
    chunks: Option<[usize; 2]>,
    rows: Option<usize>,
) -> Result<()> {
    check_path(dataset)?;
    ensure!(!column.is_empty(), "empty matrix column name");
    staged(
        output.as_ref(),
        |file| {
            let schema = source.schema();
            let mut sink = matrix::Writer::try_open(schema.clone(), column, rows, |layout| {
                row_size(layout)?;
                let field = schema.field_with_name(column)?;
                let storage = Storage::from_field(field, layout, dataset, chunks)?;
                writer(file, layout, dataset, &storage)
            })?;
            for (i, batch) in source.enumerate() {
                let batch = batch.with_context(|| format!("reading Arrow batch {i}"))?;
                ensure!(
                    batch.schema_ref() == &schema,
                    "Arrow schema changed in batch {i}"
                );
                sink.write(&batch)?;
            }
            sink.close()?;
            Ok(())
        },
        |file| Ok(file.close()?),
    )
}

/// Export one column from an IPC file.
pub fn from_ipc(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    dataset: &str,
    column: &str,
    chunks: Option<[usize; 2]>,
) -> Result<()> {
    let mut rows = 0;
    let source = ipc::open_ipc_file(input.as_ref(), Some(&mut rows))?;
    write(source, output, dataset, column, chunks, Some(rows))
}

/// Export one column from Parquet LIST with a fixed width in the embedded Arrow schema.
pub fn from_parquet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    dataset: &str,
    column: &str,
    chunks: Option<[usize; 2]>,
    batch_rows: usize,
) -> Result<()> {
    let (source, rows) = matrix::open_parquet(input.as_ref(), column, batch_rows)?;
    write(source, output, dataset, column, chunks, Some(rows))
}

#[cfg(test)]
mod tests {
    #[test]
    fn close_failure_prevents_publication() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let error = super::staged(
            &dir.path().join("out.h5"),
            |file| {
                file.new_dataset::<i32>()
                    .shape((1, 1))
                    .create("data")?
                    .write_raw(&[5])?;
                Ok(())
            },
            |file| {
                file.close()?;
                anyhow::bail!("simulated close failure")
            },
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("simulated close failure"));
        assert_eq!(dir.path().read_dir()?.count(), 0);
        Ok(())
    }
}

//! Packed two-dimensional numeric arrays as one named Arrow column.
//!
//! Axis 0 is the row number, axis 1 indexes a FixedSizeList. Each input
//! slice contains whole rows in C order, with little-endian elements.
//! Only the selected payload is transferred, without a container header.
//!
//! ```
//! use arrow_array::{RecordBatchReader, RecordBatchWriter};
//! use arrow_schema::DataType;
//! use transcolumn::matrix::{ByteOrder, Layout, Order, Reader, Writer};
//!
//! let layout = Layout::try_new(DataType::UInt8, [2, 3], Order::RowMajor, ByteOrder::Little)?;
//! let input = [1, 2, 3, 4, 5, 6];
//! let batches = Reader::try_new(&input[..], "values", layout.clone(), 1)?;
//! let mut bytes = Vec::new();
//! let mut out = Writer::try_new(&mut bytes, batches.schema(), "values", None)?;
//! assert_eq!(out.layout(), &layout);
//! for batch in batches {
//!     out.write(&batch?)?;
//! }
//! out.close()?;
//! assert_eq!(bytes, input);
//! # Ok::<_, anyhow::Error>(())
//! ```

use std::{
    fs::File,
    io::{Read, Write},
    ops::Range,
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, PrimitiveArray, RecordBatch, RecordBatchReader,
    RecordBatchWriter,
};
use arrow_buffer::MutableBuffer;
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use parquet::{
    arrow::{ArrowWriter, ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder},
    file::properties::{DEFAULT_MAX_ROW_GROUP_ROW_COUNT, WriterProperties},
};

const ROWS: &str = "transcolumn.matrix.rows";
const ORDER: &str = "transcolumn.matrix.order";
const BYTE_ORDER: &str = "transcolumn.matrix.byte_order";

/// Traversal of the source payload. Column-major input requires repacking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    RowMajor,
    ColumnMajor,
}

/// Byte order of each element in the source payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

/// A validated row-major, little-endian matrix with no padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    element: DataType,
    rows: usize,
    width: i32,
    row_bytes: usize,
}

impl Layout {
    /// Accept integer and floating-point Arrow primitives only. The width
    /// must fit FixedSizeList, including when there are no rows.
    pub fn try_new(
        element: DataType,
        [rows, width]: [usize; 2],
        order: Order,
        byte_order: ByteOrder,
    ) -> Result<Self> {
        ensure!(order == Order::RowMajor, "expected packed row-major matrix");
        ensure!(
            byte_order == ByteOrder::Little && cfg!(target_endian = "little"),
            "matrix requires little-endian elements and host"
        );
        ensure!(
            element.is_integer() || element.is_floating(),
            "unsupported matrix element type {element}"
        );
        let bytes = element.primitive_width().context("unknown element width")?;
        let row_bytes = width
            .checked_mul(bytes)
            .context("matrix row size overflow")?;
        let width = i32::try_from(width).context("matrix width exceeds FixedSizeList limit")?;
        i64::try_from(rows).context("matrix row count exceeds Arrow limit")?;
        rows.checked_mul(row_bytes)
            .context("matrix byte size overflow")?;
        Ok(Self {
            element,
            rows,
            width,
            row_bytes,
        })
    }

    pub fn element(&self) -> &DataType {
        &self.element
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.width as usize]
    }

    /// Byte offsets relative to the start of the selected array.
    pub fn byte_range(&self, first: usize, rows: usize) -> Result<Range<usize>> {
        let end = first
            .checked_add(rows)
            .context("matrix row offset overflow")?;
        ensure!(
            end <= self.rows,
            "matrix batch ends at row {end}, expected at most {}",
            self.rows
        );
        // The constructor checked the product for the entire matrix.
        Ok(first * self.row_bytes..end * self.row_bytes)
    }

    fn schema(&self, name: &str) -> SchemaRef {
        let item = Field::new_list_field(self.element.clone(), false);
        let ty = DataType::FixedSizeList(Arc::new(item), self.width);
        let field = Field::new(name, ty, false).with_metadata([
            (ROWS, self.rows.to_string()),
            (ORDER, "C".into()),
            (BYTE_ORDER, "little".into()),
        ]);
        Arc::new(Schema::new(vec![field]))
    }

    fn from_field(field: &Field, rows: Option<usize>) -> Result<Self> {
        let DataType::FixedSizeList(item, width) = field.data_type() else {
            bail!(
                "matrix column requires FixedSizeList with a declared width, got {}",
                field.data_type()
            );
        };
        ensure!(
            field.extension_type_name().is_none() && item.extension_type_name().is_none(),
            "unsupported matrix extension type"
        );
        for (key, expected) in [(ORDER, "C"), (BYTE_ORDER, "little")] {
            if let Some(value) = field.metadata().get(key) {
                ensure!(
                    value == expected,
                    "unsupported {key}={value:?}, expected {expected}"
                );
            }
        }
        let declared = field
            .metadata()
            .get(ROWS)
            .map(|s| s.parse::<usize>())
            .transpose()
            .context("invalid matrix row count")?;
        if let (Some(rows), Some(n)) = (rows, declared) {
            ensure!(rows == n, "expected {rows} matrix rows, field declares {n}");
        }
        let rows = rows
            .or(declared)
            .context("missing matrix row count, supply it explicitly")?;
        let width = usize::try_from(*width).context("negative matrix width")?;
        Self::try_new(
            item.data_type().clone(),
            [rows, width],
            Order::RowMajor,
            ByteOrder::Little,
        )
    }
}

/// Read exactly one packed payload, checking for trailing bytes at EOF.
/// Use a bounded reader for a range inside a larger container.
pub struct Reader<R> {
    input: R,
    schema: SchemaRef,
    layout: Layout,
    batch_rows: usize,
    row: usize,
    finished: bool,
}

impl<R: Read> Reader<R> {
    /// Each batch has at most `batch_rows` complete rows, including when
    /// the width is zero. Input is consumed only on demand.
    pub fn try_new(input: R, column: &str, layout: Layout, batch_rows: usize) -> Result<Self> {
        ensure!(batch_rows > 0, "matrix batch size must be positive");
        Ok(Self {
            input,
            schema: layout.schema(column),
            layout,
            batch_rows,
            row: 0,
            finished: false,
        })
    }

    #[cfg(feature = "hdf5")]
    pub(crate) fn with_metadata(mut self, key: &str, value: String) -> Self {
        let mut field = self.schema.field(0).clone();
        field.metadata_mut().insert(key.to_owned(), value);
        self.schema = Arc::new(Schema::new(vec![field]));
        self
    }

    /// Write this single validated column as Parquet LIST with the embedded
    /// Arrow schema preserving its width and field metadata. The general
    /// flat Parquet writer does not accept nested columns. Start with a
    /// fresh reader so that the declared shape describes the entire file.
    pub fn write_parquet(self, output: impl AsRef<Path>) -> Result<()> {
        ensure!(
            self.row == 0 && !self.finished,
            "matrix reader already consumed"
        );
        // Bound buffered row groups even for wide matrices.
        let limit = self.batch_rows.min(DEFAULT_MAX_ROW_GROUP_ROW_COUNT);
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(limit))
            .build();
        crate::arrow_stream::write_file(self, output, |file, schema| {
            Ok(ArrowWriter::try_new(file, schema, Some(props))?)
        })
    }

    fn batch(&mut self) -> Result<Option<RecordBatch>> {
        let rows = self.batch_rows.min(self.layout.rows - self.row);
        if rows == 0 {
            ensure!(self.input.read(&mut [0])? == 0, "trailing matrix bytes");
            return Ok(None);
        }
        let range = self.layout.byte_range(self.row, rows)?;
        let mut bytes = MutableBuffer::try_from_len_zeroed(range.len())?;
        self.input
            .read_exact(bytes.as_slice_mut())
            .with_context(|| format!("reading matrix bytes {range:?}"))?;
        // The buffer is aligned and sized for an exact number of elements.
        macro_rules! array {
            ($t:ty) => {
                Arc::new(PrimitiveArray::<$t>::new(bytes.into(), None))
            };
        }
        let values: ArrayRef = arrow_array::downcast_primitive!(
            self.layout.element() => (array), _ => unreachable!()
        );
        let DataType::FixedSizeList(item, width) = self.schema.field(0).data_type() else {
            unreachable!()
        };
        let lists =
            FixedSizeListArray::try_new_with_length(item.clone(), *width, values, None, rows)?;
        self.row += rows;
        Ok(Some(RecordBatch::try_new(
            self.schema.clone(),
            vec![Arc::new(lists)],
        )?))
    }
}

fn into_arrow<T>(result: Result<T>) -> Result<T, ArrowError> {
    result.map_err(|e| ArrowError::ExternalError(e.into_boxed_dyn_error()))
}

impl<R: Read> Iterator for Reader<R> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let result = self.batch();
        self.finished = !matches!(result, Ok(Some(_)));
        result.transpose().map(into_arrow)
    }
}

impl<R: Read> RecordBatchReader for Reader<R> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Extract a named column as a packed payload. Call [`RecordBatchWriter::close`]
/// to verify the final row count. Use [`crate::arrow_stream::write_file`] to
/// stage file output until all batches have been validated.
pub struct Writer<W> {
    output: W,
    schema: SchemaRef,
    index: usize,
    layout: Layout,
    row: usize,
}

pub(crate) fn column_index(schema: &Schema, column: &str) -> Result<usize> {
    let mut matches = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| f.name() == column);
    let (index, _) = matches
        .next()
        .with_context(|| format!("missing matrix column {column:?}"))?;
    ensure!(
        matches.next().is_none(),
        "ambiguous matrix column {column:?}"
    );
    Ok(index)
}

/// Project one matrix and check the declared row count before creating a container.
pub(crate) fn open_parquet(
    input: &Path,
    column: &str,
    batch_rows: usize,
) -> Result<(impl RecordBatchReader + use<>, usize)> {
    ensure!(batch_rows > 0, "matrix batch size must be positive");
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
    let index = column_index(builder.schema(), column)?;
    let projection = ProjectionMask::roots(builder.parquet_schema(), [index]);
    let rows = usize::try_from(builder.metadata().file_metadata().num_rows())?;
    let groups = builder
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0usize, |n, group| {
            n.checked_add(usize::try_from(group.num_rows()).ok()?)
        });
    ensure!(groups == Some(rows), "invalid Parquet row count");
    let source = builder
        .with_projection(projection)
        .with_batch_size(batch_rows)
        .build()?;
    Ok((source, rows))
}

impl<W: Write> Writer<W> {
    /// Select exactly one matching column. Supply `rows` when the field
    /// lacks `transcolumn.matrix.rows`. A conflicting declaration is an error.
    pub fn try_new(
        output: W,
        schema: SchemaRef,
        column: &str,
        rows: Option<usize>,
    ) -> Result<Self> {
        Self::try_open(schema, column, rows, |_| Ok(output))
    }

    /// Allow a container to write its header using the validated layout.
    pub(crate) fn try_open(
        schema: SchemaRef,
        column: &str,
        rows: Option<usize>,
        open: impl FnOnce(&Layout) -> Result<W>,
    ) -> Result<Self> {
        let index = column_index(&schema, column)?;
        let layout = Layout::from_field(schema.field(index), rows)?;
        let output = open(&layout)?;
        Ok(Self {
            output,
            schema,
            index,
            layout,
            row: 0,
        })
    }

    /// Shape and element type are known before consuming the first batch.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    fn batch(&mut self, batch: &RecordBatch) -> Result<()> {
        ensure!(
            batch.schema_ref().fields() == self.schema.fields(),
            "matrix schema changed"
        );
        let range = self.layout.byte_range(self.row, batch.num_rows())?;
        let array = batch.column(self.index);
        ensure!(
            array.data_type() == self.schema.field(self.index).data_type(),
            "matrix column type changed"
        );
        let lists = array
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .context("expected FixedSizeList array")?;
        let values = lists.values();
        ensure!(lists.null_count() == 0, "NULL matrix row");
        ensure!(values.null_count() == 0, "NULL matrix element");
        // FixedSizeList slices its child too. Respect the primitive
        // array's logical slice, never the whole backing allocation.
        arrow_array::downcast_primitive_array!(values => {
            let bytes = values.values().inner();
            ensure!(bytes.len() == range.len(), "matrix batch byte length mismatch");
            self.output.write_all(bytes)?;
        }
            _ => bail!("expected numeric matrix elements")
        );
        self.row += batch.num_rows();
        Ok(())
    }
}

impl<W: Write> RecordBatchWriter for Writer<W> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        into_arrow(self.batch(batch))
    }

    fn close(mut self) -> Result<(), ArrowError> {
        if self.row != self.layout.rows {
            return Err(ArrowError::InvalidArgumentError(format!(
                "expected {} matrix rows, got {}",
                self.layout.rows, self.row
            )));
        }
        Ok(self.output.flush()?)
    }
}

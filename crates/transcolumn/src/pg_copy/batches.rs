use super::{CopyEvent, read_binary_copy};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchOptions,
    builder::{ArrayBuilder, BooleanBuilder, FixedSizeBinaryBuilder, Int32Builder, Int64Builder},
};
use arrow_schema::{DataType, Field, SchemaRef, extension::Uuid};
use std::io::Read;

/// Decode a PostgreSQL binary COPY export into Arrow batches of at most `batch_size` rows.
///
/// Supply the COPY columns in wire order as Int32 (INTEGER), Int64 (BIGINT),
/// Boolean (BOOLEAN) or FixedSizeBinary(16) (UUID, optionally marked arrow.uuid).
/// The schema, including nullability, is preserved. Legacy rows with OIDs are rejected.
///
/// Returns the total row count. No empty batches are emitted. As with [`read_binary_copy`],
/// a later error may follow successful callbacks. Publish output only after success.
pub fn read_binary_copy_batches(
    input: impl Read,
    schema: SchemaRef,
    batch_size: usize,
    mut emit: impl FnMut(RecordBatch) -> Result<()>,
) -> Result<u64> {
    ensure!(batch_size > 0, "COPY batch size must be positive");
    let mut columns = schema
        .fields()
        .iter()
        .map(|field| Column::new(field).with_context(|| format!("COPY column {}", field.name())))
        .collect::<Result<Vec<_>>>()?;
    let mut rows = 0;
    let total = read_binary_copy(input, schema.fields(), |event| {
        match event {
            CopyEvent::Field {
                index,
                column,
                data,
                remaining,
            } => {
                // Every supported value fits in one chunk. Reject oversized fields immediately.
                ensure!(remaining == 0, "oversized fixed-width COPY field");
                ensure!(
                    data.is_some() || column.is_nullable(),
                    "NULL in non-nullable column"
                );
                columns[index].append(data)?;
            }
            CopyEvent::RowEnd { oid } => {
                ensure!(oid.is_none(), "COPY batches do not support legacy OIDs");
                rows += 1;
                if rows == batch_size {
                    emit(finish_batch(&schema, &mut columns, rows)?)?;
                    rows = 0;
                }
            }
        }
        Ok(())
    })?;
    if rows != 0 {
        emit(finish_batch(&schema, &mut columns, rows)?)?;
    }
    Ok(total)
}

fn finish_batch(schema: &SchemaRef, columns: &mut [Column], rows: usize) -> Result<RecordBatch> {
    let arrays = columns.iter_mut().map(Column::finish).collect();
    // Explicit row count also preserves COPY rows with no columns.
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        arrays,
        &options,
    )?)
}

enum Column {
    Integer(Int32Builder),
    Bigint(Int64Builder),
    Boolean(BooleanBuilder),
    Uuid(FixedSizeBinaryBuilder),
}

impl Column {
    fn new(field: &Field) -> Result<Self> {
        if field.extension_type_name().is_some() {
            field.try_extension_type::<Uuid>()?;
        }
        // Grow with actual rows, even if the caller sets a very large batch limit.
        Ok(match field.data_type() {
            DataType::Int32 => Self::Integer(Int32Builder::with_capacity(0)),
            DataType::Int64 => Self::Bigint(Int64Builder::with_capacity(0)),
            DataType::Boolean => Self::Boolean(BooleanBuilder::with_capacity(0)),
            DataType::FixedSizeBinary(16) => {
                Self::Uuid(FixedSizeBinaryBuilder::with_capacity(0, 16))
            }
            ty => bail!("unsupported COPY type {ty}"),
        })
    }

    fn append(&mut self, data: Option<&[u8]>) -> Result<()> {
        match (self, data) {
            (Self::Integer(b), None) => b.append_null(),
            (Self::Bigint(b), None) => b.append_null(),
            (Self::Boolean(b), None) => b.append_null(),
            (Self::Uuid(b), None) => b.append_null(),
            (Self::Integer(b), Some(bytes)) => {
                b.append_value(i32::from_be_bytes(
                    bytes.try_into().context("expected 4-byte INTEGER")?,
                ));
            }
            (Self::Bigint(b), Some(bytes)) => {
                b.append_value(i64::from_be_bytes(
                    bytes.try_into().context("expected 8-byte BIGINT")?,
                ));
            }
            (Self::Boolean(b), Some([0])) => b.append_value(false),
            (Self::Boolean(b), Some([1])) => b.append_value(true),
            (Self::Boolean(_), Some(_)) => bail!("expected one BOOLEAN byte, 0 or 1"),
            (Self::Uuid(b), Some(bytes)) => {
                b.append_value(bytes).context("expected 16-byte UUID")?
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Integer(b) => ArrayBuilder::finish(b),
            Self::Bigint(b) => ArrayBuilder::finish(b),
            Self::Boolean(b) => ArrayBuilder::finish(b),
            Self::Uuid(b) => ArrayBuilder::finish(b),
        }
    }
}

use super::{CopyEvent, read_binary_copy};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchOptions, StringArray,
    builder::{
        ArrayBuilder, BinaryBuilder, BooleanBuilder, FixedSizeBinaryBuilder, Int32Builder,
        Int64Builder, TimestampMicrosecondBuilder,
    },
};
use arrow_schema::{DataType, Field, SchemaRef, TimeUnit, extension::Uuid};
use std::{
    io::{Read, Write},
    sync::Arc,
};

/// Decode a PostgreSQL binary COPY export into Arrow batches of at most `batch_size` rows.
///
/// Supply the COPY columns in wire order as Int32 (INTEGER), Int64 (BIGINT),
/// Boolean (BOOLEAN), FixedSizeBinary(16) (UUID, optionally marked arrow.uuid),
/// Utf8 (TEXT in UTF-8), Binary (BYTEA) or microsecond timestamps without a
/// timezone (TIMESTAMP) or with UTC (TIMESTAMPTZ). Timestamps retain their
/// precision. Infinities and values outside the PostgreSQL or Arrow range fail.
/// Each variable-width column must fit within i32::MAX bytes of values per batch.
/// The schema, including nullability, is preserved. Legacy rows with OIDs are rejected.
///
/// Returns the total row count. No empty batches are emitted. As with [`read_binary_copy`],
/// a later error may follow successful callbacks. Publish output only after success.
pub fn read_binary_copy_batches(
    input: impl Read,
    schema: SchemaRef,
    batch_size: usize,
    emit: impl FnMut(RecordBatch) -> Result<()>,
) -> Result<u64> {
    read_batches(input, schema, batch_size, usize::MAX, emit)
}

pub(super) fn read_batches(
    input: impl Read,
    schema: SchemaRef,
    batch_size: usize,
    target_bytes: usize,
    mut emit: impl FnMut(RecordBatch) -> Result<()>,
) -> Result<u64> {
    ensure!(batch_size > 0, "COPY batch size must be positive");
    let mut columns = schema
        .fields()
        .iter()
        .map(|field| Column::new(field).with_context(|| format!("COPY column {}", field.name())))
        .collect::<Result<Vec<_>>>()?;
    let mut rows = 0;
    let mut bytes = 0usize;
    let total = read_binary_copy(input, schema.fields(), |event| {
        match event {
            CopyEvent::Field {
                index,
                column,
                data,
                remaining,
            } => {
                ensure!(
                    data.is_some() || column.is_nullable(),
                    "NULL in non-nullable column"
                );
                columns[index].append(data, remaining)?;
                // Account for payload chunks and one length word per field, including NULL.
                bytes = bytes.saturating_add(data.map_or(0, <[u8]>::len));
                if remaining == 0 {
                    bytes = bytes.saturating_add(4);
                }
            }
            CopyEvent::RowEnd { oid } => {
                ensure!(oid.is_none(), "COPY batches do not support legacy OIDs");
                rows += 1;
                if rows == batch_size || bytes >= target_bytes {
                    emit(finish_batch(&schema, &mut columns, rows)?)?;
                    rows = 0;
                    bytes = 0;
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
    let arrays = columns
        .iter_mut()
        .enumerate()
        .map(|(index, column)| {
            column.finish().with_context(|| {
                format!("COPY column {} ({})", index + 1, schema.field(index).name())
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // Explicit row count also preserves COPY rows with no columns.
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        arrays,
        &options,
    )?)
}

fn timestamp_micros(bytes: &[u8]) -> Result<i64> {
    // PostgreSQL src/include/datatype/timestamp.h, IS_VALID_TIMESTAMP.
    const MIN_TIMESTAMP: i64 = -211_813_488_000_000_000;
    const END_TIMESTAMP: i64 = 9_223_371_331_200_000_000;
    const PG_EPOCH_UNIX_MICROS: i64 = 946_684_800_000_000;

    let micros = i64::from_be_bytes(
        bytes
            .try_into()
            .context("expected 8-byte TIMESTAMP or TIMESTAMPTZ")?,
    );
    match micros {
        i64::MIN => bail!("unsupported PostgreSQL timestamp -infinity"),
        i64::MAX => bail!("unsupported PostgreSQL timestamp infinity"),
        MIN_TIMESTAMP..END_TIMESTAMP => {
            // Both wire types count microseconds since 2000-01-01. TIMESTAMPTZ
            // is already UTC and TIMESTAMP must not receive any zone offset.
            micros
                .checked_add(PG_EPOCH_UNIX_MICROS)
                .context("timestamp overflows Arrow Unix microseconds")
        }
        _ => bail!("timestamp outside PostgreSQL range"),
    }
}

enum Column {
    Integer(Int32Builder),
    Bigint(Int64Builder),
    Timestamp(TimestampMicrosecondBuilder),
    Boolean(BooleanBuilder),
    Uuid(FixedSizeBinaryBuilder),
    Text(BinaryBuilder),
    Bytea(BinaryBuilder),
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
            DataType::Timestamp(TimeUnit::Microsecond, zone)
                if matches!(zone.as_deref(), None | Some("UTC")) =>
            {
                Self::Timestamp(
                    TimestampMicrosecondBuilder::with_capacity(0).with_timezone_opt(zone.clone()),
                )
            }
            DataType::Boolean => Self::Boolean(BooleanBuilder::with_capacity(0)),
            DataType::FixedSizeBinary(16) => {
                Self::Uuid(FixedSizeBinaryBuilder::with_capacity(0, 16))
            }
            DataType::Utf8 => Self::Text(BinaryBuilder::with_capacity(0, 0)),
            DataType::Binary => Self::Bytea(BinaryBuilder::with_capacity(0, 0)),
            ty => bail!("unsupported COPY type {ty}"),
        })
    }

    fn append(&mut self, data: Option<&[u8]>, remaining: usize) -> Result<()> {
        match (self, data) {
            (Self::Text(b) | Self::Bytea(b), None) => b.append_null(),
            (Self::Text(b) | Self::Bytea(b), Some(bytes)) => {
                // The chunk and remainder partition a non-negative i32 wire length.
                // Check the final offset before growing the buffer, even on the first chunk.
                ensure!(
                    bytes.len() + remaining <= i32::MAX as usize - b.values_slice().len(),
                    "COPY column exceeds Arrow's i32 offset limit, reduce the batch size"
                );
                if remaining == 0 {
                    // Only the final chunk commits an offset and validity bit, even if empty.
                    b.append_value(bytes);
                } else {
                    b.write_all(bytes)?;
                }
            }
            _ if remaining != 0 => bail!("oversized fixed-width COPY field"),
            (Self::Integer(b), None) => b.append_null(),
            (Self::Bigint(b), None) => b.append_null(),
            (Self::Timestamp(b), None) => b.append_null(),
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
            (Self::Timestamp(b), Some(bytes)) => b.append_value(timestamp_micros(bytes)?),
            (Self::Boolean(b), Some([0])) => b.append_value(false),
            (Self::Boolean(b), Some([1])) => b.append_value(true),
            (Self::Boolean(_), Some(_)) => bail!("expected one BOOLEAN byte, 0 or 1"),
            (Self::Uuid(b), Some(bytes)) => {
                b.append_value(bytes).context("expected 16-byte UUID")?
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<ArrayRef> {
        Ok(match self {
            Self::Integer(b) => ArrayBuilder::finish(b),
            Self::Bigint(b) => ArrayBuilder::finish(b),
            Self::Timestamp(b) => ArrayBuilder::finish(b),
            Self::Boolean(b) => ArrayBuilder::finish(b),
            Self::Uuid(b) => ArrayBuilder::finish(b),
            Self::Bytea(b) => ArrayBuilder::finish(b),
            // Reuse the buffers and validate UTF-8 and character boundaries at
            // field offsets. A code point may span chunks, but never two rows.
            Self::Text(b) => Arc::new(StringArray::try_from_binary(b.finish())?),
        })
    }
}

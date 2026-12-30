use super::{CopyEvent, CopyRows, network};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchOptions, RecordBatchReader, StringArray,
    builder::{
        ArrayBuilder, BinaryBuilder, BooleanBuilder, Decimal128Builder, FixedSizeBinaryBuilder,
        Int32Builder, Int64Builder, StructBuilder, TimestampMicrosecondBuilder,
    },
};
use arrow_schema::{ArrowError, DataType, Field, SchemaRef, TimeUnit, extension::Uuid};
use std::{
    io::{Read, Write},
    sync::Arc,
};

/// Decode a PostgreSQL binary COPY export into Arrow batches of at most `batch_size` rows.
///
/// Supply the COPY columns in wire order as Int32 (INTEGER), Int64 (BIGINT),
/// Boolean (BOOLEAN), FixedSizeBinary(16) (UUID, optionally marked arrow.uuid),
/// Utf8 (TEXT in UTF-8), Binary (BYTEA), Decimal128 (NUMERIC) or microsecond timestamps without a
/// timezone (TIMESTAMP) or with UTC (TIMESTAMPTZ). Use [`super::inet_field`] and
/// [`super::macaddr_field`] for network columns. Timestamps retain their
/// precision. Infinities and values outside the PostgreSQL or Arrow range fail.
/// NUMERIC requires precision 1..=38 and scale 0..=precision. NaN, infinities
/// and values that would require rounding or exceed the precision are rejected.
/// Each variable-width column must fit within i32::MAX bytes of values per batch.
/// The schema, including nullability, is preserved. Legacy rows with OIDs are rejected.
///
/// Returns the total row count. No empty batches are emitted. As with [`super::read_binary_copy`],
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
    let mut batches = CopyBatches::new(input, schema, batch_size, target_bytes)?;
    while let Some(batch) = batches.next_batch()? {
        emit(batch)?;
    }
    Ok(batches.rows.count)
}

// Finish a batch at a row boundary, even when a single row exceeds the target.
pub(super) const BATCH_BYTES: usize = 8 << 20;

/// Expose [`read_binary_copy_batches`] as a pull-based Arrow source.
///
/// The external schema and batch size are checked without reading the input.
/// Each call to `next` reads at most `batch_size` rows, also ending a batch
/// after the row that reaches 8 MiB of field lengths and payloads. Consume
/// the reader to completion to check the trailer and EOF. Errors are terminal.
pub fn binary_copy_reader(
    input: impl Read,
    schema: SchemaRef,
    batch_size: usize,
) -> Result<impl RecordBatchReader> {
    let mut batches = CopyBatches::new(input, schema.clone(), batch_size, BATCH_BYTES)?;
    let stream = std::iter::from_fn(move || {
        batches.next_batch().transpose().map(|result| {
            result.map_err(|err| ArrowError::ExternalError(err.into_boxed_dyn_error()))
        })
    });
    Ok(RecordBatchIterator::new(stream, schema))
}

struct CopyBatches<R> {
    rows: CopyRows<R>,
    schema: SchemaRef,
    columns: Vec<Column>,
    batch_size: usize,
    target_bytes: usize,
    done: bool,
}

impl<R: Read> CopyBatches<R> {
    fn new(input: R, schema: SchemaRef, batch_size: usize, target_bytes: usize) -> Result<Self> {
        ensure!(batch_size > 0, "COPY batch size must be positive");
        let rows = CopyRows::new(input, schema.fields().len())?;
        let columns = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                Column::new(field)
                    .with_context(|| format!("COPY column {} ({})", index + 1, field.name()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rows,
            schema,
            columns,
            batch_size,
            target_bytes,
            done: false,
        })
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.done {
            return Ok(None);
        }
        // Only resume after a full, successfully decoded batch. A short batch
        // means we already consumed the trailer. Never retry after an error.
        self.done = true;
        let mut rows = 0;
        let mut bytes = 0usize;
        while self.rows.read_row(self.schema.fields(), |event| {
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
                    self.columns[index].append(data, remaining)?;
                    // Account for payload chunks and one length word per field, including NULL.
                    bytes = bytes.saturating_add(data.map_or(0, <[u8]>::len));
                    if remaining == 0 {
                        bytes = bytes.saturating_add(4);
                    }
                }
                CopyEvent::RowEnd { oid } => {
                    ensure!(oid.is_none(), "COPY batches do not support legacy OIDs");
                }
            }
            Ok(())
        })? {
            rows += 1;
            if rows == self.batch_size || bytes >= self.target_bytes {
                let batch = finish_batch(&self.schema, &mut self.columns, rows)?;
                self.done = false;
                return Ok(Some(batch));
            }
        }
        if rows == 0 {
            return Ok(None);
        }
        Ok(Some(finish_batch(&self.schema, &mut self.columns, rows)?))
    }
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

// PostgreSQL numeric_send writes a four-word header followed by big-endian
// base-10000 digits. Return the exact integer coefficient at the target scale.
fn numeric(bytes: &[u8], scale: i8, limit: i128) -> Result<i128> {
    let (header, digits) = bytes
        .split_first_chunk::<8>()
        .context("short NUMERIC header")?;
    let count = u16::from_be_bytes([header[0], header[1]]);
    let weight = i16::from_be_bytes([header[2], header[3]]);
    let sign = u16::from_be_bytes([header[4], header[5]]);
    let dscale = u16::from_be_bytes([header[6], header[7]]);
    ensure!(
        digits.len() == 2 * usize::from(count),
        "invalid NUMERIC length"
    );
    ensure!(dscale <= 0x3fff, "invalid NUMERIC dscale");
    let negative = match sign {
        0x0000 => false,
        0x4000 => true,
        0xc000 => bail!("Decimal128 cannot represent NUMERIC NaN"),
        0xd000 => bail!("Decimal128 cannot represent NUMERIC Infinity"),
        0xf000 => bail!("Decimal128 cannot represent NUMERIC -Infinity"),
        _ => bail!("invalid NUMERIC sign"),
    };

    let mut value = 0i128;
    for (index, &pair) in digits.as_chunks::<2>().0.iter().enumerate() {
        let mut digit = u16::from_be_bytes(pair);
        ensure!(digit < 10_000, "invalid NUMERIC digit");
        if digit == 0 {
            continue;
        }
        // Group i contributes digit * 10^(4 * (weight - i)). Remove padding
        // before scaling so even a 38-digit value never needs a wider temporary.
        let mut power = 4 * (i32::from(weight) - index as i32);
        while digit.is_multiple_of(10) {
            digit /= 10;
            power += 1;
        }
        ensure!(
            power >= -i32::from(dscale),
            "NUMERIC digits exceed wire dscale"
        );
        let Ok(shift) = u32::try_from(power + i32::from(scale)) else {
            bail!("NUMERIC would lose precision at scale {scale}");
        };
        value = 10i128
            .checked_pow(shift)
            .and_then(|factor| factor.checked_mul(i128::from(digit)))
            .and_then(|part| value.checked_add(part))
            .filter(|&n| n < limit)
            .context("NUMERIC exceeds Decimal128 precision")?;
    }
    Ok(if negative { -value } else { value })
}

fn append_binary(b: &mut BinaryBuilder, bytes: &[u8], remaining: usize) -> Result<()> {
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
    Ok(())
}

enum Column {
    Integer(Int32Builder),
    Bigint(Int64Builder),
    Numeric {
        builder: Decimal128Builder,
        scale: i8,
        limit: i128,
    },
    Timestamp(TimestampMicrosecondBuilder),
    Boolean(BooleanBuilder),
    Uuid(FixedSizeBinaryBuilder),
    Inet(StructBuilder),
    Macaddr(FixedSizeBinaryBuilder),
    Text(BinaryBuilder),
    Bytea(BinaryBuilder),
}

impl Column {
    fn new(field: &Field) -> Result<Self> {
        match field.extension_type_name() {
            Some(name @ (network::INET | network::MACADDR)) => {
                ensure!(
                    field.extension_type_metadata().is_none_or(str::is_empty),
                    "unexpected network extension metadata"
                );
                if name == network::INET {
                    return Ok(Self::Inet(network::inet_builder(field)?));
                }
                ensure!(
                    field.data_type() == &DataType::FixedSizeBinary(6),
                    "invalid MACADDR storage type"
                );
                return Ok(Self::Macaddr(FixedSizeBinaryBuilder::with_capacity(0, 6)));
            }
            Some(_) => {
                field.try_extension_type::<Uuid>()?;
            }
            None => {}
        }
        // Grow with actual rows, even if the caller sets a very large batch limit.
        Ok(match field.data_type() {
            DataType::Int32 => Self::Integer(Int32Builder::with_capacity(0)),
            DataType::Int64 => Self::Bigint(Int64Builder::with_capacity(0)),
            DataType::Decimal128(precision, scale) => {
                ensure!(*scale >= 0, "negative NUMERIC scale is not supported");
                let builder = Decimal128Builder::with_capacity(0)
                    .with_precision_and_scale(*precision, *scale)?;
                Self::Numeric {
                    builder,
                    scale: *scale,
                    limit: 10i128.pow(u32::from(*precision)),
                }
            }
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
                append_binary(b, bytes, remaining)?;
            }
            (
                Self::Numeric {
                    builder,
                    scale,
                    limit,
                },
                Some(bytes),
            ) => {
                // PostgreSQL strips leading and trailing zero groups. At most
                // eleven groups can intersect a Decimal128's 38 digits.
                ensure!(remaining == 0, "NUMERIC too large for Decimal128");
                builder.append_value(numeric(bytes, *scale, *limit)?);
            }
            _ if remaining != 0 => bail!("oversized COPY field length"),
            (Self::Inet(b), data) => network::append_inet(b, data)?,
            (Self::Macaddr(b), Some(bytes)) => b
                .append_value(bytes)
                .context("invalid MACADDR length, expected 6 bytes")?,
            (Self::Integer(b), None) => b.append_null(),
            (Self::Bigint(b), None) => b.append_null(),
            (Self::Numeric { builder, .. }, None) => builder.append_null(),
            (Self::Timestamp(b), None) => b.append_null(),
            (Self::Boolean(b), None) => b.append_null(),
            (Self::Uuid(b) | Self::Macaddr(b), None) => b.append_null(),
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
            Self::Numeric { builder, .. } => ArrayBuilder::finish(builder),
            Self::Timestamp(b) => ArrayBuilder::finish(b),
            Self::Boolean(b) => ArrayBuilder::finish(b),
            Self::Uuid(b) | Self::Macaddr(b) => ArrayBuilder::finish(b),
            Self::Inet(b) => ArrayBuilder::finish(b),
            Self::Bytea(b) => ArrayBuilder::finish(b),
            // Reuse the buffers and validate UTF-8 and character boundaries at
            // field offsets. A code point may span chunks, but never two rows.
            Self::Text(b) => Arc::new(StringArray::try_from_binary(b.finish())?),
        })
    }
}

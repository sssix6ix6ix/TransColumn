use std::{collections::HashSet, io::Write};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{Array, RecordBatch, cast::AsArray};
use arrow_schema::{DataType, Schema};

fn native_type(ty: &DataType) -> Result<&'static str> {
    Ok(match ty {
        DataType::Int8 => "Int8",
        DataType::Int16 => "Int16",
        DataType::Int32 => "Int32",
        DataType::Int64 => "Int64",
        DataType::UInt8 => "UInt8",
        DataType::UInt16 => "UInt16",
        DataType::UInt32 => "UInt32",
        DataType::UInt64 => "UInt64",
        DataType::Float32 => "Float32",
        DataType::Float64 => "Float64",
        DataType::Binary => "String",
        _ => bail!("unsupported Arrow type {ty} for ClickHouse Native"),
    })
}

pub(crate) fn check_schema(schema: &Schema) -> Result<()> {
    ensure!(
        !schema.fields().is_empty(),
        "expected at least one Native column"
    );
    ensure!(
        schema.metadata().is_empty(),
        "Native cannot preserve schema metadata"
    );
    let mut names = HashSet::new();
    for field in schema.fields() {
        let name = field.name();
        ensure!(names.insert(name), "duplicate Native column {name:?}");
        ensure!(
            field.metadata().is_empty(),
            "Native cannot preserve field metadata for {name:?}"
        );
        native_type(field.data_type()).with_context(|| format!("Native column {name:?}"))?;
    }
    Ok(())
}

/// Write one uncompressed FORMAT Native block (revision 0, textual types).
///
/// Accepts signed and unsigned 8/16/32/64-bit integers, Float32, Float64 and
/// Binary (ClickHouse String), including nullable fields. The schema must have
/// unique names, at least one field and no metadata. No terminator is needed.
/// On I/O failure the caller must discard the partial stream.
pub fn write_block(out: &mut impl Write, batch: &RecordBatch) -> Result<()> {
    check_schema(batch.schema_ref())?;
    encode(out, batch)
}

#[cfg(feature = "ipc")]
pub(crate) fn write(
    reader: Box<dyn arrow_array::RecordBatchReader>,
    file: &mut std::fs::File,
) -> Result<()> {
    let schema = reader.schema();
    let mut out = std::io::BufWriter::new(file);
    let mut wrote = false;
    for (index, batch) in reader.enumerate() {
        let batch = batch.with_context(|| format!("reading Arrow batch {index}"))?;
        ensure!(
            batch.schema_ref() == &schema,
            "schema changed in Arrow batch {index}"
        );
        encode(&mut out, &batch).with_context(|| format!("writing Native block {index}"))?;
        wrote = true;
    }
    if !wrote {
        encode(&mut out, &RecordBatch::new_empty(schema))?;
    }
    Ok(out.flush()?)
}

fn encode(out: &mut impl Write, batch: &RecordBatch) -> Result<()> {
    size(out, batch.num_columns())?;
    size(out, batch.num_rows())?;
    for (field, column) in batch.schema_ref().fields().iter().zip(batch.columns()) {
        bytes(out, field.name().as_bytes())?;
        let ty = native_type(field.data_type())?;
        if field.is_nullable() {
            bytes(out, format!("Nullable({ty})").as_bytes())?;
            for row in 0..column.len() {
                out.write_all(&[u8::from(column.is_null(row))])?;
            }
        } else {
            ensure!(
                column.null_count() == 0,
                "NULL in required Native column {}",
                field.name()
            );
            bytes(out, ty.as_bytes())?;
        }
        if column.data_type() == &DataType::Binary {
            for value in column.as_binary::<i32>() {
                bytes(out, value.unwrap_or_default())?;
            }
        } else {
            let values = arrow_array::downcast_primitive_array! {
                column => { column.values().inner().as_slice() }
                _ => bail!("expected a Native numeric column"),
            };
            numeric(out, column.as_ref(), values)?;
        }
    }
    Ok(())
}

fn numeric(out: &mut impl Write, column: &dyn Array, values: &[u8]) -> Result<()> {
    if cfg!(target_endian = "little") && column.null_count() == 0 {
        return Ok(out.write_all(values)?);
    }
    // Do not expose arbitrary bytes behind NULLs. A physical slot is mandatory.
    let width = column
        .data_type()
        .primitive_width()
        .context("expected primitive type")?;
    for (i, value) in values.chunks_exact(width).enumerate() {
        let mut slot = [0; 8];
        if column.is_valid(i) {
            slot[..width].copy_from_slice(value);
            if cfg!(target_endian = "big") {
                slot[..width].reverse();
            }
        }
        out.write_all(&slot[..width])?;
    }
    Ok(())
}

fn bytes(out: &mut impl Write, value: &[u8]) -> Result<()> {
    size(out, value.len())?;
    Ok(out.write_all(value)?)
}

fn size(out: &mut impl Write, mut value: usize) -> Result<()> {
    ensure!(value as u64 <= i64::MAX as u64, "oversized Native VarUInt");
    while value >= 128 {
        out.write_all(&[value as u8 | 0x80])?;
        value >>= 7;
    }
    Ok(out.write_all(&[value as u8])?)
}

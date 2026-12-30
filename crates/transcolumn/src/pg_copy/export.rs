use std::{
    collections::HashSet,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    Array, RecordBatch, RecordBatchReader, RecordBatchWriter,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use arrow_schema::{ArrowError, DataType, Schema, extension::Uuid};

use super::SIGNATURE;

/// PostgreSQL target type for a column of [`write_binary_copy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CopyType {
    /// INTEGER from Arrow Int32.
    Integer,
    /// BIGINT from Arrow Int64.
    Bigint,
    /// BOOLEAN from Arrow Boolean.
    Boolean,
    /// UUID from FixedSizeBinary(16) in network order, optionally marked arrow.uuid.
    Uuid,
    /// TEXT from Arrow Utf8, excluding NUL.
    Text,
    /// BYTEA from Arrow Binary.
    Bytea,
}

impl CopyType {
    fn arrow_type(self) -> DataType {
        match self {
            Self::Integer => DataType::Int32,
            Self::Bigint => DataType::Int64,
            Self::Boolean => DataType::Boolean,
            Self::Uuid => DataType::FixedSizeBinary(16),
            Self::Text => DataType::Utf8,
            Self::Bytea => DataType::Binary,
        }
    }
}

/// Stream Arrow batches into a new file for PostgreSQL COPY FROM STDIN (FORMAT BINARY).
///
/// Supply the target names and types in COPY order. Names must be unique and
/// match the source fields in order, with the exact [`CopyType`] mappings.
/// The wire format carries neither names nor types. Use the same column list
/// on import and UTF-8 client encoding for TEXT. NULLs are preserved.
///
/// Even an empty stream has a header and trailer. Only a complete, flushed
/// file is published and an existing destination is never replaced.
pub fn write_binary_copy(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    columns: &[(&str, CopyType)],
) -> Result<()> {
    crate::arrow_stream::write_file(source, output, |file, schema| {
        let width = check_columns(&schema, columns)?;
        let mut out = BufWriter::new(file);
        out.write_all(SIGNATURE)?;
        out.write_all(&[0; 8])?; // No flags or header extension.
        Ok(CopyWriter { out, width })
    })
}

fn check_columns(schema: &Schema, columns: &[(&str, CopyType)]) -> Result<i16> {
    let width = i16::try_from(columns.len()).context("too many columns for binary COPY")?;
    ensure!(
        columns.len() == schema.fields().len(),
        "expected {} COPY columns, got {} Arrow fields",
        columns.len(),
        schema.fields().len()
    );
    let mut names = HashSet::new();
    for (i, (&(name, ty), field)) in columns.iter().zip(schema.fields()).enumerate() {
        let position = i + 1;
        ensure!(
            !name.is_empty() && !name.contains('\0'),
            "invalid COPY column name at {position}"
        );
        ensure!(names.insert(name), "duplicate COPY column {name:?}");
        ensure!(
            name == field.name() && &ty.arrow_type() == field.data_type(),
            "COPY column {position}: expected {name:?} ({ty:?}), got {:?} ({})",
            field.name(),
            field.data_type()
        );
        if field.extension_type_name().is_some() || field.extension_type_metadata().is_some() {
            field.try_extension_type::<Uuid>().with_context(|| {
                format!("unsupported Arrow extension for COPY column {position} ({name})")
            })?;
        }
    }
    Ok(width)
}

struct CopyWriter {
    out: BufWriter<File>,
    width: i16,
}

impl RecordBatchWriter for CopyWriter {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        for row in 0..batch.num_rows() {
            self.out.write_all(&self.width.to_be_bytes())?;
            for (i, column) in batch.columns().iter().enumerate() {
                write_field(&mut self.out, column.as_ref(), row)
                    .with_context(|| {
                        format!(
                            "COPY row {}, column {} ({})",
                            row + 1,
                            i + 1,
                            batch.schema_ref().field(i).name()
                        )
                    })
                    .map_err(|e| ArrowError::ExternalError(e.into_boxed_dyn_error()))?;
            }
        }
        Ok(())
    }

    fn close(mut self) -> Result<(), ArrowError> {
        self.out.write_all(&(-1i16).to_be_bytes())?;
        Ok(self.out.flush()?)
    }
}

fn write_field(out: &mut impl Write, column: &dyn Array, row: usize) -> Result<()> {
    if column.is_null(row) {
        out.write_all(&(-1i32).to_be_bytes())?;
        return Ok(());
    }
    let bytes: &[u8] = match column.data_type() {
        DataType::Int32 => &column.as_primitive::<Int32Type>().value(row).to_be_bytes(),
        DataType::Int64 => &column.as_primitive::<Int64Type>().value(row).to_be_bytes(),
        DataType::Boolean => &[u8::from(column.as_boolean().value(row))],
        DataType::FixedSizeBinary(16) => column.as_fixed_size_binary().value(row),
        DataType::Utf8 => {
            let bytes = column.as_string::<i32>().value(row).as_bytes();
            ensure!(!bytes.contains(&0), "NUL in PostgreSQL TEXT");
            bytes
        }
        DataType::Binary => column.as_binary::<i32>().value(row),
        _ => unreachable!("COPY schema checked before writing"),
    };
    // PostgreSQL varlena values must also fit MaxAllocSize including VARHDRSZ.
    ensure!(
        bytes.len() <= 0x3fff_ffff - 4,
        "field too large for PostgreSQL"
    );
    out.write_all(&i32::try_from(bytes.len())?.to_be_bytes())?;
    out.write_all(bytes)?;
    Ok(())
}

use std::{
    fmt::Write as _,
    io::{BufWriter, Write},
};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    Array, RecordBatch, RecordBatchWriter,
    cast::AsArray,
    types::{Decimal128Type, DecimalType},
};
use arrow_schema::{ArrowError, DataType, SchemaRef};

use super::Dialect;

/// Writes LF-terminated records. Empty strings, literal NULL markers and
/// fields containing special characters are quoted. Call [`RecordBatchWriter::close`]
/// to flush, or use [`crate::arrow_stream::write_file`] for atomic publication.
pub struct Writer<'a, W: Write> {
    out: BufWriter<W>,
    schema: SchemaRef,
    dialect: Dialect<'a>,
    scratch: String,
    record: u64,
}

impl<'a, W: Write> Writer<'a, W> {
    /// Validate options before writing anything, then emit the optional header.
    pub fn try_new(output: W, schema: SchemaRef, dialect: Dialect<'a>) -> Result<Self> {
        dialect.validate(&schema)?;
        let mut writer = Self {
            out: BufWriter::new(output),
            schema,
            dialect,
            scratch: String::new(),
            record: 0,
        };
        if dialect.header {
            writer.write_record(None)?;
        }
        Ok(writer)
    }

    fn write_record(&mut self, data: Option<(&RecordBatch, usize)>) -> Result<()> {
        self.record = self
            .record
            .checked_add(1)
            .context("record number overflow")?;
        for (index, field) in self.schema.fields().iter().enumerate() {
            let location = || {
                format!(
                    "record {}, column {} {:?}",
                    self.record,
                    index + 1,
                    field.name()
                )
            };
            let text = if let Some((batch, row)) = data {
                let column = batch.column(index);
                if column.is_null(row) {
                    ensure!(
                        field.is_nullable(),
                        "{}: NULL in required field",
                        location()
                    );
                    None
                } else {
                    Some(value(column.as_ref(), row, &mut self.scratch).with_context(location)?)
                }
            } else {
                Some(field.name().as_str())
            };
            match text {
                Some(text) => write_text(&mut self.out, self.dialect, text),
                None => self.out.write_all(self.dialect.null.as_bytes()),
            }
            .with_context(location)?;
            let separator = if index + 1 == self.schema.fields().len() {
                b'\n'
            } else {
                self.dialect.delimiter
            };
            self.out.write_all(&[separator]).with_context(location)?;
        }
        Ok(())
    }

    fn batch(&mut self, batch: &RecordBatch) -> Result<()> {
        ensure!(
            batch.schema_ref() == &self.schema,
            "delimited schema changed"
        );
        for row in 0..batch.num_rows() {
            self.write_record(Some((batch, row)))?;
        }
        Ok(())
    }
}

impl<W: Write> RecordBatchWriter for Writer<'_, W> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.batch(batch)
            .map_err(|e| ArrowError::CsvError(format!("{e:#}")))
    }

    fn close(mut self) -> Result<(), ArrowError> {
        Ok(self.out.flush()?)
    }
}

fn write_text(out: &mut impl Write, dialect: Dialect<'_>, text: &str) -> std::io::Result<()> {
    if !text.is_empty() && text != dialect.null && !text.bytes().any(|b| dialect.special(b)) {
        return out.write_all(text.as_bytes());
    }
    let quote = [dialect.quote];
    out.write_all(&quote)?;
    for chunk in text.as_bytes().split_inclusive(|&b| b == dialect.quote) {
        out.write_all(chunk)?;
        if chunk.ends_with(&quote) {
            out.write_all(&quote)?;
        }
    }
    out.write_all(&quote)
}

fn value<'a>(column: &'a dyn Array, row: usize, scratch: &'a mut String) -> Result<&'a str> {
    scratch.clear();
    arrow_array::downcast_integer_array!(column => {
        write!(scratch, "{}", column.value(row))?;
    }
        DataType::Boolean => return Ok(if column.as_boolean().value(row) { "true" } else { "false" }),
        DataType::Utf8 => return Ok(column.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => return Ok(column.as_string::<i64>().value(row)),
        DataType::Decimal128(p, s) => {
            let values = column.as_primitive::<Decimal128Type>();
            Decimal128Type::validate_decimal_precision(values.value(row), *p, *s)?;
            *scratch = values.value_as_string(row);
        }
        _ => arrow_array::downcast_temporal_array!(column => {
            write!(scratch, "{}", column.value(row))?;
        }
            _ => unreachable!()
        )
    );
    Ok(scratch)
}

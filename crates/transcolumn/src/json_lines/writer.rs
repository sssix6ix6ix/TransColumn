use std::io::{BufWriter, Write};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    Array, RecordBatch, RecordBatchWriter,
    cast::AsArray,
    types::{Decimal128Type, DecimalType},
};
use arrow_schema::{ArrowError, DataType, SchemaRef};

use super::{fields, path};
use crate::routing::{Adapter, Format, Writer as Destination};

/// A staged JSON Lines destination for [`Format::to`]. For input construct a
/// [`super::Reader`] with the required schema instead.
pub const OUTPUT: Format = Format::Adapter(Adapter {
    name: "JSON Lines",
    reader: None,
    writer: Some(Destination::Adapter {
        check_schema: |schema| fields(schema).map(|_| ()),
        write: |source, file| {
            let mut writer = Writer::try_new(file, source.schema())?;
            for batch in source {
                writer.write(&batch?)?;
            }
            Ok(writer.close()?)
        },
    }),
});

/// Write one object per row, in schema order, with a trailing LF.
/// Call [`RecordBatchWriter::close`] to flush the buffer. For atomic file
/// publication use [`OUTPUT`] or [`crate::arrow_stream::write_file`].
pub struct Writer<W: Write> {
    out: BufWriter<W>,
    schema: SchemaRef,
    keys: Vec<Vec<u8>>,
    line: u64,
}

impl<W: Write> Writer<W> {
    /// Validate the schema and pre-encode the object keys.
    pub fn try_new(output: W, schema: SchemaRef) -> Result<Self> {
        fields(&schema)?;
        let mut keys = Vec::new();
        for field in schema.fields() {
            let mut key = Vec::new();
            if !keys.is_empty() {
                key.push(b',');
            }
            serde_json::to_writer(&mut key, field.name())?;
            key.push(b':');
            keys.push(key);
        }
        Ok(Self {
            out: BufWriter::new(output),
            schema,
            keys,
            line: 0,
        })
    }

    fn batch(&mut self, batch: &RecordBatch) -> Result<()> {
        ensure!(
            batch.schema_ref() == &self.schema,
            "JSON Lines schema changed"
        );
        for row in 0..batch.num_rows() {
            self.line = self.line.checked_add(1).context("line number overflow")?;
            self.out.write_all(b"{")?;
            for (i, column) in batch.columns().iter().enumerate() {
                let field = self.schema.field(i);
                self.out.write_all(&self.keys[i])?;
                write_value(&mut self.out, column.as_ref(), row, field.is_nullable())
                    .with_context(|| path(field.name()))?;
            }
            self.out.write_all(b"}\n")?;
        }
        Ok(())
    }
}

impl<W: Write> RecordBatchWriter for Writer<W> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.batch(batch)
            .map_err(|e| ArrowError::JsonError(format!("JSON Lines line {}: {e:#}", self.line)))
    }

    fn close(mut self) -> Result<(), ArrowError> {
        Ok(self.out.flush()?)
    }
}

fn write_value(out: &mut impl Write, column: &dyn Array, row: usize, nullable: bool) -> Result<()> {
    if column.is_null(row) {
        ensure!(nullable, "null in required field");
        out.write_all(b"null")?;
        return Ok(());
    }
    arrow_array::downcast_integer_array!(column => {
        write!(out, "{}", column.value(row))?;
    }
        DataType::Boolean => serde_json::to_writer(out, &column.as_boolean().value(row))?,
        DataType::Utf8 => serde_json::to_writer(out, column.as_string::<i32>().value(row))?,
        DataType::LargeUtf8 => serde_json::to_writer(out, column.as_string::<i64>().value(row))?,
        DataType::Decimal128(p, s) => {
            let values = column.as_primitive::<Decimal128Type>();
            Decimal128Type::validate_decimal_precision(values.value(row), *p, *s)?;
            serde_json::to_writer(out, &values.value_as_string(row))?;
        }
        _ => arrow_array::downcast_temporal_array!(column => {
            write!(out, "{}", column.value(row))?;
        }
            _ => unreachable!()
        )
    );
    Ok(())
}

use std::{collections::HashMap, io::BufRead};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    RecordBatch, RecordBatchOptions, RecordBatchReader,
    builder::{
        ArrayBuilder, BooleanBuilder, Decimal128Builder, LargeStringBuilder, PrimitiveBuilder,
        StringBuilder, make_builder,
    },
    types::{Decimal128Type, DecimalType},
};
use arrow_schema::{ArrowError, DataType, Field, SchemaRef};

use super::{fields, path};

/// A pull-based reader. An error is terminal, even when it follows valid batches.
pub struct Reader<R> {
    input: R,
    schema: SchemaRef,
    indices: HashMap<String, usize>,
    columns: Vec<Box<dyn ArrayBuilder>>,
    batch_size: usize,
    buffer: Vec<u8>,
    line: u64,
    finished: bool,
}

impl<R: BufRead> Reader<R> {
    /// Check the schema without reading any input. Batches contain at most
    /// `batch_size` rows. A final newline is optional. Blank lines are errors.
    pub fn try_new(input: R, schema: SchemaRef, batch_size: usize) -> Result<Self> {
        ensure!(batch_size != 0, "JSON Lines batch size must be positive");
        let indices = fields(&schema)?;
        let columns = schema
            .fields()
            .iter()
            .map(|field| make_builder(field.data_type(), 0))
            .collect();
        Ok(Self {
            input,
            schema,
            indices,
            columns,
            batch_size,
            buffer: Vec::new(),
            line: 0,
            finished: false,
        })
    }

    fn batch(&mut self) -> Result<Option<RecordBatch>> {
        let mut rows = 0;
        while rows < self.batch_size {
            self.buffer.clear();
            self.line = self.line.checked_add(1).context("line number overflow")?;
            if self.input.read_until(b'\n', &mut self.buffer)? == 0 {
                self.finished = true;
                break;
            }
            self.object(rows)?;
            rows += 1;
        }
        if rows == 0 {
            return Ok(None);
        }
        let arrays = self.columns.iter_mut().map(|b| b.finish()).collect();
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(Some(RecordBatch::try_new_with_options(
            self.schema.clone(),
            arrays,
            &options,
        )?))
    }

    fn object(&mut self, row: usize) -> Result<()> {
        let mut line = Line(&self.buffer);
        ensure!(line.take(b"{"), "expected an object");
        if !line.take(b"}") {
            loop {
                let name = line.string()?;
                let &index = self
                    .indices
                    .get(&name)
                    .with_context(|| format!("{}: unknown key", path(&name)))?;
                let column = self.columns[index].as_mut();
                // Every earlier row appended once, including absent nullable fields.
                ensure!(column.len() == row, "{}: duplicate key", path(&name));
                let last = line
                    .member(self.schema.field(index), column)
                    .with_context(|| path(&name))?;
                if last {
                    break;
                }
            }
        }
        ensure!(line.0.is_empty(), "trailing data after object");
        for (field, column) in self.schema.fields().iter().zip(&mut self.columns) {
            if column.len() == row {
                ensure!(
                    field.is_nullable(),
                    "{}: missing required key",
                    path(field.name())
                );
                append(column.as_mut(), field.data_type(), None)?;
            }
        }
        Ok(())
    }
}

impl<R: BufRead> Iterator for Reader<R> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        self.batch()
            .map_err(|e| {
                self.finished = true;
                ArrowError::JsonError(format!("JSON Lines line {}: {e:#}", self.line))
            })
            .transpose()
    }
}

impl<R: BufRead> RecordBatchReader for Reader<R> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

// Consume one member at a time. Deserializing into a JSON map here would
// discard duplicate keys and could silently turn overflowing integers into f64.
struct Line<'a>(&'a [u8]);

impl Line<'_> {
    fn whitespace(&mut self) {
        while let [b' ' | b'\t' | b'\r' | b'\n', rest @ ..] = self.0 {
            self.0 = rest;
        }
    }

    fn take(&mut self, token: &[u8]) -> bool {
        self.whitespace();
        let Some(rest) = self.0.strip_prefix(token) else {
            return false;
        };
        self.0 = rest;
        self.whitespace();
        true
    }

    fn string(&mut self) -> Result<String> {
        ensure!(self.0.starts_with(b"\""), "expected JSON string");
        let mut strings = serde_json::Deserializer::from_slice(self.0).into_iter::<String>();
        let value = strings.next().context("missing string")??;
        self.0 = &self.0[strings.byte_offset()..];
        Ok(value)
    }

    fn member(&mut self, field: &Field, column: &mut dyn ArrayBuilder) -> Result<bool> {
        ensure!(self.take(b":"), "expected ':'");
        let null = self.take(b"null");
        ensure!(!null || field.is_nullable(), "null in required field");
        append(column, field.data_type(), (!null).then_some(&mut *self))?;
        if self.take(b"}") {
            return Ok(true);
        }
        ensure!(self.take(b","), "expected ',' or '}}'");
        Ok(false)
    }

    fn scalar(&mut self) -> &[u8] {
        let end = self
            .0
            .iter()
            .position(|b| matches!(b, b',' | b'}'))
            .unwrap_or(self.0.len());
        let (value, rest) = self.0.split_at(end);
        self.0 = rest;
        value
    }
}

fn decimal(text: &str, precision: u8, scale: i8) -> Result<i128> {
    let value = text.replace('.', "").parse::<i128>()?;
    ensure!(
        Decimal128Type::is_valid_decimal_precision(value, precision),
        "Decimal128 exceeds precision {precision}"
    );
    ensure!(
        Decimal128Type::format_decimal(value, precision, scale) == text,
        "expected canonical Decimal128 string at scale {scale}"
    );
    Ok(value)
}

fn builder<T: ArrayBuilder>(column: &mut dyn ArrayBuilder) -> &mut T {
    column
        .as_any_mut()
        .downcast_mut()
        .expect("builder matches checked schema")
}

fn append(
    column: &mut dyn ArrayBuilder,
    ty: &DataType,
    value: Option<&mut Line<'_>>,
) -> Result<()> {
    match ty {
        DataType::Boolean => {
            let value = value
                .map(|v| serde_json::from_slice::<bool>(v.scalar()))
                .transpose()?;
            builder::<BooleanBuilder>(column).append_option(value);
        }
        DataType::Utf8 => {
            let b = builder::<StringBuilder>(column);
            let text = value.map(Line::string).transpose()?;
            ensure!(
                text.as_ref().map_or(0, String::len) <= i32::MAX as usize - b.values_slice().len(),
                "Utf8 offset overflow, reduce the batch size"
            );
            b.append_option(text);
        }
        DataType::LargeUtf8 => {
            builder::<LargeStringBuilder>(column)
                .append_option(value.map(Line::string).transpose()?);
        }
        DataType::Decimal128(p, s) => {
            let value = value.map(|v| decimal(&v.string()?, *p, *s)).transpose()?;
            builder::<Decimal128Builder>(column).append_option(value);
        }
        _ => {
            // serde_json's i128 parser checks the JSON integer grammar directly.
            let n = value
                .map(|v| serde_json::from_slice::<i128>(v.scalar()))
                .transpose()?;
            macro_rules! integer {
                ($t:ty) => {
                    builder::<PrimitiveBuilder<$t>>(column).append_option(
                        n.map(TryInto::try_into)
                            .transpose()
                            .with_context(|| format!("integer outside {ty}"))?,
                    )
                };
            }
            arrow_array::downcast_integer!(ty => (integer),
                _ => arrow_array::downcast_temporal!(ty => (integer), _ => unreachable!())
            );
        }
    }
    Ok(())
}

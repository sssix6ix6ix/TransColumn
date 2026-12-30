use std::io::BufRead;

use anyhow::{Context, Result, ensure};
use arrow_array::{
    RecordBatch, RecordBatchReader,
    builder::{
        ArrayBuilder, BooleanBuilder, Decimal128Builder, LargeStringBuilder, StringBuilder,
        make_builder,
    },
};
use arrow_schema::{ArrowError, DataType, SchemaRef};

use super::Dialect;
use crate::arrow_stream::text::{append_integer, builder, decimal};

/// Reads one batch per request, retaining a scratch buffer for a single field.
pub struct Reader<'a, R> {
    input: R,
    schema: SchemaRef,
    dialect: Dialect<'a>,
    columns: Vec<Box<dyn ArrayBuilder>>,
    buffer: Vec<u8>,
    batch_size: usize,
    record: u64,
    finished: bool,
}

impl<'a, R: BufRead> Reader<'a, R> {
    /// Check the dialect, schema and row limit before reading any bytes.
    pub fn try_new(
        input: R,
        schema: SchemaRef,
        dialect: Dialect<'a>,
        batch_size: usize,
    ) -> Result<Self> {
        ensure!(batch_size > 0, "batch size must be positive");
        dialect.validate(&schema)?;
        let columns = schema
            .fields()
            .iter()
            .map(|f| make_builder(f.data_type(), 0))
            .collect();
        Ok(Self {
            input,
            schema,
            dialect,
            columns,
            buffer: Vec::new(),
            batch_size,
            record: 0,
            finished: false,
        })
    }

    fn batch(&mut self) -> Result<Option<RecordBatch>> {
        let mut rows = 0;
        while rows < self.batch_size {
            self.record = self
                .record
                .checked_add(1)
                .context("record number overflow")?;
            if self.input.fill_buf().context("column 1")?.is_empty() {
                self.finished = true;
                break;
            }
            let header = self.record == 1 && self.dialect.header;
            self.read_record(header)?;
            if !header {
                rows += 1;
            }
        }
        if rows == 0 {
            return Ok(None);
        }
        let arrays = self.columns.iter_mut().map(|b| b.finish()).collect();
        Ok(Some(RecordBatch::try_new(self.schema.clone(), arrays)?))
    }

    fn read_record(&mut self, header: bool) -> Result<()> {
        let mut more = true;
        for (i, field) in self.schema.fields().iter().enumerate() {
            let context = || format!("column {} {:?}", i + 1, field.name());
            ensure!(more, "{}: missing field", context());
            let (quoted, has_next) = read_field(&mut self.input, &mut self.buffer, self.dialect)
                .with_context(context)?;
            more = has_next;
            let text = std::str::from_utf8(&self.buffer).with_context(context)?;
            if header {
                ensure!(text == field.name(), "{}: header mismatch", context());
            } else {
                let value = (quoted || text != self.dialect.null).then_some(text);
                ensure!(
                    value.is_some() || field.is_nullable(),
                    "{}: NULL in required field",
                    context()
                );
                append(self.columns[i].as_mut(), field.data_type(), value).with_context(context)?;
            }
        }
        ensure!(!more, "column {}: extra field", self.columns.len() + 1);
        Ok(())
    }
}

impl<R: BufRead> Iterator for Reader<'_, R> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.batch() {
            Ok(batch) => batch.map(Ok),
            Err(error) => {
                self.finished = true;
                Some(Err(ArrowError::CsvError(format!(
                    "record {}, {error:#}",
                    self.record
                ))))
            }
        }
    }
}

impl<R: BufRead> RecordBatchReader for Reader<'_, R> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn take(input: &mut impl BufRead, byte: u8) -> std::io::Result<bool> {
    let found = input.fill_buf()?.first() == Some(&byte);
    if found {
        input.consume(1);
    }
    Ok(found)
}

// Keep quote provenance until after UTF-8 decoding. Neither UTF-8 characters,
// doubled quotes nor CRLF have to fit within one fill_buf() result.
fn read_field(
    input: &mut impl BufRead,
    buffer: &mut Vec<u8>,
    dialect: Dialect<'_>,
) -> Result<(bool, bool)> {
    buffer.clear();
    let quoted = take(input, dialect.quote)?;
    loop {
        let chunk = input.fill_buf()?;
        if chunk.is_empty() {
            ensure!(!quoted, "unterminated quoted field");
            return Ok((false, false));
        }
        let stop = if quoted {
            chunk.iter().position(|&b| b == dialect.quote)
        } else {
            chunk.iter().position(|&b| dialect.special(b))
        };
        let count = stop.unwrap_or(chunk.len());
        buffer.extend_from_slice(&chunk[..count]);
        input.consume(count);
        if stop.is_none() {
            continue;
        }
        if !quoted {
            break;
        }
        input.consume(1);
        if !take(input, dialect.quote)? {
            break;
        }
        buffer.push(dialect.quote);
    }
    if take(input, dialect.delimiter)? {
        return Ok((quoted, true));
    }
    if take(input, b'\r')? {
        ensure!(take(input, b'\n')?, "expected LF after CR");
    } else {
        ensure!(
            take(input, b'\n')? || input.fill_buf()?.is_empty(),
            "unexpected quote or trailing data"
        );
    }
    Ok((quoted, false))
}

fn append(column: &mut dyn ArrayBuilder, ty: &DataType, value: Option<&str>) -> Result<()> {
    match ty {
        DataType::Boolean => {
            builder::<BooleanBuilder>(column).append_option(value.map(str::parse).transpose()?)
        }
        DataType::Utf8 => {
            let strings = builder::<StringBuilder>(column);
            ensure!(
                value.map_or(0, str::len) <= i32::MAX as usize - strings.values_slice().len(),
                "Utf8 offset overflow, reduce batch size"
            );
            strings.append_option(value);
        }
        DataType::LargeUtf8 => builder::<LargeStringBuilder>(column).append_option(value),
        DataType::Decimal128(p, s) => {
            builder::<Decimal128Builder>(column)
                .append_option(value.map(|v| decimal(v, *p, *s)).transpose()?);
        }
        _ => {
            let n = value
                .map(str::parse::<i128>)
                .transpose()
                .with_context(|| format!("invalid {ty}"))?;
            append_integer(column, ty, n)?;
        }
    }
    Ok(())
}

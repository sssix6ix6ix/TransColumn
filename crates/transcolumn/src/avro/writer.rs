use std::io::{BufWriter, Write};

use anyhow::{Result, ensure};
use arrow_array::{
    Array, RecordBatch, RecordBatchWriter,
    cast::AsArray,
    types::{Float32Type, Float64Type, Int32Type, Int64Type},
};
use arrow_schema::{ArrowError, DataType, SchemaRef};

use super::{
    BLOCK_LIMIT, MAGIC,
    schema::{self, NullBranches},
};

/// Write uncompressed OCF blocks with a fresh sync marker per container.
/// Call [`RecordBatchWriter::close`] to flush the final block. Discard the
/// stream on error, or use [`super::FORMAT`] for atomic file publication.
pub struct Writer<W: Write> {
    out: BufWriter<W>,
    schema: SchemaRef,
    nulls: NullBranches,
    sync: [u8; 16],
    block: Vec<u8>,
    rows: usize,
}

impl<W: Write> Writer<W> {
    /// Check the Arrow fields and write the header even for a table with no rows.
    pub fn try_new(output: W, schema: SchemaRef) -> Result<Self> {
        let (text, nulls) = schema::for_output(&schema)?;
        let sync = uuid::Uuid::new_v4().into_bytes();
        let mut header = MAGIC.to_vec();
        long(&mut header, 2);
        bytes(&mut header, b"avro.schema")?;
        bytes(&mut header, text.as_bytes())?;
        bytes(&mut header, b"avro.codec")?;
        bytes(&mut header, b"null")?;
        long(&mut header, 0);
        let mut out = BufWriter::new(output);
        out.write_all(&header)?;
        out.write_all(&sync)?;
        Ok(Self {
            out,
            schema,
            nulls,
            sync,
            block: Vec::new(),
            rows: 0,
        })
    }

    fn flush_block(&mut self) -> std::io::Result<()> {
        if self.rows != 0 {
            let mut prefix = Vec::with_capacity(16);
            long(&mut prefix, self.rows as i64);
            long(&mut prefix, self.block.len() as i64);
            self.out.write_all(&prefix)?;
            self.out.write_all(&self.block)?;
            self.out.write_all(&self.sync)?;
            self.block.clear();
            self.rows = 0;
        }
        Ok(())
    }

    fn encode(&self, record: &mut Vec<u8>, batch: &RecordBatch, row: usize) -> Result<()> {
        record.clear();
        for (i, column) in batch.columns().iter().enumerate() {
            let null = column.is_null(row);
            if let Some(index) = self.nulls[i] {
                long(record, if null { index } else { 1 - index });
                if null {
                    continue;
                }
            }
            ensure!(
                !null,
                "NULL in required Avro field {:?}",
                self.schema.field(i).name()
            );
            value(record, column.as_ref(), row)?;
        }
        ensure!(record.len() <= BLOCK_LIMIT, "Avro record exceeds 16 MiB");
        Ok(())
    }
}

impl<W: Write> RecordBatchWriter for Writer<W> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        if batch.schema_ref() != &self.schema {
            return Err(ArrowError::SchemaError("Avro schema changed".into()));
        }
        let mut record = Vec::new();
        for row in 0..batch.num_rows() {
            self.encode(&mut record, batch, row)
                .map_err(|err| ArrowError::ExternalError(err.into()))?;
            if self.block.len() + record.len() > 64 * 1024 || self.rows == 8192 {
                self.flush_block()?;
            }
            self.block.extend_from_slice(&record);
            self.rows += 1;
        }
        Ok(())
    }

    fn close(mut self) -> Result<(), ArrowError> {
        self.flush_block()?;
        Ok(self.out.flush()?)
    }
}

fn value(out: &mut Vec<u8>, column: &dyn Array, row: usize) -> Result<()> {
    match column.data_type() {
        DataType::Int32 => long(
            out,
            i64::from(column.as_primitive::<Int32Type>().value(row)),
        ),
        DataType::Int64 => long(out, column.as_primitive::<Int64Type>().value(row)),
        DataType::Float32 => out.extend_from_slice(
            &column
                .as_primitive::<Float32Type>()
                .value(row)
                .to_le_bytes(),
        ),
        DataType::Float64 => out.extend_from_slice(
            &column
                .as_primitive::<Float64Type>()
                .value(row)
                .to_le_bytes(),
        ),
        DataType::Boolean => out.push(u8::from(column.as_boolean().value(row))),
        DataType::Utf8 => bytes(out, column.as_string::<i32>().value(row).as_bytes())?,
        DataType::Binary => bytes(out, column.as_binary::<i32>().value(row))?,
        _ => unreachable!(),
    }
    Ok(())
}

fn bytes(out: &mut Vec<u8>, value: &[u8]) -> Result<()> {
    long(out, value.len() as i64);
    ensure!(
        out.len() + value.len() <= BLOCK_LIMIT,
        "Avro record exceeds 16 MiB"
    );
    out.extend_from_slice(value);
    Ok(())
}

fn long(out: &mut Vec<u8>, value: i64) {
    let mut n = ((value << 1) ^ (value >> 63)) as u64;
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

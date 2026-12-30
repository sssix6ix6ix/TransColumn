use std::io::{BufRead, Read};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    RecordBatch, RecordBatchReader,
    builder::{
        ArrayBuilder, BinaryBuilder, BooleanBuilder, Float32Builder, Float64Builder, Int32Builder,
        Int64Builder, StringBuilder, make_builder,
    },
};
use arrow_schema::{ArrowError, DataType, SchemaRef};

use super::{
    BLOCK_LIMIT, MAGIC, SCHEMA_LIMIT,
    schema::{self, NullBranches},
};
use crate::arrow_stream::text::builder;

/// Pull one Arrow batch at a time, across or within OCF blocks.
/// An invalid block or row terminates the iterator with an error.
pub struct Reader<R> {
    input: R,
    schema: SchemaRef,
    nulls: NullBranches,
    sync: [u8; 16],
    batch_size: usize,
    block: Vec<u8>,
    position: usize,
    remaining: usize,
    index: u64,
    finished: bool,
}

impl<R: BufRead> Reader<R> {
    /// Parse the embedded schema. Read up to `batch_size` rows per batch.
    /// Schemas up to 1 MiB and uncompressed blocks up to 16 MiB are supported.
    pub fn try_new(mut input: R, batch_size: usize) -> Result<Self> {
        ensure!(batch_size > 0, "Avro batch size must be positive");
        ensure!(&fixed(&mut input)? == MAGIC, "invalid Avro OCF magic");
        let text = metadata(&mut input).context("reading Avro OCF metadata")?;
        let (schema, nulls) = schema::for_input(text)?;
        let sync = fixed(&mut input).context("reading Avro header sync marker")?;
        Ok(Self {
            input,
            schema: schema.into(),
            nulls,
            sync,
            batch_size,
            block: Vec::new(),
            position: 0,
            remaining: 0,
            index: 0,
            finished: false,
        })
    }

    fn read_block(&mut self) -> Result<bool> {
        if self.input.fill_buf()?.is_empty() {
            return Ok(false);
        }
        self.index += 1;
        self.remaining = usize::try_from(long(&mut self.input)?).context("invalid row count")?;
        let size = usize::try_from(long(&mut self.input)?).context("invalid block size")?;
        ensure!(size <= BLOCK_LIMIT, "Avro block exceeds 16 MiB");
        // Each supported field needs at least one byte, including a null union tag.
        ensure!(
            self.remaining > 0 && self.remaining <= size / self.nulls.len(),
            "impossible row count for Avro block size"
        );
        self.block.resize(size, 0);
        self.input
            .read_exact(&mut self.block)
            .context("truncated block")?;
        ensure!(
            fixed::<16>(&mut self.input)? == self.sync,
            "invalid sync marker"
        );
        self.position = 0;
        Ok(true)
    }

    fn batch(&mut self) -> Result<Option<RecordBatch>> {
        let mut columns: Vec<_> = self
            .schema
            .fields()
            .iter()
            .map(|field| make_builder(field.data_type(), 0))
            .collect();
        let mut rows = 0;
        let mut total = 0;
        // Stop at the next row boundary after 16 MiB. Even with one extra
        // block, the Utf8 and Binary arrays fit in signed 32-bit offsets.
        while rows < self.batch_size && total < BLOCK_LIMIT {
            if self.remaining == 0 && !self.read_block()? {
                self.finished = true;
                break;
            }
            let mut row = &self.block[self.position..];
            let before = row.len();
            for (i, column) in columns.iter_mut().enumerate() {
                let field = self.schema.field(i);
                append(&mut row, column.as_mut(), field.data_type(), self.nulls[i])
                    .with_context(|| format!("field {:?}", field.name()))?;
            }
            total += before - row.len();
            self.position += before - row.len();
            self.remaining -= 1;
            rows += 1;
            ensure!(
                self.remaining != 0 || row.is_empty(),
                "trailing bytes in Avro block"
            );
        }
        if rows == 0 {
            return Ok(None);
        }
        let arrays = columns.iter_mut().map(|column| column.finish()).collect();
        Ok(Some(RecordBatch::try_new(self.schema.clone(), arrays)?))
    }
}

impl<R: BufRead> std::iter::FusedIterator for Reader<R> {}

impl<R: BufRead> Iterator for Reader<R> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let batch = self.batch().transpose()?;
        Some(batch.map_err(|err| {
            self.finished = true;
            ArrowError::ParseError(format!("Avro block {}: {err:#}", self.index))
        }))
    }
}

impl<R: BufRead> RecordBatchReader for Reader<R> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn fixed<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

// Avro binary long uses unsigned base-128 digits of the zig-zag value.
fn long(input: &mut impl Read) -> Result<i64> {
    let mut value = 0_u64;
    for shift in (0..=63).step_by(7) {
        let [b] = fixed(input)?;
        ensure!(shift != 63 || b <= 1, "overflowing Avro long");
        value |= u64::from(b & 127) << shift;
        if b < 128 {
            ensure!(shift == 0 || b != 0, "overlong Avro integer");
            return Ok(((value >> 1) as i64) ^ -((value & 1) as i64));
        }
    }
    unreachable!()
}

fn text(input: &mut impl Read) -> Result<String> {
    let len = usize::try_from(long(input)?).context("negative metadata length")?;
    ensure!(len <= SCHEMA_LIMIT, "Avro metadata entry exceeds 1 MiB");
    let mut bytes = vec![0; len];
    input.read_exact(&mut bytes)?;
    Ok(String::from_utf8(bytes)?)
}

fn metadata(input: &mut impl Read) -> Result<String> {
    let mut schema = None;
    let mut codec = None;
    // Negative map counts are followed by the exact byte size of the entries.
    let mut map = input.take((SCHEMA_LIMIT + 128) as u64);
    loop {
        let count = long(&mut map)?;
        if count == 0 {
            break;
        }
        let size = if count < 0 {
            Some(u64::try_from(long(&mut map)?)?)
        } else {
            None
        };
        let before = map.limit();
        for _ in 0..count.unsigned_abs() {
            match text(&mut map)?.as_str() {
                "avro.schema" if schema.is_none() => schema = Some(text(&mut map)?),
                "avro.codec" if codec.is_none() => codec = Some(text(&mut map)?),
                key => bail!("unsupported or duplicate Avro metadata key {key:?}"),
            }
        }
        if let Some(size) = size {
            ensure!(
                before - map.limit() == size,
                "wrong Avro metadata block size"
            );
        }
    }
    if let Some(codec) = codec {
        ensure!(codec == "null", "unsupported Avro codec {codec:?}");
    }
    schema.context("missing avro.schema")
}

fn bytes<'a>(input: &mut &'a [u8]) -> Result<&'a [u8]> {
    let size = usize::try_from(long(input)?).context("invalid byte length")?;
    input.split_off(..size).context("truncated Avro bytes")
}

fn append(
    input: &mut &[u8],
    column: &mut dyn ArrayBuilder,
    ty: &DataType,
    null: Option<i64>,
) -> Result<()> {
    let is_null = if let Some(null) = null {
        let tag = long(input)?;
        ensure!(matches!(tag, 0 | 1), "invalid Avro union tag {tag}");
        tag == null
    } else {
        false
    };
    macro_rules! put {
        ($builder:ty, $value:expr) => {
            builder::<$builder>(column).append_option(if is_null { None } else { Some($value) })
        };
    }
    match ty {
        DataType::Int32 => put!(
            Int32Builder,
            i32::try_from(long(input)?).context("int out of range")?
        ),
        DataType::Int64 => put!(Int64Builder, long(input)?),
        DataType::Float32 => put!(Float32Builder, f32::from_le_bytes(fixed(input)?)),
        DataType::Float64 => put!(Float64Builder, f64::from_le_bytes(fixed(input)?)),
        DataType::Boolean => put!(
            BooleanBuilder,
            match fixed(input)? {
                [0] => false,
                [1] => true,
                _ => bail!("invalid Avro boolean"),
            }
        ),
        DataType::Utf8 => put!(StringBuilder, std::str::from_utf8(bytes(input)?)?),
        DataType::Binary => put!(BinaryBuilder, bytes(input)?),
        _ => unreachable!(),
    }
    Ok(())
}

//! Uncompressed ClickHouse FORMAT Native files (revision 0, textual types).

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    ArrayRef, BinaryArray, PrimitiveArray, RecordBatch,
    types::{
        ArrowPrimitiveType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
        UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_buffer::{Buffer, MutableBuffer, NullBuffer, OffsetBuffer};
use arrow_schema::{Field, Schema};
use std::{
    io::{BufRead, Read, Take},
    sync::Arc,
};

mod writer;
pub use writer::write_block;
#[cfg(feature = "ipc")]
pub(crate) use writer::{check_schema, write};

/// Read one block, advancing the input only on success. Empty input means EOF.
///
/// Each block has its own schema. Network packets, BlockInfo, custom serialization
/// flags and compressed frames are outside this format. String maps to Binary.
/// Aligned little-endian numeric arrays keep the input allocation alive.
pub fn read_block(input: &mut Buffer) -> Result<Option<RecordBatch>> {
    if input.is_empty() {
        return Ok(None);
    }
    let mut reader = Reader {
        source: Some(input),
        input: input.as_slice().take(input.len() as u64),
    };
    let batch = reader.block()?;
    let consumed = input.len() - reader.input.limit() as usize;
    input.advance(consumed);
    Ok(Some(batch))
}

#[cfg(feature = "ipc")]
pub(crate) fn open(path: &std::path::Path) -> Result<Box<dyn arrow_array::RecordBatchReader>> {
    use arrow_schema::ArrowError;
    use std::{fs::File, io::BufReader};

    let file = File::open(path)?;
    let len = file.metadata()?.len();
    ensure!(len != 0, "empty ClickHouse Native input has no schema");
    let mut reader = Reader {
        source: None,
        input: BufReader::new(file).take(len),
    };
    // The first block supplies the schema. Deliver it once, without seeking back.
    let first = reader.block().context("reading first Native block")?;
    let schema = first.schema();
    let expected = schema.clone();
    let mut done = false;
    let rest = std::iter::from_fn(move || {
        if done || reader.input.limit() == 0 {
            return None;
        }
        let result = reader.block().and_then(|batch| {
            ensure!(
                batch.schema_ref() == &expected,
                "ClickHouse Native block schema changed"
            );
            Ok(batch)
        });
        done = result.is_err();
        Some(result.map_err(|error| ArrowError::ExternalError(error.into_boxed_dyn_error())))
    });
    let batches = std::iter::once(Ok(first)).chain(rest);
    Ok(Box::new(arrow_array::RecordBatchIterator::new(
        batches, schema,
    )))
}

// Limit allocations by the remaining input length for both memory and files.
// A buffer source additionally permits borrowing aligned numeric columns.
struct Reader<'a, R> {
    source: Option<&'a Buffer>,
    input: Take<R>,
}

impl<R: BufRead> Reader<'_, R> {
    fn block(&mut self) -> Result<RecordBatch> {
        let columns = self.size().context("Native column count")?;
        let rows = self.size().context("Native row count")?;
        ensure!(columns > 0, "expected at least one Native column");
        // Never reserve from an unchecked column count in the file header.
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        for index in 0..columns {
            let name = self
                .text()
                .with_context(|| format!("column {index} name"))?;
            let ty = self
                .text()
                .with_context(|| format!("column {index} type"))?;
            let inner = ty
                .strip_prefix("Nullable(")
                .and_then(|s| s.strip_suffix(')'));
            let array = self
                .column(inner.unwrap_or(&ty), rows, inner.is_some())
                .with_context(|| format!("Native column {index} ({name}, {ty})"))?;
            fields.push(Field::new(name, array.data_type().clone(), inner.is_some()));
            arrays.push(array);
        }
        Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
    }

    fn check_len(&self, len: usize) -> Result<()> {
        ensure!((len as u64) <= self.input.limit(), "truncated Native block");
        Ok(())
    }

    fn take(&mut self, len: usize) -> Result<Buffer> {
        self.check_len(len)?;
        if let Some(source) = self.source {
            let offset = source.len() - self.input.limit() as usize;
            self.input.consume(len);
            return Ok(source.slice_with_length(offset, len));
        }
        let mut data = MutableBuffer::try_from_len_zeroed(len)?;
        self.input.read_exact(data.as_slice_mut())?;
        Ok(data.into())
    }

    // ClickHouse VarUInt lengths use at most nine groups of seven bits.
    fn size(&mut self) -> Result<usize> {
        let mut value = 0u64;
        for shift in (0..63).step_by(7) {
            let mut byte = [0];
            self.input
                .read_exact(&mut byte)
                .context("truncated Native block")?;
            let byte = byte[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                ensure!(shift == 0 || byte != 0, "non-canonical Native VarUInt");
                return Ok(value.try_into()?);
            }
        }
        bail!("oversized Native VarUInt")
    }

    fn text(&mut self) -> Result<String> {
        let len = self.size()?;
        Ok(str::from_utf8(&self.take(len)?)?.to_owned())
    }

    fn column(&mut self, ty: &str, rows: usize, nullable: bool) -> Result<ArrayRef> {
        let nulls = if nullable {
            // The nested column still has one physical slot per row, including NULLs.
            let flags = self.take(rows)?;
            ensure!(flags.iter().all(|&v| v <= 1), "invalid Native null map");
            Some(NullBuffer::from_iter(flags.iter().map(|&v| v == 0)))
        } else {
            None
        };
        match ty {
            "UInt8" => self.fixed::<UInt8Type>(rows, nulls),
            "UInt16" => self.fixed::<UInt16Type>(rows, nulls),
            "UInt32" => self.fixed::<UInt32Type>(rows, nulls),
            "UInt64" => self.fixed::<UInt64Type>(rows, nulls),
            "Int8" => self.fixed::<Int8Type>(rows, nulls),
            "Int16" => self.fixed::<Int16Type>(rows, nulls),
            "Int32" => self.fixed::<Int32Type>(rows, nulls),
            "Int64" => self.fixed::<Int64Type>(rows, nulls),
            "Float32" => self.fixed::<Float32Type>(rows, nulls),
            "Float64" => self.fixed::<Float64Type>(rows, nulls),
            "String" => self.strings(rows, nulls),
            _ => bail!("unsupported ClickHouse Native type {ty}"),
        }
    }

    fn fixed<T: ArrowPrimitiveType>(
        &mut self,
        rows: usize,
        nulls: Option<NullBuffer>,
    ) -> Result<ArrayRef> {
        let width = size_of::<T::Native>();
        let len = rows
            .checked_mul(width)
            .context("Native column size overflow")?;
        let bytes = self.take(len)?;
        let swap = cfg!(target_endian = "big") && width > 1;
        let values = if !swap && bytes.as_ptr().cast::<T::Native>().is_aligned() {
            bytes
        } else {
            let mut aligned = MutableBuffer::new(len);
            aligned.extend_from_slice(&bytes);
            if swap {
                for item in aligned.as_slice_mut().chunks_exact_mut(width) {
                    item.reverse();
                }
            }
            aligned.into()
        };
        Ok(Arc::new(PrimitiveArray::<T>::try_new(
            values.into(),
            nulls,
        )?))
    }

    fn strings(&mut self, rows: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        // Even an empty string has a length prefix. Bound the offset allocation first.
        self.check_len(rows)
            .context("truncated Native String column")?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows.checked_add(1).context("Native row count overflow")?)?;
        offsets.push(0i32);
        let mut data = Vec::new();
        for _ in 0..rows {
            let len = self.size()?;
            self.check_len(len)?;
            let start = data.len();
            let end = i32::try_from(
                start
                    .checked_add(len)
                    .context("Native String size overflow")?,
            )
            .context("Arrow Binary offset overflow")?;
            data.try_reserve(len)?;
            data.resize(end as usize, 0);
            self.input.read_exact(&mut data[start..])?;
            offsets.push(end);
        }
        let array = BinaryArray::try_new(OffsetBuffer::new(offsets.into()), data.into(), nulls)?;
        Ok(Arc::new(array))
    }
}

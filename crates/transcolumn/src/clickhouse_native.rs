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
use std::{str, sync::Arc};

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
        source: input,
        rest: input.as_slice(),
    };
    let columns = reader.size().context("Native column count")?;
    let rows = reader.size().context("Native row count")?;
    ensure!(columns > 0, "expected at least one Native column");
    // Never reserve from an unchecked column count in the file header.
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for index in 0..columns {
        let name = reader
            .text()
            .with_context(|| format!("column {index} name"))?;
        let ty = reader
            .text()
            .with_context(|| format!("column {index} type"))?;
        let inner = ty
            .strip_prefix("Nullable(")
            .and_then(|s| s.strip_suffix(')'));
        let array = reader
            .column(inner.unwrap_or(ty), rows, inner.is_some())
            .with_context(|| format!("Native column {index} ({name}, {ty})"))?;
        fields.push(Field::new(name, array.data_type().clone(), inner.is_some()));
        arrays.push(array);
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?;
    let consumed = input.len() - reader.rest.len();
    input.advance(consumed);
    Ok(Some(batch))
}

struct Reader<'a> {
    source: &'a Buffer,
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        self.rest.split_off(..len).context("truncated Native block")
    }

    // ClickHouse VarUInt lengths use at most nine groups of seven bits.
    fn size(&mut self) -> Result<usize> {
        let mut value = 0u64;
        for shift in (0..63).step_by(7) {
            let byte = self.take(1)?[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                ensure!(shift == 0 || byte != 0, "non-canonical Native VarUInt");
                return Ok(value.try_into()?);
            }
        }
        bail!("oversized Native VarUInt")
    }

    fn text(&mut self) -> Result<&'a str> {
        let len = self.size()?;
        Ok(str::from_utf8(self.take(len)?)?)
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
        let offset = self.source.len() - self.rest.len();
        let bytes = self.take(len)?;
        let swap = cfg!(target_endian = "big") && width > 1;
        let values = if !swap && bytes.as_ptr().cast::<T::Native>().is_aligned() {
            self.source.slice_with_length(offset, len)
        } else {
            let mut aligned = MutableBuffer::new(len);
            aligned.extend_from_slice(bytes);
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
        ensure!(rows <= self.rest.len(), "truncated Native String column");
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows + 1)?;
        offsets.push(0i32);
        let mut data = Vec::new();
        for _ in 0..rows {
            let len = self.size()?;
            let bytes = self.take(len)?;
            let end = i32::try_from(data.len() + len).context("Arrow Binary offset overflow")?;
            data.extend_from_slice(bytes);
            offsets.push(end);
        }
        let array = BinaryArray::try_new(OffsetBuffer::new(offsets.into()), data.into(), nulls)?;
        Ok(Arc::new(array))
    }
}

//! Only non-null rows have entries in the value streams.
use std::{fs::File, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, PrimitiveArray,
    builder::StringBuilder,
    types::{
        ArrowPrimitiveType, Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type,
        Int16Type, Int32Type, Int64Type, TimestampNanosecondType,
    },
};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;

use crate::orc::{
    Column, MAX_STREAM, OrcStats, Streams, Values,
    dictionary::Dictionary,
    rle::{self, Integers},
};

impl Column {
    pub(super) fn array(
        mut self,
        file: &mut File,
        streams: &Streams,
        rows: usize,
        ty: &DataType,
        dictionary: fn(Dictionary, usize) -> Result<ArrayRef>,
    ) -> Result<ArrayRef> {
        if ty == &DataType::Utf8 {
            return match self.read(file, streams, rows, &mut OrcStats::default())? {
                Values::Direct(strings) => Ok(Arc::new(strings)),
                Values::Dictionary(dict) => dictionary(dict, rows),
            };
        }
        ensure!(
            self.length.is_none() || ty == &DataType::Binary,
            "unexpected ORC LENGTH for {ty}"
        );
        ensure!(
            self.secondary.is_none()
                || matches!(ty, DataType::Timestamp(..) | DataType::Decimal128(..)),
            "unexpected ORC SECONDARY for {ty}"
        );
        let valid = self.validity(file, streams, rows)?;
        let mut load = |range| streams.load(file, range, MAX_STREAM);
        let data = load(self.data.unwrap_or_default())?;
        if ty == &DataType::Binary {
            let lengths = load(self.length.unwrap_or_default())?;
            let offsets = rle::offsets(&lengths, self.v2, rows, valid.as_ref())?;
            ensure!(
                offsets.last() == i32::try_from(data.len())?,
                "ORC BINARY LENGTH sum differs from DATA size"
            );
            return Ok(Arc::new(BinaryArray::try_new(offsets, data.into(), valid)?));
        }
        let secondary = load(self.secondary.unwrap_or_default())?;
        let values = ValuesReader {
            rows,
            valid,
            data: &data,
            v2: self.v2,
        };
        values.decode(ty, &secondary)
    }
}

pub(super) fn expand(dict: Dictionary, rows: usize) -> Result<ArrayRef> {
    let mut out = StringBuilder::with_capacity(rows, 0);
    let mut ids = Integers::new(&dict.data, dict.v2);
    for row in 0..rows {
        if dict.valid.as_ref().is_some_and(|v| v.is_null(row)) {
            out.append_null();
        } else {
            let id = ids.read().context("invalid ORC dictionary DATA")?;
            ensure!(
                id < dict.entries.len() as u64,
                "ORC dictionary index {id} out of range at row {row}"
            );
            let text = dict.entries.value(id as usize);
            ensure!(
                text.len() <= MAX_STREAM - out.values_slice().len(),
                "expanded ORC strings exceed {MAX_STREAM} bytes"
            );
            out.append_value(text);
        }
    }
    ensure!(ids.exhausted(), "excess ORC dictionary DATA indices");
    Ok(Arc::new(out.finish()))
}

struct ValuesReader<'a> {
    rows: usize,
    valid: Option<NullBuffer>,
    data: &'a [u8],
    v2: bool,
}

impl ValuesReader<'_> {
    fn primitive<T: ArrowPrimitiveType>(
        &self,
        mut read: impl FnMut() -> Result<T::Native>,
    ) -> Result<PrimitiveArray<T>> {
        ensure!(
            self.rows * size_of::<T::Native>() <= MAX_STREAM,
            "ORC values exceed {MAX_STREAM} bytes"
        );
        let mut values = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            values.push(if self.valid.as_ref().is_some_and(|v| v.is_null(row)) {
                T::Native::default()
            } else {
                read()?
            });
        }
        Ok(PrimitiveArray::new(values.into(), self.valid.clone()))
    }

    fn integers<T: ArrowPrimitiveType>(&self) -> Result<ArrayRef>
    where
        T::Native: TryFrom<i64>,
    {
        let mut values = Integers::signed(self.data, self.v2);
        let array = self.primitive::<T>(|| {
            T::Native::try_from(values.read_signed()?)
                .ok()
                .context("ORC integer out of range")
        })?;
        ensure!(values.exhausted(), "excess ORC integer values");
        Ok(Arc::new(array))
    }

    fn decode(&self, ty: &DataType, secondary: &[u8]) -> Result<ArrayRef> {
        use DataType::*;
        let count = self.rows - self.valid.as_ref().map_or(0, NullBuffer::null_count);
        let mut data = self.data;
        let result: ArrayRef = match ty {
            Boolean => {
                let bits = rle::present(data, count)?;
                let mut next = 0;
                let array = BooleanArray::from_iter((0..self.rows).map(|row| {
                    if self.valid.as_ref().is_some_and(|v| v.is_null(row)) {
                        return None;
                    }
                    next += 1;
                    Some(bits.is_valid(next - 1))
                }));
                return Ok(Arc::new(array));
            }
            Int8 => {
                let mut bytes = rle::bytes(data, count)?.into_iter();
                return Ok(Arc::new(self.primitive::<Int8Type>(|| {
                    Ok(bytes.next().context("short ORC BYTE")? as i8)
                })?));
            }
            Int16 => return self.integers::<Int16Type>(),
            Int32 => return self.integers::<Int32Type>(),
            Int64 => return self.integers::<Int64Type>(),
            Date32 => return self.integers::<Date32Type>(),
            Float32 => Arc::new(
                self.primitive::<Float32Type>(|| Ok(f32::from_le_bytes(take(&mut data)?)))?,
            ),
            Float64 => Arc::new(
                self.primitive::<Float64Type>(|| Ok(f64::from_le_bytes(take(&mut data)?)))?,
            ),
            Decimal128(p, s) => {
                let mut scales = Integers::signed(secondary, self.v2);
                let array = self
                    .primitive::<Decimal128Type>(|| decimal(&mut data, scales.read_signed()?, *s))?
                    .with_precision_and_scale(*p, *s)?;
                ensure!(scales.exhausted(), "excess ORC decimal scales");
                array.validate_decimal_precision(*p)?;
                Arc::new(array)
            }
            Timestamp(_, zone) => {
                let mut seconds = Integers::signed(data, self.v2);
                let mut nanos = Integers::nanos(secondary, self.v2);
                let array = self.primitive::<TimestampNanosecondType>(|| {
                    timestamp(seconds.read_signed()?, nanos.read_signed()?)
                })?;
                ensure!(
                    seconds.exhausted() && nanos.exhausted(),
                    "excess ORC timestamp values"
                );
                return Ok(Arc::new(array.with_timezone_opt(zone.clone())));
            }
            _ => bail!("unsupported ORC destination {ty}"),
        };
        ensure!(data.is_empty(), "trailing ORC DATA bytes");
        Ok(result)
    }
}

fn take<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = data.split_first_chunk().context("truncated ORC DATA")?;
    *data = rest;
    Ok(*head)
}

fn decimal(data: &mut &[u8], scale: i64, target: i8) -> Result<i128> {
    let mut raw = 0u128;
    for shift in (0..128).step_by(7) {
        let [byte] = take(data)?;
        ensure!(shift < 126 || byte < 4, "ORC decimal overflow");
        raw |= u128::from(byte & 127) << shift;
        if byte < 128 {
            let value = ((raw >> 1) as i128) ^ -((raw & 1) as i128);
            let diff = i64::from(target).abs_diff(scale);
            let factor = 10i128
                .checked_pow(diff.try_into()?)
                .context("invalid ORC decimal scale")?;
            if scale > i64::from(target) {
                ensure!(value % factor == 0, "inexact ORC decimal rescaling");
                return Ok(value / factor);
            }
            return value.checked_mul(factor).context("ORC decimal overflow");
        }
    }
    bail!("invalid ORC decimal")
}

fn timestamp(seconds: i64, encoded: i64) -> Result<i64> {
    // PyArrow writes signed fractional remainders for pre-epoch timestamps.
    let zeros = (encoded & 7) as u32;
    let factor = if zeros == 0 { 1 } else { 10i128.pow(zeros + 1) };
    let ns = i128::from(encoded >> 3) * factor;
    ensure!(ns.abs() < 1_000_000_000, "invalid ORC nanoseconds");
    let unix = i128::from(seconds) + 1_420_070_400;
    // Writers disagree about whether negative seconds with a positive
    // fraction are rounded down or truncated toward zero.
    ensure!(
        unix == 0 || ns == 0 || ns.signum() == unix.signum(),
        "ambiguous ORC timestamp fraction"
    );
    (unix * 1_000_000_000 + ns)
        .try_into()
        .context("ORC timestamp outside nanosecond range")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_rescaling_must_be_exact_and_fit() -> Result<()> {
        assert_eq!(decimal(&mut &[23][..], 1, 3)?, -1200);
        assert_eq!(decimal(&mut &[60][..], 2, 1)?, 3);
        assert!(decimal(&mut &[61][..], 2, 1).is_err());
        assert!(decimal(&mut &[80][..], 0, 38).is_err());
        assert!(decimal(&mut &[0xff; 19][..], 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn timestamps_require_unambiguous_fractions_and_checked_ranges() -> Result<()> {
        let epoch = -1_420_070_400;
        assert_eq!(timestamp(epoch, -8)?, -1);
        assert_eq!(timestamp(epoch - 1, -33)?, -1_500_000_000);
        assert_eq!(timestamp(epoch + 1, 47)?, 1_500_000_000);
        assert!(timestamp(epoch - 1, 47).is_err());
        assert!(timestamp(epoch, 87).is_err());
        assert!(timestamp(i64::MAX, 0).is_err());
        Ok(())
    }
}

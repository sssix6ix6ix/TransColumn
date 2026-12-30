//! Direct ORC streams. A literal run may span any number of input batches.
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array,
    cast::AsArray,
    types::{
        Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType,
    },
};
use arrow_schema::{DataType, TimeUnit};
use prost::encoding::{encode_varint, encoded_len_varint};

use super::super::{MAX_ROWS, MAX_STREAM};

// Only fixed-width floats, byte RLE and bitmaps can grow without a size
// check on each value. Even the largest, DOUBLE, fits at the stripe limit.
const _: () = assert!(MAX_ROWS * 8 <= MAX_STREAM);

// Byte RLE and integer RLEv1 use the same negative count for 1..=128
// literals. Update the count in place, including for a short final run.
#[derive(Default)]
struct Buffer<const LIMIT: usize = MAX_STREAM> {
    bytes: Vec<u8>,
    header: usize,
    bits: u8,
}

impl<const LIMIT: usize> Buffer<LIMIT> {
    fn check_space(&self, len: usize) -> Result<()> {
        ensure!(
            len <= LIMIT - self.bytes.len(),
            "ORC stream exceeds {LIMIT} bytes, reduce stripe_rows"
        );
        Ok(())
    }

    fn starts_run(&self) -> bool {
        self.bytes.is_empty() || self.bytes[self.header] == 128
    }

    fn literal(&mut self) {
        if self.starts_run() {
            self.header = self.bytes.len();
            self.bytes.push(0);
        }
        self.bytes[self.header] = self.bytes[self.header].wrapping_sub(1);
    }

    fn byte(&mut self, value: u8) {
        self.literal();
        self.bytes.push(value);
    }

    fn bit(&mut self, value: bool) {
        if self.bits == 0 {
            self.byte(0);
        }
        if value {
            *self.bytes.last_mut().unwrap() |= 0x80 >> self.bits;
        }
        self.bits = (self.bits + 1) % 8;
    }

    fn unsigned(&mut self, value: u64) -> Result<()> {
        self.check_space(encoded_len_varint(value) + usize::from(self.starts_run()))?;
        self.literal();
        encode_varint(value, &mut self.bytes);
        Ok(())
    }

    fn signed(&mut self, value: i64) -> Result<()> {
        self.unsigned(((value << 1) ^ (value >> 63)) as u64)
    }

    fn integers<T: Into<i64>>(&mut self, values: impl Iterator<Item = Option<T>>) -> Result<()> {
        for value in values.flatten() {
            self.signed(value.into())?;
        }
        Ok(())
    }

    // DECIMAL DATA uses base-128 zigzag coefficients without RLE headers.
    fn decimal(&mut self, value: i128) -> Result<()> {
        let mut n = ((value << 1) ^ (value >> 127)) as u128;
        let bits = u128::BITS - (n | 1).leading_zeros();
        self.check_space(bits.div_ceil(7) as usize)?;
        while n >= 128 {
            self.bytes.push((n as u8) | 128);
            n >>= 7;
        }
        self.bytes.push(n as u8);
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct ColumnBuffers {
    present: Buffer,
    data: Buffer,
    extra: Buffer,
}

impl ColumnBuffers {
    pub(super) fn streams(&self, ty: &DataType) -> impl Iterator<Item = (i32, &[u8])> {
        let extra = match ty {
            DataType::Utf8 | DataType::Binary => Some(2), // LENGTH
            DataType::Timestamp(..) | DataType::Decimal128(..) => Some(5), // SECONDARY
            _ => None,
        };
        [
            (!self.present.bytes.is_empty()).then_some((0, self.present.bytes.as_slice())),
            Some((1, self.data.bytes.as_slice())),
            extra.map(|kind| (kind, self.extra.bytes.as_slice())),
        ]
        .into_iter()
        .flatten()
    }

    fn validity(&mut self, array: &dyn Array, preceding: usize) {
        // Defer PRESENT entirely until a NULL occurs. If that happens in
        // a later batch, all preceding values in this stripe were valid.
        if self.present.bytes.is_empty() {
            if array.null_count() == 0 {
                return;
            }
            for _ in 0..preceding {
                self.present.bit(true);
            }
        }
        for i in 0..array.len() {
            self.present.bit(array.is_valid(i));
        }
    }

    pub(super) fn append(&mut self, array: &dyn Array, preceding: usize) -> Result<()> {
        use DataType::*;
        self.validity(array, preceding);
        let data = &mut self.data;
        match array.data_type() {
            Boolean => array
                .as_boolean()
                .iter()
                .flatten()
                .for_each(|v| data.bit(v)),
            Int8 => array
                .as_primitive::<Int8Type>()
                .iter()
                .flatten()
                .for_each(|v| data.byte(v as u8)),
            Int16 => data.integers(array.as_primitive::<Int16Type>().iter())?,
            Int32 => data.integers(array.as_primitive::<Int32Type>().iter())?,
            Int64 => data.integers(array.as_primitive::<Int64Type>().iter())?,
            Date32 => data.integers(array.as_primitive::<Date32Type>().iter())?,
            Float32 => {
                for v in array.as_primitive::<Float32Type>().iter().flatten() {
                    data.bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            Float64 => {
                for v in array.as_primitive::<Float64Type>().iter().flatten() {
                    data.bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            Utf8 => self.bytes(array.as_string::<i32>().iter().flatten().map(str::as_bytes))?,
            Binary => self.bytes(array.as_binary::<i32>().iter().flatten())?,
            Decimal128(precision, scale) => {
                let values = array.as_primitive::<Decimal128Type>();
                values.validate_decimal_precision(*precision)?;
                for v in values.iter().flatten() {
                    data.decimal(v)?;
                    self.extra.signed(i64::from(*scale))?;
                }
            }
            Timestamp(unit, _) => self.timestamp_array(array, *unit)?,
            ty => bail!("unsupported ORC type {ty}"),
        }
        Ok(())
    }

    fn bytes<'a>(&mut self, values: impl Iterator<Item = &'a [u8]>) -> Result<()> {
        for value in values {
            self.data.check_space(value.len())?;
            self.extra.unsigned(value.len() as u64)?;
            self.data.bytes.extend_from_slice(value);
        }
        Ok(())
    }

    fn timestamp_array(&mut self, array: &dyn Array, unit: TimeUnit) -> Result<()> {
        match unit {
            TimeUnit::Second => self.timestamps(
                array.as_primitive::<TimestampSecondType>().iter(),
                1_000_000_000,
            ),
            TimeUnit::Millisecond => self.timestamps(
                array.as_primitive::<TimestampMillisecondType>().iter(),
                1_000_000,
            ),
            TimeUnit::Microsecond => self.timestamps(
                array.as_primitive::<TimestampMicrosecondType>().iter(),
                1_000,
            ),
            TimeUnit::Nanosecond => {
                self.timestamps(array.as_primitive::<TimestampNanosecondType>().iter(), 1)
            }
        }
    }

    fn timestamps(&mut self, values: impl Iterator<Item = Option<i64>>, factor: i64) -> Result<()> {
        const ORC_EPOCH: i64 = 1_420_070_400; // 2015-01-01 00:00:00 UTC
        for v in values.flatten() {
            let ns = v
                .checked_mul(factor)
                .context("timestamp outside the Arrow nanosecond range")?;
            // Use PyArrow's signed fractional remainder before 1970. The low
            // three bits are zero (no trailing decimal zero suppression).
            self.data.signed(ns / 1_000_000_000 - ORC_EPOCH)?;
            self.extra.unsigned(((ns % 1_000_000_000) << 3) as u64)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orc::rle::Integers;

    #[test]
    fn integer_and_decimal_limits_apply_before_extending_the_stream() -> Result<()> {
        // i64::MIN needs 10 bytes plus the run header. A new literal run
        // after 128 entries must also account for its own count byte.
        let mut ints = Buffer::<139>::default();
        ints.signed(i64::MIN)?;
        for _ in 1..128 {
            ints.signed(0)?;
        }
        assert!(ints.signed(0).is_err());
        assert_eq!(ints.bytes.len(), 138);
        let mut run = Integers::new(&ints.bytes, false);
        assert_eq!(run.read()?, u64::MAX);
        for _ in 1..128 {
            assert_eq!(run.read()?, 0);
        }
        assert!(run.exhausted());

        let mut decimal = Buffer::<19>::default();
        decimal.decimal(-(10_i128.pow(38) - 1))?;
        assert_eq!(decimal.bytes.len(), 19);
        assert!(decimal.decimal(0).is_err());
        assert_eq!(decimal.bytes.len(), 19);
        Ok(())
    }
}

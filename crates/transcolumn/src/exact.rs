use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array, ArrayRef, Int64Array, PrimitiveArray,
    cast::AsArray,
    make_array,
    types::{
        Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType, Int64Type,
        validate_decimal_precision_and_scale,
    },
};
use arrow_buffer::i256;
use arrow_schema::{DataType, TimeUnit};
use std::sync::Arc;

/// Convert an Arrow decimal, timestamp or duration array without rounding.
///
/// Decimal widths and scales may change. Both declared precisions are checked.
/// Time units may change within one kind, preserving the exact timestamp zone
/// (including its absence). A remainder, overflow or incompatible type fails
/// the entire conversion. Null slots are preserved and their payloads ignored.
pub fn cast_exact(input: &ArrayRef, target: &DataType) -> Result<ArrayRef> {
    use DataType::*;
    match (input.data_type(), target) {
        (Decimal32(..), _) => decimal::<Decimal32Type>(input, target),
        (Decimal64(..), _) => decimal::<Decimal64Type>(input, target),
        (Decimal128(..), _) => decimal::<Decimal128Type>(input, target),
        (Decimal256(..), _) => decimal::<Decimal256Type>(input, target),
        (Timestamp(from, zone), Timestamp(to, other)) => {
            ensure!(zone == other, "timestamp time zone change");
            temporal(input, *from, *to, target)
        }
        (Duration(from), Duration(to)) => temporal(input, *from, *to, target),
        (source, _) => bail!("unsupported exact conversion from {source} to {target}"),
    }
}

fn decimal<S: DecimalType>(input: &ArrayRef, target: &DataType) -> Result<ArrayRef>
where
    S::Native: Into<i256>,
{
    let values = input
        .as_primitive_opt::<S>()
        .context("expected a decimal array")?;
    validate_decimal_precision_and_scale::<S>(values.precision(), values.scale())?;
    if input.data_type() == target {
        values.validate_decimal_precision(values.precision())?;
        return Ok(input.clone());
    }
    match *target {
        DataType::Decimal32(p, s) => {
            rescale::<S, Decimal32Type>(values, p, s, |v| i32::try_from(v.to_i128()?).ok())
        }
        DataType::Decimal64(p, s) => {
            rescale::<S, Decimal64Type>(values, p, s, |v| i64::try_from(v.to_i128()?).ok())
        }
        DataType::Decimal128(p, s) => rescale::<S, Decimal128Type>(values, p, s, |v| v.to_i128()),
        DataType::Decimal256(p, s) => rescale::<S, Decimal256Type>(values, p, s, Some),
        _ => bail!("expected a decimal target, got {target}"),
    }
}

fn rescale<S: DecimalType, D: DecimalType>(
    input: &PrimitiveArray<S>,
    precision: u8,
    scale: i8,
    narrow: fn(i256) -> Option<D::Native>,
) -> Result<ArrayRef>
where
    S::Native: Into<i256>,
{
    validate_decimal_precision_and_scale::<D>(precision, scale)?;
    let shift = i32::from(scale) - i32::from(input.scale());
    // The difference of two valid scales can exceed 76. Only zero can then
    // be represented exactly at both scales.
    let factor = i256::from(10).checked_pow(shift.unsigned_abs());
    let source_precision = input.precision();
    let output = input.try_unary::<_, D, anyhow::Error>(|v| {
        ensure!(
            S::is_valid_decimal_precision(v, source_precision),
            "invalid source precision"
        );
        let v = v.into();
        let adjusted = if shift == 0 || v == i256::ZERO {
            v
        } else if shift > 0 {
            factor
                .and_then(|f| v.checked_mul(f))
                .context("decimal overflow")?
        } else {
            let (quotient, remainder) = factor
                .and_then(|f| v.checked_div_rem(f))
                .context("decimal would lose precision")?;
            ensure!(remainder == i256::ZERO, "decimal would lose precision");
            quotient
        };
        let result = narrow(adjusted).context("decimal width overflow")?;
        ensure!(
            D::is_valid_decimal_precision(result, precision),
            "decimal exceeds target precision"
        );
        Ok(result)
    })?;
    Ok(Arc::new(output.with_precision_and_scale(precision, scale)?))
}

fn ticks_per_second(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    }
}

fn temporal(input: &ArrayRef, from: TimeUnit, to: TimeUnit, target: &DataType) -> Result<ArrayRef> {
    if from == to {
        return Ok(input.clone());
    }
    let from = ticks_per_second(from);
    let to = ticks_per_second(to);
    // All eight temporal layouts store signed i64 ticks. Retag the buffers
    // only after checking the logical kind and zone in cast_exact.
    let ticks = Int64Array::from(
        input
            .to_data()
            .into_builder()
            .data_type(DataType::Int64)
            .build()?,
    );
    let scaled = if to > from {
        ticks.try_unary::<_, Int64Type, _>(|v| v.checked_mul(to / from).context("time overflow"))?
    } else {
        let divisor = from / to;
        ticks.try_unary::<_, Int64Type, anyhow::Error>(|v| {
            ensure!(v % divisor == 0, "time would lose precision");
            Ok(v / divisor)
        })?
    };
    Ok(make_array(
        scaled
            .into_data()
            .into_builder()
            .data_type(target.clone())
            .build()?,
    ))
}

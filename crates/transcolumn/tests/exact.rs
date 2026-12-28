#![cfg(feature = "ipc")]

use anyhow::Result;
use arrow_array::{
    Array, ArrayRef, Decimal32Array, Decimal256Array, DurationNanosecondArray, DurationSecondArray,
    TimestampNanosecondArray, TimestampSecondArray, new_empty_array,
};
use arrow_buffer::i256;
use arrow_ipc::reader::FileReader;
use arrow_schema::{DataType::*, TimeUnit::*};
use std::{io::Cursor, sync::Arc};
use transcolumn::cast_exact;

#[test]
fn every_pair_within_each_matrix_matches_pyarrow() -> Result<()> {
    let input = Cursor::new(include_bytes!("fixtures/precision.arrow"));
    let batch = FileReader::try_new(input, None)?.next().unwrap()?;
    assert_eq!((batch.num_columns(), batch.num_rows()), (16, 5));
    for group in batch.columns().as_chunks::<4>().0 {
        for source in group {
            for expected in group {
                let actual = cast_exact(source, expected.data_type())?;
                assert_eq!(actual.to_data(), expected.to_data());
                let slice = cast_exact(&source.slice(1, 3), expected.data_type())?;
                assert_eq!(slice.to_data(), expected.slice(1, 3).to_data());
            }
        }
    }
    Ok(())
}

fn decimal(value: i256, precision: u8, scale: i8) -> ArrayRef {
    Arc::new(
        Decimal256Array::from(vec![value])
            .with_precision_and_scale(precision, scale)
            .unwrap(),
    )
}

#[test]
fn precision_and_scale_limits_include_both_signs() -> Result<()> {
    for (ty, p) in [
        (Decimal32(9, 9), 9u8),
        (Decimal64(18, 18), 18),
        (Decimal128(38, 38), 38),
        (Decimal256(76, 76), 76),
    ] {
        let limit = i256::from(10).checked_pow(p.into()).unwrap();
        for sign in [i256::ONE, i256::MINUS_ONE] {
            let value = decimal(sign * (limit - i256::ONE), p, p as i8);
            let narrow = cast_exact(&value, &ty)?;
            assert_eq!(
                cast_exact(&narrow, value.data_type())?.to_data(),
                value.to_data()
            );
            let overflow = decimal(sign * limit, 76, p as i8);
            assert!(cast_exact(&overflow, &ty).is_err());
        }
    }
    let bad: ArrayRef = Arc::new(Decimal32Array::from(vec![10]).with_precision_and_scale(1, 0)?);
    assert!(cast_exact(&bad, &Decimal256(76, 0)).is_err());
    let empty = new_empty_array(&Decimal32(1, 0));
    for ty in [
        Decimal32(0, 0),
        Decimal32(10, 0),
        Decimal64(19, 0),
        Decimal128(39, 0),
        Decimal256(77, 0),
        Decimal256(1, 2),
    ] {
        assert!(cast_exact(&empty, &ty).is_err());
    }
    Ok(())
}

#[test]
fn decimal_rejects_rounding_and_overflow_but_skips_null_payloads() -> Result<()> {
    let cents = decimal(i256::from(-101), 3, 2);
    assert!(cast_exact(&cents, &Decimal32(9, 1)).is_err());
    assert!(
        cast_exact(
            &decimal(i256::from(3_000_000_000i64), 10, 0),
            &Decimal32(9, 0)
        )
        .is_err()
    );
    assert!(cast_exact(&decimal(i256::from(9), 1, 0), &Decimal256(76, 76)).is_err());
    let small = Decimal256(76, 76);
    let large = Decimal32(1, i8::MIN);
    assert!(cast_exact(&decimal(i256::ONE, 1, i8::MIN), &small).is_err());
    assert!(cast_exact(&decimal(i256::ONE, 76, 76), &large).is_err());
    let zero = decimal(i256::ZERO, 76, 76);
    assert_eq!(
        cast_exact(&cast_exact(&zero, &large)?, &small)?.to_data(),
        zero.to_data()
    );
    let hidden: ArrayRef = Arc::new(
        Decimal32Array::new(vec![i32::MAX, -20].into(), Some(vec![false, true].into()))
            .with_precision_and_scale(2, 1)?,
    );
    let expected = Decimal32Array::from(vec![None, Some(-2)]).with_precision_and_scale(1, 0)?;
    assert_eq!(
        cast_exact(&hidden, expected.data_type())?.to_data(),
        expected.to_data()
    );
    Ok(())
}

#[test]
fn time_checks_signed_limits_remainders_kind_and_zone() -> Result<()> {
    for value in [i64::MIN, i64::MAX, i64::MIN / 1000 - 1, i64::MAX / 1000 + 1] {
        let stamp: ArrayRef = Arc::new(TimestampSecondArray::from(vec![value]));
        let span: ArrayRef = Arc::new(DurationSecondArray::from(vec![value]));
        assert!(cast_exact(&stamp, &Timestamp(Millisecond, None)).is_err());
        assert!(cast_exact(&span, &Duration(Millisecond)).is_err());
    }
    let edge: ArrayRef = Arc::new(DurationSecondArray::from(vec![
        i64::MIN / 1000,
        i64::MAX / 1000,
    ]));
    let ms = cast_exact(&edge, &Duration(Millisecond))?;
    assert_eq!(cast_exact(&ms, edge.data_type())?.to_data(), edge.to_data());
    for v in [-1001, -1, 1, 1001] {
        let ns: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![v]));
        assert!(cast_exact(&ns, &Timestamp(Microsecond, None)).is_err());
        let span: ArrayRef = Arc::new(DurationNanosecondArray::from(vec![v]));
        assert!(cast_exact(&span, &Duration(Microsecond)).is_err());
    }
    let utc = Timestamp(Second, Some("UTC".into()));
    let local = Timestamp(Second, None);
    for ty in [
        local,
        Timestamp(Second, Some("Europe/Paris".into())),
        Duration(Second),
    ] {
        assert!(cast_exact(&new_empty_array(&utc), &ty).is_err());
        assert!(cast_exact(&new_empty_array(&ty), &utc).is_err());
    }
    Ok(())
}

//! Exact scalar representations shared by JSON Lines and delimited text.
use anyhow::{Context, Result, ensure};
use arrow_array::{
    builder::{ArrayBuilder, PrimitiveBuilder},
    types::{Decimal128Type, DecimalType},
};
use arrow_schema::{DataType, Field};

pub(crate) fn supported(field: &Field) -> bool {
    let ty = field.data_type();
    field.extension_type_name().is_none()
        && (ty.is_integer()
            || matches!(
                ty,
                DataType::Boolean
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Decimal128(_, 0..)
                    | DataType::Timestamp(..)
                    | DataType::Date32
            ))
}

pub(crate) fn decimal(text: &str, precision: u8, scale: i8) -> Result<i128> {
    // A sign, a leading zero and the decimal point may accompany the digits.
    ensure!(text.len() <= usize::from(precision) + 3, "decimal too long");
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

pub(crate) fn builder<T: ArrayBuilder>(column: &mut dyn ArrayBuilder) -> &mut T {
    column
        .as_any_mut()
        .downcast_mut()
        .expect("builder matches checked schema")
}

/// Append an integer or a temporal value in the schema's native units.
pub(crate) fn append_integer(
    column: &mut dyn ArrayBuilder,
    ty: &DataType,
    n: Option<i128>,
) -> Result<()> {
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
    Ok(())
}

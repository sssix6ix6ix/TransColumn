//! Streaming JSON Lines (NDJSON) with an explicit, flat Arrow schema.
//!
//! Each UTF-8 line must contain one object. Keys may arrive in any order.
//! Missing keys and explicit nulls are allowed only for nullable fields.
//! Unknown and duplicate keys are errors. Output always includes every key.
//!
//! Integers, Date32 (days) and Timestamp (ticks in the declared unit) use
//! integer JSON tokens. The epoch is 1970-01-01. The schema carries the time
//! zone, if any. Decimal128 uses canonical fixed-point strings with exactly
//! the declared number of fractional digits. Boolean and Utf8/LargeUtf8 use
//! JSON booleans and strings. Other types, including lists, are rejected.
//!
//! ```no_run
//! # use std::{fs::File, io::BufReader};
//! # fn convert(schema: arrow_schema::SchemaRef) -> anyhow::Result<()> {
//! use transcolumn::{arrow_stream::Target, json_lines, routing::Format};
//!
//! let input = BufReader::new(File::open("rows.jsonl")?);
//! let rows = json_lines::Reader::try_new(input, schema, 8192)?;
//! Target::Parquet.write_file(rows, "rows.parquet", |file, schema| {
//!     Ok(parquet::arrow::ArrowWriter::try_new(file, schema, None)?)
//! })?;
//! Format::Parquet.to(json_lines::OUTPUT)?
//!     .plan("rows.parquet", Default::default())?
//!     .execute("copy.jsonl")?;
//! # Ok(())
//! # }
//! ```

mod reader;
mod writer;

pub use reader::Reader;
pub use writer::{OUTPUT, Writer};

use std::collections::HashMap;

use anyhow::{Result, ensure};
use arrow_array::types::{Decimal128Type, validate_decimal_precision_and_scale};
use arrow_schema::{DataType, Schema};

fn path(name: &str) -> String {
    format!("$[{}]", serde_json::Value::from(name))
}

fn fields(schema: &Schema) -> Result<HashMap<String, usize>> {
    let mut indices = HashMap::new();
    for (i, field) in schema.fields().iter().enumerate() {
        let ty = field.data_type();
        ensure!(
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
                    )),
            "unsupported JSON Lines field {} ({ty} or Arrow extension)",
            path(field.name())
        );
        if let DataType::Decimal128(p, s) = ty {
            validate_decimal_precision_and_scale::<Decimal128Type>(*p, *s)
                .map_err(|e| anyhow::anyhow!("{}: {e}", path(field.name())))?;
        }
        if let DataType::Timestamp(_, Some(zone)) = ty {
            ensure!(!zone.is_empty(), "{}: empty time zone", path(field.name()));
        }
        ensure!(
            indices.insert(field.name().clone(), i).is_none(),
            "duplicate JSON Lines field {}",
            path(field.name())
        );
    }
    Ok(indices)
}

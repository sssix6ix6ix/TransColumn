//! Print one JSON record per block for the Lance interoperability check.
use anyhow::{Context, Result};
use serde_json::json;
use transcolumn::lance::{Representation, inspect_i32};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a Lance file")?;
    let bytes = std::fs::read(path)?;
    for block in inspect_i32(&bytes)? {
        let encoding = match block.representation {
            Representation::Flat { values } => json!({"flat": values}),
            Representation::InlineBitpacking { bits, packed } => {
                json!({"packed": packed, "bits": bits})
            }
            Representation::Constant(value) => json!({"constant": value}),
            Representation::ReadValues(reason) => json!({"read_values": format!("{reason:?}")}),
        };
        println!(
            "{}",
            json!({
                "page": block.page, "rows": block.rows, "encoding": encoding,
                "stored_bytes": block.stored_bytes, "null_count": block.null_count,
            })
        );
    }
    Ok(())
}

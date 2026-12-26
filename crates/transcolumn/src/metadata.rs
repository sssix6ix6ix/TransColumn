use crate::format::KeyValue;
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use polars_arrow_format::ipc::{MessageHeaderRef, MessageRef, planus::ReadAsRoot};

pub(super) fn check_row_count_change(entries: Option<&[KeyValue]>) -> Result<()> {
    for entry in entries.unwrap_or_default() {
        let Some(value) = &entry.value else { continue };
        match entry.key.as_slice() {
            b"pandas" => check_pandas(value)?,
            b"ARROW:schema" => check_arrow_schema(value).context("checking ARROW:schema")?,
            _ => {}
        }
    }
    Ok(())
}

fn check_pandas(value: &[u8]) -> Result<()> {
    let pandas: serde_json::Value =
        serde_json::from_slice(value).context("reading pandas metadata")?;
    if let Some(columns) = pandas["index_columns"].as_array() {
        ensure!(
            !columns.iter().any(|column| column["kind"] == "range"),
            "cannot change the row range of a virtual pandas RangeIndex"
        );
    }
    Ok(())
}

fn check_arrow_schema(value: &[u8]) -> Result<()> {
    // Accept the raw IPC message and both legacy and continuation-prefixed frames.
    let bytes = STANDARD.decode(value)?;
    let continuation = bytes.strip_prefix(&[0xff; 4]);
    let framed = continuation.unwrap_or(&bytes);
    let (size, payload) = framed
        .split_first_chunk::<4>()
        .context("missing IPC length")?;
    let length = u32::from_le_bytes(*size) as usize;
    let message = if continuation.is_some() || length == payload.len() {
        payload.get(..length).context("short IPC message")?
    } else {
        &bytes
    };
    let Some(MessageHeaderRef::Schema(schema)) = MessageRef::read_as_root(message)?.header()?
    else {
        anyhow::bail!("missing Arrow schema");
    };
    if let Some(entries) = schema.custom_metadata()? {
        for entry in entries {
            let entry = entry?;
            if matches!(entry.key(), Ok(Some("pandas")))
                && let Some(pandas) = entry.value()?
            {
                check_pandas(pandas.as_bytes())?;
            }
        }
    }
    Ok(())
}

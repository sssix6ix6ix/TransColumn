use super::format::{FileMetaData, KeyValue};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use polars_arrow_format::ipc::{MessageHeaderRef, MessageRef, planus::ReadAsRoot};
use polars_parquet_format::FieldRepetitionType;

pub(super) fn check_columns(file: &FileMetaData) -> Result<()> {
    // Schema elements are in pre-order. Keep the remaining child counts and
    // repetition state of the current path, including any repeated ancestors.
    let (root, fields) = file.schema.split_first().context("missing schema")?;
    let mut parents = vec![(root.num_children.context("missing root group")?, false)];
    let mut path = Vec::new();
    let mut leaf = 0;
    for field in fields {
        let (remaining, ancestor_repeated) = parents.last_mut().context("extra schema element")?;
        ensure!(*remaining > 0, "invalid schema child count");
        *remaining -= 1;
        let repeated =
            *ancestor_repeated || field.repetition_type == Some(FieldRepetitionType::REPEATED);
        path.push(field.name.as_str());
        if let Some(kind) = field.type_ {
            for group in &file.row_groups {
                let column = group
                    .columns
                    .get(leaf)
                    .and_then(|c| c.meta_data.as_ref())
                    .context("missing column metadata")?;
                ensure!(
                    column.type_ == kind && column.path_in_schema == path,
                    "column {leaf} does not match schema"
                );
                ensure!(
                    column.num_values == group.num_rows
                        || (repeated && group.num_rows > 0 && column.num_values > group.num_rows),
                    "inconsistent value count for column {leaf}"
                );
            }
            leaf += 1;
            path.pop();
        } else {
            parents.push((field.num_children.context("missing child count")?, repeated));
        }
        while matches!(parents.last(), Some((0, _))) {
            parents.pop();
            path.pop();
        }
    }
    ensure!(
        parents.is_empty() || (fields.is_empty() && root.num_children == Some(0)),
        "incomplete schema"
    );
    ensure!(
        file.row_groups
            .iter()
            .all(|group| group.columns.len() == leaf),
        "invalid column count"
    );
    Ok(())
}

pub(super) fn check_no_virtual_index(entries: Option<&[KeyValue]>) -> Result<()> {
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
            "cannot preserve a virtual pandas RangeIndex"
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

pub(super) fn compatible(left: &FileMetaData, right: &FileMetaData) -> bool {
    left.schema == right.schema
        && left.column_orders == right.column_orders
        && same_key_value_metadata(
            left.key_value_metadata.as_deref(),
            right.key_value_metadata.as_deref(),
        )
}

fn same_key_value_metadata(left: Option<&[KeyValue]>, right: Option<&[KeyValue]>) -> bool {
    let left = left.unwrap_or_default();
    let right = right.unwrap_or_default();
    if left == right {
        return true;
    }
    if left.len() != right.len() {
        return false;
    }
    // Keep the relative order of repeated keys for readers that use their last value.
    let mut left: Vec<_> = left.iter().collect();
    let mut right: Vec<_> = right.iter().collect();
    left.sort_by(|a, b| a.key.cmp(&b.key));
    right.sort_by(|a, b| a.key.cmp(&b.key));
    left == right
}

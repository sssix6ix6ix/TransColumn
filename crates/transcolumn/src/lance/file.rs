use super::proto::{Column, Descriptor, Encoding, Location, Schema};
use anyhow::{Context, Result, bail, ensure};
use prost::Message;
use std::ops::Range;

// Bound the number of structures allocated from repeated protobuf fields.
pub(super) const METADATA_LIMIT: usize = 1 << 20;

pub(super) fn direct(encoding: Option<Encoding>, expected: &str) -> Result<Vec<u8>> {
    let Some(Location::Direct(direct)) = encoding.and_then(|e| e.location) else {
        bail!("expected direct Lance encoding for {expected}");
    };
    let any = direct.encoding.context("missing Lance encoding")?;
    ensure!(
        any.type_url.rsplit('/').next() == Some(expected),
        "unexpected Lance encoding type {}",
        any.type_url
    );
    Ok(any.value)
}

pub(super) fn range(offset: u64, size: u64, limit: usize) -> Result<Range<usize>> {
    let start = usize::try_from(offset)?;
    let end = start
        .checked_add(usize::try_from(size)?)
        .filter(|end| *end <= limit)
        .context("Lance buffer outside section")?;
    Ok(start..end)
}

pub(super) fn offset(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(*bytes.first_chunk().unwrap())
}

pub(super) fn entry(bytes: &[u8], limit: usize) -> Result<Range<usize>> {
    let span = range(offset(bytes), offset(&bytes[8..]), limit)?;
    ensure!(span.len() <= METADATA_LIMIT, "Lance metadata too large");
    Ok(span)
}

pub(super) struct File<'a> {
    pub data: &'a [u8],
    pub minor_version: u8,
    pub rows: u64,
    pub schema: Schema,
    pub column: Column,
}

pub(super) fn parse(bytes: &[u8]) -> Result<File<'_>> {
    // One column metadata offset pair, one global buffer (the descriptor)
    // and the 40-byte little-endian footer.
    let tail = bytes.last_chunk::<72>().context("short Lance file")?;
    let footer = &tail[32..];
    ensure!(&footer[36..] == b"LANC", "invalid Lance magic");
    ensure!(
        matches!(footer[32..36], [2, 0, 1 | 2, 0]),
        "expected Lance 2.1 or 2.2"
    );
    ensure!(
        footer[24..32] == [1, 0, 0, 0, 1, 0, 0, 0],
        "expected one Lance column and one global buffer"
    );
    let table = bytes.len() - tail.len();
    ensure!(
        offset(&footer[8..]) == table as u64 && offset(&footer[16..]) == (table + 16) as u64,
        "invalid Lance offset tables"
    );
    let column = entry(tail, table)?;
    ensure!(
        offset(footer) == column.start as u64 && column.end == table,
        "invalid Lance column metadata range"
    );
    let schema = entry(&tail[16..], column.start)?;
    let data = &bytes[..schema.start];
    let descriptor = Descriptor::decode(&bytes[schema])?;
    let schema = descriptor.schema.context("missing Lance schema")?;
    let [field] = schema.fields.as_slice() else {
        bail!("expected one Lance field");
    };
    ensure!(
        field.parent == -1 && field.logical_type == "int32",
        "expected a top-level Lance Int32 field"
    );
    let column = values_column(&bytes[column])?;
    Ok(File {
        data,
        minor_version: footer[34],
        rows: descriptor.rows,
        schema,
        column,
    })
}

pub(super) fn values_column(bytes: &[u8]) -> Result<Column> {
    let mut column = Column::decode(bytes)?;
    // The Values variant is an empty message at field 1. Column wrappers
    // (zone indices, blobs) need their own interpretation of page buffers.
    ensure!(
        direct(column.encoding.take(), "lance.encodings.ColumnEncoding")? == [0x0a, 0]
            && column.offsets.is_empty()
            && column.sizes.is_empty(),
        "unsupported Lance column encoding"
    );
    Ok(column)
}

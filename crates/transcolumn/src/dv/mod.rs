//! Direct transfer of portable deletion vectors between Delta and Iceberg v3 Puffin.
mod delta;
mod portable;

pub use delta::{DeltaSidecar, DeltaTarget, PuffinVector, to_delta};

use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::ops::Range;

const ROW_POSITION_ID: i32 = 2147483645;

/// Trusted identity from the table snapshot, with the physical row count before deletes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataFile<'a> {
    /// Canonical, fully qualified location of the data file.
    pub uri: &'a str,
    /// Immutable object generation or content identifier, independent of table version.
    pub version: &'a str,
    pub rows: u64,
}

#[derive(Clone, Copy)]
pub enum Storage<'a> {
    /// Entire v1 sidecar resolved from the same Delta descriptor (storage type u or p).
    /// The offset points to the big-endian length prefix.
    External { file: &'a [u8], offset: u32 },
    /// The descriptor's Z85 pathOrInlineDv (storage type i).
    Inline(&'a str),
}

/// A resolved vector and its data file from one Delta Add action.
#[derive(Clone, Copy)]
pub struct DeltaVector<'a> {
    pub data_file: DataFile<'a>,
    pub storage: Storage<'a>,
    /// Delta sizeInBytes, including magic and excluding framing and Z85 padding.
    pub size_in_bytes: u32,
    pub cardinality: u64,
}

/// Build a complete uncompressed Puffin file with a single deletion-vector-v1 blob.
///
/// The caller resolves the sidecar, file identities and physical source ranges from
/// trusted metadata. Ranges are half-open and listed in target order. They must
/// cover the same immutable data file exactly once in its original order.
/// No data file is read. Snapshot and sequence numbers are inherited on commit.
/// Positions must be below 2^48 to bound the sparse map array in the Java reader.
pub fn to_puffin(
    dv: DeltaVector<'_>,
    target: DataFile<'_>,
    source_ranges: &[Range<u64>],
) -> Result<Vec<u8>> {
    check_binding(dv.data_file, target, source_ranges)?;
    let size = dv.size_in_bytes as usize;
    ensure!(
        size <= i32::MAX as usize - 8,
        "DV exceeds Iceberg record limit"
    );
    let decoded;
    let (payload, record) = match dv.storage {
        Storage::External { file, offset } => {
            let frame = external(file, offset, size)?;
            (frame_payload(frame)?, Some(frame))
        }
        Storage::Inline(text) => {
            decoded = inline(text, size)?;
            (decoded.as_slice(), None)
        }
    };
    portable::validate(payload, dv.cardinality, target.rows)?;

    let length = payload.len() + 8;
    let metadata = footer(length, target.uri, dv.cardinality)?;
    let footer_size = i32::try_from(metadata.len())?;
    let mut output = Vec::new();
    output.try_reserve_exact(
        length
            .checked_add(metadata.len() + 20)
            .context("Puffin size")?,
    )?;
    output.extend_from_slice(b"PFA1");
    if let Some(frame) = record {
        output.extend_from_slice(frame);
    } else {
        output.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        output.extend_from_slice(payload);
        output.extend_from_slice(&crc32fast::hash(payload).to_be_bytes());
    }
    output.extend_from_slice(b"PFA1");
    output.extend_from_slice(&metadata);
    output.extend_from_slice(&footer_size.to_le_bytes());
    output.extend_from_slice(&[0; 4]); // Uncompressed footer, no other flags.
    output.extend_from_slice(b"PFA1");
    Ok(output)
}

fn check_binding(source: DataFile<'_>, target: DataFile<'_>, ranges: &[Range<u64>]) -> Result<()> {
    ensure!(source == target, "data file, version or row count changed");
    ensure!(
        !source.version.trim().is_empty(),
        "missing immutable file version"
    );
    ensure!(
        source
            .uri
            .split_once("://")
            .is_some_and(|(scheme, path)| !scheme.is_empty() && !path.trim().is_empty()),
        "expected a fully qualified data file URI"
    );
    let mut next = 0;
    for range in ranges {
        ensure!(
            range.start == next && !range.is_empty(),
            "source row order changed"
        );
        next = range.end;
    }
    ensure!(
        next == source.rows,
        "incomplete or excessive source row coverage"
    );
    Ok(())
}

fn external(file: &[u8], offset: u32, size: usize) -> Result<&[u8]> {
    ensure!(file.first() == Some(&1), "expected a Delta DV v1 sidecar");
    ensure!(
        (1..=i32::MAX as u32).contains(&offset),
        "invalid Delta offset"
    );
    file.get(offset as usize..)
        .and_then(|tail| tail.get(..size + 8))
        .context("truncated Delta record")
}

// The two formats use the same big-endian length prefix and CRC around the bitmap.
fn frame_payload(frame: &[u8]) -> Result<&[u8]> {
    let size = frame.len().checked_sub(8).context("truncated DV frame")?;
    let (length, rest) = frame.split_at(4);
    let (data, crc) = rest.split_at(size);
    ensure!(
        length == u32::try_from(size)?.to_be_bytes(),
        "DV length mismatch"
    );
    ensure!(
        crc == crc32fast::hash(data).to_be_bytes(),
        "DV CRC mismatch"
    );
    Ok(data)
}

fn inline(text: &str, size: usize) -> Result<Vec<u8>> {
    ensure!(text.len() == size.div_ceil(4) * 5, "incorrect Z85 length");
    if size == 0 {
        // Delta EMPTY has no serialized bitmap. Emit a portable map of zero entries.
        let mut data = portable::MAGIC.to_le_bytes().to_vec();
        data.extend_from_slice(&0u64.to_le_bytes());
        return Ok(data);
    }
    let mut data = z85::decode(text)?;
    ensure!(
        data.len() == size.next_multiple_of(4) && data[size..].iter().all(|&byte| byte == 0),
        "invalid Delta Z85 padding"
    );
    data.truncate(size);
    Ok(data)
}

fn footer(length: usize, uri: &str, count: u64) -> Result<Vec<u8>> {
    let metadata = json!({"blobs": [{
        "type": "deletion-vector-v1",
        "fields": [ROW_POSITION_ID],
        "snapshot-id": -1,
        "sequence-number": -1,
        "offset": 4,
        "length": length,
        "properties": {"referenced-data-file": uri, "cardinality": count.to_string()}
    }]});
    Ok(serde_json::to_vec(&metadata)?)
}

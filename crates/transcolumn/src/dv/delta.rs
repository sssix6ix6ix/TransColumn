use super::{DataFile, ROW_POSITION_ID, check_binding, frame_payload, portable};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::ops::Range;
use uuid::Uuid;

/// One live Iceberg position delete and the Parquet file it references.
/// Resolve these fields from the same snapshot, independently of the Puffin footer.
#[derive(Clone, Copy)]
pub struct PuffinVector<'a> {
    pub format_version: u32,
    pub data_file: DataFile<'a>,
    /// Iceberg data file format from the manifest.
    pub data_file_format: &'a str,
    /// Any additional applicable deletes, including equality deletes.
    pub has_other_deletes: bool,
    /// Complete Puffin file.
    pub file: &'a [u8],
    /// Iceberg content_offset.
    pub offset: u64,
    /// Iceberg content_size_in_bytes, including the length and CRC.
    pub length: u64,
    /// Delete file record_count.
    pub cardinality: u64,
}

/// Resolved protocol, table property and file identity for a Delta Add action.
#[derive(Clone, Copy)]
pub struct DeltaTarget<'a> {
    /// Physical rows must match stats.numRecords, before applying any deletes.
    pub data_file: DataFile<'a>,
    pub min_reader_version: i32,
    pub min_writer_version: i32,
    pub reader_features: &'a [&'a str],
    pub writer_features: &'a [&'a str],
    /// Effective delta.enableDeletionVectors property (false when absent).
    pub enable_deletion_vectors: bool,
    /// Replacing or combining an existing Delta DV is unsupported.
    pub has_deletion_vector: bool,
}

/// A new external file and the JSON value of add.deletionVector.
#[derive(Debug)]
pub struct DeltaSidecar {
    /// Relative to the table root. Publish without overwriting an existing file.
    pub file_name: String,
    pub bytes: Vec<u8>,
    pub descriptor: Value,
}

/// Copy an uncompressed Iceberg DV to a Delta v1 sidecar with a relative UUID.
///
/// Only the deletionVectors feature on protocol 3/7 is supported. The caller
/// supplies trusted identities and source ranges as in [super::to_puffin], and
/// must verify schema and partition compatibility. This function neither reads
/// the Parquet file nor commits a transaction. When publishing, record the
/// physical numRecords and mark pre-delete statistics as wide bounds.
pub fn to_delta(
    source: PuffinVector<'_>,
    target: DeltaTarget<'_>,
    source_ranges: &[Range<u64>],
) -> Result<DeltaSidecar> {
    check_protocol(target)?;
    ensure!(source.format_version == 3, "expected Iceberg v3");
    ensure!(
        source.data_file_format == "PARQUET",
        "expected PARQUET data file"
    );
    ensure!(!source.has_other_deletes, "cannot discard other deletes");
    ensure!(
        source.data_file.rows <= i64::MAX as u64,
        "numRecords exceeds Delta long"
    );
    check_binding(source.data_file, target.data_file, source_ranges)?;

    let frame = select_frame(source)?;
    let payload = frame_payload(frame)?;
    portable::validate(payload, source.cardinality, source.data_file.rows)?;

    let id = Uuid::new_v4();
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(frame.len() + 1)?;
    bytes.push(1);
    bytes.extend_from_slice(frame);
    Ok(DeltaSidecar {
        file_name: format!("deletion_vector_{id}.bin"),
        bytes,
        descriptor: json!({
            "storageType": "u",
            "pathOrInlineDv": z85::encode(id.as_bytes()),
            "offset": 1,
            "sizeInBytes": payload.len(),
            "cardinality": source.cardinality,
        }),
    })
}

fn check_protocol(target: DeltaTarget<'_>) -> Result<()> {
    ensure!(
        target.min_reader_version == 3,
        "expected minReaderVersion 3"
    );
    ensure!(
        target.min_writer_version == 7,
        "expected minWriterVersion 7"
    );
    ensure!(
        target.reader_features == ["deletionVectors"],
        "expected only deletionVectors in readerFeatures"
    );
    ensure!(
        target.writer_features == ["deletionVectors"],
        "expected only deletionVectors in writerFeatures"
    );
    ensure!(
        target.enable_deletion_vectors,
        "delta.enableDeletionVectors must be true"
    );
    ensure!(
        !target.has_deletion_vector,
        "cannot replace an existing Delta DV"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Footer {
    blobs: Vec<Blob>,
}

// Fail closed on compression-codec and other extensions outside this subset.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct Blob {
    r#type: String,
    fields: Vec<i32>,
    snapshot_id: i64,
    sequence_number: i64,
    offset: u64,
    length: u64,
    properties: Properties,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct Properties {
    referenced_data_file: String,
    cardinality: String,
}

fn read_footer(file: &[u8]) -> Result<(&[u8], Footer)> {
    ensure!(
        file.len() >= 20 && file.starts_with(b"PFA1") && file.ends_with(b"PFA1"),
        "expected Puffin PFA1"
    );
    let (prefix, tail) = file.split_at(file.len() - 12);
    ensure!(
        tail[4..8] == [0; 4],
        "unsupported Puffin footer flags or compression"
    );
    let size = usize::try_from(i32::from_le_bytes(tail[..4].try_into()?))
        .context("invalid Puffin footer length")?;
    let start = prefix
        .len()
        .checked_sub(size)
        .context("truncated Puffin footer")?;
    ensure!(
        start >= 8 && &prefix[start - 4..start] == b"PFA1",
        "missing Puffin footer magic"
    );
    Ok((
        &file[..start - 4],
        serde_json::from_slice(&prefix[start..])?,
    ))
}

// Match both the manifest location and the file URI. Require tightly packed
// records so another blob cannot overlap the selected DV or point into the footer.
fn select_frame(source: PuffinVector<'_>) -> Result<&[u8]> {
    let (prefix, footer) = read_footer(source.file)?;
    let mut next = 4;
    let mut selected = None;
    for blob in footer.blobs {
        ensure!(
            blob.r#type == "deletion-vector-v1" && blob.fields == [ROW_POSITION_ID],
            "expected a row-position deletion-vector-v1"
        );
        ensure!(
            blob.snapshot_id == -1 && blob.sequence_number == -1,
            "expected inherited snapshot and sequence numbers"
        );
        ensure!(
            blob.offset == next && (20..=i32::MAX as u64).contains(&blob.length),
            "invalid Puffin DV offset or length"
        );
        next = blob
            .offset
            .checked_add(blob.length)
            .context("Puffin range overflow")?;
        ensure!(next <= prefix.len() as u64, "DV enters Puffin footer");
        if blob.properties.referenced_data_file == source.data_file.uri {
            ensure!(selected.is_none(), "multiple DVs for the same data file");
            ensure!(
                (blob.offset, blob.length) == (source.offset, source.length),
                "DV location differs from manifest"
            );
            ensure!(
                blob.properties.cardinality == source.cardinality.to_string(),
                "DV cardinality differs from manifest"
            );
            selected = Some(&prefix[blob.offset as usize..next as usize]);
        }
    }
    ensure!(next == prefix.len() as u64, "unaccounted Puffin bytes");
    selected.context("missing DV for the referenced data file")
}

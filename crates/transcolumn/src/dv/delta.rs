use super::{DataFile, check_binding, frame_payload, portable, puffin};
use anyhow::{Result, ensure};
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

    let frame = puffin::select_frame(source)?;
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

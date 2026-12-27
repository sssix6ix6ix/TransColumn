use super::{PuffinVector, ROW_POSITION_ID, portable};
use anyhow::{Context, Result, ensure};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};

pub(super) enum Record<'a> {
    /// Validated Delta length, payload and CRC. Copy the complete frame verbatim.
    Framed(&'a [u8]),
    Inline(&'a [u8]),
    Positions(&'a RoaringTreemap),
}

pub(super) struct Puffin {
    bytes: Vec<u8>,
    blobs: Vec<Blob>,
}

impl Puffin {
    pub(super) fn new() -> Self {
        Self {
            bytes: b"PFA1".to_vec(),
            blobs: vec![],
        }
    }

    pub(super) fn push(&mut self, uri: &str, count: u64, record: Record<'_>) -> Result<()> {
        let offset = self.bytes.len();
        match record {
            Record::Framed(frame) => {
                self.bytes.try_reserve(frame.len())?;
                self.bytes.extend_from_slice(frame);
            }
            Record::Inline(data) => self.write_payload(data.len(), |out| {
                out.extend_from_slice(data);
                Ok(())
            })?,
            Record::Positions(positions) => {
                // Magic and map count, then a high key and a Roaring32 bitmap per entry.
                let size = positions
                    .bitmaps()
                    .try_fold(12usize, |n, (_, bitmap)| {
                        n.checked_add(4)?.checked_add(bitmap.serialized_size())
                    })
                    .context("Roaring size overflow")?;
                self.write_payload(size, |out| {
                    out.extend_from_slice(&portable::MAGIC.to_le_bytes());
                    positions.serialize_into(out)?;
                    Ok(())
                })?;
            }
        }
        self.blobs.push(Blob {
            r#type: "deletion-vector-v1".into(),
            fields: vec![ROW_POSITION_ID],
            snapshot_id: -1,
            sequence_number: -1,
            offset: offset as u64,
            length: (self.bytes.len() - offset) as u64,
            properties: Properties {
                referenced_data_file: uri.into(),
                cardinality: count.to_string(),
            },
        });
        Ok(())
    }

    fn write_payload(
        &mut self,
        size: usize,
        write: impl FnOnce(&mut Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            size <= i32::MAX as usize - 8,
            "DV exceeds Iceberg record limit"
        );
        self.bytes.try_reserve(size + 8)?;
        self.bytes.extend_from_slice(&(size as u32).to_be_bytes());
        let start = self.bytes.len();
        write(&mut self.bytes)?;
        let payload = &self.bytes[start..];
        ensure!(payload.len() == size, "unexpected DV payload size");
        let crc = crc32fast::hash(payload);
        self.bytes.extend_from_slice(&crc.to_be_bytes());
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Vec<u8>> {
        let metadata = serde_json::to_vec(&Footer { blobs: self.blobs })?;
        let size = i32::try_from(metadata.len())?;
        self.bytes.try_reserve_exact(metadata.len() + 16)?;
        self.bytes.extend_from_slice(b"PFA1");
        self.bytes.extend_from_slice(&metadata);
        self.bytes.extend_from_slice(&size.to_le_bytes());
        self.bytes.extend_from_slice(&[0; 4]); // Uncompressed footer, no other flags.
        self.bytes.extend_from_slice(b"PFA1");
        Ok(self.bytes)
    }
}

#[derive(Deserialize, Serialize)]
struct Footer {
    blobs: Vec<Blob>,
}

// Fail closed on compression-codec and other extensions outside this subset.
#[derive(Deserialize, Serialize)]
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

#[derive(Deserialize, Serialize)]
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
pub(super) fn select_frame(source: PuffinVector<'_>) -> Result<&[u8]> {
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

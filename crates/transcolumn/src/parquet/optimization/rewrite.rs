use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{Encoding, FieldRepetitionType, Type};

use crate::parquet::format::{ColumnMetaData, RowGroup, SchemaElement};
use crate::parquet::input::Input;
use crate::parquet::pages::{Change, Compression};
use crate::parquet::transform::{Operation, transform};

/// Zero-based coordinates in the output. Row groups count continuously across
/// all inputs, including empty groups. Columns are physical leaves in schema order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Chunk {
    pub row_group: usize,
    pub column: usize,
}

/// What happened to an explicitly selected chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rewrite {
    ByteStreamSplit,
    /// The entire chunk was copied verbatim for this reason.
    Copied(&'static str),
}

/// Merge local files in input order, changing PLAIN to BYTE_STREAM_SPLIT only
/// in the specified flat INT64 chunks. Keep the codec, page boundaries, levels,
/// statistics and Bloom filters. No size comparison is performed.
///
/// Only one page at a time is transposed. The report includes every requested
/// chunk, including unsupported ones copied unchanged. Duplicate or out-of-range
/// coordinates, inconsistent metadata, checksum failures and I/O errors abort
/// publication. The destination must not exist.
///
/// ```no_run
/// use transcolumn::parquet_optimization::{Chunk, rewrite_byte_stream_split};
/// let selected = [Chunk { row_group: 0, column: 1 }];
/// let report = rewrite_byte_stream_split(&["a.parquet", "b.parquet"], "out.parquet", &selected)?;
/// println!("{:?}", report[&selected[0]]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn rewrite_byte_stream_split(
    inputs: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    selected: &[Chunk],
) -> Result<BTreeMap<Chunk, Rewrite>> {
    let pending: BTreeSet<_> = selected.iter().copied().collect();
    ensure!(pending.len() == selected.len(), "duplicate chunk selection");
    let mut selection = Selection {
        pending,
        report: BTreeMap::new(),
    };
    transform(inputs, output.as_ref(), Operation::Rewrite(&mut selection))?;
    Ok(selection.report)
}

pub(in crate::parquet) struct Selection {
    pending: BTreeSet<Chunk>,
    report: BTreeMap<Chunk, Rewrite>,
}

impl Selection {
    pub(in crate::parquet) fn prepare(
        &mut self,
        input: &Input,
        group: &RowGroup,
        row_group: usize,
    ) -> Result<Vec<Change>> {
        let fields = input.template().schema[1..]
            .iter()
            .filter(|f| f.type_.is_some());
        let mut changes = Vec::with_capacity(group.columns.len());
        for (column, (chunk, field)) in group.columns.iter().zip(fields).enumerate() {
            let meta = chunk
                .meta_data
                .as_ref()
                .context("missing column metadata")?;
            super::check_statistics(meta, field).with_context(|| format!("column {column}"))?;
            let key = Chunk { row_group, column };
            let change = if self.pending.remove(&key) {
                match split(meta, field, input.writer().legacy_v2) {
                    Ok(change) => {
                        self.report.insert(key, Rewrite::ByteStreamSplit);
                        change
                    }
                    Err(reason) => {
                        self.report.insert(key, Rewrite::Copied(reason));
                        Change::CheckedCopy
                    }
                }
            } else {
                Change::CheckedCopy
            };
            changes.push(change);
        }
        Ok(changes)
    }

    pub(in crate::parquet) fn check_complete(&self) -> Result<()> {
        if let Some(key) = self.pending.first() {
            anyhow::bail!("chunk out of range: {key:?}");
        }
        Ok(())
    }
}

fn split(
    meta: &ColumnMetaData,
    field: &SchemaElement,
    legacy_v2: bool,
) -> Result<Change, &'static str> {
    if meta.num_values == 0 {
        return Err("empty chunk");
    }
    if meta.type_ != Type::INT64 {
        return Err("expected INT64");
    }
    if meta.path_in_schema.len() != 1
        || !matches!(
            field.repetition_type,
            Some(FieldRepetitionType::OPTIONAL | FieldRepetitionType::REQUIRED)
        )
    {
        return Err("nested or repeated field");
    }
    if meta.dictionary_page_offset.is_some()
        || !meta.encodings.contains(&Encoding::PLAIN)
        || meta
            .encodings
            .iter()
            .any(|e| !matches!(*e, Encoding::PLAIN | Encoding::RLE))
    {
        return Err("expected PLAIN data without a dictionary and RLE levels");
    }
    let codec = Compression::from_id(meta.codec).ok_or("unsupported compression codec")?;
    if legacy_v2 && !matches!(codec, Compression::Uncompressed) {
        return Err("ambiguous legacy parquet-cpp compression");
    }
    Ok(Change::split(
        codec,
        field.repetition_type == Some(FieldRepetitionType::OPTIONAL),
    ))
}

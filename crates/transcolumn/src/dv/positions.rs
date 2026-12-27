//! Iceberg v2 snapshot planning for position delete files.
mod parquet;

use super::puffin::{Puffin, Record};
use super::{DataFile, check_identity, check_uri};
use ::parquet::file::reader::FileReader;
use anyhow::{Result, ensure};
use roaring::RoaringTreemap;
use std::collections::BTreeMap;

/// Resolved manifest metadata from one live Iceberg v2 snapshot.
#[derive(Clone, Copy, Debug)]
pub struct FileScope<'a> {
    /// Data sequence after inheritance, not the file sequence number.
    pub data_sequence_number: i64,
    pub spec_id: i32,
    /// Canonical partition tuple for this spec, including null markers.
    /// None means an unpartitioned spec. Never use it for missing metadata.
    pub partition: Option<&'a [u8]>,
}

impl FileScope<'_> {
    fn validate(self) -> Result<()> {
        ensure!(self.spec_id >= 0, "invalid partition spec ID");
        ensure!(self.data_sequence_number >= 0, "unresolved data sequence");
        Ok(())
    }

    fn same_partition(self, other: Self) -> bool {
        self.spec_id == other.spec_id && self.partition == other.partition
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V2DataFile<'a> {
    pub file: DataFile<'a>,
    pub scope: FileScope<'a>,
}

#[derive(Clone, Copy)]
pub enum DeleteContent<'a> {
    /// Decoded (file_path, pos) pairs in physical row coordinates.
    Positions(&'a [(&'a str, i64)]),
    /// Reader for the delete file. Only file_path and pos are projected.
    ParquetPositions(&'a dyn FileReader),
    /// Raw equality keys cannot identify physical positions without data.
    Equality,
}

#[derive(Clone, Copy)]
pub struct V2DeleteFile<'a> {
    pub scope: FileScope<'a>,
    /// When present, every position in this delete file must name this URI.
    pub referenced_data_file: Option<&'a str>,
    pub content: DeleteContent<'a>,
}

/// Build one Puffin file for all applicable position deletes, or None if empty.
///
/// Pass the complete live data and delete file sets from one v2 snapshot. Paths
/// are compared verbatim and never opened. Entries for removed files are ignored.
/// Applicable equality deletes fail the entire conversion. Each nonempty bitmap
/// becomes one DV in URI order. When committing to v3, keep the referenced file
/// unchanged and use its spec and partition for the corresponding manifest entry.
pub fn position_deletes_to_puffin(
    files: &[V2DataFile<'_>],
    deletes: &[V2DeleteFile<'_>],
) -> Result<Option<Vec<u8>>> {
    let mut by_path = BTreeMap::new();
    for data in files {
        data.scope.validate()?;
        check_identity(data.file)?;
        ensure!(
            data.file.rows <= i64::MAX as u64,
            "invalid Iceberg record_count"
        );
        let old = by_path.insert(data.file.uri, (data, RoaringTreemap::new()));
        ensure!(old.is_none(), "duplicate live data file: {}", data.file.uri);
    }

    for delete in deletes {
        let scope = delete.scope;
        scope.validate()?;
        let mut add = |path: &str, pos: i64| -> Result<()> {
            ensure!(
                delete.referenced_data_file.is_none_or(|uri| uri == path),
                "position contradicts referenced_data_file"
            );
            let Some((data, bitmap)) = by_path.get_mut(path) else {
                // A shared delete file may outlive a target, but an empty or
                // relative file_path is not a valid reference to a removed file.
                return check_uri(path);
            };
            if !scope.same_partition(data.scope)
                || scope.data_sequence_number < data.scope.data_sequence_number
            {
                return Ok(());
            }
            ensure!(
                pos >= 0 && (pos as u64) < data.file.rows,
                "position {pos} outside {path}"
            );
            ensure!(
                pos < 1 << 48,
                "position exceeds supported Iceberg reader limit"
            );
            bitmap.insert(pos as u64);
            Ok(())
        };
        match delete.content {
            DeleteContent::Positions(rows) => {
                for &(path, pos) in rows {
                    add(path, pos)?;
                }
            }
            DeleteContent::ParquetPositions(reader) => parquet::read(reader, add)?,
            DeleteContent::Equality => {
                ensure!(
                    delete.referenced_data_file.is_none(),
                    "Equality Deletes cannot reference a single file"
                );
                let applies = files.iter().any(|data| {
                    scope.data_sequence_number > data.scope.data_sequence_number
                        && (scope.partition.is_none() || scope.same_partition(data.scope))
                });
                ensure!(
                    !applies,
                    "applicable Equality Deletes require resolved row positions"
                );
            }
        }
    }

    let mut output = None;
    for (path, (_, mut bitmap)) in by_path {
        if !bitmap.is_empty() {
            bitmap.optimize();
            output.get_or_insert_with(Puffin::new).push(
                path,
                bitmap.len(),
                Record::Positions(&bitmap),
            )?;
        }
    }
    output.map(Puffin::finish).transpose()
}

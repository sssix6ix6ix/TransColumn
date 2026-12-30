use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::thrift::protocol::TCompactOutputProtocol;
use tempfile::NamedTempFile;

use super::format::{FileMetaData, RowGroup, ThriftValue};
use super::input::Input;
use super::{layout, metadata, optimization::IntegerSelection, transform::GroupWrite};

pub(super) struct Part {
    file: NamedTempFile,
    indexes: tempfile::SpooledTempFile,
    footer: FileMetaData,
    source_rows: i64,
    bytes: u64,
    keep_indexes: bool,
}

impl Part {
    pub(super) fn new(parent: &Path, input: &Input) -> Result<Self> {
        let template = input.template();
        let mut file = NamedTempFile::new_in(parent)?;
        file.write_all(b"PAR1")?;
        let mut footer = template.clone();
        footer.num_rows = 0;
        Ok(Self {
            file,
            indexes: tempfile::spooled_tempfile_in(8 << 20, parent),
            footer,
            source_rows: template.num_rows,
            bytes: 0,
            keep_indexes: false,
        })
    }

    pub(super) fn check_compatible(&self, input: &Input, path: &Path) -> Result<()> {
        ensure!(
            metadata::compatible(&self.footer, input.template()),
            "incompatible schema or metadata in {}",
            path.display()
        );
        Ok(())
    }

    pub(super) fn should_split(&self, group: &RowGroup, target_bytes: Option<u64>) -> Result<bool> {
        // Validate the input size even when writing a single output file.
        let group_bytes = layout::compressed_size_bytes(group)?;
        Ok(!self.footer.row_groups.is_empty()
            && target_bytes.is_some_and(|limit| self.bytes.saturating_add(group_bytes) > limit))
    }

    pub(super) fn append(
        &mut self,
        input: &mut Input,
        mut group: RowGroup,
        write: GroupWrite<'_>,
    ) -> Result<()> {
        let created_by = input.template().created_by.as_deref();
        if self.footer.row_groups.is_empty() {
            self.footer.created_by = created_by.map(str::to_owned);
        } else if self.footer.created_by.as_deref() != created_by {
            ensure!(
                input.writer().compatible_with(&self.footer, &group),
                "incompatible created_by for this row group: {:?} and {:?}",
                self.footer.created_by,
                created_by
            );
        }
        // A selective rewrite derives missing offsets for mixed inputs. If no
        // input had any page index, avoid charging for entirely new indexes.
        self.keep_indexes |= !matches!(write, GroupWrite::Integers(..))
            || group
                .columns
                .iter()
                .any(|c| c.offset_index_offset.is_some() || c.column_index_offset.is_some());
        layout::write_group(
            input,
            self.file.as_file_mut(),
            &mut self.indexes,
            &mut group,
            write,
        )?;
        self.bytes += group.total_compressed_size.context("missing group size")? as u64;
        self.footer.num_rows = self
            .footer
            .num_rows
            .checked_add(group.num_rows)
            .context("row count overflow")?;
        self.footer.row_groups.push(group);
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        selection: Option<&mut IntegerSelection>,
    ) -> Result<tempfile::TempPath> {
        if self.footer.num_rows != self.source_rows {
            metadata::check_no_virtual_index(self.footer.key_value_metadata.as_deref())?;
        }
        // Arrow can reconstruct missing ordinals only if the entire file omits them.
        let groups = &mut self.footer.row_groups;
        let ordinals_fit = groups.len() <= i16::MAX as usize + 1;
        for (i, group) in groups.iter_mut().enumerate() {
            group.ordinal = ordinals_fit.then_some(i as i16);
        }
        layout::finish_indexes(
            &mut self.indexes,
            self.file.as_file_mut(),
            groups,
            self.keep_indexes,
        )?;
        if let Some(selection) = selection {
            selection.record_sizes(groups)?;
        }
        let mut footer = Vec::new();
        self.footer
            .write(&mut TCompactOutputProtocol::new(&mut footer))?;
        self.file.write_all(&footer)?;
        self.file
            .write_all(&u32::try_from(footer.len())?.to_le_bytes())?;
        self.file.write_all(b"PAR1")?;
        self.file.flush()?;
        Ok(self.file.into_temp_path())
    }
}

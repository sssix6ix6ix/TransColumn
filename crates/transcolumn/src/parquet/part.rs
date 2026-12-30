use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::thrift::protocol::TCompactOutputProtocol;
use tempfile::NamedTempFile;

use super::format::{FileMetaData, RowGroup, ThriftValue};
use super::input::Input;
use super::writer::Writer;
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
        let total = self
            .bytes
            .checked_add(group_bytes)
            .context("part size overflow")?;
        Ok(!self.footer.row_groups.is_empty() && target_bytes.is_some_and(|limit| total > limit))
    }

    pub(super) fn allows_dictionary(&self, input: &Input) -> bool {
        // The first group determines created_by, even after empty inputs.
        if self.footer.row_groups.is_empty() {
            !input.writer().short_dictionary
        } else {
            !Writer::parse(self.footer.created_by.as_deref()).short_dictionary
        }
    }

    // Encode the next group only once. If it starts a new part, keep the
    // temporary file directly. Otherwise copy its encoded pages into this
    // part and relocate indexes and filters through the normal copy path.
    pub(super) fn pack(
        &mut self,
        parent: &Path,
        input: &mut Input,
        group: RowGroup,
        row_group: usize,
        selection: &mut IntegerSelection,
        limit: u64,
    ) -> Result<Option<Self>> {
        if self.footer.row_groups.is_empty() {
            let write =
                selection.prepare(input, &group, row_group, self.allows_dictionary(input))?;
            self.append(input, group, write)?;
            return Ok(None);
        }
        let mut next = Self::new(parent, input)?;
        let write = selection.prepare(input, &group, row_group, next.allows_dictionary(input))?;
        next.append(input, group, write)?;
        let group = &next.footer.row_groups[0];
        let incompatible = self.footer.created_by != next.footer.created_by
            && (!input.writer().compatible_with(&self.footer, group)
                || (!self.allows_dictionary(input)
                    && group.columns.iter().any(|c| {
                        c.meta_data
                            .as_ref()
                            .is_some_and(|m| m.dictionary_page_offset.is_some())
                    })));
        if incompatible || self.should_split(group, Some(limit))? {
            return Ok(Some(std::mem::replace(self, next)));
        }

        let mut group = next.footer.row_groups.pop().unwrap();
        layout::finish_indexes(
            &mut next.indexes,
            next.file.as_file_mut(),
            std::slice::from_mut(&mut group),
            true,
        )?;
        let mut staged = Input::staged(next.file.into_file(), next.footer)?;
        self.append(
            &mut staged,
            group,
            GroupWrite::Packed {
                keep_indexes: next.keep_indexes,
            },
        )?;
        Ok(None)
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
        self.keep_indexes |= match write {
            GroupWrite::Packed { keep_indexes } => keep_indexes,
            GroupWrite::Integers(..) => group
                .columns
                .iter()
                .any(|c| c.offset_index_offset.is_some() || c.column_index_offset.is_some()),
            _ => true,
        };
        layout::write_group(
            input,
            self.file.as_file_mut(),
            &mut self.indexes,
            &mut group,
            write,
        )?;
        let group_bytes =
            u64::try_from(group.total_compressed_size.context("missing group size")?)?;
        self.bytes = self
            .bytes
            .checked_add(group_bytes)
            .context("part size overflow")?;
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

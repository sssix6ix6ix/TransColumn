use anyhow::{Result, ensure};
use polars_parquet_format::{CompressionCodec, ConvertedType, Encoding, Type};

use super::format::{ColumnMetaData, FileMetaData, LogicalType, RowGroup, SchemaElement};

// Readers select workarounds for all chunks in a file from one created_by tag.
#[derive(Clone, Copy)]
pub(super) struct Writer {
    pub(super) short_dictionary: bool,
    pub(super) legacy_v2: bool,
    legacy_sort_order: bool,
    legacy_binary_stats: bool,
    pub(super) modern_java: bool,
    pub(super) arrow_delta_sizes: bool,
}

impl Writer {
    pub(super) fn parse(created_by: Option<&str>) -> Self {
        let name = created_by.unwrap_or_default();
        // Arrow splits at the literal version marker first. Without one,
        // even a trailing "(build ...)" is part of the application name.
        let (app, version) = name.split_once(" version ").unwrap_or((name, ""));
        let mr = app.trim_ascii() == "parquet-mr";
        let cpp = app.trim_ascii() == "parquet-cpp";
        let number = arrow_version(version);
        let legacy_binary_stats = mr && number < (1, 8, 0);
        let java_version = version
            .strip_suffix(')')
            .and_then(|s| s.split_once(" (build "))
            .filter(|(_, build)| !build.contains(')'))
            .map_or(version, |(prefix, _)| prefix);
        let modern_java = !app.trim().is_empty()
            && !java_version.is_empty()
            && !app.contains(['(', ')', '\n', '\r'])
            && !java_version.contains(['(', ')', '\n', '\r'])
            && if mr {
                !legacy_binary_stats
                    && java_version == format!("{}.{}.{}", number.0, number.1, number.2)
            } else {
                !app.starts_with("parquet-mr")
            };
        Self {
            short_dictionary: mr && number < (1, 2, 9),
            legacy_v2: cpp && number < (2, 0, 0),
            legacy_sort_order: (mr && number < (1, 10, 0)) || (cpp && number < (1, 3, 0)),
            legacy_binary_stats,
            modern_java,
            // Arrow C++ 27 can omit complete prefixes from SizeStatistics.
            arrow_delta_sizes: app.trim_ascii() == "parquet-cpp-arrow",
        }
    }

    pub(super) fn check_dictionary_sizes(&self, file: &FileMetaData) -> Result<()> {
        // PARQUET-816: the declared size excludes the dictionary page header.
        if self.short_dictionary {
            for col in file.row_groups.iter().flat_map(|group| &group.columns) {
                ensure!(
                    !col.meta_data
                        .as_ref()
                        .is_some_and(|meta| meta.dictionary_page_offset.is_some()),
                    "unreliable dictionary size from {:?} (PARQUET-816)",
                    file.created_by
                );
            }
        }
        Ok(())
    }

    pub(super) fn compatible_with(&self, output: &FileMetaData, group: &RowGroup) -> bool {
        let dest = Self::parse(output.created_by.as_deref());
        let leaves = output.schema.iter().filter(|s| s.type_.is_some());
        group.columns.iter().zip(leaves).all(|(column, field)| {
            let Some(meta) = &column.meta_data else {
                return false;
            };
            // ARROW-10353: old readers disregard is_compressed in V2 headers.
            // PyArrow may report DATA_PAGE for V2 in encoding_stats.
            if self.legacy_v2 != dest.legacy_v2 && meta.codec != CompressionCodec::UNCOMPRESSED {
                return false;
            }
            let binary = matches!(meta.type_, Type::BYTE_ARRAY | Type::FIXED_LEN_BYTE_ARRAY);
            // PARQUET-246 and PARQUET-251 affect prefix handling and old bounds.
            if !(self.modern_java && dest.modern_java) && java_sensitive(meta, binary) {
                return false;
            }
            // Arrow also filters min_value/max_value using the writer version.
            meta.statistics.is_none()
                || ((!binary || self.legacy_binary_stats == dest.legacy_binary_stats)
                    && (self.legacy_sort_order == dest.legacy_sort_order
                        || !(binary || unsigned_or_unknown(field))))
        })
    }
}

// Arrow retains already parsed components and defaults omitted ones to zero.
// Only the patch component can have a suffix without a separating dot.
fn arrow_version(text: &str) -> (i32, i32, i32) {
    let text = text.split_once(" (").map_or(text, |(version, _)| version);
    let mut parts = text.trim_ascii().splitn(3, '.');
    let mut number = [0; 3];
    for (i, slot) in number.iter_mut().enumerate() {
        let Some(mut part) = parts.next() else { break };
        if i == 2 {
            part = part
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or_default();
        }
        if !part.bytes().all(|c| c.is_ascii_digit()) {
            break;
        }
        let Ok(value) = part.parse() else { break };
        *slot = value;
    }
    number.into()
}

pub(super) fn uses_delta_bytes(meta: &ColumnMetaData) -> bool {
    meta.encodings.contains(&Encoding::DELTA_BYTE_ARRAY)
        || meta.encoding_stats.as_ref().is_some_and(|pages| {
            pages
                .iter()
                .any(|page| page.encoding == Encoding::DELTA_BYTE_ARRAY)
        })
}

fn java_sensitive(meta: &ColumnMetaData, binary: bool) -> bool {
    uses_delta_bytes(meta)
        || (binary
            && meta
                .statistics
                .as_ref()
                .is_some_and(|s| s.min.is_some() || s.max.is_some()))
}

fn unsigned_or_unknown(field: &SchemaElement) -> bool {
    matches!(field.type_, Some(Type::INT96))
        || matches!(&field.logical_type, Some(LogicalType::Unknown(_)))
        || matches!(&field.logical_type, Some(LogicalType::Integer(int)) if !int.is_signed)
        || matches!(
            field.converted_type,
            Some(
                ConvertedType::UINT_8
                    | ConvertedType::UINT_16
                    | ConvertedType::UINT_32
                    | ConvertedType::UINT_64
            )
        )
}

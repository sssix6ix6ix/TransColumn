//! Plan Parquet → Parquet transformations or explicitly rewrite selected chunks.
//! [`plan`] does not write a file. [`rewrite_byte_stream_split`] is independent
//! of trial planning and takes explicit physical coordinates.
//! [`optimize`] compares completed outputs before publishing a file or directory.
//!
//! Each input is planned independently. Use `compression: None` to preserve
//! the per-chunk codecs (as in `merge` and `compact`), or request one codec
//! for the whole file (as in `convert`). The plan describes which lossless
//! encodings to compare. It neither runs trials nor predicts a size winner.
//!
//! ```no_run
//! use transcolumn::{Compression, parquet_optimization::{Mode, Options, plan}};
//!
//! let result = plan("input.parquet", Options {
//!     mode: Mode::Balanced,
//!     compression: Some(Compression::Zstd),
//!     ..Default::default()
//! })?;
//! for (i, group) in result.groups.iter().enumerate() {
//!     for chunk in &group.columns {
//!         println!("{i} {:?} {:?} {:?}", chunk.path, chunk.baseline, chunk.decision);
//!     }
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```

mod integers;
mod operation;
pub use operation::{Operation, Outcome, Report, Source, explain, optimize};
mod rewrite;
pub use integers::{
    IntegerBudget, IntegerChoice, IntegerEstimate, IntegerTrial, optimize_integers,
    optimize_integers_with_budget,
};
pub(super) use integers::{Request, TrialSelection};
pub(super) use rewrite::Selection;
pub use rewrite::{Chunk, Rewrite, rewrite_byte_stream_split};

use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::FieldRepetitionType;

use super::format::{ColumnChunk, ColumnMetaData, RowGroup};
use super::input::Input;
use super::{Compression, layout, writer};

pub use super::format::{LogicalType, SchemaElement, Statistics};
pub use polars_parquet_format::{CompressionCodec, ConvertedType, Encoding, TimeUnit, Type};

/// How many encodings to consider in addition to the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Retain page boundaries and encodings. No trials.
    #[default]
    Fast,
    /// By default allow two trials for chunks up to
    /// 1,048,576 values and 16 MiB of uncompressed pages.
    Balanced,
    /// By default allow all encodings (two for floats, three for integers,
    /// four for byte arrays) for chunks up to 16,777,216 values and 256 MiB of
    /// uncompressed pages.
    Smallest,
}

/// Maximum work admitted for trials on **one** column chunk. The counts
/// exclude the baseline and validation. Bytes refer to the uncompressed
/// encoded source pages including headers. For BYTE_ARRAY, the same limit
/// also applies to the total length of decoded values, counting duplicates.
/// BYTE_ARRAY trials cap both limits at the Smallest defaults even
/// with custom settings. This is separate from process memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialLimits {
    pub max_trials: usize,
    pub max_values: u64,
    pub max_uncompressed_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub mode: Mode,
    /// `None` keeps each source codec, including in heterogeneous groups.
    pub compression: Option<Compression>,
    /// Optional replacement for the mode's default limits. All must be
    /// positive. Supplying trial limits in fast mode is an error.
    pub limits: Option<TrialLimits>,
}

// Offsets into the byte arena are u32. Bound both the number of offsets
// and the materialized bytes even when a caller passes unlimited trials.
const SMALLEST_VALUES: u64 = 1 << 24;
const SMALLEST_BYTES: u64 = 256 << 20;

impl Options {
    fn trial_limits(self) -> Result<Option<TrialLimits>> {
        let defaults = match self.mode {
            Mode::Fast => {
                ensure!(self.limits.is_none(), "fast mode does not run trials");
                return Ok(None);
            }
            Mode::Balanced => TrialLimits {
                max_trials: 2,
                max_values: 1 << 20,
                max_uncompressed_bytes: 16 << 20,
            },
            Mode::Smallest => TrialLimits {
                max_trials: 4,
                max_values: SMALLEST_VALUES,
                max_uncompressed_bytes: SMALLEST_BYTES,
            },
        };
        let limits = self.limits.unwrap_or(defaults);
        ensure!(
            limits.max_trials > 0 && limits.max_values > 0 && limits.max_uncompressed_bytes > 0,
            "trial limits must be positive"
        );
        Ok(Some(limits))
    }
}

/// Original page encodings, boundaries and order are retained in both cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Baseline {
    /// The requested codec matches, or the source codec was retained.
    Copy,
    /// Only change compression of the already encoded pages.
    Recompress,
}

/// Why there are no alternative encodings to try. An error reading the
/// source is never a reason to select the baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    Fast,
    EmptyChunk,
    AllNull,
    NestedOrRepeated,
    UnsupportedType,
    /// The source uses a floating-point encoding outside the supported set.
    UnsupportedEncoding,
    ValueLimit,
    ByteLimit,
    /// Legacy prefixes or writer-specific size statistics require the baseline.
    IncompatibleWriter,
    /// Too many data pages to retain for trials.
    PageLimit,
    /// Trial output would exceed the byte budget. Discard any partial winner.
    TrialByteLimit,
    /// No sample predicted a reduction against the compressed baseline.
    NoPredictedGain,
}

/// A trial may change only the encoding. Every alternative uses the same
/// target codec and preserves the physical type, logical annotations (including
/// time units and UTC semantics), bits of each value, NULLs and row order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    BaselineOnly(SkipReason),
    /// Candidate encodings. Balanced filters these using a sample at write
    /// time. No alternative has been chosen for writing yet.
    Compare(&'static [Encoding]),
}

/// Plan in input order. Each group's columns correspond to the same leaf
/// fields, including when individual groups use different codecs or encodings.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub mode: Mode,
    /// Effective trial limits. Fast mode has none.
    pub limits: Option<TrialLimits>,
    /// Leaf schema elements in physical column order.
    pub fields: Vec<SchemaElement>,
    pub groups: Vec<RowGroupPlan>,
}

#[derive(Debug, PartialEq)]
pub struct RowGroupPlan {
    pub rows: i64,
    pub columns: Vec<ColumnPlan>,
}

/// The input facts and decision for one physical column in one row group.
#[derive(Debug, PartialEq)]
pub struct ColumnPlan {
    pub path: Vec<String>,
    pub source_codec: CompressionCodec,
    pub target_codec: CompressionCodec,
    pub source_encodings: Vec<Encoding>,
    pub num_values: i64,
    pub compressed_bytes: i64,
    pub uncompressed_bytes: i64,
    /// Original footer statistics. Both the struct and its individual
    /// fields can be absent. `Some(0)` is a measured count. Bounds retain
    /// their raw bytes and exactness flags, separately from legacy min/max.
    pub statistics: Option<Statistics>,
    pub baseline: Baseline,
    pub decision: Decision,
    /// Why ALP is excluded from FLOAT and DOUBLE trials, independently of
    /// the decision to compare other encodings.
    pub alp_exclusion: Option<&'static str>,
}

pub(super) fn alp_exclusion(kind: Type) -> Option<&'static str> {
    matches!(kind, Type::FLOAT | Type::DOUBLE)
        .then_some("ALP is experimental: no verified reader profile selected")
}

/// Plan one local Parquet file. A valid file without groups yields an empty
/// plan. Empty groups keep their positions. Invalid options, malformed files
/// and I/O failures return errors without a partial plan or an Arrow retry.
///
/// Fast mode skips page bodies for verbatim copies. Recompression and both
/// trial modes check page CRCs when present and decompress one page at a
/// time, even for chunks excluded from trials. An unsupported source codec
/// is an error when decompression is required. No mode decodes column values,
/// so these checks cannot detect arbitrary changes to unchecksummed values.
pub fn plan(path: impl AsRef<Path>, options: Options) -> Result<Plan> {
    let limits = options.trial_limits()?;
    let path = path.as_ref();
    let (mut input, groups) =
        Input::open(path).with_context(|| format!("reading {}", path.display()))?;
    check_ranges(&groups).with_context(|| format!("checking {}", path.display()))?;
    let fields: Vec<_> = input.template().schema[1..]
        .iter()
        .filter(|field| field.type_.is_some())
        .cloned()
        .collect();
    let mut plans = Vec::with_capacity(groups.len());
    for (i, group) in groups.into_iter().enumerate() {
        let mut columns = Vec::with_capacity(group.columns.len());
        for (j, (column, field)) in group.columns.into_iter().zip(&fields).enumerate() {
            let plan = plan_column(
                &mut input,
                column,
                group.num_rows,
                field,
                options.compression,
                limits,
            )
            .with_context(|| format!("{} row group {i}, column {j}", path.display()))?;
            columns.push(plan);
        }
        plans.push(RowGroupPlan {
            rows: group.num_rows,
            columns,
        });
    }
    Ok(Plan {
        mode: options.mode,
        limits,
        fields,
        groups: plans,
    })
}

// A corrupt footer can point two individually valid chunks at the same pages.
// Check physical ranges independently of the logical group and column order.
pub(super) fn check_ranges(groups: &[RowGroup]) -> Result<()> {
    let mut ranges = Vec::new();
    for column in groups.iter().flat_map(|group| &group.columns) {
        let meta = column
            .meta_data
            .as_ref()
            .context("missing column metadata")?;
        let len = meta.total_compressed_size;
        ensure!(len >= 0, "negative column size");
        if len > 0 {
            let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
            ranges.push((
                start,
                start.checked_add(len).context("column end overflow")?,
            ));
        }
    }
    ranges.sort_unstable();
    ensure!(
        ranges.windows(2).all(|w| w[0].1 <= w[1].0),
        "overlapping column chunks"
    );
    Ok(())
}

fn plan_column(
    input: &mut Input,
    mut column: ColumnChunk,
    rows: i64,
    field: &SchemaElement,
    compression: Option<Compression>,
    limits: Option<TrialLimits>,
) -> Result<ColumnPlan> {
    let meta = column
        .meta_data
        .as_ref()
        .context("missing column metadata")?;
    let target = layout::recompression(meta, compression);
    // Validate before *any* exclusion, including unsupported types and exhausted budgets.
    layout::inspect_chunk(
        input,
        &mut column,
        rows,
        target.is_some() || limits.is_some(),
    )?;
    let meta = column.meta_data.unwrap();
    check_statistics(&meta, field)?;
    let decision = decide(&meta, field, limits, Some(input.writer()));
    Ok(ColumnPlan {
        path: meta.path_in_schema,
        source_codec: meta.codec,
        target_codec: target.map_or(meta.codec, Compression::id),
        source_encodings: meta.encodings,
        num_values: meta.num_values,
        compressed_bytes: meta.total_compressed_size,
        uncompressed_bytes: meta.total_uncompressed_size,
        statistics: meta.statistics,
        baseline: if target.is_some() {
            Baseline::Recompress
        } else {
            Baseline::Copy
        },
        decision,
        alp_exclusion: alp_exclusion(meta.type_),
    })
}

fn checked_columns<'a>(
    input: &'a Input,
    group: &'a RowGroup,
    row_group: usize,
) -> impl Iterator<Item = Result<(Chunk, &'a ColumnMetaData, &'a SchemaElement)>> {
    let fields = input.template().schema[1..]
        .iter()
        .filter(|field| field.type_.is_some());
    group
        .columns
        .iter()
        .zip(fields)
        .enumerate()
        .map(move |(column, (chunk, field))| {
            let meta = chunk
                .meta_data
                .as_ref()
                .context("missing column metadata")?;
            check_statistics(meta, field).with_context(|| format!("column {column}"))?;
            Ok((Chunk { row_group, column }, meta, field))
        })
}

fn check_statistics(meta: &ColumnMetaData, field: &SchemaElement) -> Result<()> {
    if let Some(stats) = &meta.statistics {
        ensure!(
            [stats.null_count, stats.distinct_count, stats.nan_count]
                .into_iter()
                .flatten()
                .all(|n| (0..=meta.num_values).contains(&n)),
            "invalid statistics count"
        );
        if meta.path_in_schema.len() == 1
            && field.repetition_type == Some(FieldRepetitionType::REQUIRED)
        {
            ensure!(
                stats.null_count.is_none_or(|n| n == 0),
                "NULL in required column statistics"
            );
        }
    }
    Ok(())
}

fn decide(
    meta: &ColumnMetaData,
    field: &SchemaElement,
    limits: Option<TrialLimits>,
    output_writer: Option<&writer::Writer>,
) -> Decision {
    use Decision::BaselineOnly;
    let Some(limits) = limits else {
        return BaselineOnly(SkipReason::Fast);
    };
    if meta.num_values == 0 {
        return BaselineOnly(SkipReason::EmptyChunk);
    }
    if meta.path_in_schema.len() != 1
        || !matches!(
            field.repetition_type,
            Some(FieldRepetitionType::REQUIRED | FieldRepetitionType::OPTIONAL)
        )
    {
        return BaselineOnly(SkipReason::NestedOrRepeated);
    }
    let trials = match trial_encodings(meta, field, output_writer) {
        Ok(encodings) => encodings,
        Err(reason) => return BaselineOnly(reason),
    };
    if meta.statistics.as_ref().and_then(|s| s.null_count) == Some(meta.num_values) {
        return BaselineOnly(SkipReason::AllNull);
    }
    let binary = meta.type_ == Type::BYTE_ARRAY;
    if meta.num_values as u64 > limits.max_values
        || binary && meta.num_values as u64 > SMALLEST_VALUES
    {
        return BaselineOnly(SkipReason::ValueLimit);
    }
    if meta.total_uncompressed_size as u64 > limits.max_uncompressed_bytes
        || binary && meta.total_uncompressed_size as u64 > SMALLEST_BYTES
    {
        return BaselineOnly(SkipReason::ByteLimit);
    }
    Decision::Compare(&trials[..limits.max_trials.min(trials.len())])
}

fn trial_encodings(
    meta: &ColumnMetaData,
    field: &SchemaElement,
    output_writer: Option<&writer::Writer>,
) -> Result<&'static [Encoding], SkipReason> {
    let trials: &'static [Encoding] = if integer_or_time(field) {
        &[
            Encoding::DELTA_BINARY_PACKED,
            Encoding::RLE_DICTIONARY,
            Encoding::PLAIN,
        ]
    } else if output_writer.is_some()
        && matches!(field.type_, Some(Type::FLOAT | Type::DOUBLE))
        && field.logical_type.is_none()
        && field.converted_type.is_none()
    {
        // Preserve existing ALP and other unsupported source encodings
        // through the baseline. Never introduce them as candidates.
        if !meta.encodings.iter().all(|e| {
            matches!(
                *e,
                Encoding::PLAIN
                    | Encoding::BYTE_STREAM_SPLIT
                    | Encoding::RLE_DICTIONARY
                    | Encoding::PLAIN_DICTIONARY
                    | Encoding::RLE
                    | Encoding::BIT_PACKED
            )
        }) {
            return Err(SkipReason::UnsupportedEncoding);
        }
        &[Encoding::BYTE_STREAM_SPLIT, Encoding::PLAIN]
    } else if let Some(writer) = output_writer
        && field.type_ == Some(Type::BYTE_ARRAY)
        && matches!(field.converted_type, None | Some(ConvertedType::UTF8))
        && matches!(field.logical_type, None | Some(LogicalType::String(_)))
    {
        if writer.modern_java {
            &[
                Encoding::DELTA_BYTE_ARRAY,
                Encoding::RLE_DICTIONARY,
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
                Encoding::PLAIN,
            ]
        } else if writer::uses_delta_bytes(meta) {
            return Err(SkipReason::IncompatibleWriter);
        } else {
            &[
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
                Encoding::RLE_DICTIONARY,
                Encoding::PLAIN,
            ]
        }
    } else {
        return Err(SkipReason::UnsupportedType);
    };
    Ok(trials)
}

fn integer_or_time(field: &SchemaElement) -> bool {
    use ConvertedType as C;
    use LogicalType as L;
    let logical = field.logical_type.as_ref();
    match field.type_ {
        Some(Type::INT32) => {
            matches!(
                field.converted_type,
                None | Some(
                    C::INT_8
                        | C::INT_16
                        | C::INT_32
                        | C::UINT_8
                        | C::UINT_16
                        | C::UINT_32
                        | C::DATE
                        | C::TIME_MILLIS
                )
            ) && match logical {
                None | Some(L::Date(_)) => true,
                Some(L::Integer(i)) => matches!(i.bit_width, 8 | 16 | 32),
                Some(L::Time(t)) => matches!(t.unit, TimeUnit::MILLIS(_)),
                _ => false,
            }
        }
        Some(Type::INT64) => {
            matches!(
                field.converted_type,
                None | Some(
                    C::INT_64
                        | C::UINT_64
                        | C::TIME_MICROS
                        | C::TIMESTAMP_MILLIS
                        | C::TIMESTAMP_MICROS
                )
            ) && match logical {
                None | Some(L::Timestamp(_)) => true,
                Some(L::Integer(i)) => i.bit_width == 64,
                Some(L::Time(t)) => matches!(t.unit, TimeUnit::MICROS(_) | TimeUnit::NANOS(_)),
                _ => false,
            }
        }
        _ => false,
    }
}

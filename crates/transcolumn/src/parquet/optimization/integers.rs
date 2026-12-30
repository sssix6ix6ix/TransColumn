use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use polars_parquet_format::FieldRepetitionType;

use super::{Chunk, Decision, Encoding, Mode, Options, SkipReason, TrialLimits};
use crate::parquet::{
    format::RowGroup,
    input::Input,
    layout,
    pages::{Change, chunk_bytes},
    transform::GroupWrite,
    writer::Writer,
};

/// Additional per-chunk limits for [super::optimize] and [optimize_integers_with_budget].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntegerBudget {
    /// Seed for Balanced's stratified sample. The default is zero.
    pub seed: u64,
    /// Maximum compressed bytes accepted across samples and whole-chunk
    /// trials, excluding the baseline. Defaults to 32 MiB for Balanced and
    /// 1,536 MiB for Smallest. Zero disables decoding and trials, keeping
    /// page validation. Fast rejects explicit budget settings.
    pub max_trial_bytes: Option<u64>,
}

/// Balanced's projection from compressed non-null values. This excludes
/// levels, page headers and indexes and is only used to shortlist trials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerEstimate {
    pub encoding: Encoding,
    pub sample_bytes: u64,
    pub estimated_payload_bytes: u64,
}

/// One trial on the whole chunk, after compression. A dictionary larger
/// than 1 MiB of PLAIN entries or incompatible with a legacy parquet-mr
/// writer tag (PARQUET-816) is skipped and has no measured size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerTrial {
    pub encoding: Encoding,
    pub block_size: Option<usize>,
    pub mini_blocks: Option<usize>,
    /// Measured compressed pages including headers and any dictionary.
    pub page_bytes: Option<u64>,
    /// Local cost including indexes, Bloom filter and column metadata.
    pub bytes: Option<u64>,
}

/// The baseline wins ties. For a baseline win the encoding and both delta
/// parameters are absent, even if the input itself used delta encoding.
/// Sizes include compressed pages (including dictionary and headers), the
/// serialized offset index and column metadata. Index and filter pointers
/// use the same provisional positions for all trials. They are relocated
/// when the file is finalized. These are local costs, not whole-file sizes.
#[derive(Debug, PartialEq, Eq)]
pub struct IntegerChoice {
    /// Whether the target codec differs from the source codec.
    pub recompressed: bool,
    pub encoding: Option<Encoding>,
    pub block_size: Option<usize>,
    /// Number of mini-blocks per block.
    pub mini_blocks: Option<usize>,
    pub baseline_bytes: u64,
    pub bytes: u64,
    /// Actual local cost after final relocation and index retention.
    /// Excludes shared row-group and file metadata.
    pub written_bytes: u64,
    /// Whether the chunk's values were decoded for trials.
    pub decoded: bool,
    pub sampled_values: usize,
    pub estimates: Vec<IntegerEstimate>,
    /// Compressed samples and complete trial pages accepted into memory,
    /// including discarded trials and excluding baseline and final writes.
    /// One more sample or page can be compressed and rejected at the limit.
    pub trial_bytes: u64,
    pub skip_reason: Option<SkipReason>,
    /// As in [super::ColumnPlan], independent of the winning encoding.
    pub alp_exclusion: Option<&'static str>,
    pub trials: Vec<IntegerTrial>,
}

/// Merge local files in input order and compare lossless encodings for
/// selected flat integers, dates and times. `None` selects all chunks.
/// Explicit coordinates use the same numbering as [super::rewrite_byte_stream_split].
/// The requested compression applies even to unselected chunks.
///
/// Each admitted chunk is decoded once. Trials reuse page boundaries,
/// definition levels and statistics. The work limits from [super::plan]
/// count distinct encodings. Balanced samples up to 4,096 non-null values
/// and tries promising encodings with 128 deltas in four mini-blocks.
/// Smallest also tries 256 and 1024 deltas in four mini-blocks
/// and 128 deltas in one mini-block.
/// Chunks outside the limits keep their baseline. Fast never decodes values.
/// A read, validation or write failure aborts the operation. The destination
/// must not exist. The complete output must beat Fast to replace it.
/// See [super::optimize] for the operation-wide size report.
pub fn optimize_integers(
    inputs: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    options: Options,
    selected: Option<&[Chunk]>,
) -> Result<BTreeMap<Chunk, IntegerChoice>> {
    optimize_integers_with_budget(inputs, output, options, selected, IntegerBudget::default())
}

/// Like [optimize_integers], with an explicit sampling seed and byte budget.
/// Only the current chunk's decoded values, current trial and best candidate
/// are retained. If a limit is reached the entire chunk keeps its baseline,
/// including the requested compression. Errors always abort the operation.
pub fn optimize_integers_with_budget(
    inputs: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    options: Options,
    selected: Option<&[Chunk]>,
    budget: IntegerBudget,
) -> Result<BTreeMap<Chunk, IntegerChoice>> {
    Ok(super::operation::run(
        inputs,
        Some(output.as_ref()),
        None,
        options,
        selected,
        budget,
        false,
    )?
    .choices)
}

pub(in crate::parquet) struct TrialSelection {
    options: Options,
    budget: IntegerBudget,
    limits: Option<TrialLimits>,
    pending: Option<BTreeSet<Chunk>>,
    recorded: usize,
    all_types: bool,
    pub(super) sources: Option<BTreeMap<Chunk, super::Source>>,
    pub(super) report: BTreeMap<Chunk, IntegerChoice>,
}

pub(in crate::parquet) struct Request {
    pub key: Chunk,
    pub decision: Option<Decision>,
    pub change: Change,
    pub optional: bool,
    pub smallest: bool,
    pub budget: IntegerBudget,
    pub allow_dictionary: bool,
    pub source_writer: Writer,
    pub byte_limit: u64,
}

impl TrialSelection {
    pub(super) fn new(
        options: Options,
        selected: Option<&[Chunk]>,
        budget: IntegerBudget,
        all_types: bool,
    ) -> Result<Self> {
        ensure!(
            options.mode != Mode::Fast || budget == IntegerBudget::default(),
            "fast mode does not run trials"
        );
        let pending = selected.map(|chunks| chunks.iter().copied().collect::<BTreeSet<_>>());
        ensure!(
            pending.as_ref().map(BTreeSet::len) == selected.map(<[Chunk]>::len),
            "duplicate chunk selection"
        );
        Ok(Self {
            options,
            budget,
            limits: options.trial_limits()?,
            pending,
            recorded: 0,
            all_types,
            sources: None,
            report: BTreeMap::new(),
        })
    }

    pub(in crate::parquet) fn runs_trials(&self) -> bool {
        self.options.mode != Mode::Fast
    }

    pub(in crate::parquet) fn prepare(
        &mut self,
        input: &Input,
        group: &RowGroup,
        row_group: usize,
        writer: Writer,
    ) -> Result<GroupWrite<'_>> {
        let allow_dictionary = !writer.short_dictionary;
        let mut requests = Vec::with_capacity(group.columns.len());
        for column in super::checked_columns(input, group, row_group) {
            let (key, meta, field) = column?;
            ensure!(
                allow_dictionary || meta.dictionary_page_offset.is_none(),
                "incompatible created_by for dictionary in column {} (PARQUET-816)",
                key.column
            );
            let selected = self.pending.as_mut().is_none_or(|p| p.remove(&key));
            let target = layout::recompression(meta, self.options.compression);
            let change = match self.options.mode {
                Mode::Fast => target.map_or(Change::Copy, Change::Recompress),
                _ => Change::Verify(target),
            };
            let decision = selected.then(|| {
                match super::decide(meta, field, self.limits, self.all_types.then_some(&writer)) {
                    Decision::Compare(_) if self.budget.max_trial_bytes == Some(0) => {
                        Decision::BaselineOnly(SkipReason::TrialByteLimit)
                    }
                    decision => decision,
                }
            });
            if let (Some(sources), Some(decision)) = (&mut self.sources, decision) {
                sources.insert(
                    key,
                    super::Source {
                        path: meta.path_in_schema.clone(),
                        encodings: meta.encodings.clone(),
                        codec: meta.codec,
                        target_codec: target.map_or(meta.codec, super::Compression::id),
                        decision,
                        allow_dictionary,
                    },
                );
            }
            requests.push(Request {
                key,
                decision,
                change,
                optional: field.repetition_type == Some(FieldRepetitionType::OPTIONAL),
                smallest: self.options.mode == Mode::Smallest,
                budget: self.budget,
                allow_dictionary,
                source_writer: *input.writer(),
                byte_limit: self
                    .limits
                    .map_or(0, |l| l.max_uncompressed_bytes.min(super::SMALLEST_BYTES)),
            });
        }
        Ok(GroupWrite::Trials(requests, &mut self.report))
    }

    pub(in crate::parquet) fn check_complete(&self) -> Result<()> {
        if let Some(key) = self.pending.as_ref().and_then(BTreeSet::first) {
            anyhow::bail!("chunk out of range: {key:?}");
        }
        Ok(())
    }

    pub(in crate::parquet) fn record_sizes(&mut self, groups: &[RowGroup]) -> Result<()> {
        let first = self.recorded;
        self.recorded = first
            .checked_add(groups.len())
            .context("group count overflow")?;
        let start = Chunk {
            row_group: first,
            column: 0,
        };
        let end = Chunk {
            row_group: self.recorded,
            column: 0,
        };
        for (key, choice) in self.report.range_mut(start..end) {
            choice.written_bytes = chunk_bytes(&groups[key.row_group - first].columns[key.column])?;
        }
        Ok(())
    }
}

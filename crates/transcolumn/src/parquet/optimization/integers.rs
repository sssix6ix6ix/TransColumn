use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Result, ensure};
use polars_parquet_format::FieldRepetitionType;

use super::{Chunk, Decision, Encoding, Mode, Options, SkipReason, TrialLimits};
use crate::parquet::{
    format::RowGroup,
    input::Input,
    layout,
    pages::Change,
    transform::{GroupWrite, Operation, transform},
};

/// One trial on the whole chunk, after compression. A dictionary larger
/// than 1 MiB of PLAIN entries or incompatible with a legacy parquet-mr
/// writer tag (PARQUET-816) is skipped and has no measured size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerTrial {
    pub encoding: Encoding,
    pub block_size: Option<usize>,
    pub mini_blocks: Option<usize>,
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
    pub encoding: Option<Encoding>,
    pub block_size: Option<usize>,
    /// Number of mini-blocks per block.
    pub mini_blocks: Option<usize>,
    pub baseline_bytes: u64,
    pub bytes: u64,
    pub skip_reason: Option<SkipReason>,
    pub trials: Vec<IntegerTrial>,
}

/// Merge local files in input order and compare lossless encodings for
/// selected flat integers, dates and times. `None` selects all chunks.
/// Explicit coordinates use the same numbering as [super::rewrite_byte_stream_split].
/// The requested compression applies even to unselected chunks.
///
/// Each admitted chunk is decoded once. Trials reuse page boundaries,
/// definition levels and statistics. The work limits from [super::plan]
/// count distinct encodings. Balanced tries 128 deltas per block in four
/// mini-blocks. Smallest also tries 256 and 1024 deltas in four mini-blocks
/// and 128 deltas in one mini-block.
/// Chunks outside the limits keep their baseline. Fast never decodes values.
/// A read, validation or write failure aborts the operation. The destination
/// must not exist.
pub fn optimize_integers(
    inputs: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    options: Options,
    selected: Option<&[Chunk]>,
) -> Result<BTreeMap<Chunk, IntegerChoice>> {
    let pending = selected.map(|chunks| chunks.iter().copied().collect::<BTreeSet<_>>());
    ensure!(
        pending.as_ref().map(BTreeSet::len) == selected.map(<[Chunk]>::len),
        "duplicate chunk selection"
    );
    let mut selection = IntegerSelection {
        options,
        limits: options.trial_limits()?,
        pending,
        allow_dictionary: true,
        report: BTreeMap::new(),
    };
    transform(inputs, output.as_ref(), Operation::Integers(&mut selection))?;
    Ok(selection.report)
}

pub(in crate::parquet) struct IntegerSelection {
    options: Options,
    limits: Option<TrialLimits>,
    pending: Option<BTreeSet<Chunk>>,
    allow_dictionary: bool,
    report: BTreeMap<Chunk, IntegerChoice>,
}

pub(in crate::parquet) struct Request {
    pub key: Chunk,
    pub decision: Option<Decision>,
    pub change: Change,
    pub optional: bool,
    pub smallest: bool,
    pub allow_dictionary: bool,
}

impl IntegerSelection {
    pub(in crate::parquet) fn prepare(
        &mut self,
        input: &Input,
        group: &RowGroup,
        row_group: usize,
    ) -> Result<GroupWrite<'_>> {
        // Part inherits created_by from the first group, even if earlier
        // inputs were empty. A short-dictionary tag affects every group.
        if row_group == 0 {
            self.allow_dictionary = !input.writer().short_dictionary;
        }
        let mut requests = Vec::with_capacity(group.columns.len());
        for column in super::checked_columns(input, group, row_group) {
            let (key, meta, field) = column?;
            ensure!(
                self.allow_dictionary || meta.dictionary_page_offset.is_none(),
                "incompatible created_by for dictionary in column {} (PARQUET-816)",
                key.column
            );
            let selected = self.pending.as_mut().is_none_or(|p| p.remove(&key));
            let target = layout::recompression(meta, self.options.compression);
            let change = match self.options.mode {
                Mode::Fast => target.map_or(Change::Copy, Change::Recompress),
                _ => Change::Verify(target),
            };
            requests.push(Request {
                key,
                decision: selected.then(|| super::decide(meta, field, self.limits)),
                change,
                optional: field.repetition_type == Some(FieldRepetitionType::OPTIONAL),
                smallest: self.options.mode == Mode::Smallest,
                allow_dictionary: self.allow_dictionary,
            });
        }
        Ok(GroupWrite::Integers(requests, &mut self.report))
    }

    pub(in crate::parquet) fn check_complete(&self) -> Result<()> {
        if let Some(key) = self.pending.as_ref().and_then(BTreeSet::first) {
            anyhow::bail!("chunk out of range: {key:?}");
        }
        Ok(())
    }
}

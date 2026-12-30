use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Result, ensure};

use super::{Chunk, IntegerBudget, IntegerChoice, Mode, Options, SkipReason, TrialSelection};
use crate::parquet::{compact_inputs, transform};

/// The input and output layout. Only Convert accepts an explicit codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// One input file. Set [Options::compression] to the requested codec.
    Convert,
    /// One or more input files in the specified order. Keep source codecs.
    Merge,
    /// One input directory. Pack sorted Parquet files in whole groups,
    /// counting compressed chunks against the target. Keep source codecs.
    Compact { target_bytes: u64 },
}

/// Why the complete output was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// No alternative was requested.
    Fast,
    /// The complete candidate was strictly smaller than Fast.
    Smaller,
    /// Fast won a tie or was smaller.
    NoSavings,
    /// Trial limits prevented a local win and the candidate did not beat Fast.
    Budget,
}

/// Final file lengths or checked totals across all parts, including metadata.
/// Candidate figures are absent in Fast mode. Chunk coordinates count across
/// all inputs and parts. Choices describe the published output, retaining
/// estimates and trial measurements even if the whole candidate was rejected.
#[derive(Debug, PartialEq, Eq)]
pub struct Report {
    pub baseline_bytes: u64,
    pub candidate_bytes: Option<u64>,
    pub written_bytes: u64,
    pub baseline_parts: usize,
    pub candidate_parts: Option<usize>,
    pub written_parts: usize,
    pub outcome: Outcome,
    pub choices: BTreeMap<Chunk, IntegerChoice>,
}

/// Optimize flat integer, time, floating-point, string and binary chunks
/// (all for `None`). FLOAT and DOUBLE trials preserve raw IEEE 754 bits and
/// compare BYTE_STREAM_SPLIT and PLAIN. Existing ALP pages stay on the baseline.
/// Stage Fast with the same inputs, requested codec and split target. Balanced and
/// Smallest also stage a complete candidate using the same per-chunk limits
/// as [super::optimize_integers_with_budget]. Only strict savings win.
///
/// The destination must not exist. Errors abort publication of both outputs.
///
/// ```no_run
/// use transcolumn::parquet_optimization::{optimize, Mode, Operation, Options};
/// let options = Options { mode: Mode::Balanced, ..Default::default() };
/// let report = optimize(&["input"], "output", Operation::Compact { target_bytes: 1 << 26 },
///                       options, None, Default::default())?;
/// assert!(report.written_bytes <= report.baseline_bytes);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn optimize(
    inputs: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    operation: Operation,
    options: Options,
    selected: Option<&[Chunk]>,
    budget: IntegerBudget,
) -> Result<Report> {
    ensure!(
        options.compression.is_some() == (operation == Operation::Convert),
        "only convert requires and accepts a compression codec"
    );
    match operation {
        Operation::Compact { target_bytes } => {
            ensure!(inputs.len() == 1, "compact requires one input directory");
            ensure!(target_bytes > 0, "target file size must be positive");
            let files = compact_inputs(inputs[0].as_ref())?;
            run(
                &files,
                output.as_ref(),
                Some(target_bytes),
                options,
                selected,
                budget,
                true,
            )
        }
        Operation::Convert | Operation::Merge => {
            ensure!(
                operation == Operation::Merge || inputs.len() == 1,
                "convert requires one input file"
            );
            run(
                inputs,
                output.as_ref(),
                None,
                options,
                selected,
                budget,
                true,
            )
        }
    }
}

pub(super) fn run(
    inputs: &[impl AsRef<Path>],
    output: &Path,
    target: Option<u64>,
    options: Options,
    selected: Option<&[Chunk]>,
    budget: IntegerBudget,
    all_types: bool,
) -> Result<Report> {
    let requested = TrialSelection::new(options, selected, budget, all_types)?;
    let (mut fast, mut trials) = if options.mode == Mode::Fast {
        (requested, None)
    } else {
        let fast = Options {
            compression: options.compression,
            ..Options::default()
        };
        (
            TrialSelection::new(fast, selected, IntegerBudget::default(), all_types)?,
            Some(requested),
        )
    };
    let (baseline, candidate) = transform::stage(
        inputs,
        output,
        transform::Operation::Optimize(&mut fast),
        target,
        trials.as_mut(),
    )?;
    let baseline_bytes = baseline.bytes;
    let baseline_parts = baseline.count();
    let candidate_bytes = candidate.as_ref().map(|result| result.bytes);
    let candidate_parts = candidate.as_ref().map(|result| result.count());
    let (winner, choices, outcome) = match candidate.zip(trials) {
        None => (baseline, fast.report, Outcome::Fast),
        Some((files, trials)) if files.bytes < baseline_bytes => {
            (files, trials.report, Outcome::Smaller)
        }
        Some((_, mut trials)) => {
            let mut outcome = Outcome::NoSavings;
            for (key, choice) in &mut trials.report {
                if matches!(
                    choice.skip_reason,
                    Some(
                        SkipReason::ValueLimit
                            | SkipReason::ByteLimit
                            | SkipReason::PageLimit
                            | SkipReason::TrialByteLimit
                    )
                ) {
                    outcome = Outcome::Budget;
                }
                choice.encoding = None;
                choice.block_size = None;
                choice.mini_blocks = None;
                choice.bytes = choice.baseline_bytes;
                choice.written_bytes = fast.report[key].written_bytes;
            }
            (baseline, trials.report, outcome)
        }
    };
    let report = Report {
        baseline_bytes,
        baseline_parts,
        candidate_bytes,
        candidate_parts,
        written_bytes: winner.bytes,
        written_parts: winner.count(),
        outcome,
        choices,
    };
    winner.publish(output, target.is_some())?;
    Ok(report)
}

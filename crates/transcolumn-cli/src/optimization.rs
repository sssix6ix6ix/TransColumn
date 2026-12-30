use std::{
    io::{self, Write},
    path::PathBuf,
};

use clap::ValueEnum;
use transcolumn::{
    Compression,
    parquet_optimization::{
        self, CompressionCodec, Decision, Encoding, IntegerChoice, IntegerTrial, Mode, Operation,
        Options, Outcome, Report, SkipReason,
    },
};

use super::{Codec, invalid_conversion, parse_size};

#[derive(Clone, Copy, ValueEnum)]
pub(super) enum Level {
    /// Keep the source encodings and skip trials.
    Fast,
    /// Use samples to shortlist candidates.
    Balanced,
    /// Measure all supported candidates within the trial limits.
    Smallest,
}

impl Level {
    pub(super) fn options(self, compression: Option<Compression>) -> Options {
        let mode = match self {
            Self::Fast => Mode::Fast,
            Self::Balanced => Mode::Balanced,
            Self::Smallest => Mode::Smallest,
        };
        Options {
            mode,
            compression,
            ..Default::default()
        }
    }
}

// A one-file merge retains the original per-column codecs, exactly as in convert.
pub(super) fn file_operation(compression: Option<Compression>) -> Operation {
    if compression.is_some() {
        Operation::Convert
    } else {
        Operation::Merge
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Target {
    Parquet,
    Vortex,
}

#[derive(clap::Args)]
pub(super) struct Explain {
    /// One Parquet file, files in merge order, or one directory for compact.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Parquet trials or automatic Parquet to Vortex conversion.
    #[arg(long, value_enum, default_value = "parquet")]
    to: Target,
    /// Parquet output only (default: balanced).
    #[arg(long, value_enum)]
    optimize: Option<Level>,
    /// Change compression for one Parquet file, as in convert.
    #[arg(
        long,
        value_enum,
        ignore_case = true,
        conflicts_with = "target_file_size"
    )]
    compression: Option<Codec>,
    /// Directory input only (default: 512MB).
    #[arg(long, value_parser = parse_size)]
    target_file_size: Option<u64>,
}

impl Explain {
    fn vortex(&self, out: &mut dyn Write, single: bool) -> Result<(), String> {
        if !single
            || self.optimize.is_some()
            || self.compression.is_some()
            || self.target_file_size.is_some()
        {
            invalid_conversion(
                "--to vortex takes one Parquet file without --optimize, --compression or --target-file-size",
            );
        }
        let (report, size) = transcolumn::parquet_to_vortex::explain(&self.inputs[0])
            .map_err(|e| format!("{e:#}"))?;
        writeln!(out, "preview vortex measured_bytes={size}").map_err(|e| e.to_string())?;
        for decision in report.decisions {
            writeln!(out, "{decision}").map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub(super) fn run(self, timing: bool) -> Result<(), String> {
        // Keep stdout exclusively numeric for --timing.
        let out: &mut dyn Write = if timing {
            &mut io::stderr().lock()
        } else {
            &mut io::stdout().lock()
        };
        let directory = self.inputs.len() == 1 && self.inputs[0].is_dir();
        let single = self.inputs.len() == 1 && !directory;
        if matches!(self.to, Target::Vortex) {
            return self.vortex(out, single);
        }
        let compression = self.compression.map(Into::into);
        if compression.is_some() && !single {
            invalid_conversion("--compression requires one Parquet file");
        }
        let operation = if directory {
            Operation::Compact {
                target_bytes: self.target_file_size.unwrap_or(512_000_000),
            }
        } else {
            if self.target_file_size.is_some() {
                invalid_conversion("--target-file-size requires one directory");
            }
            file_operation(compression)
        };
        let options = self
            .optimize
            .unwrap_or(Level::Balanced)
            .options(compression);
        let result = parquet_optimization::explain(&self.inputs, operation, options)
            .map_err(|e| format!("{e:#}"))?;
        preview(out, &result).map_err(|e| e.to_string())
    }
}

fn summary(out: &mut dyn Write, result: &Report) -> io::Result<()> {
    let recoded = result
        .choices
        .values()
        .filter(|c| c.encoding.is_some())
        .count();
    let recompressed = result
        .choices
        .values()
        .filter(|c| c.encoding.is_none() && c.recompressed)
        .count();
    let changed = recoded + recompressed;
    let copied = result.choices.len() - changed;
    let saved = result.baseline_bytes - result.written_bytes;
    let fallback = matches!(result.outcome, Outcome::NoSavings | Outcome::Budget);
    writeln!(
        out,
        "fast_bytes={} measured_bytes={} saved_bytes={saved} parts={} copied={copied} changed={changed} recoded={recoded} recompressed={recompressed} outcome={:?} fallback={fallback}",
        result.baseline_bytes, result.written_bytes, result.written_parts, result.outcome
    )
}

pub(super) fn report(result: Report) {
    // A closed diagnostics stream cannot undo a successful publication.
    let _ = summary(&mut io::stderr().lock(), &result);
}

fn preview(out: &mut dyn Write, result: &Report) -> io::Result<()> {
    write!(out, "preview parquet ")?;
    summary(out, result)?;
    for (key, choice) in &result.choices {
        let source = &result.sources[key];
        let original = source
            .encodings
            .iter()
            .copied()
            .map(encoding)
            .collect::<Vec<_>>()
            .join(",");
        let selected = choice
            .encoding
            .map(encoding)
            .unwrap_or_else(|| original.clone());
        writeln!(
            out,
            "group={} column={} path={:?} source_codec={} codec={} source=[{}] selected=[{}] baseline_bytes={} measured_bytes={}",
            key.row_group,
            key.column,
            source.path,
            codec(source.codec),
            codec(source.target_codec),
            original,
            selected,
            choice.baseline_bytes,
            choice.written_bytes
        )?;
        if let Some(reason) = choice.skip_reason {
            writeln!(out, "  skip={reason:?}")?;
        }
        if let Some(reason) = choice.alp_exclusion {
            writeln!(out, "  skip=ALP {reason}")?;
        }
        if let Decision::Compare(encodings) = source.decision {
            for &candidate in encodings {
                write_candidate(
                    out,
                    candidate,
                    choice,
                    result.outcome,
                    source.allow_dictionary,
                )?;
            }
        }
    }
    Ok(())
}

fn write_candidate(
    out: &mut dyn Write,
    candidate: Encoding,
    choice: &IntegerChoice,
    outcome: Outcome,
    allow_dictionary: bool,
) -> io::Result<()> {
    let name = encoding(candidate);
    let estimate = choice.estimates.iter().find(|e| e.encoding == candidate);
    if let Some(e) = estimate {
        writeln!(
            out,
            "  {name} estimated_payload_bytes={}",
            e.estimated_payload_bytes
        )?;
    }
    let mut attempted = false;
    for trial in choice
        .trials
        .iter()
        .filter(|trial| trial.encoding == candidate)
    {
        attempted = true;
        write!(out, "  {name}")?;
        if let (Some(block), Some(minis)) = (trial.block_size, trial.mini_blocks) {
            write!(out, " block={block} mini_blocks={minis}")?;
        }
        let Some(bytes) = trial.bytes else {
            writeln!(out, " skip={}", skip(choice, allow_dictionary))?;
            continue;
        };
        let reason = trial_reason(choice, trial, bytes, outcome);
        writeln!(out, " measured_local_bytes={bytes} {reason}")?;
    }
    if !attempted {
        let reason = if estimate.is_some()
            && matches!(choice.skip_reason, None | Some(SkipReason::NoPredictedGain))
        {
            "estimate did not beat leader".to_owned()
        } else {
            skip(choice, allow_dictionary)
        };
        writeln!(out, "  {name} skip={reason}")?;
    }
    Ok(())
}

fn trial_reason(
    choice: &IntegerChoice,
    trial: &IntegerTrial,
    bytes: u64,
    outcome: Outcome,
) -> &'static str {
    if choice.encoding == Some(trial.encoding)
        && trial.block_size == choice.block_size
        && trial.mini_blocks == choice.mini_blocks
    {
        "selected"
    } else if choice.skip_reason == Some(SkipReason::TrialByteLimit) {
        "trial budget exhausted"
    } else if matches!(outcome, Outcome::Budget | Outcome::NoSavings)
        && bytes < choice.baseline_bytes
    {
        "complete output did not beat fast"
    } else {
        "no strict improvement over winner"
    }
}

fn skip(choice: &IntegerChoice, allow_dictionary: bool) -> String {
    match choice.skip_reason {
        None | Some(SkipReason::NoPredictedGain) if !allow_dictionary => {
            "incompatible writer".into()
        }
        None | Some(SkipReason::NoPredictedGain) => "dictionary exceeds byte limit".into(),
        Some(reason) => format!("{reason:?}"),
    }
}

fn codec(value: CompressionCodec) -> String {
    match value {
        CompressionCodec::UNCOMPRESSED => "UNCOMPRESSED",
        CompressionCodec::SNAPPY => "SNAPPY",
        CompressionCodec::GZIP => "GZIP",
        CompressionCodec::LZO => "LZO",
        CompressionCodec::BROTLI => "BROTLI",
        CompressionCodec::LZ4 => "LZ4",
        CompressionCodec::ZSTD => "ZSTD",
        CompressionCodec::LZ4_RAW => "LZ4_RAW",
        other => return format!("codec({})", other.0),
    }
    .into()
}

fn encoding(value: Encoding) -> String {
    match value {
        Encoding::PLAIN => "PLAIN",
        Encoding::PLAIN_DICTIONARY => "PLAIN_DICTIONARY",
        Encoding::RLE => "RLE",
        Encoding::BIT_PACKED => "BIT_PACKED",
        Encoding::DELTA_BINARY_PACKED => "DELTA_BINARY_PACKED",
        Encoding::DELTA_LENGTH_BYTE_ARRAY => "DELTA_LENGTH_BYTE_ARRAY",
        Encoding::DELTA_BYTE_ARRAY => "DELTA_BYTE_ARRAY",
        Encoding::RLE_DICTIONARY => "RLE_DICTIONARY",
        Encoding::BYTE_STREAM_SPLIT => "BYTE_STREAM_SPLIT",
        // polars-parquet-format 0.1 has no named constant for parquet-rs 60 ALP.
        Encoding(10) => "ALP",
        other => return format!("encoding({})", other.0),
    }
    .into()
}

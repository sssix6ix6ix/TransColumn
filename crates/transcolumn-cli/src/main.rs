use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use std::{path::PathBuf, process::ExitCode};
use transcolumn::Compression;

#[derive(Parser)]
#[command(name="transcolumn",version=transcolumn::VERSION,about="Transform Parquet, Arrow IPC, ORC and Vortex files")]
struct Cli {
    /// Report operation time in seconds, excluding startup and argument parsing.
    #[arg(long, global = true)]
    timing: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Recompress Parquet pages or write flat Vortex data to Parquet via Arrow.
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, value_enum, ignore_case = true)]
        compression: Codec,
    },
    /// Encode Arrow IPC file batches as Parquet row groups.
    IpcToParquet { input: PathBuf, output: PathBuf },
    /// Convert flat ORC Direct and Dictionary string columns to Parquet.
    OrcToParquet { input: PathBuf, output: PathBuf },
    /// Decode flat Parquet row groups into an Arrow IPC file.
    ParquetToIpc { input: PathBuf, output: PathBuf },
    /// Copy row groups into one file in argument order.
    Merge {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Pack .parquet files in filename order into a new directory.
    Compact {
        input: PathBuf,
        /// Defaults to INPUT/compacted.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Approximate compressed chunk bytes per file, e.g. 512MB.
        #[arg(long,default_value="512MB",value_parser=parse_size)]
        target_file_size: u64,
    },
}

#[derive(Clone, ValueEnum)]
enum Codec {
    #[value(alias = "none")]
    Uncompressed,
    Zstd,
    Snappy,
    Gzip,
    Brotli,
    #[value(alias = "lz4_raw")]
    Lz4Raw,
}

impl From<Codec> for Compression {
    fn from(codec: Codec) -> Self {
        match codec {
            Codec::Uncompressed => Self::Uncompressed,
            Codec::Snappy => Self::Snappy,
            Codec::Gzip => Self::Gzip,
            Codec::Brotli => Self::Brotli,
            Codec::Zstd => Self::Zstd,
            Codec::Lz4Raw => Self::Lz4Raw,
        }
    }
}

fn parse_size(value: &str) -> Result<u64, String> {
    let (digits, unit) = value.split_at(
        value
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(value.len()),
    );
    let multiplier = match unit.to_ascii_uppercase().as_str() {
        "" | "B" => 1,
        "KB" => 1000,
        "MB" => 1_000_000,
        "GB" => 1_000_000_000,
        "KIB" => 1 << 10,
        "MIB" => 1 << 20,
        "GIB" => 1 << 30,
        _ => return Err(format!("unknown size unit {unit}")),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(multiplier))
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("invalid file size {value}"))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let Some(command) = cli.command else {
        return match Cli::command().print_help() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("transcolumn: {error}");
                ExitCode::FAILURE
            }
        };
    };
    let start = std::time::Instant::now();
    let result = match command {
        Command::Convert {
            input,
            output,
            compression,
        } => transcolumn::convert(input, output, compression.into()),
        Command::IpcToParquet { input, output } => transcolumn::ipc_to_parquet(input, output),
        Command::OrcToParquet { input, output } => {
            transcolumn::orc_to_parquet(input, output).map(|stats| {
                if cli.timing {
                    eprintln!(
                        "reused_bytes={} length_seconds={}",
                        stats.reused_bytes,
                        stats.length_time.as_secs_f64()
                    );
                }
            })
        }
        Command::ParquetToIpc { input, output } => transcolumn::parquet_to_ipc(input, output),
        Command::Merge { inputs, output } => transcolumn::merge(&inputs, output),
        Command::Compact {
            input,
            output,
            target_file_size,
        } => {
            let destination = output.unwrap_or_else(|| input.join("compacted"));
            transcolumn::compact(input, destination, target_file_size)
        }
    };
    if let Err(error) = result {
        eprintln!("transcolumn: {error:#}");
        return ExitCode::FAILURE;
    }
    if cli.timing {
        println!("{}", start.elapsed().as_secs_f64());
    }
    ExitCode::SUCCESS
}

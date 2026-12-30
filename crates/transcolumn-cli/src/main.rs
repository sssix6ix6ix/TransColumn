use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit, extension::Uuid};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use std::{fs::File, io, num::NonZeroUsize, path::PathBuf, process::ExitCode};
use transcolumn::{
    Compression,
    routing::{Format, Options},
};

#[derive(Parser)]
#[command(name="transcolumn",version=transcolumn::VERSION,about="Transform Parquet, Arrow IPC, Avro OCF, ClickHouse Native, Lance, PostgreSQL COPY, ORC, SafeTensors and Vortex data")]
struct Cli {
    /// Report operation time in seconds, excluding startup and argument parsing.
    #[arg(long, global = true)]
    timing: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Write Parquet with --compression or convert Avro OCF, ClickHouse Native, Lance or SafeTensors with --from and --to.
    Convert {
        input: PathBuf,
        output: PathBuf,
        /// Recompress Parquet pages or encode flat Vortex data as Parquet.
        #[arg(
            long,
            value_enum,
            ignore_case = true,
            required_unless_present = "from",
            conflicts_with_all = ["from", "to", "native_revision"]
        )]
        compression: Option<Codec>,
        /// Explicit input format. One side must be avro, clickhouse-native, lance or safetensors.
        #[arg(long, value_enum, requires = "to")]
        from: Option<FileFormat>,
        /// Explicit output format.
        #[arg(long, value_enum, requires = "from")]
        to: Option<FileFormat>,
        /// ClickHouse Native revision (default and only supported value: 0).
        #[arg(long, requires = "from")]
        native_revision: Option<u64>,
        /// Select one named 2D SafeTensors tensor or name the sole tensor in a new file.
        #[arg(long, requires = "from", conflicts_with = "native_revision", value_parser = clap::builder::NonEmptyStringValueParser::new())]
        tensor: Option<String>,
        /// FixedSizeList column in IPC or Parquet (defaults to the tensor name).
        #[arg(long, requires = "tensor", value_parser = clap::builder::NonEmptyStringValueParser::new())]
        column: Option<String>,
    },
    /// Encode Arrow IPC file batches as Parquet row groups.
    IpcToParquet { input: PathBuf, output: PathBuf },
    /// Preserve dictionaries and run ends from an Arrow IPC file in Vortex.
    IpcToVortex { input: PathBuf, output: PathBuf },
    /// Write flat Vortex columns to an Arrow IPC file.
    VortexToIpc { input: PathBuf, output: PathBuf },
    /// Convert flat ORC Direct and Dictionary string columns to Parquet.
    OrcToParquet { input: PathBuf, output: PathBuf },
    /// Stream PostgreSQL binary COPY into a new Parquet file.
    PgCopyToParquet {
        /// Binary COPY file, or - to read standard input.
        input: PathBuf,
        output: PathBuf,
        /// Columns in COPY order. Types: INTEGER, BIGINT, BOOLEAN, UUID, TEXT (UTF-8),
        /// BYTEA, INET, MACADDR, TIMESTAMP (local), TIMESTAMPTZ (UTC), NUMERIC(precision,scale).
        #[arg(long, required = true, value_parser = parse_copy_schema, value_name = "NAME:TYPE,...")]
        schema: Vec<Fields>,
        /// Maximum rows per Arrow batch.
        #[arg(long, default_value = "8192")]
        batch_size: NonZeroUsize,
    },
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

#[derive(Clone, Copy, ValueEnum)]
enum FileFormat {
    Avro,
    #[value(name = "clickhouse-native")]
    ClickHouseNative,
    /// Standalone Lance 2.2 file.
    Lance,
    /// One named numeric matrix (--tensor required).
    #[value(name = "safetensors")]
    SafeTensors,
    Parquet,
    Ipc,
}

fn invalid_conversion(message: &str) -> ! {
    Cli::command()
        .error(clap::error::ErrorKind::InvalidValue, message)
        .exit()
}

impl FileFormat {
    fn table(self) -> Format {
        match self {
            Self::Avro => transcolumn::avro::FORMAT,
            Self::ClickHouseNative => Format::ClickHouseNative,
            Self::Lance => transcolumn::lance::FILE,
            Self::SafeTensors => invalid_conversion("--tensor is required for safetensors"),
            Self::Parquet => Format::Parquet,
            Self::Ipc => Format::IpcFile,
        }
    }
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

fn parse_copy_schema(value: &str) -> Result<Fields, String> {
    // Only parentheses in the type can protect a comma from splitting fields.
    let mut in_type = false;
    let mut in_args = false;
    value
        .split(|c| {
            match c {
                ':' => in_type = true,
                '(' if in_type => in_args = true,
                ')' => in_args = false,
                ',' if !in_args => {
                    in_type = false;
                    return true;
                }
                _ => {}
            }
            false
        })
        .map(parse_copy_field)
        .collect()
}

fn parse_numeric(ty: &str) -> Option<DataType> {
    let args = ty
        .strip_prefix("NUMERIC")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?;
    let (precision, scale) = args.split_once(',')?;
    Some(DataType::Decimal128(
        precision.trim().parse().ok()?,
        scale.trim().parse().ok()?,
    ))
}

fn parse_copy_field(value: &str) -> Result<Field, String> {
    let (name, ty) = value
        .split_once(':')
        .ok_or_else(|| format!("expected NAME:TYPE, got {value}"))?;
    let name = name.trim();
    if name.is_empty() {
        return Err("empty COPY column name".into());
    }
    let data_type = match ty.trim().to_ascii_uppercase().as_str() {
        "INTEGER" => DataType::Int32,
        "BIGINT" => DataType::Int64,
        "BOOLEAN" => DataType::Boolean,
        "UUID" => {
            return Ok(
                Field::new(name, DataType::FixedSizeBinary(16), true).with_extension_type(Uuid)
            );
        }
        "TEXT" => DataType::Utf8,
        "BYTEA" => DataType::Binary,
        "INET" => return Ok(transcolumn::pg_copy::inet_field(name, true)),
        "MACADDR" => return Ok(transcolumn::pg_copy::macaddr_field(name, true)),
        "TIMESTAMP" => DataType::Timestamp(TimeUnit::Microsecond, None),
        "TIMESTAMPTZ" => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        ty if ty.starts_with("NUMERIC") => parse_numeric(ty)
            .ok_or_else(|| format!("expected NUMERIC(precision,scale) for {name}"))?,
        _ => return Err(format!("unsupported COPY type {ty} for {name}")),
    };
    Ok(Field::new(name, data_type, true))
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

fn execute(command: Command, timing: bool) -> Result<(), impl std::fmt::Display> {
    match command {
        Command::Convert {
            input,
            output,
            compression: Some(codec),
            ..
        } => transcolumn::convert(input, output, codec.into()),
        Command::Convert {
            input,
            output,
            from: Some(from),
            to: Some(to),
            tensor: Some(tensor),
            column,
            ..
        } => {
            use FileFormat::{Ipc, Parquet, SafeTensors};
            use transcolumn::safetensors;
            const BATCH_ROWS: usize = 8192;
            let name = column.as_deref().unwrap_or(&tensor);
            match (from, to) {
                (SafeTensors, Ipc) => safetensors::open(input, &tensor, name, BATCH_ROWS)
                    .and_then(|reader| transcolumn::write_ipc(reader, output)),
                (SafeTensors, Parquet) => safetensors::open(input, &tensor, name, BATCH_ROWS)
                    .and_then(|reader| reader.write_parquet(output)),
                (Ipc, SafeTensors) => safetensors::from_ipc(input, output, &tensor, name),
                (Parquet, SafeTensors) => {
                    safetensors::from_parquet(input, output, &tensor, name, BATCH_ROWS)
                }
                _ => invalid_conversion("--tensor requires safetensors paired with ipc or parquet"),
            }
        }
        Command::Convert {
            input,
            output,
            from: Some(from),
            to: Some(to),
            native_revision,
            ..
        } => {
            if [from, to]
                .iter()
                .all(|format| matches!(format, FileFormat::Parquet | FileFormat::Ipc))
            {
                invalid_conversion(
                    "--from or --to must be avro, clickhouse-native, lance or safetensors",
                );
            }
            let options = Options {
                native_revision,
                ..Default::default()
            };
            from.table()
                .to(to.table())
                .and_then(|conversion| conversion.plan(input, options))
                .and_then(|plan| plan.execute(output))
                .map(|_| ())
        }
        Command::Convert { .. } => unreachable!("clap requires --compression or both formats"),
        Command::IpcToParquet { input, output } => transcolumn::ipc_to_parquet(input, output),
        Command::IpcToVortex { input, output } => transcolumn::ipc_to_vortex(input, output),
        Command::VortexToIpc { input, output } => transcolumn::vortex_to_ipc(input, output),
        Command::PgCopyToParquet {
            input,
            output,
            schema,
            batch_size,
        } => {
            let schema = Schema::new(schema.iter().flatten().cloned().collect::<Fields>()).into();
            if input.as_os_str() == "-" {
                transcolumn::pg_copy::copy_to_parquet(
                    io::stdin().lock(),
                    output,
                    schema,
                    batch_size.get(),
                )
            } else {
                File::open(input).map_err(Into::into).and_then(|file| {
                    transcolumn::pg_copy::copy_to_parquet(file, output, schema, batch_size.get())
                })
            }
        }
        Command::OrcToParquet { input, output } => {
            transcolumn::orc_to_parquet(input, output).map(|stats| {
                if timing {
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
    }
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
    let result = execute(command, cli.timing);
    if let Err(error) = result {
        eprintln!("transcolumn: {error:#}");
        return ExitCode::FAILURE;
    }
    if cli.timing {
        println!("{}", start.elapsed().as_secs_f64());
    }
    ExitCode::SUCCESS
}

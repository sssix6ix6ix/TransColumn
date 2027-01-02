mod optimization;

use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit, extension::Uuid};
use clap::{
    CommandFactory, Parser, Subcommand, ValueEnum,
    builder::{PossibleValue, PossibleValuesParser, TypedValueParser},
};
use optimization::{Explain, Level};
use std::{fs::File, io, num::NonZeroUsize, path::PathBuf, process::ExitCode};
use transcolumn::parquet_optimization::{Operation, optimize};
use transcolumn::{
    Compression,
    routing::{
        Options,
        files::{FileFormat, FileOptions},
    },
};

#[derive(Parser)]
#[command(name="transcolumn",version=transcolumn::VERSION,about="Transform Parquet, Arrow IPC, Avro OCF, ClickHouse Native, Lance, PostgreSQL COPY, ORC, HDF5, NPY, SafeTensors, Zarr v3 and Vortex data")]
struct Cli {
    /// Report operation time in seconds, excluding startup and argument parsing.
    #[arg(long, global = true)]
    timing: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Convert files by signature and extension, or specify --from and --to.
    Convert(Convert),
    /// Encode Arrow IPC file batches as Parquet row groups.
    IpcToParquet { input: PathBuf, output: PathBuf },
    /// Preserve dictionaries and run ends from an Arrow IPC file in Vortex.
    IpcToVortex { input: PathBuf, output: PathBuf },
    /// Show input and output routes, API examples and type limits for this build.
    Formats,
    /// Write flat Vortex columns to an Arrow IPC file.
    VortexToIpc { input: PathBuf, output: PathBuf },
    /// Convert a flat ORC table to Parquet, preserving local STRING dictionaries.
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
        /// Compare Parquet encodings and report final sizes on stderr.
        #[arg(long, value_enum)]
        optimize: Option<Level>,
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
        /// Compare Parquet encodings and report totals for all parts on stderr.
        #[arg(long, value_enum)]
        optimize: Option<Level>,
    },
    /// Measure Parquet trials or preview Parquet to Vortex without publishing files.
    Explain(Explain),
}

#[derive(clap::Args)]
struct Convert {
    input: PathBuf,
    output: PathBuf,
    /// Parquet or Vortex to Parquet only. Without --from and --to this always writes Parquet.
    #[arg(
        long,
        value_enum,
        ignore_case = true,
        conflicts_with = "native_revision"
    )]
    compression: Option<Codec>,
    /// Parquet to Parquet only. Report savings against fast on stderr.
    #[arg(long, value_enum)]
    optimize: Option<Level>,
    /// Input format (default: file signature, then extension).
    #[arg(long, value_parser = formats(), value_name = "FORMAT")]
    from: Option<FileFormat>,
    /// Output format (default: extension).
    #[arg(long, value_parser = formats(), value_name = "FORMAT")]
    to: Option<FileFormat>,
    /// PostgreSQL binary COPY columns in wire order, as for pg-copy-to-parquet.
    #[arg(long, value_parser = parse_copy_schema, value_name = "NAME:TYPE,...")]
    schema: Vec<Fields>,
    /// Maximum COPY rows per Arrow batch.
    #[arg(long, requires = "schema", default_value = "8192")]
    batch_size: NonZeroUsize,
    /// ClickHouse Native revision (default and only supported value: 0).
    #[arg(long)]
    native_revision: Option<u64>,
    /// Select one named 2D SafeTensors tensor or name the sole tensor in a new file.
    #[arg(long, conflicts_with = "native_revision", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    tensor: Option<String>,
    /// Select or create one 2D HDF5 dataset by absolute path, for example /group/data.
    #[arg(long, conflicts_with_all = ["native_revision", "tensor"], value_parser = clap::builder::NonEmptyStringValueParser::new())]
    dataset: Option<String>,
    /// FixedSizeList column in IPC or Parquet (defaults to "values" for HDF5, NPY and Zarr or the tensor name).
    #[arg(long, value_parser = clap::builder::NonEmptyStringValueParser::new())]
    column: Option<String>,
    /// Positive chunk dimensions for the new HDF5 dataset or Zarr v3 array (required with --to zarr).
    #[arg(long, conflicts_with_all = ["native_revision", "tensor"], value_name="ROWSxCOLS", value_parser=parse_chunks)]
    chunks: Option<[usize; 2]>,
}

mod formats;

fn formats() -> impl TypedValueParser<Value = FileFormat> {
    let choices = FileFormat::NAMES.iter().map(|&(name, format)| {
        let value = PossibleValue::new(name);
        match format {
            FileFormat::Lance => value.help("Standalone Lance 2.2 file."),
            FileFormat::SafeTensors => value.help("One named numeric matrix (--tensor required)."),
            FileFormat::Hdf5 => value.help("One 2D numeric HDF5 dataset (--dataset required)."),
            FileFormat::Npy => value.help("One 2D numeric NumPy array in C order."),
            FileFormat::Zarr => value.help("Local Zarr v3 array directory."),
            FileFormat::PostgresCopy => value.help("Binary COPY input (--schema required)."),
            FileFormat::Orc => value.help("Flat ORC table input."),
            FileFormat::JsonLines => value.help("JSON Lines output."),
            _ => value,
        }
    });
    PossibleValuesParser::new(choices).map(|value| {
        FileFormat::NAMES
            .iter()
            .find_map(|&(name, format)| (name == value).then_some(format))
            .expect("validated by PossibleValuesParser")
    })
}

fn parse_chunks(text: &str) -> Result<[usize; 2], &'static str> {
    let message = "expected two positive dimensions, e.g. 1024x32";
    let (rows, columns) = text.split_once('x').ok_or(message)?;
    let dimension = |s: &str| {
        s.parse::<NonZeroUsize>()
            .map(NonZeroUsize::get)
            .map_err(|_| message)
    };
    Ok([dimension(rows)?, dimension(columns)?])
}

fn invalid_conversion(message: &str) -> ! {
    Cli::command()
        .error(clap::error::ErrorKind::InvalidValue, message)
        .exit()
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

fn copy_schema(schema: Vec<Fields>) -> arrow_schema::SchemaRef {
    Schema::new(schema.iter().flatten().cloned().collect::<Fields>()).into()
}

impl Convert {
    fn run(self) -> Result<(), impl std::fmt::Display> {
        // The original --compression command wrote Parquet even to paths like "out.arrow".
        let target = if self.compression.is_some() && self.from.is_none() && self.to.is_none() {
            FileFormat::Parquet
        } else {
            FileFormat::output(&self.output, self.to)
                .unwrap_or_else(|error| invalid_conversion(&format!("{error}, specify --to")))
        };
        let source = match FileFormat::input(&self.input, self.from) {
            Ok(source) => source,
            Err(error) if error.is::<io::Error>() => return Err(error),
            Err(error) => invalid_conversion(&format!("{error:#}, check --from")),
        };
        if self.optimize.is_some()
            && (source != FileFormat::Parquet || target != FileFormat::Parquet)
        {
            invalid_conversion("--optimize requires Parquet input and Parquet output");
        }
        if self.compression.is_some() && !source.accepts_compression(target) {
            invalid_conversion(&format!(
                "--compression is not supported for {source:?} to {target:?}"
            ));
        }
        let options = FileOptions {
            table: Options {
                compression: self.compression.map(Into::into),
                native_revision: self.native_revision,
                copy: (!self.schema.is_empty())
                    .then(|| (copy_schema(self.schema), self.batch_size.get())),
            },
            dataset: self.dataset,
            tensor: self.tensor,
            column: self.column,
            chunks: self.chunks,
        };
        let compression = options.table.compression;
        let plan = options.plan(&self.input, source, target)?;
        if let Some(level) = self.optimize {
            return optimize(
                &[self.input],
                self.output,
                optimization::file_operation(compression),
                level.options(compression),
                None,
                Default::default(),
            )
            .map(optimization::report);
        }
        plan.execute(self.output).map(|_| ())
    }
}

fn execute(command: Command, timing: bool) -> Result<(), String> {
    match command {
        Command::Convert(args) => return args.run().map_err(|error| format!("{error:#}")),
        Command::IpcToParquet { input, output } => transcolumn::ipc_to_parquet(input, output),
        Command::IpcToVortex { input, output } => transcolumn::ipc_to_vortex(input, output),
        Command::Formats => {
            return formats::show(io::stdout().lock()).map_err(|error| error.to_string());
        }
        Command::VortexToIpc { input, output } => transcolumn::vortex_to_ipc(input, output),
        Command::PgCopyToParquet {
            input,
            output,
            schema,
            batch_size,
        } => {
            let schema = copy_schema(schema);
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
                        "reused_bytes={} length_seconds={} stripes_read={} stripe_bytes_read={} dictionary_bytes={}",
                        stats.reused_bytes,
                        stats.length_time.as_secs_f64(),
                        stats.stripes_read,
                        stats.stripe_bytes_read,
                        stats.dictionary_bytes
                    );
                }
            })
        }
        Command::ParquetToIpc { input, output } => transcolumn::parquet_to_ipc(input, output),
        Command::Merge {
            inputs,
            output,
            optimize: level,
        } => match level {
            None => transcolumn::merge(&inputs, output),
            Some(level) => optimize(
                &inputs,
                output,
                Operation::Merge,
                level.options(None),
                None,
                Default::default(),
            )
            .map(optimization::report),
        },
        Command::Compact {
            input,
            output,
            target_file_size,
            optimize: level,
        } => {
            let destination = output.unwrap_or_else(|| input.join("compacted"));
            match level {
                None => transcolumn::compact(input, destination, target_file_size),
                Some(level) => optimize(
                    &[input],
                    destination,
                    Operation::Compact {
                        target_bytes: target_file_size,
                    },
                    level.options(None),
                    None,
                    Default::default(),
                )
                .map(optimization::report),
            }
        }
        Command::Explain(args) => return args.run(timing),
    }
    .map_err(|error| format!("{error:#}"))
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

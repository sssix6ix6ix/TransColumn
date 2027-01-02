//! Choose a file conversion for this build. A plan executes once. Neither
//! failure to open a reader nor an error in a specialized operation triggers
//! another conversion attempt.
//!
//! ```no_run
//! use transcolumn::{Compression, routing::{Format, Options}};
//!
//! let conversion = Format::Parquet.to(Format::Parquet)?;
//! let plan = conversion.plan("source.parquet", Options {
//!     compression: Some(Compression::Zstd),
//!     ..Default::default()
//! })?;
//! println!("{}", plan.route().reason());
//! plan.execute("output.parquet")?;
//! # Ok::<(), anyhow::Error>(())
//! ```

use std::{fmt, path::Path};

use anyhow::{Result, bail, ensure};

use crate::Compression;

mod capabilities;
pub use capabilities::Capabilities;

#[cfg(feature = "ipc")]
mod batches;
#[cfg(feature = "ipc")]
pub mod files;
#[cfg(feature = "ipc")]
pub use batches::{Adapter, Reader, Writer};

/// File formats remain addressable even when disabled. Use [`Format::to`]
/// for a build-specific answer without opening any files.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Format {
    Parquet,
    IpcFile,
    Orc,
    Vortex,
    PostgresCopy,
    ClickHouseNative,
    /// A user-supplied format with independent Arrow endpoints.
    #[cfg(feature = "ipc")]
    Adapter(Adapter),
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "ipc")]
        if let Self::Adapter(adapter) = self {
            return f.write_str(adapter.name);
        }
        write!(f, "{self:?}")
    }
}

impl Format {
    /// Built-in formats, including those without a route in this build.
    pub const ALL: &[Self] = &[
        Self::Parquet,
        Self::IpcFile,
        Self::Orc,
        Self::Vortex,
        Self::PostgresCopy,
        Self::ClickHouseNative,
    ];

    /// Resolve the pair before any I/O. A specialized conversion takes
    /// precedence over composing independent Arrow endpoints.
    pub fn to(self, target: Self) -> Result<Conversion> {
        use Format::*;
        let (operation, preferred) = match (self, target) {
            (Parquet, Parquet) => (Operation::Pages, Route::ParquetPages),
            #[cfg(feature = "orc")]
            (Orc, Parquet) => (Operation::ReadOrc, Route::OrcStrings),
            #[cfg(all(feature = "orc", feature = "vortex"))]
            (Orc, Vortex) => (Operation::OrcToVortex, Route::OrcStrings),
            #[cfg(feature = "vortex")]
            (Parquet, Vortex) => (Operation::VortexColumns, Route::VortexColumns),
            #[cfg(feature = "vortex")]
            (Vortex, Parquet) => (Operation::ReadVortex, Route::Arrow),
            #[cfg(all(feature = "ipc", feature = "vortex"))]
            (Vortex, IpcFile) => (Operation::VortexToIpc, Route::VortexEncodings),
            #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
            (PostgresCopy, _)
                if let Some(writer) = target.writer()
                    && (!matches!(writer, Writer::Parquet)
                        || cfg!(feature = "pg-copy-parquet")) =>
            {
                (Operation::Copy(writer), Route::Arrow)
            }
            #[cfg(feature = "ipc")]
            _ if let (Some(open), Some(writer)) = (self.reader(), target.writer()) => {
                let preferred = match writer {
                    Writer::Parquet => Route::Utf8Buffers,
                    #[cfg(feature = "vortex")]
                    Writer::Vortex => Route::VortexEncodings,
                    _ => Route::Arrow,
                };
                (
                    Operation::Batches {
                        open,
                        writer,
                        checked: matches!(self, Parquet),
                    },
                    preferred,
                )
            }
            _ => bail!("unsupported conversion in this build: {self} -> {target}"),
        };
        Ok(Conversion {
            operation,
            preferred,
            #[cfg(all(feature = "clickhouse-native", feature = "ipc"))]
            native: matches!(self, ClickHouseNative) || matches!(target, ClickHouseNative),
        })
    }
}

/// Parameters available for the selected pair. Supplying an inapplicable
/// parameter is an error. By default, Parquet → Parquet retains each
/// source codec. New Parquet pages use uncompressed output.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub compression: Option<Compression>,
    /// Native files carry no revision header. Only revision 0 (the default) is supported.
    #[cfg(all(feature = "clickhouse-native", feature = "ipc"))]
    pub native_revision: Option<u64>,
    /// External schema in wire order and maximum rows per batch.
    #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
    pub copy: Option<(arrow_schema::SchemaRef, usize)>,
}

/// The physical operation selected for a file. Per-column decisions are
/// made by the existing converter as it sees each group or batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Route {
    ParquetPages,
    OrcStrings,
    VortexColumns,
    VortexEncodings,
    Utf8Buffers,
    ParquetDictionary,
    Arrow,
}

impl Route {
    pub fn reason(self) -> &'static str {
        match self {
            Self::ParquetPages => {
                "copy compatible Parquet chunks and recompress other encoded pages"
            }
            Self::OrcStrings => {
                "process ORC STRING columns per stripe, retaining local dictionaries when present"
            }
            Self::VortexColumns => {
                "plan dictionary transfer or Arrow separately per Parquet column and group"
            }
            Self::VortexEncodings => {
                "retain compatible dictionary codes and run ends between IPC and Vortex"
            }
            Self::ParquetDictionary => {
                "write Utf8 and Binary dictionaries and their codes directly to Parquet pages"
            }
            Self::Utf8Buffers => {
                "reuse contiguous Utf8 buffers per column, encode other values through Arrow"
            }
            Self::Arrow => {
                "the reader and writer exchange RecordBatch values without a direct transfer"
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Operation {
    Pages,
    #[cfg(feature = "orc")]
    ReadOrc,
    #[cfg(all(feature = "orc", feature = "vortex"))]
    OrcToVortex,
    #[cfg(feature = "vortex")]
    VortexColumns,
    #[cfg(feature = "vortex")]
    ReadVortex,
    #[cfg(all(feature = "ipc", feature = "vortex"))]
    VortexToIpc,
    #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
    Copy(Writer),
    #[cfg(feature = "ipc")]
    Batches {
        open: Reader,
        writer: Writer,
        checked: bool,
    },
}

/// A supported direction in the current build, before inspecting its input.
#[derive(Clone, Copy, Debug)]
pub struct Conversion {
    operation: Operation,
    preferred: Route,
    #[cfg(all(feature = "clickhouse-native", feature = "ipc"))]
    native: bool,
}

impl Conversion {
    /// Best available route before inspecting the schema. A batch writer
    /// can select plain Arrow when no field qualifies for buffer reuse.
    pub fn preferred_route(self) -> Route {
        self.preferred
    }

    pub fn accepts_compression(self) -> bool {
        #[cfg(feature = "vortex")]
        if matches!(self.operation, Operation::ReadVortex) {
            return true;
        }
        matches!(self.operation, Operation::Pages)
    }

    pub fn requires_copy_schema(self) -> bool {
        #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
        {
            matches!(self.operation, Operation::Copy(_))
        }
        #[cfg(not(all(feature = "pg-copy-arrow", feature = "ipc")))]
        {
            false
        }
    }

    /// Check the parameters and, for composed readers and writers, open the
    /// reader and check its actual schema before staging or reading batches.
    /// Specialized operations with their own input validation run that
    /// validation once, in [`Plan::execute`].
    pub fn plan(self, input: impl AsRef<Path>, options: Options) -> Result<Plan> {
        ensure!(
            self.accepts_compression() || options.compression.is_none(),
            "compression is not supported for this conversion"
        );
        #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
        ensure!(
            self.requires_copy_schema() || options.copy.is_none(),
            "COPY parameters require a PostgreSQL binary COPY input"
        );
        #[cfg(all(feature = "clickhouse-native", feature = "ipc"))]
        if let Some(revision) = options.native_revision {
            ensure!(
                self.native,
                "Native revision requires a ClickHouse Native input or output"
            );
            ensure!(
                revision == 0,
                "unsupported ClickHouse Native revision {revision}, expected 0"
            );
        }
        let input = input.as_ref().to_owned();
        let route = self.preferred;
        Ok(match self.operation {
            Operation::Pages => Plan::new(route, move |out| {
                // The input format is explicit. Do not auto-detect Vortex.
                match options.compression {
                    Some(codec) => crate::parquet::convert(input, out, codec),
                    None => crate::parquet::merge(&[input], out),
                }
            }),
            #[cfg(feature = "orc")]
            Operation::ReadOrc => {
                let reader = crate::open_orc(input)?;
                if reader.strings_only() {
                    Plan::new(route, move |out| reader.write_strings(out).map(|_| ()))
                } else {
                    Writer::Parquet.plan(Box::new(reader), false)?
                }
            }
            #[cfg(all(feature = "orc", feature = "vortex"))]
            Operation::OrcToVortex => {
                use arrow_array::RecordBatchReader;
                let reader = crate::open_orc(input)?;
                let schema = reader.schema();
                if schema
                    .fields()
                    .iter()
                    .any(|f| f.data_type() == &arrow_schema::DataType::Utf8)
                {
                    crate::arrow_stream::Target::Vortex.check_schema(&schema)?;
                    Plan::new(route, move |out| {
                        crate::ipc_vortex::write_orc_stripes(reader, out)
                    })
                } else {
                    Writer::Vortex.plan(Box::new(reader), false)?
                }
            }
            #[cfg(feature = "vortex")]
            Operation::VortexColumns => {
                use crate::parquet_to_vortex::{Mode, convert};
                Plan {
                    route,
                    run: Box::new(move |out| Ok(convert(input, out, Mode::Auto)?.decisions)),
                }
            }
            #[cfg(feature = "vortex")]
            Operation::ReadVortex => Plan::new(route, move |out| {
                crate::vortex_input::convert(
                    &input,
                    out,
                    options.compression.unwrap_or(Compression::Uncompressed),
                )
            }),
            #[cfg(all(feature = "ipc", feature = "vortex"))]
            Operation::VortexToIpc => Plan::new(route, move |out| crate::vortex_to_ipc(input, out)),
            #[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
            Operation::Copy(writer) => {
                use anyhow::Context;
                let (schema, rows) = options
                    .copy
                    .context("COPY requires a schema and batch size")?;
                ensure!(rows > 0, "COPY batch size must be positive");
                #[cfg(feature = "pg-copy-parquet")]
                if matches!(writer, Writer::Parquet) {
                    return Ok(Plan::new(route, move |out| {
                        crate::pg_copy::copy_to_parquet(
                            std::fs::File::open(input)?,
                            out,
                            schema,
                            rows,
                        )
                    }));
                }
                let reader =
                    crate::pg_copy::binary_copy_reader(std::fs::File::open(input)?, schema, rows)?;
                writer.plan(Box::new(reader), false)?
            }
            #[cfg(feature = "ipc")]
            Operation::Batches {
                open,
                writer,
                checked,
            } => writer.plan(open(&input)?, checked)?,
        })
    }
}

type Execute = Box<dyn FnOnce(&Path) -> Result<Vec<String>>>;

/// A single-use conversion. Batch readers are retained so execution cannot
/// accidentally reopen the input with a different schema.
pub struct Plan {
    route: Route,
    run: Execute,
}

impl Plan {
    fn new(route: Route, write: impl FnOnce(&Path) -> Result<()> + 'static) -> Self {
        Self {
            route,
            run: Box::new(move |out| {
                write(out)?;
                Ok(Vec::new())
            }),
        }
    }

    pub fn route(&self) -> Route {
        self.route
    }

    /// Write without replacing an existing destination. Returns the original
    /// per-group, per-column decisions for Parquet → Vortex, empty otherwise.
    pub fn execute(self, output: impl AsRef<Path>) -> Result<Vec<String>> {
        let output = output.as_ref();
        ensure!(
            !output.try_exists()?,
            "destination already exists: {}",
            output.display()
        );
        (self.run)(output)
    }
}

#[cfg(all(test, not(feature = "ipc")))]
#[test]
fn no_ipc_endpoints_without_ipc() {
    use Format::*;
    assert!(Parquet.to(Parquet).is_ok());
    for &format in Format::ALL {
        assert!(format.to(IpcFile).is_err());
        assert!(IpcFile.to(format).is_err());
    }
}

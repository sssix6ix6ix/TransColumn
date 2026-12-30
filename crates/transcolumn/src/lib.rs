//! Physical Parquet transformations, run-end planning and conversions through Arrow batches.

mod parquet;
pub mod pg_copy;
pub mod routing;
pub mod run_end;

#[cfg(feature = "ipc")]
pub mod arrow_stream;
#[cfg(feature = "ipc")]
pub mod avro;
#[cfg(feature = "ipc")]
pub mod delimited;
#[cfg(feature = "hdf5")]
pub mod hdf5;
#[cfg(feature = "ipc")]
pub mod json_lines;
#[cfg(feature = "ipc")]
pub mod matrix;
#[cfg(feature = "ipc")]
pub mod npy;
#[cfg(feature = "ipc")]
pub mod safetensors;

#[cfg(feature = "clickhouse-native")]
pub mod clickhouse_native;

#[cfg(feature = "zarr")]
pub mod zarr;

#[cfg(feature = "dv")]
pub mod dv;

#[cfg(feature = "fsst")]
pub mod fsst;

#[cfg(feature = "lance")]
pub mod lance;

#[cfg(feature = "ipc")]
mod exact;
#[cfg(feature = "ipc")]
pub use exact::cast_exact;

#[cfg(feature = "ipc")]
mod ipc;

#[cfg(feature = "ipc")]
pub use ipc::{ipc_to_parquet, open_ipc, open_parquet, parquet_to_ipc, write_ipc, write_parquet};

#[cfg(all(feature = "ipc", feature = "vortex"))]
mod ipc_vortex;
#[cfg(all(feature = "ipc", feature = "vortex"))]
pub use ipc_vortex::{ipc_to_vortex, open_vortex, vortex_to_ipc, write_vortex};

#[cfg(feature = "orc")]
mod orc;

#[cfg(feature = "orc")]
pub use orc::{OrcReader, OrcStats, OrcWriteOptions, open_orc, orc_to_parquet, write_orc};

#[cfg(feature = "vortex")]
pub mod parquet_to_vortex;
#[cfg(feature = "vortex")]
mod vortex_input;

#[cfg(not(feature = "vortex"))]
pub use parquet::convert;

#[cfg(feature = "vortex")]
use anyhow::{Context, Result};
#[cfg(feature = "vortex")]
use std::{fs::File, io::Read, path::Path};

pub use parquet::{
    Compression, compact, merge, optimization as parquet_optimization,
    read_parquet_footer_for_arrow,
};

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Write Parquet with the selected compression. Flat Vortex inputs are decoded
/// through Arrow. Parquet inputs retain their page encodings.
#[cfg(feature = "vortex")]
pub fn convert(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    compression: Compression,
) -> Result<()> {
    let input = input.as_ref();
    let mut magic = [0; 4];
    File::open(input)
        .and_then(|mut file| file.read_exact(&mut magic))
        .with_context(|| format!("reading {}", input.display()))?;
    if magic == vortex::file::MAGIC_BYTES {
        return vortex_input::convert(input, output.as_ref(), compression)
            .with_context(|| format!("converting Vortex file {}", input.display()));
    }
    parquet::convert(input, output, compression)
}

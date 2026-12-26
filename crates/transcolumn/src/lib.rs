//! Physical Parquet transformations and Vortex to Parquet conversion.

mod parquet;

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

pub use parquet::{Compression, compact, merge, read_parquet_footer_for_arrow};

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

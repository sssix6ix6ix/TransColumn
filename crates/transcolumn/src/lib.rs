//! Physical Parquet transformations without decoding column values.

mod parquet;

#[cfg(feature = "vortex")]
pub mod parquet_to_vortex;

pub use parquet::{Compression, compact, convert, merge, read_parquet_footer_for_arrow};

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

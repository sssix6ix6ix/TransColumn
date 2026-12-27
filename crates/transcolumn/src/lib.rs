//! Physical Parquet transformations, run-end planning and conversions through Arrow batches.

mod parquet;
pub mod run_end;

#[cfg(feature = "dv")]
pub mod dv;

#[cfg(feature = "fsst")]
pub mod fsst;

#[cfg(feature = "lance")]
pub mod lance;

#[cfg(feature = "ipc")]
mod ipc;

#[cfg(feature = "ipc")]
pub use ipc::{ipc_to_parquet, parquet_to_ipc};

#[cfg(feature = "orc")]
mod orc;

#[cfg(feature = "orc")]
pub use orc::{OrcStats, orc_to_parquet};

#[cfg(feature = "vortex")]
pub mod parquet_to_vortex;

pub use parquet::{Compression, compact, convert, merge, read_parquet_footer_for_arrow};

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

//! Transcoding physical representations of columnar data.
//!
//! The first planned operations are Parquet recompression and row group merging
//! while preserving the page encodings.

/// Version of the TransColumn library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

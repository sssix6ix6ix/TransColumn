//! Avro Object Container Files with the null codec and a flat record schema.
//! Supports int, long, float, double, boolean, string and bytes, including
//! two-way unions with null in either position. Logical types are rejected.
//!
//! ```no_run
//! use transcolumn::{avro::FORMAT, routing::Format};
//!
//! FORMAT.to(Format::Parquet)?.plan("rows.avro", Default::default())?
//!     .execute("rows.parquet")?;
//! Format::IpcFile.to(FORMAT)?.plan("rows.arrow", Default::default())?
//!     .execute("copy.avro")?;
//! # Ok::<(), anyhow::Error>(())
//! ```

mod reader;
mod schema;
mod writer;

use std::{fs::File, io::BufReader};

use anyhow::Context;
use arrow_array::RecordBatchWriter;

use crate::routing::{Adapter, Format, Writer as Destination};
pub use reader::Reader;
pub use writer::Writer;

pub(crate) const MAGIC: &[u8; 4] = b"Obj\x01";
const SCHEMA_LIMIT: usize = 1 << 20;
const BLOCK_LIMIT: usize = 16 << 20;

/// File endpoints with staged publication and up to 8192 rows per read.
pub const FORMAT: Format = Format::Adapter(Adapter {
    name: "Avro OCF",
    reader: Some(|path| {
        Ok(Box::new(Reader::try_new(
            BufReader::new(File::open(path)?),
            8192,
        )?))
    }),
    writer: Some(Destination::Adapter {
        check_schema: |schema| schema::for_output(schema).map(|_| ()),
        write: |source, file| {
            let mut writer = Writer::try_new(file, source.schema())?;
            for (i, batch) in source.enumerate() {
                let batch = batch.with_context(|| format!("reading Arrow batch {i}"))?;
                writer
                    .write(&batch)
                    .with_context(|| format!("writing Avro batch {i}"))?;
            }
            writer.close().context("closing Avro OCF")
        },
    }),
});

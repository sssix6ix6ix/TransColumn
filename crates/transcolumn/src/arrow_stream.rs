//! Synchronous file conversion through Arrow record batches.

mod schema;
pub(crate) mod text;
pub use schema::Target;

use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatchReader, RecordBatchWriter};
use arrow_schema::SchemaRef;

use crate::ipc::staged;

impl Target {
    /// Run [`write_file`] with the chosen format's checks. The schema is
    /// checked before staging the output, opening the writer or reading a
    /// batch. Invalid values and schema changes are rejected before writing
    /// the offending batch. IPC retains only the first dictionary per column.
    ///
    /// `open` must supply a matching writer that preserves the Arrow schema,
    /// including the embedded schema for Parquet and Vortex.
    ///
    /// ```no_run
    /// # use arrow_array::RecordBatchReader;
    /// # fn export(source: impl RecordBatchReader) -> anyhow::Result<()> {
    /// use parquet::arrow::ArrowWriter;
    /// use transcolumn::arrow_stream::Target;
    ///
    /// Target::Parquet.write_file(source, "output.parquet", |file, schema| {
    ///     Ok(ArrowWriter::try_new(file, schema, None)?)
    /// })
    /// # }
    /// ```
    pub fn write_file<W: RecordBatchWriter>(
        self,
        source: impl RecordBatchReader,
        output: impl AsRef<Path>,
        open: impl FnOnce(File, SchemaRef) -> Result<W>,
    ) -> Result<()> {
        stream_file(source, output.as_ref(), open, Some(self))
    }
}

/// Stream a reader into a new file, without replacing an existing destination.
///
/// For format-specific preflight and value checks use [`Target::write_file`].
///
/// `open` receives the staged file and the reader's schema before the first read,
/// including for a table with no batches. Each batch must match this schema.
/// The executor passes even empty batches to the writer, then releases the batch
/// before requesting the next one. Adapters control their own internal buffering.
///
/// The writer must flush all buffers and report any finalization errors from
/// [`RecordBatchWriter::close`]. On a read or write error it is dropped without
/// calling `close`. Only a successful close and file sync allow publication.
///
/// ```no_run
/// # use arrow_array::RecordBatchReader;
/// # fn export(source: impl RecordBatchReader) -> anyhow::Result<()> {
/// use arrow_ipc::writer::FileWriter;
/// use transcolumn::arrow_stream::write_file;
///
/// write_file(source, "output.arrow", |file, schema| {
///     Ok(FileWriter::try_new(file, &schema)?)
/// })
/// # }
/// ```
pub fn write_file<W: RecordBatchWriter>(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    open: impl FnOnce(File, SchemaRef) -> Result<W>,
) -> Result<()> {
    stream_file(source, output.as_ref(), open, None)
}

fn stream_file<W: RecordBatchWriter>(
    source: impl RecordBatchReader,
    output: &Path,
    open: impl FnOnce(File, SchemaRef) -> Result<W>,
    target: Option<Target>,
) -> Result<()> {
    ensure!(
        !output.try_exists()?,
        "destination already exists: {}",
        output.display()
    );
    let schema = source.schema();
    if let Some(target) = target {
        target.check_schema(&schema)?;
    }
    staged(output, |file| {
        let mut dictionaries = HashMap::new();
        let mut writer = open(file.try_clone()?, schema.clone()).context("opening Arrow writer")?;
        for (index, batch) in source.enumerate() {
            let batch = batch.map_err(|error| {
                let context = format!("reading Arrow batch {index}: {error}");
                anyhow::Error::new(error).context(context)
            })?;
            if let Some(target) = target {
                target
                    .check_batch(&schema, &batch, &mut dictionaries)
                    .map_err(|e| anyhow::anyhow!("Arrow batch {index} for {target}: {e}"))?;
            } else {
                ensure!(
                    batch.schema_ref() == &schema,
                    "Arrow batch {index} differs from the source schema"
                );
            }
            writer
                .write(&batch)
                .with_context(|| format!("writing Arrow batch {index}"))?;
        }
        writer.close().context("closing Arrow writer")?;
        file.sync_all().context("syncing staged file")
    })
}

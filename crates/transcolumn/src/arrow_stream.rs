//! Synchronous file conversion through Arrow record batches.

use std::{fs::File, path::Path};

use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatchReader, RecordBatchWriter};
use arrow_schema::SchemaRef;

use crate::ipc::staged;

/// Stream a reader into a new file, without replacing an existing destination.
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
    let output = output.as_ref();
    ensure!(
        !output.try_exists()?,
        "destination already exists: {}",
        output.display()
    );
    let schema = source.schema();
    staged(output, |file| {
        let mut writer = open(file.try_clone()?, schema.clone()).context("opening Arrow writer")?;
        for (index, batch) in source.enumerate() {
            let batch = batch.with_context(|| format!("reading Arrow batch {index}"))?;
            ensure!(
                batch.schema_ref() == &schema,
                "Arrow batch {index} differs from the source schema"
            );
            writer
                .write(&batch)
                .with_context(|| format!("writing Arrow batch {index}"))?;
        }
        writer.close().context("closing Arrow writer")?;
        file.sync_all().context("syncing staged file")
    })
}

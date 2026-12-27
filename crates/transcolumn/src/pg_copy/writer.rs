use super::batches::read_batches;
use crate::ipc::staged;
use anyhow::{Context, Result, ensure};
use arrow_schema::{DataType, SchemaRef};
use parquet::{
    arrow::ArrowWriter,
    file::properties::{EnabledStatistics, WriterProperties},
};
use std::{collections::HashSet, io::Read, path::Path};

// Finish a batch at a row boundary, even when a single row exceeds the target.
const BATCH_BYTES: usize = 8 << 20;

/// Stream one PostgreSQL binary COPY export into a new Parquet file.
///
/// The schema must describe the fields in COPY order. The same types and nullability
/// rules apply as in [`super::read_binary_copy_batches`]. Batches contain at most
/// `batch_size` rows. Parquet row groups are buffered independently of that limit.
/// The destination is published without replacement only after the trailer, EOF
/// and Parquet footer have all been processed successfully.
pub fn copy_to_parquet(
    input: impl Read,
    output: impl AsRef<Path>,
    schema: SchemaRef,
    batch_size: usize,
) -> Result<()> {
    let output = output.as_ref();
    ensure!(
        !output.try_exists()?,
        "destination already exists: {}",
        output.display()
    );
    ensure!(
        !schema.fields().is_empty(),
        "expected at least one COPY column"
    );
    let mut names = HashSet::new();
    // Avoid one footer entry per batch when callers request very small batches.
    let mut props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(65_536))
        .set_max_row_group_bytes(Some(64 << 20));
    for field in schema.fields() {
        let name = field.name();
        ensure!(!name.is_empty(), "empty COPY column name");
        ensure!(names.insert(name), "duplicate COPY column {name}");
        // Untruncatable maxima (e.g. all 0xff) could retain large values until close.
        if matches!(field.data_type(), DataType::Utf8 | DataType::Binary) {
            props = props
                .set_column_statistics_enabled(vec![name.clone()].into(), EnabledStatistics::None);
        }
    }
    staged(output, |file| {
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props.build()))
            .context("creating Parquet writer for COPY")?;
        let rows = read_batches(input, schema, batch_size, BATCH_BYTES, |batch| {
            writer
                .write(&batch)
                .context("writing COPY batch to Parquet")
        })?;
        let metadata = writer.close().context("closing Parquet writer")?;
        ensure!(
            u64::try_from(metadata.file_metadata().num_rows())? == rows,
            "COPY and Parquet row counts differ"
        );
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{Field, Schema};
    use std::{fs, io, sync::Arc};

    const SAMPLE: &[u8] = include_bytes!("../../tests/fixtures/pg_copy.bin");

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("city", DataType::Utf8, true),
            Field::new("data", DataType::Binary, true),
        ]))
    }

    #[test]
    fn byte_target_finishes_the_current_row_and_resets_after_each_batch() -> Result<()> {
        // The sample's field lengths and payloads use 30, 16 and 12 bytes.
        let mut batches = Vec::new();
        read_batches(SAMPLE, schema(), 10, 29, |batch| {
            batches.push(batch.num_rows());
            Ok(())
        })?;
        assert_eq!(batches, [1, 2]);
        Ok(())
    }

    #[test]
    fn destination_created_during_import_wins() -> Result<()> {
        struct CreateAtEof<'a>(&'a Path);
        impl Read for CreateAtEof<'_> {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                fs::write(self.0, b"keep")?;
                Ok(0)
            }
        }
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("result.parquet");
        let input = SAMPLE.chain(CreateAtEof(&out));
        let error = copy_to_parquet(input, &out, schema(), 1).unwrap_err();
        assert!(error.to_string().contains("publishing"), "{error:#}");
        assert_eq!(fs::read(out)?, b"keep");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
}

//! Independent streaming arrow-rs/parquet-rs baseline for the benchmark matrix.
use std::{env, fs::File, path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::RecordBatchReader;
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::{Compression, ZstdLevel},
    file::properties::WriterProperties,
};
use tempfile::NamedTempFile;

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let output = PathBuf::from(args.next().context("missing output")?);
    let size = args.next().context("missing group size")?.parse()?;
    ensure!(size > 0);
    let codec = match args.next().as_deref() {
        Some("zstd") => Compression::ZSTD(ZstdLevel::try_new(3)?),
        Some("snappy") => Compression::SNAPPY,
        Some("uncompressed") => Compression::UNCOMPRESSED,
        _ => bail!("unexpected codec"),
    };
    let inputs: Vec<_> = args.map(PathBuf::from).collect();
    ensure!(!inputs.is_empty(), "missing input");
    let start = Instant::now();
    let mut staged = NamedTempFile::new_in(output.parent().context("missing output filename")?)?;
    if output.extension().is_some_and(|ext| ext == "arrow") {
        ensure!(inputs.len() == 1);
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&inputs[0])?)?
            .with_batch_size(8192)
            .build()?;
        let mut writer = FileWriter::try_new_buffered(staged.as_file_mut(), &reader.schema())?;
        for batch in reader {
            writer.write(&batch?)?;
        }
        writer.finish()?;
    } else {
        let props = WriterProperties::builder()
            .set_compression(codec)
            .set_max_row_group_row_count(Some(size))
            .build();
        let mut readers = inputs.iter().map(|path| batches(path));
        let first = readers.next().context("missing input")??;
        let schema = first.schema();
        let mut writer = ArrowWriter::try_new(staged.as_file_mut(), schema.clone(), Some(props))?;
        for reader in std::iter::once(Ok(first)).chain(readers) {
            let reader = reader?;
            ensure!(reader.schema() == schema, "incompatible schemas");
            for batch in reader {
                writer.write(&batch?)?;
            }
        }
        writer.close()?;
    }
    staged.persist_noclobber(output)?;
    println!("{}", start.elapsed().as_secs_f64());
    Ok(())
}

fn batches(path: &std::path::Path) -> Result<Box<dyn RecordBatchReader>> {
    let input = File::open(path)?;
    if path.extension().is_some_and(|ext| ext == "arrow") {
        Ok(Box::new(FileReader::try_new_buffered(input, None)?))
    } else {
        Ok(Box::new(
            ParquetRecordBatchReaderBuilder::try_new(input)?.build()?,
        ))
    }
}

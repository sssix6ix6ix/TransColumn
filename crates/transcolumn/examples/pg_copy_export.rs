//! Export a six-column table for COPY FROM STDIN (FORMAT BINARY).
use std::{env, fs::File, path::Path};

use arrow_array::RecordBatchReader;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use anyhow::{Context, Result, bail, ensure};
use transcolumn::{
    pg_copy::{CopyType, write_binary_copy},
    routing::Format,
};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let format = args.next().context("missing input format")?;
    let input = args.next().context("missing input path")?;
    let output = args.next().context("missing output path")?;
    ensure!(args.next().is_none(), "unexpected extra argument");
    let reader: Box<dyn RecordBatchReader> = match format.to_str() {
        // Read the UUID annotation with parquet-rs. The generic flat Parquet
        // routing adapter currently rejects Arrow extension types.
        Some("parquet") => Box::new(
            ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?
                .with_batch_size(2)
                .build()?,
        ),
        Some("ipc") => Format::IpcFile.reader().context("reader unavailable")?(Path::new(&input))?,
        _ => bail!("usage: pg_copy_export parquet|ipc INPUT OUTPUT"),
    };
    let columns = [
        ("id", CopyType::Integer),
        ("amount", CopyType::Bigint),
        ("active", CopyType::Boolean),
        ("key", CopyType::Uuid),
        ("city", CopyType::Text),
        ("payload", CopyType::Bytea),
    ];
    write_binary_copy(reader, output, &columns)
}

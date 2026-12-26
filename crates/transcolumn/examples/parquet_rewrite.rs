//! Full decode/encode baseline for the flat, optional INT64 benchmark columns.
use anyhow::{Context, Result, ensure};
use parquet::{
    basic::Compression,
    column::reader::ColumnReader,
    data_type::Int64Type,
    file::{
        properties::WriterProperties,
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
};
use std::{env, fs::File, path::PathBuf};
use tempfile::NamedTempFile;

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let output = PathBuf::from(args.next().context("expected output path")?);
    let inputs = args
        .map(|path| SerializedFileReader::new(File::open(path)?))
        .collect::<Result<Vec<_>, _>>()?;
    let first = inputs.first().context("expected input paths")?;
    let schema = first.metadata().file_metadata().schema_descr();
    for column in schema.columns() {
        ensure!(column.max_def_level() == 1 && column.max_rep_level() == 0);
    }
    let properties = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut staged = NamedTempFile::new_in(output.parent().context("missing output filename")?)?;
    let mut writer = SerializedFileWriter::new(
        staged.as_file_mut(),
        schema.root_schema_ptr(),
        properties.into(),
    )?;
    let mut values = Vec::new();
    let mut levels = Vec::new();
    for input in inputs {
        for index in 0..input.num_row_groups() {
            let group = input.get_row_group(index)?;
            let rows = usize::try_from(group.metadata().num_rows())?;
            let mut out = writer.next_row_group()?;
            for i in 0..group.num_columns() {
                let ColumnReader::Int64ColumnReader(mut reader) = group.get_column_reader(i)?
                else {
                    anyhow::bail!("expected INT64 column");
                };
                values.clear();
                levels.clear();
                let (read, _, _) =
                    reader.read_records(rows, Some(&mut levels), None, &mut values)?;
                ensure!(read == rows);
                let mut column = out.next_column()?.context("missing output column")?;
                column
                    .typed::<Int64Type>()
                    .write_batch(&values, Some(&levels), None)?;
                column.close()?;
            }
            out.close()?;
        }
    }
    writer.close()?;
    staged.persist_noclobber(output)?;
    Ok(())
}

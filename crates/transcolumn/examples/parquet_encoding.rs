//! Fixed encodings for the three optional INT64 columns of --group-runs.
use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{Compression, Encoding, Type},
    column::{page::Page, reader::ColumnReader, writer::ColumnCloseResult},
    data_type::Int64Type,
    file::{
        metadata::FileMetaData,
        properties::{DeltaBinaryPackedEncoderOptions, EnabledStatistics, WriterProperties},
        reader::{FileReader, RowGroupReader, SerializedFileReader},
        writer::{SerializedFileWriter, SerializedRowGroupWriter},
    },
};
use std::{
    env,
    fs::File,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

fn properties(source: &FileMetaData) -> Result<WriterProperties> {
    let mut builder = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_key_value_metadata(source.key_value_metadata().cloned())
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(131_072)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .set_encoding(Encoding::PLAIN);
    for (name, block, mini_blocks) in [("i", 1024, 4), ("category", 128, 1)] {
        builder = builder
            .set_column_encoding(name.into(), Encoding::DELTA_BINARY_PACKED)
            .set_column_delta_binary_packed_encoder_options(
                name.into(),
                DeltaBinaryPackedEncoderOptions::try_new(block, mini_blocks)?,
            );
    }
    Ok(builder.build())
}

fn check_page(page: Page, i: usize) -> Result<()> {
    let Page::DataPage { buf, encoding, .. } = page else {
        bail!("expected a V1 data page");
    };
    if i == 2 {
        ensure!(encoding == Encoding::PLAIN);
        return Ok(());
    }
    ensure!(encoding == Encoding::DELTA_BINARY_PACKED);
    // Skip the length-prefixed definition levels of a flat optional field.
    let (len, rest) = buf
        .split_first_chunk::<4>()
        .context("missing level length")?;
    let values = rest
        .get(u32::from_le_bytes(*len) as usize..)
        .context("truncated levels")?;
    // Unsigned varints for (block size, mini-block count): (1024, 4) or (128, 1).
    let header = if i == 0 { [0x80, 8, 4] } else { [0x80, 1, 1] };
    ensure!(values.starts_with(&header), "wrong delta layout");

    Ok(())
}

fn check_schema(metadata: &FileMetaData) -> Result<()> {
    let schema = metadata.schema_descr();
    let names = ["i", "category", "payload"];
    ensure!(
        schema.num_columns() == names.len(),
        "expected three columns"
    );
    for (column, name) in schema.columns().iter().zip(names) {
        ensure!(column.path().string() == name && column.physical_type() == Type::INT64);
        ensure!(column.max_def_level() == 1 && column.max_rep_level() == 0);
    }
    Ok(())
}

// Run separately from the timed write. The footer only identifies the encoding,
// not the block layout stored at the start of each DELTA_BINARY_PACKED stream.
fn check_layout(path: &Path, id_only: bool) -> Result<()> {
    let file = SerializedFileReader::try_from(path)?;
    let metadata = file.metadata().file_metadata();
    check_schema(metadata)?;
    ensure!(
        file.num_row_groups() > 0 && metadata.num_rows() > 0,
        "empty benchmark file"
    );
    for index in 0..file.num_row_groups() {
        let group = file.get_row_group(index)?;
        ensure!(group.num_columns() == 3 && group.metadata().num_rows() > 0);
        let rewritten = if id_only { 1 } else { 3 };
        for i in 0..rewritten {
            let mut pages = group.get_column_page_reader(i)?;
            let mut rows = 0_i64;
            while let Some(page) = pages.get_next_page()? {
                rows += i64::from(page.num_values());
                check_page(page, i).with_context(|| format!("group {index}, column {i}"))?;
            }
            ensure!(rows == group.metadata().num_rows());
        }
    }
    Ok(())
}

fn write_group(
    file: &File,
    group: &dyn RowGroupReader,
    mut out: SerializedRowGroupWriter<'_, &mut File>,
    id_only: bool,
    values: &mut Vec<i64>,
    levels: &mut Vec<i16>,
) -> Result<()> {
    let rows = usize::try_from(group.metadata().num_rows())?;

    for (i, chunk) in group.metadata().columns().iter().enumerate() {
        ensure!(chunk.compression() == Compression::SNAPPY);
        if id_only && i != 0 {
            // The PyArrow fixture has no page indexes or Bloom filters.
            ensure!(
                chunk.column_index_offset().is_none()
                    && chunk.offset_index_offset().is_none()
                    && chunk.bloom_filter_offset().is_none()
            );
            out.append_column(
                file,
                ColumnCloseResult {
                    bytes_written: u64::try_from(chunk.compressed_size())?,
                    rows_written: u64::try_from(rows)?,
                    metadata: chunk.clone(),
                    bloom_filter: None,
                    column_index: None,
                    offset_index: None,
                },
            )?;
            continue;
        }
        let ColumnReader::Int64ColumnReader(mut column) = group.get_column_reader(i)? else {
            bail!("expected INT64 column");
        };
        values.clear();
        levels.clear();
        let (read, _, _) = column.read_records(rows, Some(levels), None, values)?;
        ensure!(read == rows);
        let mut dest = out.next_column()?.context("missing output column")?;
        let written = dest
            .typed::<Int64Type>()
            .write_batch(values, Some(levels), None)?;
        ensure!(written == values.len());
        dest.close()?;
    }
    out.close()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).peekable();
    let check = args.next_if_eq("--check").is_some();
    let id_only = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("id") => true,
        Some("all") => false,
        _ => bail!("expected id or all"),
    };
    let output = PathBuf::from(args.next().context("expected output path")?);
    if check {
        ensure!(args.next().is_none());
        return check_layout(&output, id_only);
    }
    let inputs = args
        .map(|path| {
            let file = File::open(path)?;
            let reader = SerializedFileReader::new(file.try_clone()?)?;
            Ok((file, reader))
        })
        .collect::<Result<Vec<_>>>()?;
    let (_, first) = inputs.first().context("expected input paths")?;
    let source = first.metadata().file_metadata();
    let schema = source.schema_descr();
    check_schema(source)?;
    let mut staged = NamedTempFile::new_in(output.parent().context("missing output filename")?)?;
    let mut writer = SerializedFileWriter::new(
        staged.as_file_mut(),
        schema.root_schema_ptr(),
        properties(source)?.into(),
    )?;
    let mut values = Vec::new();
    let mut levels = Vec::new();
    for (file, reader) in &inputs {
        ensure!(reader.metadata().file_metadata().schema_descr() == schema);
        ensure!(
            reader.metadata().file_metadata().key_value_metadata() == source.key_value_metadata()
        );
        for index in 0..reader.num_row_groups() {
            let group = reader.get_row_group(index)?;
            write_group(
                file,
                group.as_ref(),
                writer.next_row_group()?,
                id_only,
                &mut values,
                &mut levels,
            )?;
        }
    }
    writer.close()?;
    staged.persist_noclobber(output)?;
    Ok(())
}

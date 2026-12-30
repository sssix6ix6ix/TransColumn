//! File-to-file conversions via Arrow record batches.
pub(crate) mod utf8;

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use crate::arrow_stream::Target;
use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use arrow_ipc::{
    reader::{FileReader, read_footer_length},
    writer::FileWriter,
};
use arrow_schema::{ArrowError, DataType, SchemaRef};
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_reader::{
            ArrowReaderMetadata, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder,
        },
        arrow_writer::{ArrowRowGroupWriterFactory, compute_leaves},
        parquet_to_arrow_schema,
    },
    basic::{ConvertedType, LogicalType, Type},
    file::{
        metadata::ParquetMetaDataReader, properties::DEFAULT_MAX_ROW_GROUP_ROW_COUNT,
        writer::SerializedFileWriter,
    },
};

pub(crate) fn staged(output: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let mut file =
        tempfile::NamedTempFile::new_in(output.parent().context("missing output name")?)?;
    write(file.as_file_mut())?;
    file.persist_noclobber(output)
        // PersistError owns the temporary file. Drop it before returning the I/O error.
        .map_err(|error| error.error)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

// FileReader allocates from the signed lengths in the footer index. Check
// those ranges against the file before it loads dictionary or record blocks.
fn check_ipc_index(file: &mut File) -> Result<()> {
    let mut magic = [0; 6];
    file.read_exact(&mut magic)?;
    ensure!(&magic == b"ARROW1", "expected Arrow IPC file");
    let trailer = file.seek(SeekFrom::End(-10))?;
    let mut buf = [0; 10];
    file.read_exact(&mut buf)?;
    let size = read_footer_length(buf)?;
    let end = trailer
        .checked_sub(size as u64)
        .filter(|&n| n >= 8)
        .context("invalid IPC footer length")?;
    file.seek(SeekFrom::Start(end))?;
    let mut bytes = vec![0; size];
    file.read_exact(&mut bytes)?;
    let footer = arrow_ipc::root_as_footer(&bytes)
        .map_err(|e| anyhow::anyhow!("invalid IPC footer: {e}"))?;
    for blocks in [footer.dictionaries(), footer.recordBatches()]
        .into_iter()
        .flatten()
    {
        for block in blocks {
            let offset = u64::try_from(block.offset())?;
            let metadata = u64::try_from(block.metaDataLength())?;
            let body = u64::try_from(block.bodyLength())?;
            ensure!(
                offset >= 8 && metadata >= 8 && offset <= end && metadata + body <= end - offset,
                "invalid IPC block range"
            );
        }
    }
    // FileReader loads every dictionary before the first batch. A second base
    // with the same id would silently change the meaning of earlier indices.
    let mut ids = HashSet::new();
    for block in footer.dictionaries().into_iter().flatten() {
        file.seek(SeekFrom::Start(block.offset() as u64))?;
        let mut metadata = vec![0; block.metaDataLength() as usize];
        file.read_exact(&mut metadata)?;
        let prefix = if metadata.starts_with(&[0xff; 4]) {
            8
        } else {
            4
        };
        let message = arrow_ipc::root_as_message(&metadata[prefix..])
            .map_err(|e| anyhow::anyhow!("invalid IPC dictionary message: {e}"))?;
        let dict = message
            .header_as_dictionary_batch()
            .context("expected IPC dictionary")?;
        ensure!(
            dict.isDelta() || ids.insert(dict.id()),
            "replacement of IPC dictionary {}",
            dict.id()
        );
    }
    Ok(())
}

/// Encode a flat Arrow IPC file as Parquet, flushing at each nonempty batch.
/// A schema-only file and zero-length batches produce a valid empty table.
/// The destination is never replaced.
pub fn ipc_to_parquet(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    let reader = open_ipc(input.as_ref())?;
    let schema = reader.schema();
    Target::Parquet
        .check_schema(&schema)
        .map_err(|e| anyhow::anyhow!("unsupported IPC {e}"))?;
    write_parquet(reader, schema, output.as_ref(), "IPC")
}

pub(crate) fn open_ipc(input: &Path) -> Result<impl RecordBatchReader + use<>> {
    let mut file = File::open(input)?;
    check_ipc_index(&mut file)?;
    let mut reader = FileReader::try_new_buffered(file, None)?;
    ensure!(
        reader.custom_metadata().is_empty(),
        "cannot preserve IPC footer metadata"
    );
    let schema = reader.schema();
    // FileReader can signal EOF for a malformed indexed message.
    let batches = (0..reader.num_batches()).map(move |_| {
        reader
            .next()
            .unwrap_or_else(|| Err(ArrowError::IpcError("missing IPC batch".into())))
    });
    Ok(until_error(batches, schema))
}

// A failed reader may not advance. Never poll it again after an error.
fn until_error(
    mut batches: impl Iterator<Item = Result<RecordBatch, ArrowError>>,
    schema: SchemaRef,
) -> impl RecordBatchReader {
    let mut done = false;
    let stream = std::iter::from_fn(move || {
        if done {
            return None;
        }
        let item = batches.next();
        done = !matches!(item, Some(Ok(_)));
        item
    });
    RecordBatchIterator::new(stream, schema)
}

// The caller has already checked the declared schema against Target::Parquet.
pub(crate) fn write_parquet(
    reader: impl RecordBatchReader,
    schema: SchemaRef,
    output: &Path,
    source: &str,
) -> Result<()> {
    staged(output, |out| {
        let (mut writer, factory) =
            ArrowWriter::try_new(out, schema.clone(), None)?.into_serialized_writer()?;
        let descriptors = writer.schema_descr().columns().to_vec();
        let mut dictionaries = HashMap::new();
        for (i, batch) in reader.enumerate() {
            let batch = batch.with_context(|| format!("reading {source} batch {i}"))?;
            Target::Parquet.check_batch(&schema, &batch, &mut dictionaries)?;
            for start in (0..batch.num_rows()).step_by(DEFAULT_MAX_ROW_GROUP_ROW_COUNT) {
                let rows = (batch.num_rows() - start).min(DEFAULT_MAX_ROW_GROUP_ROW_COUNT);
                write_group(
                    &mut writer,
                    &factory,
                    &descriptors,
                    &batch.slice(start, rows),
                )?;
            }
        }
        writer.close()?;
        Ok(())
    })
}

// The schema check above establishes one Parquet leaf per Arrow field.
fn write_group(
    writer: &mut SerializedFileWriter<&mut File>,
    factory: &ArrowRowGroupWriterFactory,
    descriptors: &[parquet::schema::types::ColumnDescPtr],
    batch: &RecordBatch,
) -> Result<()> {
    let columns = factory.create_column_writers(writer.flushed_row_groups().len())?;
    let schema = batch.schema();
    let mut group = writer.next_row_group()?;
    for (i, mut column) in columns.into_iter().enumerate() {
        let array = batch.column(i);
        if let Some(strings) = array.as_any().downcast_ref::<StringArray>()
            && let Some(chunk) = utf8::try_encode(strings, descriptors[i].clone())?
        {
            chunk.append(&mut group)?;
        } else {
            for leaf in compute_leaves(schema.field(i), array)? {
                column.write(&leaf)?;
            }
            column.close()?.append_to_row_group(&mut group)?;
        }
    }
    group.close()?;
    Ok(())
}

// A stored Arrow schema can provide wider offsets and a time zone, but
// must not reinterpret a column's values, unit, or decimal scale.
fn check_parquet_types(metadata: &ArrowReaderMetadata) -> Result<()> {
    let native = parquet_to_arrow_schema(metadata.parquet_schema(), None)?;
    for (i, col) in metadata.parquet_schema().columns().iter().enumerate() {
        let field = metadata.schema().field(i);
        let ty = native.field(i).data_type();
        let compatible = match (ty, field.data_type()) {
            (DataType::Utf8, DataType::LargeUtf8) | (DataType::Binary, DataType::LargeBinary) => {
                true
            }
            (DataType::Timestamp(a, tz), DataType::Timestamp(b, zone)) => {
                a == b && tz.is_some() == zone.is_some()
            }
            (a, b) => a == b,
        };
        ensure!(
            compatible
                && col.physical_type() != Type::INT96
                && !matches!(
                    col.converted_type(),
                    ConvertedType::ENUM | ConvertedType::BSON | ConvertedType::JSON
                )
                && !matches!(
                    col.logical_type_ref(),
                    Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
                ),
            "unsupported or conflicting Parquet type for {}",
            field.name()
        );
    }
    Ok(())
}

/// Decode flat Parquet to an Arrow IPC file in batches of at most 8192 rows.
/// Empty groups contribute no rows. The destination is never replaced.
pub fn parquet_to_ipc(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    write_checked_ipc(open_parquet(input.as_ref())?, output.as_ref())
}

// The flat Parquet reader has already checked schema, row counts and values.
pub(crate) fn write_checked_ipc(reader: impl RecordBatchReader, output: &Path) -> Result<()> {
    staged(output, |file| {
        let mut writer = FileWriter::try_new_buffered(file, &reader.schema())?;
        for batch in reader {
            writer.write(&batch?)?;
        }
        writer.finish()?;
        Ok(())
    })
}

pub(crate) fn open_parquet(input: &Path) -> Result<impl RecordBatchReader + use<>> {
    let mut file = File::open(input)?;
    let footer = crate::read_parquet_footer_for_arrow(&mut file)?;
    let parquet = ParquetMetaDataReader::decode_metadata(&footer)?;
    let metadata = ArrowReaderMetadata::try_new(parquet.into(), Default::default())?;
    Target::Parquet.check_schema(metadata.schema())?;
    check_parquet_types(&metadata)?;
    let schema = metadata.schema().clone();
    let mut index = 0usize;
    let mut remaining = 0usize;
    let mut current: Option<ParquetRecordBatchReader> = None;
    let mut next = move || -> Result<Option<RecordBatch>> {
        loop {
            if let Some(reader) = &mut current {
                if let Some(batch) = reader.next() {
                    let batch =
                        batch.with_context(|| format!("reading Parquet group {}", index - 1))?;
                    remaining = remaining
                        .checked_sub(batch.num_rows())
                        .context("extra Parquet rows")?;
                    Target::Parquet.check_values(&batch)?;
                    // parquet-rs omits file metadata from its per-batch schemas.
                    return Ok(Some(batch.with_schema(metadata.schema().clone())?));
                }
                ensure!(
                    remaining == 0,
                    "missing rows in Parquet group {}",
                    index - 1
                );
                current = None;
            }
            let Some(group) = metadata.metadata().row_groups().get(index) else {
                return Ok(None);
            };
            remaining = usize::try_from(group.num_rows())?;
            if remaining > 0 {
                current = Some(
                    ParquetRecordBatchReaderBuilder::new_with_metadata(
                        file.try_clone()?,
                        metadata.clone(),
                    )
                    .with_row_groups(vec![index])
                    .with_batch_size(8192)
                    .build()?,
                );
            }
            index += 1;
        }
    };
    let batches = std::iter::from_fn(move || {
        next()
            .transpose()
            .map(|result| result.map_err(|e| ArrowError::ExternalError(e.into_boxed_dyn_error())))
    });
    Ok(until_error(batches, schema))
}

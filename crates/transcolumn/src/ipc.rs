//! File-to-file conversions via Arrow record batches.
pub(crate) mod utf8;

use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    RecordBatch, StringArray,
    cast::AsArray,
    types::{Decimal128Type, validate_decimal_precision_and_scale},
};
use arrow_ipc::{
    reader::{FileReader, read_footer_length},
    writer::FileWriter,
};
use arrow_schema::{DataType, Schema, TimeUnit};
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder},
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

pub(crate) fn check_field_names(schema: &Schema) -> Result<()> {
    ensure!(!schema.fields().is_empty(), "expected at least one column");
    let mut names = HashSet::new();
    for field in schema.fields() {
        let name = field.name();
        ensure!(names.insert(name), "duplicate column {name}");
    }
    Ok(())
}

fn check_schema(schema: &Schema) -> Result<()> {
    use DataType::*;
    check_field_names(schema)?;
    for field in schema.fields() {
        let ty = field.data_type();
        if let Decimal128(p, s) = ty {
            validate_decimal_precision_and_scale::<Decimal128Type>(*p, *s)
                .with_context(|| format!("invalid decimal type for {}", field.name()))?;
        }
        let supported = ty.is_integer()
            || ty.is_floating()
            || matches!(
                ty,
                Boolean
                    | Utf8
                    | LargeUtf8
                    | Binary
                    | LargeBinary
                    | FixedSizeBinary(1..)
                    | Date32
                    | Timestamp(
                        TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond,
                        _
                    )
                    | Decimal128(_, 0..)
            );
        ensure!(
            supported && field.extension_type_name().is_none(),
            "unsupported IPC field {field}"
        );
    }
    Ok(())
}

// Arrow allows coefficients outside the declared precision. A narrow Parquet
// physical type can discard their high bits before a reader ever sees them.
fn check_decimals(batch: &RecordBatch) -> Result<()> {
    for (field, array) in batch.schema().fields().iter().zip(batch.columns()) {
        if let DataType::Decimal128(precision, _) = field.data_type() {
            array
                .as_primitive::<Decimal128Type>()
                .validate_decimal_precision(*precision)
                .with_context(|| format!("invalid decimal precision for {}", field.name()))?;
        }
    }
    Ok(())
}

// FileReader allocates from the signed lengths in the footer index. Check
// those ranges against the file before it loads dictionary or record blocks.
pub(crate) fn check_ipc_index(file: &mut File) -> Result<()> {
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
    let mut file = File::open(input)?;
    check_ipc_index(&mut file)?;
    let mut reader = FileReader::try_new_buffered(file, None)?;
    let schema = reader.schema();
    check_schema(&schema)?;
    staged(output.as_ref(), |out| {
        let (mut writer, factory) =
            ArrowWriter::try_new(out, schema, None)?.into_serialized_writer()?;
        let descriptors = writer.schema_descr().columns().to_vec();
        for i in 0..reader.num_batches() {
            let batch = reader
                .next()
                .context("missing IPC batch")?
                .with_context(|| format!("reading IPC batch {i}"))?;
            check_decimals(&batch)?;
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
    let mut file = File::open(input)?;
    let footer = crate::read_parquet_footer_for_arrow(&mut file)?;
    let parquet = ParquetMetaDataReader::decode_metadata(&footer)?;
    let metadata = ArrowReaderMetadata::try_new(parquet.into(), Default::default())?;
    check_schema(metadata.schema())?;
    check_parquet_types(&metadata)?;
    staged(output.as_ref(), |out| {
        let mut writer = FileWriter::try_new_buffered(out, metadata.schema())?;
        for (index, group) in metadata.metadata().row_groups().iter().enumerate() {
            let mut remaining = usize::try_from(group.num_rows())?;
            if remaining == 0 {
                continue;
            }
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                file.try_clone()?,
                metadata.clone(),
            )
            .with_row_groups(vec![index])
            .with_batch_size(8192)
            .build()?;
            for batch in reader {
                let batch = batch.with_context(|| format!("reading Parquet group {index}"))?;
                check_decimals(&batch)?;
                remaining = remaining
                    .checked_sub(batch.num_rows())
                    .context("extra Parquet rows")?;
                writer.write(&batch)?;
            }
            ensure!(remaining == 0, "missing rows in Parquet group {index}");
        }
        writer.finish()?;
        Ok(())
    })
}

//! Independent Arrow IPC and flat Parquet endpoints for Arrow record batches.
pub(crate) mod utf8;

mod dictionary;

use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use crate::arrow_stream::{self, Target};
use anyhow::{Context, Result, ensure};
use arrow_array::{
    RecordBatch, RecordBatchIterator, RecordBatchReader, RecordBatchWriter, StringArray,
};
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
    schema::types::ColumnDescPtr,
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
fn check_ipc_index(file: &mut File, rows: Option<&mut usize>) -> Result<()> {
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
    // Some destinations must write the shape before the first batch. Count
    // rows from message headers only, using the same open file as FileReader.
    let mut metadata = Vec::new();
    if let Some(rows) = rows {
        *rows = 0;
        for block in footer.recordBatches().into_iter().flatten() {
            let message = read_ipc_message(file, block, &mut metadata)?;
            let batch = message
                .header_as_record_batch()
                .context("expected IPC record batch")?;
            *rows = rows
                .checked_add(usize::try_from(batch.length())?)
                .context("IPC row count overflow")?;
        }
    }
    // FileReader loads every dictionary before the first batch. A second base
    // with the same id would silently change the meaning of earlier indices.
    let mut ids = HashSet::new();
    for block in footer.dictionaries().into_iter().flatten() {
        let message = read_ipc_message(file, block, &mut metadata)?;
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

fn read_ipc_message<'a>(
    file: &mut File,
    block: &arrow_ipc::Block,
    metadata: &'a mut Vec<u8>,
) -> Result<arrow_ipc::Message<'a>> {
    file.seek(SeekFrom::Start(block.offset() as u64))?;
    metadata.resize(block.metaDataLength() as usize, 0);
    file.read_exact(metadata)?;
    let prefix = if metadata.starts_with(&[0xff; 4]) {
        8
    } else {
        4
    };
    arrow_ipc::root_as_message(&metadata[prefix..])
        .map_err(|e| anyhow::anyhow!("invalid IPC message: {e}"))
}

/// Encode a flat Arrow IPC file as Parquet, flushing at each nonempty batch.
/// A schema-only file and zero-length batches produce a valid empty table.
/// The destination is never replaced.
pub fn ipc_to_parquet(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    let reader = open_ipc(input)?;
    Target::Parquet
        .check_schema(&reader.schema())
        .map_err(|e| anyhow::anyhow!("unsupported IPC {e}"))?;
    write_parquet(reader, output)
}

/// Open a file-format Arrow IPC source (not an IPC stream).
/// The schema and dictionaries are loaded up front. Each call to `next`
/// reads one indexed batch, including empty batches. An error ends iteration.
/// Separate footer metadata is rejected because it has no place in the schema.
pub fn open_ipc(input: impl AsRef<Path>) -> Result<impl RecordBatchReader + 'static> {
    open_ipc_file(input.as_ref(), None)
}

pub(crate) fn open_ipc_file(
    input: &Path,
    rows: Option<&mut usize>,
) -> Result<impl RecordBatchReader + use<>> {
    let mut file = File::open(input)?;
    check_ipc_index(&mut file, rows)?;
    let mut reader = FileReader::try_new_buffered(file, None)?;
    ensure!(
        reader.custom_metadata().is_empty(),
        "cannot preserve IPC footer metadata"
    );
    let schema = reader.schema();
    // FileReader can signal EOF for a malformed indexed message.
    let batches = (0..reader.num_batches()).map(move |index| {
        reader
            .next()
            .unwrap_or_else(|| Err(ArrowError::IpcError("missing IPC batch".into())))
            .map_err(|e| ArrowError::IpcError(format!("IPC batch {index}: {e}")))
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

/// Stream any Arrow reader into a new flat Parquet file.
/// Each nonempty batch becomes one or more row groups. Compatible Utf8
/// columns reuse the original value buffer. Unordered Utf8/Binary dictionaries
/// keep their entries and codes. Each column must use one dictionary without
/// NULL or duplicate entries. See [`Target::Parquet`].
pub fn write_parquet(source: impl RecordBatchReader, output: impl AsRef<Path>) -> Result<()> {
    Target::Parquet.write_file(source, output, ParquetWriter::open)
}

struct ParquetWriter {
    writer: SerializedFileWriter<File>,
    factory: ArrowRowGroupWriterFactory,
    descriptors: Vec<ColumnDescPtr>,
}

impl ParquetWriter {
    fn open(file: File, schema: SchemaRef) -> Result<Self> {
        let (writer, factory) =
            ArrowWriter::try_new(file, schema, None)?.into_serialized_writer()?;
        let descriptors = writer.schema_descr().columns().to_vec();
        Ok(Self {
            writer,
            factory,
            descriptors,
        })
    }

    // The schema check establishes one Parquet leaf per Arrow field.
    fn write_group(&mut self, batch: &RecordBatch) -> Result<()> {
        let columns = self
            .factory
            .create_column_writers(self.writer.flushed_row_groups().len())?;
        let mut group = self.writer.next_row_group()?;
        for (i, mut column) in columns.into_iter().enumerate() {
            let array = batch.column(i);
            if matches!(array.data_type(), DataType::Dictionary(..)) {
                dictionary::append(array.as_ref(), self.descriptors[i].clone(), &mut group)?;
            } else if let Some(strings) = array.as_any().downcast_ref::<StringArray>()
                && let Some(chunk) = utf8::try_encode(strings, self.descriptors[i].clone())?
            {
                chunk.append(&mut group)?;
            } else {
                for leaf in compute_leaves(batch.schema_ref().field(i), array)? {
                    column.write(&leaf)?;
                }
                column.close()?.append_to_row_group(&mut group)?;
            }
        }
        group.close()?;
        Ok(())
    }
}

impl RecordBatchWriter for ParquetWriter {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        for start in (0..batch.num_rows()).step_by(DEFAULT_MAX_ROW_GROUP_ROW_COUNT) {
            let rows = (batch.num_rows() - start).min(DEFAULT_MAX_ROW_GROUP_ROW_COUNT);
            self.write_group(&batch.slice(start, rows))
                .map_err(|e| ArrowError::ExternalError(e.into_boxed_dyn_error()))?;
        }
        Ok(())
    }

    fn close(self) -> Result<(), ArrowError> {
        self.writer.close()?;
        Ok(())
    }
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
            (DataType::Utf8 | DataType::Binary, DataType::Dictionary(_, value)) => {
                field.dict_is_ordered() == Some(false) && ty == value.as_ref()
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
    write_checked_ipc(open_parquet(input)?, output.as_ref())
}

/// Stream any Arrow reader into a new Arrow IPC file. The schema is written
/// even for a reader that yields no batches. Batch boundaries, including
/// zero-length batches, are retained. See [`Target::IpcFile`].
pub fn write_ipc(source: impl RecordBatchReader, output: impl AsRef<Path>) -> Result<()> {
    Target::IpcFile.write_file(source, output, ipc_writer)
}

fn ipc_writer(file: File, schema: SchemaRef) -> Result<impl RecordBatchWriter> {
    Ok(FileWriter::try_new_buffered(file, &schema)?)
}

// The flat Parquet reader has already checked schema, row counts and values.
pub(crate) fn write_checked_ipc(reader: impl RecordBatchReader, output: &Path) -> Result<()> {
    // External Parquet row groups may use different dictionaries. IPC files
    // need the same codes to mean the same thing across the entire file.
    if reader
        .schema()
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::Dictionary(..)))
    {
        return write_ipc(reader, output);
    }
    arrow_stream::write_file(reader, output, ipc_writer)
}

/// Open a flat Parquet source with the original Arrow schema and metadata.
/// Batches have at most 8192 rows and never span row groups. Empty groups
/// are skipped. Read to EOF to verify all values and row counts.
pub fn open_parquet(input: impl AsRef<Path>) -> Result<impl RecordBatchReader + 'static> {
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

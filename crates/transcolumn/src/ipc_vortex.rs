//! File conversions retaining Arrow's physical dictionary and run-end arrays.
use std::{fs::File, io::Seek, num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_array::{ArrayRef, RecordBatch, cast::AsArray};
use arrow_ipc::{
    convert::try_schema_from_flatbuffer_bytes,
    reader::FileReader,
    writer::{DictionaryTracker, FileWriter, IpcDataGenerator},
};
use arrow_schema::{DataType, Field, Schema};
use vortex::{
    VortexSessionDefault,
    array::{
        ArrayRef as VortexArray, ExecutionCtx, VortexSessionExecute,
        arrays::{Dict, RunEnd, StructArray, dict::DictArraySlotsExt, struct_::StructArrayExt},
    },
    arrow::{ArrowSessionExt, ExecuteArrowExt},
    file::{OpenOptionsSessionExt, VortexFile, WriteOptionsSessionExt},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::{
        layouts::{
            chunked::writer::ChunkedLayoutStrategy, flat::writer::FlatLayoutStrategy,
            struct_::StructStrategy,
        },
        scan::split_by::SplitBy,
    },
    session::VortexSession,
};

use crate::ipc::{check_field_names, check_ipc_index, staged};

// A Vortex dtype describes the values, not code widths, offsets or encodings.
// Store just the IPC schema message, never the data or a second copy of a dictionary.
const IPC_SCHEMA: &str = "transcolumn.arrow.schema";

fn check_schema(schema: &Schema) -> Result<()> {
    use DataType::*;
    check_field_names(schema)?;
    for field in schema.fields() {
        let value = match field.data_type() {
            Dictionary(key, value) => {
                ensure!(
                    key.is_dictionary_key_type() && field.dict_is_ordered() != Some(true),
                    "unsupported dictionary {field}"
                );
                value.as_ref()
            }
            RunEndEncoded(ends, values) => {
                ensure!(
                    ends.data_type().is_run_ends_type()
                        && !ends.is_nullable()
                        && ends.name() == Field::REE_RUN_ENDS_FIELD_DEFAULT_NAME
                        && ends.metadata().is_empty()
                        && values.extension_type_name().is_none(),
                    "unsupported run-end field {field}"
                );
                values.data_type()
            }
            ty => ty,
        };
        ensure!(
            field.extension_type_name().is_none()
                && (value.is_integer()
                    || value.is_floating()
                    || matches!(
                        value,
                        Boolean | Utf8 | Binary | LargeUtf8 | LargeBinary | Utf8View | BinaryView
                    )),
            "unsupported IPC/Vortex field {field}"
        );
    }
    Ok(())
}

// Non-nullable Vortex imports fill nulls with the storage type's zero.
// Check dictionary entries (including unused ones) and run values themselves.
fn check_nulls(batch: &RecordBatch) -> Result<()> {
    for (column, field) in batch.columns().iter().zip(batch.schema().fields()) {
        let valid = match field.data_type() {
            DataType::Dictionary(_, _) => {
                field.is_nullable()
                    || (column.null_count() == 0
                        && column.as_any_dictionary().values().null_count() == 0)
            }
            DataType::RunEndEncoded(_, values) => {
                (field.is_nullable() && values.is_nullable())
                    || column.as_any_ree().values().null_count() == 0
            }
            _ => field.is_nullable() || column.null_count() == 0,
        };
        ensure!(valid, "NULL in non-nullable field {}", field.name());
    }
    Ok(())
}

/// Write a flat Arrow IPC file to Vortex. Each nonempty batch is a separate
/// chunk, preserving dictionary order, code types, run boundaries and NULLs.
pub fn ipc_to_vortex(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    let mut file = File::open(input)?;
    check_ipc_index(&mut file)?;
    let mut reader = FileReader::try_new_buffered(file, None)?;
    ensure!(
        reader.custom_metadata().is_empty(),
        "cannot preserve IPC footer metadata"
    );
    let schema = reader.schema();
    check_schema(&schema)?;
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let dtype = session.arrow().from_arrow_schema(&schema)?;
    let message = IpcDataGenerator {}.schema_to_bytes_with_dictionary_tracker(
        &schema,
        &mut DictionaryTracker::new(true),
        &Default::default(),
    );
    let column = Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
    let options = session
        .write_options()
        .with_strategy(Arc::new(StructStrategy::new(column.clone(), column)))
        .with_metadata_segment(IPC_SCHEMA, message.ipc_message);
    staged(output.as_ref(), |out| {
        let mut writer = options.blocking(&runtime).writer(out, dtype);
        let mut rows = 0u64;
        for i in 0..reader.num_batches() {
            let batch = reader
                .next()
                .context("missing IPC batch")?
                .with_context(|| format!("reading IPC batch {i}"))?;
            if batch.num_rows() == 0 {
                continue;
            }
            check_nulls(&batch)?;
            rows = rows
                .checked_add(batch.num_rows() as u64)
                .context("row count overflow")?;
            let chunk = session.arrow().from_arrow_record_batch(batch, &schema)?;
            writer.push(chunk)?;
        }
        ensure!(
            writer.finish()?.row_count() == rows,
            "Vortex row count mismatch"
        );
        Ok(())
    })
}

fn native_field(session: &VortexSession, field: &Field, array: &VortexArray) -> Result<Field> {
    let ty = if let Some(dict) = array.as_opt::<Dict>() {
        let key = session.arrow().to_arrow_datatype(dict.codes().dtype())?;
        DataType::Dictionary(Box::new(key), Box::new(field.data_type().clone()))
    } else if array.is::<RunEnd>() {
        // Vortex uses unsigned ends. An equally wide signed type may overflow.
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int64, false)),
            Arc::new(Field::new("values", field.data_type().clone(), true)),
        )
    } else {
        field.data_type().clone()
    };
    Ok(field.clone().with_data_type(ty))
}

// None means this chunk cannot share the column's physical IPC representation.
// In particular, never ask the exporter to narrow or re-pack mismatched keys.
fn export_column(
    array: &VortexArray,
    field: &Field,
    domain: &mut Option<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> Result<Option<ArrayRef>> {
    match field.data_type() {
        DataType::Dictionary(key, _) => {
            let Some(dict) = array.as_opt::<Dict>() else {
                return Ok(None);
            };
            if ctx
                .session()
                .arrow()
                .to_arrow_datatype(dict.codes().dtype())?
                != **key
            {
                return Ok(None);
            }
        }
        DataType::RunEndEncoded(..) if !array.is::<RunEnd>() => return Ok(None),
        _ => {}
    }
    let column = array
        .clone()
        .execute_arrow(Some(field), ctx)
        .with_context(|| format!("exporting {}", field.name()))?;
    if let Some(dict) = column.as_any_dictionary_opt() {
        let first = domain.get_or_insert_with(|| dict.values().clone());
        if first.as_ref() != dict.values().as_ref() {
            return Ok(None);
        }
    }
    Ok(Some(column))
}

/// Convert a flat Vortex file to Arrow IPC. Without an embedded Arrow schema,
/// preserve compatible physical encodings and decode block-local dictionaries.
pub fn vortex_to_ipc(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().include_metadata().open_path(input))?;
    ensure!(
        !file.dtype().is_nullable(),
        "nullable Vortex rows are not supported"
    );
    for (key, _) in file.metadata_segments() {
        ensure!(
            key == IPC_SCHEMA,
            "cannot preserve Vortex metadata segment {key:?}"
        );
    }
    let plain = session.arrow().to_arrow_schema(file.dtype())?;
    check_schema(&plain)?;
    let hint = file
        .metadata_segment(IPC_SCHEMA)
        .map(|bytes| try_schema_from_flatbuffer_bytes(bytes))
        .transpose()?;
    if let Some(schema) = &hint {
        check_schema(schema)?;
        ensure!(
            &session.arrow().from_arrow_schema(schema)? == file.dtype(),
            "IPC schema disagrees with Vortex dtype"
        );
    }
    staged(output.as_ref(), |out| {
        if let Some(revised) = write_pass(out, &file, &runtime, &session, &plain, hint)? {
            // A schema change after the first batch needs one replay. Discard
            // the partial IPC file, retaining the other columns' encodings.
            out.rewind()?;
            out.set_len(0)?;
            write_pass(out, &file, &runtime, &session, &plain, Some(revised))?;
        }
        Ok(())
    })
}

fn write_pass(
    out: &mut File,
    file: &VortexFile,
    runtime: &SingleThreadRuntime,
    session: &VortexSession,
    plain: &Schema,
    hint: Option<Schema>,
) -> Result<Option<Schema>> {
    let mut read_ctx = session.create_execution_ctx();
    let mut chunks = file
        .scan()?
        .with_split_by(SplitBy::Layout)
        .with_some_max_splits_in_flight(NonZeroUsize::new(1))
        .into_array_iter(runtime)?
        .map(|chunk| chunk?.execute::<StructArray>(&mut read_ctx));
    let first = chunks.next().transpose()?;
    let mut ctx = session.create_execution_ctx();
    let inferred = hint.is_none();
    let schema = match (hint, &first) {
        (Some(schema), _) => schema,
        (None, None) => plain.clone(),
        (None, Some(group)) => Schema::new(
            plain
                .fields()
                .iter()
                .zip(group.iter_unmasked_fields())
                .map(|(f, a)| native_field(session, f, a))
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    let mut fields = schema.fields().to_vec();
    let schema = Arc::new(schema);
    let mut dictionaries: Vec<Option<ArrayRef>> = vec![None; schema.fields().len()];
    let mut writer = Some(FileWriter::try_new(&mut *out, &schema)?);
    let mut rows = 0u64;
    for group in first.into_iter().map(Ok).chain(chunks) {
        let group = group?;
        ensure!(
            group.iter_unmasked_fields().len() == fields.len(),
            "Vortex column count mismatch"
        );
        let mut columns = Vec::with_capacity(fields.len());
        for (i, array) in group.iter_unmasked_fields().enumerate() {
            if writer.is_none() && fields[i] == plain.fields()[i] {
                continue;
            }
            if let Some(column) = export_column(array, &fields[i], &mut dictionaries[i], &mut ctx)?
            {
                columns.push(column);
            } else {
                ensure!(
                    inferred,
                    "incompatible IPC encoding in {}",
                    fields[i].name()
                );
                // Stop writing but keep checking the other columns for changes.
                writer = None;
                fields[i] = plain.fields()[i].clone();
                dictionaries[i] = None;
            }
        }
        if let Some(writer) = &mut writer {
            let batch = RecordBatch::try_new(schema.clone(), columns)?;
            check_nulls(&batch)?;
            writer.write(&batch)?;
        }
        rows = rows
            .checked_add(group.len() as u64)
            .context("row count overflow")?;
    }
    ensure!(rows == file.row_count(), "Vortex row count mismatch");
    if let Some(mut writer) = writer {
        writer.finish()?;
        return Ok(None);
    }
    Ok(Some(Schema::new(fields)))
}

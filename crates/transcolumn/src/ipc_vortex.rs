//! File conversions retaining Arrow's physical dictionary and run-end arrays.
use std::{fs::File, io::Seek, num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_array::{ArrayRef, RecordBatch, cast::AsArray};
use arrow_ipc::{convert::try_schema_from_flatbuffer_bytes, writer::FileWriter};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use vortex::{
    VortexSessionDefault,
    array::{
        ArrayRef as VortexArray, ExecutionCtx, VortexSessionExecute,
        arrays::{
            Dict, RunEnd, Slice, StructArray, dict::DictArraySlotsExt, slice::SliceArraySlotsExt,
            struct_::StructArrayExt,
        },
    },
    arrow::{ArrowSessionExt, ExecuteArrowExt},
    file::{OpenOptionsSessionExt, VortexFile},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::scan::split_by::SplitBy,
    session::VortexSession,
};

use crate::{
    arrow_stream::Target,
    ipc::{open_ipc, staged},
};

mod reader;
mod writer;
pub use reader::open_vortex;
#[cfg(feature = "orc")]
pub(crate) use writer::write_orc_stripes;
pub use writer::write_vortex;

// A Vortex dtype describes the values, not code widths, offsets or encodings.
// Store just the IPC schema message, never the data or a second copy of a dictionary.
const IPC_SCHEMA: &str = "transcolumn.arrow.schema";

fn arrow_error(error: anyhow::Error) -> ArrowError {
    ArrowError::ExternalError(error.into_boxed_dyn_error())
}

/// Write a flat Arrow IPC file to Vortex. Each nonempty batch is a separate
/// chunk, preserving dictionary order, code types, run boundaries and NULLs.
pub fn ipc_to_vortex(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    write_vortex(open_ipc(input.as_ref())?, output)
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
        DataType::RunEndEncoded(..) => {
            // A scan split inside a large block may defer slicing the runs.
            let physical = array.as_opt::<Slice>().map_or(array, |slice| slice.child());
            if !physical.is::<RunEnd>() {
                return Ok(None);
            }
        }
        _ => {}
    }
    let column = array
        .clone()
        .execute_arrow(Some(field), ctx)
        .with_context(|| format!("exporting {}", field.name()))?;
    Ok(Some(column))
}

// Only IPC files require the same dictionary for every batch of a column.
fn same_domain(domain: &mut Option<ArrayRef>, column: &ArrayRef) -> bool {
    let Some(dict) = column.as_any_dictionary_opt() else {
        return true;
    };
    let first = domain.get_or_insert_with(|| dict.values().clone());
    Arc::ptr_eq(first, dict.values()) || first.as_ref() == dict.values().as_ref()
}

fn open_file(
    input: &Path,
    runtime: &SingleThreadRuntime,
    session: &VortexSession,
) -> Result<(VortexFile, Schema, Option<Schema>)> {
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
    let hint = file
        .metadata_segment(IPC_SCHEMA)
        .map(|bytes| try_schema_from_flatbuffer_bytes(bytes))
        .transpose()?;
    if let Some(schema) = &hint {
        Target::Vortex.check_schema(schema)?;
        ensure!(
            &session.arrow().from_arrow_schema(schema)? == file.dtype(),
            "IPC schema disagrees with Vortex dtype"
        );
    }
    Ok((file, plain, hint))
}

/// Convert a flat Vortex file to Arrow IPC. Without an embedded Arrow schema,
/// preserve compatible physical encodings and decode block-local dictionaries.
pub fn vortex_to_ipc(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let (file, plain, hint) = open_file(input.as_ref(), &runtime, &session)?;
    Target::Vortex.check_schema(&plain)?;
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
            if let Some(column) = export_column(array, &fields[i], &mut ctx)?
                .filter(|column| same_domain(&mut dictionaries[i], column))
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
            Target::Vortex.check_values(&batch)?;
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

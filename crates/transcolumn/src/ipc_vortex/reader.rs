use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use vortex::{
    VortexSessionDefault,
    array::{
        VortexSessionExecute,
        arrays::{StructArray, struct_::StructArrayExt},
        iter::ArrayIterator,
    },
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    session::VortexSession,
};

use super::{arrow_error, export_column, open_file};
use crate::{
    arrow_stream::Target,
    vortex_input::{scan, scan_ranges, split_rows},
};

/// Open a flat Vortex file as a streaming Arrow source. A checked embedded
/// schema takes precedence over the native types. Without one, strings and
/// binary data are exposed as views and physical encodings may vary by block.
pub fn open_vortex(input: impl AsRef<Path>) -> Result<impl RecordBatchReader + 'static> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let (file, plain, hint) = open_file(input.as_ref(), &runtime, &session)?;
    // A native file may change physical encodings between blocks. Commit to
    // its logical schema before the first read, retaining views for bytes.
    ensure!(
        !plain.fields().is_empty(),
        "expected at least one Vortex column"
    );
    for field in plain.fields() {
        ensure!(
            !field.data_type().is_nested(),
            "expected flat Vortex schema, column {field}"
        );
        ensure!(
            field.dict_is_ordered() != Some(true),
            "unsupported ordered Vortex dictionary in {field}"
        );
    }
    Target::IpcFile.check_schema(&plain)?;
    let max_rows = split_rows(&plain);
    let mut ranges = scan_ranges(file.row_count(), max_rows)?;
    let schema = Arc::new(hint.unwrap_or(plain));
    let declared = schema.clone();
    let mut ctx = session.create_execution_ctx();
    let mut chunks: Option<Box<dyn ArrayIterator>> = None;
    let mut remaining = 0u64;
    let mut next = move || -> Result<Option<RecordBatch>> {
        loop {
            if let Some(group) = chunks.as_mut().and_then(Iterator::next) {
                let group = group?.execute::<StructArray>(&mut ctx)?;
                ensure!(
                    group.iter_unmasked_fields().len() == schema.fields().len(),
                    "Vortex column count mismatch"
                );
                let mut columns = Vec::with_capacity(schema.fields().len());
                for (field, array) in schema.fields().iter().zip(group.iter_unmasked_fields()) {
                    let column = export_column(array, field, &mut ctx)?.with_context(|| {
                        format!(
                            "incompatible IPC encoding in {} ({})",
                            field.name(),
                            array.encoding_id()
                        )
                    })?;
                    columns.push(column);
                }
                let batch = RecordBatch::try_new(schema.clone(), columns)?;
                remaining = remaining
                    .checked_sub(batch.num_rows() as u64)
                    .context("Vortex row count mismatch")?;
                Target::IpcFile.check_values(&batch)?;
                return Ok(Some(batch));
            }
            ensure!(remaining == 0, "Vortex row count mismatch");
            let Some(range) = ranges.next() else {
                return Ok(None);
            };
            remaining = range.end - range.start;
            chunks = Some(Box::new(
                scan(&file, range, max_rows)?.into_array_iter(&runtime)?,
            ));
        }
    };
    let mut done = false;
    let batches = std::iter::from_fn(move || {
        if done {
            return None;
        }
        let item = next().map_err(arrow_error).transpose();
        done = !matches!(item, Some(Ok(_)));
        item
    });
    Ok(RecordBatchIterator::new(batches, declared))
}

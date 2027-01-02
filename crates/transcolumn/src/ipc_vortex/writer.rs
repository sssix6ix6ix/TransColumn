use std::{fs::File, path::Path};

use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatch, RecordBatchReader, RecordBatchWriter};
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator};
use arrow_schema::{ArrowError, DataType, Schema};
use vortex::{
    VortexSessionDefault,
    array::{ArrayRef, Canonical, IntoArray, VortexSessionExecute, arrays::StructArray},
    arrow::ArrowSessionExt,
    compressor::BtrBlocksCompressor,
    file::{BlockingWriter, WriteOptionsSessionExt},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    session::VortexSession,
};

use super::{IPC_SCHEMA, arrow_error};
use crate::{arrow_stream::Target, parquet_to_vortex::column_layout};

const BUFFER_BYTES: u64 = 8 << 20;
const MAX_IDLE_PUSHES: usize = 16;
const MAX_PUSHES_PER_COLUMN: usize = 32;

/// Stream Arrow batches to a new Vortex file. Each nonempty batch is one
/// block. Dictionary codes and run ends are retained, and ordinary columns
/// are compressed independently. Even an empty stream keeps its schema.
pub fn write_vortex(source: impl RecordBatchReader, output: impl AsRef<Path>) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    Target::Vortex.write_file(source, output, |out, schema| {
        Writer::open(&runtime, out, &schema)
    })
}

// Store the logical ORC schema. A dictionary in the IPC schema would require
// the same representation on every stripe, including Direct stripes.
#[cfg(feature = "orc")]
pub(crate) fn write_orc_stripes(mut source: crate::OrcReader, output: &Path) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    crate::ipc::staged(output, |file| {
        let mut writer = Writer::open(&runtime, file.try_clone()?, &source.schema())?;
        while let Some(batch) = source.encoded_stripe()? {
            writer.push(&batch)?;
        }
        writer.finish()?;
        Ok(file.sync_all()?)
    })
}

struct Writer<'rt> {
    writer: BlockingWriter<'rt, 'static, SingleThreadRuntime>,
    empty: ArrayRef,
    session: VortexSession,
    compressor: BtrBlocksCompressor,
    rows: u64,
}

impl<'rt> Writer<'rt> {
    fn open(runtime: &'rt SingleThreadRuntime, out: File, schema: &Schema) -> Result<Self> {
        let session = VortexSession::default().with_handle(runtime.handle());
        let dtype = session.arrow().from_arrow_schema(schema)?;
        let empty = Canonical::try_empty(&dtype)?.into_array();
        let message = IpcDataGenerator {}.schema_to_bytes_with_dictionary_tracker(
            schema,
            &mut DictionaryTracker::new(true),
            &Default::default(),
        );
        let writer = session
            .write_options()
            .with_strategy(column_layout())
            .with_metadata_segment(IPC_SCHEMA, message.ipc_message)
            .blocking(runtime)
            .writer(out, dtype);
        Ok(Writer {
            compressor: BtrBlocksCompressor::from_session(&session),
            writer,
            empty,
            session,
            rows: 0,
        })
    }

    // Vortex 0.99 schedules an unbounded number of chunk tasks. Drive
    // pending segment writes before submitting more work. The writer
    // filters empty chunks before layout, statistics and sequence IDs.
    fn drain_pending(&mut self, columns: usize) -> Result<()> {
        // If an earlier segment needs more input, let the producer proceed.
        let mut idle = 0;
        for _ in 0..columns.saturating_mul(MAX_PUSHES_PER_COLUMN) {
            if self.writer.buffered_bytes() <= BUFFER_BYTES || idle == MAX_IDLE_PUSHES {
                break;
            }
            let written = self.writer.bytes_written();
            self.writer.push(self.empty.clone())?;
            idle = if self.writer.bytes_written() == written {
                idle + 1
            } else {
                0
            };
        }
        Ok(())
    }

    fn push(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        self.drain_pending(batch.num_columns())?;
        self.rows = self
            .rows
            .checked_add(batch.num_rows() as u64)
            .context("row count overflow")?;
        let mut ctx = self.session.create_execution_ctx();
        let mut columns = Vec::with_capacity(batch.num_columns());
        for (field, column) in batch.schema_ref().fields().iter().zip(batch.columns()) {
            let array = self
                .session
                .arrow()
                .from_arrow_array(column.clone(), field)?;
            let array = match field.data_type() {
                DataType::Dictionary(..) | DataType::RunEndEncoded(..) => array,
                _ => self.compressor.compress(&array, &mut ctx)?,
            };
            columns.push((field.name(), array));
        }
        self.writer
            .push(StructArray::from_fields(&columns)?.into_array())?;
        Ok(())
    }

    fn finish(self) -> Result<()> {
        ensure!(
            self.writer.finish()?.row_count() == self.rows,
            "Vortex row count mismatch"
        );
        Ok(())
    }
}

impl RecordBatchWriter for Writer<'_> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.push(batch).map_err(arrow_error)
    }

    fn close(self) -> Result<(), ArrowError> {
        self.finish().map_err(arrow_error)
    }
}

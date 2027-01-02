mod fallback;

use std::{fs::File, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use parquet::{
    arrow::{ProjectionMask, array_reader::ArrayReader},
    basic::{Encoding, Type},
    column::page::Page,
    file::serialized_reader::SerializedPageReader,
    schema::types::ColumnDescPtr,
};

use super::{
    ArrowReaderMetadata, DEFAULT_MAX_ROW_GROUP_ROW_COUNT, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};

const BATCH: usize = 8192;

pub(super) struct Group {
    schema: SchemaRef,
    ordinary: ParquetRecordBatchReader,
    pending: Option<RecordBatch>,
    direct: Vec<Column>,
}

impl Group {
    pub(super) fn new(file: &File, metadata: &ArrowReaderMetadata, index: usize) -> Result<Self> {
        let group = metadata.metadata().row_group(index);
        let schema = metadata.schema().clone();
        let file = Arc::new(file.try_clone()?);
        let mut projected = Vec::new();
        let mut direct = Vec::new();
        for (i, chunk) in group.columns().iter().enumerate() {
            let ty = schema.field(i).data_type();
            if chunk.column_type() == Type::BYTE_ARRAY
                && matches!(ty, DataType::Utf8 | DataType::Binary)
                && chunk.dictionary_page_offset().is_none()
                && chunk
                    .encodings()
                    .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
            {
                direct.push(Column {
                    index: i,
                    descriptor: chunk.column_descr_ptr(),
                    ty: ty.clone(),
                    pages: SerializedPageReader::new(
                        file.clone(),
                        chunk,
                        usize::try_from(group.num_rows())?,
                        None,
                    )?,
                    fallback: None,
                    current: None,
                });
            } else {
                projected.push(i);
            }
        }
        // An empty projection still supplies the row count for each batch.
        let ordinary =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file.try_clone()?, metadata.clone())
                .with_projection(ProjectionMask::leaves(metadata.parquet_schema(), projected))
                .with_row_groups(vec![index])
                .with_batch_size(BATCH)
                .build()?;
        Ok(Self {
            schema,
            ordinary,
            pending: None,
            direct,
        })
    }

    pub(super) fn next(&mut self) -> Result<Option<RecordBatch>> {
        if self.direct.is_empty() {
            return Ok(self.ordinary.next().transpose()?);
        }
        if self.pending.is_none() {
            self.pending = self.ordinary.next().transpose()?;
        }
        // Cut at the nearest page boundary in any direct column. Slicing the
        // other arrays preserves their buffers even when page sizes differ.
        let mut rows = self.pending.as_ref().map_or(0, RecordBatch::num_rows);
        for column in &mut self.direct {
            column
                .fill()
                .with_context(|| format!("reading column {}", column.index))?;
            ensure!(
                column.current.is_some() == self.pending.is_some(),
                "incorrect number of Parquet rows"
            );
            if let Some(array) = &column.current {
                rows = rows.min(array.len());
            }
        }
        let Some(batch) = self.pending.take() else {
            return Ok(None);
        };
        if rows < batch.num_rows() {
            self.pending = Some(batch.slice(rows, batch.num_rows() - rows));
        }
        let mut columns = Vec::with_capacity(self.schema.fields().len());
        let mut ordinary = batch.columns().iter();
        for column in &mut self.direct {
            while columns.len() < column.index {
                columns.push(
                    ordinary
                        .next()
                        .context("missing projected column")?
                        .slice(0, rows),
                );
            }
            let array = column.current.take().context("missing direct column")?;
            if rows < array.len() {
                column.current = Some(array.slice(rows, array.len() - rows));
            }
            columns.push(array.slice(0, rows));
        }
        columns.extend(ordinary.map(|a| a.slice(0, rows)));
        Ok(Some(RecordBatch::try_new(self.schema.clone(), columns)?))
    }
}

struct Column {
    index: usize,
    descriptor: ColumnDescPtr,
    ty: DataType,
    pages: SerializedPageReader<File>,
    fallback: Option<Box<dyn ArrayReader>>,
    current: Option<ArrayRef>,
}

// Bound the page-wide offsets allocation. Choose the decoder before
// looking at the body, never recover from a decoding failure.
fn can_reuse_values(page: &Page, optional: bool) -> bool {
    page.encoding() == Encoding::DELTA_LENGTH_BYTE_ARRAY
        && page.num_values() as usize <= DEFAULT_MAX_ROW_GROUP_ROW_COUNT
        && (!optional
            || matches!(
                page,
                Page::DataPageV2 { .. }
                    | Page::DataPage {
                        def_level_encoding: Encoding::RLE,
                        ..
                    }
            ))
}

impl Column {
    fn fill(&mut self) -> Result<()> {
        while self.current.is_none() {
            if let Some(reader) = &mut self.fallback {
                let array = reader.next_batch(BATCH)?;
                if array.is_empty() {
                    self.fallback = None;
                } else {
                    self.current = Some(array);
                }
                continue;
            }
            let Some(page) = self.pages.next().transpose()? else {
                break;
            };
            ensure!(page.is_data_page(), "unexpected dictionary");
            let optional = self.descriptor.max_def_level() != 0;
            if can_reuse_values(&page, optional) {
                let array =
                    crate::parquet::delta_length_array(&page, optional, self.ty == DataType::Utf8)?;
                if !array.is_empty() {
                    self.current = Some(array);
                }
            } else {
                self.fallback = Some(fallback::reader(
                    page,
                    self.descriptor.clone(),
                    self.ty.clone(),
                )?);
            }
        }
        Ok(())
    }
}

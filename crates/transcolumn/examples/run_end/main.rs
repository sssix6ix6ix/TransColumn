//! Experimental per-column Parquet to Vortex conversion for flat schemas.
mod runs;
use anyhow::{Context, Result, ensure};
use arrow_array::{StringViewArray, UInt32Array, UInt64Array};
use arrow_schema::DataType;
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder},
        parquet_to_arrow_schema,
    },
    basic::{ConvertedType, LogicalType, Type},
    file::{
        metadata::ParquetMetaDataReader, properties::ReaderProperties,
        serialized_reader::SerializedRowGroupReader,
    },
};
use runs::{Layout, Plan, plan};
use std::{fs::File, io::Write, sync::Arc, time::Instant};
use vortex::{
    VortexSessionDefault,
    array::{
        ArrayRef, IntoArray, VortexSessionExecute,
        arrays::{
            ChunkedArray, Dict, RunEnd, Struct, StructArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt, struct_::StructArrayExt,
        },
        stream::ArrayStreamExt,
    },
    arrow::{ArrowSessionExt, ExecuteArrowExt},
    buffer::ByteBufferMut,
    file::{OpenOptionsSessionExt, WriteOptionsSessionExt},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::layouts::{
        chunked::writer::ChunkedLayoutStrategy, flat::writer::FlatLayoutStrategy,
        struct_::StructStrategy,
    },
    session::VortexSession,
};

fn fallback(
    input: &File,
    metadata: &ArrowReaderMetadata,
    session: &VortexSession,
    g: usize,
    cols: &[usize],
    rows: usize,
) -> Result<Vec<ArrayRef>> {
    if cols.is_empty() {
        return Ok(vec![]);
    }
    let builder =
        ParquetRecordBatchReaderBuilder::new_with_metadata(input.try_clone()?, metadata.clone());
    let projection = ProjectionMask::roots(builder.parquet_schema(), cols.iter().copied());
    let reader = builder
        .with_projection(projection)
        .with_row_groups(vec![g])
        .with_batch_size(rows.min(8192))
        .build()?;
    // Keep batches separate so that Arrow's offsets and allocations are local
    // to a batch, even when the row group is very large.
    let mut columns = vec![Vec::new(); cols.len()];
    let mut remaining = rows;
    for batch in reader {
        let batch = batch?;
        remaining = remaining
            .checked_sub(batch.num_rows())
            .context("Arrow row count mismatch")?;
        let schema = batch.schema();
        ensure!(
            batch.num_columns() == cols.len(),
            "Arrow column count mismatch"
        );
        for (i, chunks) in columns.iter_mut().enumerate() {
            chunks.push(
                session
                    .arrow()
                    .from_arrow_array(batch.column(i).clone(), schema.field(i))?,
            );
        }
    }
    ensure!(remaining == 0, "Arrow row count mismatch");
    columns
        .into_iter()
        .map(|chunks| join_batches(chunks, session))
        .collect()
}

fn join_batches(mut chunks: Vec<ArrayRef>, session: &VortexSession) -> Result<ArrayRef> {
    if chunks.len() == 1 {
        return Ok(chunks.remove(0));
    }
    let dtype = chunks
        .first()
        .context("missing Arrow rows")?
        .dtype()
        .clone();
    let column = ChunkedArray::try_new(chunks, dtype)?;
    // Vortex uses u16 indices for all buffers in a flat block. Only copy
    // batches when keeping them separate would exhaust those indices.
    if column.as_ref().nbuffers_recursive() > usize::from(u16::MAX) {
        return Ok(column
            .rechunk(8 << 20, 1 << 20, &mut session.create_execution_ctx())?
            .into_array());
    }
    Ok(column.into_array())
}

fn verify(restored: ArrayRef, plans: &[Vec<Plan>], session: &VortexSession) -> Result<()> {
    let mut ctx = session.create_execution_ctx();
    let mut groups = restored.to_array_iterator();
    for columns in plans {
        let group = groups.next().context("missing group")??;
        let fields = group.as_opt::<Struct>().context("missing struct")?;
        for (i, p) in columns.iter().enumerate() {
            let Plan::Direct(column) = p else { continue };
            let field = fields.unmasked_field(i);
            let encoded = if let Layout::Runs(ends) = &column.layout {
                let rle = field.as_opt::<RunEnd>().context("lost RunEnd")?;
                let actual = rle.ends().clone().execute_arrow(None, &mut ctx)?;
                ensure!(
                    actual
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .context("expected UInt64")?
                        .values()
                        .as_ref()
                        == &**ends,
                    "run ends changed"
                );
                rle.values()
            } else {
                field
            };
            let dict = encoded.as_opt::<Dict>().context("lost Dict")?;
            let codes = dict.codes().clone().execute_arrow(None, &mut ctx)?;
            ensure!(
                codes
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .context("expected UInt32")?
                    .values()
                    .as_ref()
                    == &*column.codes,
                "dictionary codes changed"
            );
            let values = dict.values().clone().execute_arrow(None, &mut ctx)?;
            let strings = values
                .as_any()
                .downcast_ref::<StringViewArray>()
                .context("expected UTF-8 views")?;
            ensure!(
                strings
                    .iter()
                    .eq(column.dictionary.iter().map(|s| Some(s.as_str()))),
                "dictionary changed"
            );
        }
    }
    ensure!(groups.next().is_none(), "extra group");
    Ok(())
}

// An IPC hint can change the Arrow interpretation without changing the bytes.
// Check the inferred type against the same Parquet schema without hints.
fn compatible_type(native: &DataType, inferred: &DataType) -> bool {
    use DataType::*;
    match (native, inferred) {
        (_, Dictionary(_, values)) => compatible_type(native, values),
        (Timestamp(unit, zone), Timestamp(other, hint)) => {
            unit == other && zone.is_some() == hint.is_some()
        }
        (
            Decimal128(p, s),
            Decimal32(q, t) | Decimal64(q, t) | Decimal128(q, t) | Decimal256(q, t),
        ) => p == q && s == t,
        _ => true,
    }
}

fn validate_input(metadata: &ArrowReaderMetadata) -> Result<()> {
    let file = metadata.metadata();
    let fields = metadata.schema().fields();
    ensure!(
        file.num_row_groups() > 0 && !fields.is_empty(),
        "empty input"
    );
    for group in file.row_groups() {
        let rows = group.num_rows();
        ensure!(
            rows > 0 && group.num_columns() == fields.len(),
            "expected nonempty flat groups"
        );
    }
    let native = parquet_to_arrow_schema(metadata.parquet_schema(), None)?;
    for (i, col) in metadata.parquet_schema().columns().iter().enumerate() {
        let field = &fields[i];
        // INT96 can silently wrap when converted to a nanosecond timestamp.
        ensure!(
            col.physical_type() != Type::INT96,
            "INT96 timestamps are not supported"
        );
        // Vortex TIME describes a local time of day and has no UTC flag.
        let adjusted_time = match col.logical_type_ref() {
            Some(LogicalType::Time(time)) => time.is_adjusted_to_u_t_c,
            None => matches!(
                col.converted_type(),
                ConvertedType::TIME_MILLIS | ConvertedType::TIME_MICROS
            ),
            _ => false,
        };
        ensure!(!adjusted_time, "UTC-adjusted TIME is not supported");
        // These annotations would otherwise be lost when reading the storage type.
        ensure!(
            !matches!(
                col.converted_type(),
                ConvertedType::JSON | ConvertedType::BSON | ConvertedType::ENUM
            ) && !matches!(
                col.logical_type_ref(),
                Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
            ),
            "unsupported logical type for {} (JSON, BSON, ENUM or geospatial)",
            field.name()
        );
        if let Some(name) = field.extension_type_name() {
            ensure!(name == "arrow.uuid", "unsupported Arrow extension {name}");
        }
        let original = native.field(i);
        ensure!(
            original.extension_type_name() == field.extension_type_name()
                && compatible_type(original.data_type(), field.data_type()),
            "conflicting Arrow schema for {}",
            field.name()
        );
    }
    Ok(())
}

fn convert_group(
    source: &Arc<File>,
    metadata: &ArrowReaderMetadata,
    props: &Arc<ReaderProperties>,
    session: &VortexSession,
    g: usize,
    force: bool,
) -> Result<(ArrayRef, Vec<Plan>)> {
    let schema = metadata.schema();
    let mut ctx = session.create_execution_ctx();
    let file = metadata.metadata();
    let meta = file.row_group(g);
    let group = SerializedRowGroupReader::new(
        Arc::clone(source),
        meta,
        file.page_index_for_row_group(g),
        Arc::clone(props),
    )?;
    let rows = usize::try_from(meta.num_rows())?;
    let mut decisions = vec![];
    let mut projected = vec![];
    for i in 0..meta.num_columns() {
        let choice = if force {
            Plan::Arrow("forced")
        } else {
            plan(&group, i)?
        };
        if matches!(choice, Plan::Arrow(_)) {
            projected.push(i)
        }
        decisions.push(choice);
    }
    let mut decoded = fallback(source, metadata, session, g, &projected, rows)?.into_iter();
    let mut fields = vec![];
    for (i, p) in decisions.iter().enumerate() {
        let array = match p {
            Plan::Direct(column) => column.array(&mut ctx)?,
            Plan::Arrow(_) => decoded.next().context("missing Arrow column")?,
        };
        ensure!(array.len() == rows, "column length mismatch");
        fields.push((schema.field(i).name().as_str(), array));
    }
    Ok((StructArray::from_fields(&fields)?.into_array(), decisions))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input = args.next().context("expected INPUT.parquet")?;
    let output = args.next().context("expected OUTPUT.vortex")?;
    let flag = args.next();
    ensure!(
        flag.as_deref().is_none_or(|f| f == "--arrow") && args.next().is_none(),
        "expected INPUT OUTPUT [--arrow]"
    );
    let force = flag.is_some();
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let start = Instant::now();
    let mut file = File::open(input)?;
    let parquet = ParquetMetaDataReader::decode_metadata(
        &transcolumn::read_parquet_footer_for_arrow(&mut file)?,
    )?;
    let source = Arc::new(file);
    let metadata = ArrowReaderMetadata::try_new(Arc::new(parquet), Default::default())?;
    validate_input(&metadata)?;
    let schema = metadata.schema();
    let dtype = session.arrow().from_arrow_schema(schema)?;
    let props = Arc::new(ReaderProperties::builder().build());
    let mut groups = vec![];
    let mut plans = vec![];
    let mut splits = vec![0u64];
    for g in 0..metadata.metadata().num_row_groups() {
        let (group, decisions) = convert_group(&source, &metadata, &props, &session, g, force)?;
        let rows = group.len();
        groups.push(group);
        plans.push(decisions);
        splits.push(splits.last().unwrap() + rows as u64);
    }
    let array = ChunkedArray::try_new(groups, dtype)?.into_array();
    ensure!(
        i64::try_from(array.len())? == metadata.metadata().file_metadata().num_rows(),
        "file row count mismatch"
    );
    let mut bytes = ByteBufferMut::empty();
    // The per-tree Vortex buffer limit applies independently to each field.
    let column = Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
    let writer = session
        .write_options()
        .with_strategy(Arc::new(StructStrategy::new(column.clone(), column)));
    runtime.block_on(writer.write(&mut bytes, array.to_array_stream()))?;
    let mut staged = tempfile::NamedTempFile::new_in(
        std::path::Path::new(&output)
            .parent()
            .context("output path")?,
    )?;
    staged.write_all(&bytes)?;
    let elapsed = start.elapsed().as_secs_f64();
    let file = session.open_options().open_buffer(bytes)?;
    let restored = runtime.block_on(
        file.scan()?
            .with_natural_splits(Arc::from(splits))
            .into_array_stream()?
            .read_all(),
    )?;
    verify(restored, &plans, &session)?;
    staged.persist_noclobber(output)?;
    for (g, group) in plans.iter().enumerate() {
        for (i, p) in group.iter().enumerate() {
            let reason = match p {
                Plan::Direct(column) => match &column.layout {
                    Layout::Runs(ends) => format!("RunEnd {}", ends.len()),
                    Layout::Packed => "DictArray bit-packed".to_owned(),
                    Layout::Mixed => "DictArray mixed RLE/bit-packed".to_owned(),
                },
                Plan::Arrow(reason) => format!("Arrow {reason}"),
            };
            println!("{g} {} {reason}", schema.field(i).name());
        }
    }
    println!("seconds {elapsed}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::array::arrays::BoolArray;

    #[test]
    fn long_arrow_column_fits_vortex_buffer_limit() -> Result<()> {
        let session = VortexSession::default();
        let batch = BoolArray::from_iter([true, false]).into_array();
        let column = join_batches(vec![batch; 1 << 16], &session)?;
        ensure!(
            column.nbuffers_recursive() <= usize::from(u16::MAX),
            "too many Vortex buffers"
        );
        let actual = column.execute_arrow(None, &mut session.create_execution_ctx())?;
        let bits = actual
            .as_any()
            .downcast_ref::<arrow_array::BooleanArray>()
            .context("expected booleans")?;
        assert_eq!(bits.len(), 1 << 17);
        assert!(
            bits.iter()
                .enumerate()
                .all(|(i, bit)| bit == Some(i % 2 == 0))
        );
        Ok(())
    }
}

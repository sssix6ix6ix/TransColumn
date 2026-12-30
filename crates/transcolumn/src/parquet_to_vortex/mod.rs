//! Experimental per-column Parquet to Vortex conversion for flat schemas.
#[cfg(feature = "alp")]
pub mod alp;
mod dictionary;
use crate::run_end::{EncodedColumn, Policy, plan_columns};
use anyhow::{Context, Result, ensure};
use arrow_schema::DataType;
use dictionary::Dictionary;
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
use std::{fs::File, io::Write, sync::Arc, time::Instant};
use vortex::{
    VortexSessionDefault,
    array::{
        ArrayRef, IntoArray, VortexSessionExecute,
        arrays::{
            ChunkedArray, Struct, StructArray, chunked::ChunkedArrayExt, struct_::StructArrayExt,
        },
        stream::ArrayStreamExt,
    },
    arrow::ArrowSessionExt,
    buffer::ByteBufferMut,
    compressor::BtrBlocksCompressor,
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
    mode: Mode,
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
    let compressor =
        matches!(mode, Mode::Auto | Mode::U32).then(|| BtrBlocksCompressor::from_session(session));
    columns
        .into_iter()
        .map(|chunks| join_batches(chunks, compressor.as_ref(), session))
        .collect()
}

fn join_batches(
    mut chunks: Vec<ArrayRef>,
    compressor: Option<&BtrBlocksCompressor>,
    session: &VortexSession,
) -> Result<ArrayRef> {
    let mut ctx = session.create_execution_ctx();
    if chunks.len() == 1 {
        let batch = chunks.remove(0);
        return match compressor {
            Some(codec) => Ok(codec.compress(&batch, &mut ctx)?),
            None => Ok(batch),
        };
    }
    let dtype = chunks
        .first()
        .context("missing Arrow rows")?
        .dtype()
        .clone();
    let column = ChunkedArray::try_new(chunks, dtype.clone())?;
    // Vortex uses u16 buffer indices in each flat block. Preserve the
    // original batches for the comparison writers whenever they fit.
    if compressor.is_none() && column.as_ref().nbuffers_recursive() <= usize::from(u16::MAX) {
        return Ok(column.into_array());
    }
    // Sample across batches, keeping canonicalization local to a block.
    let blocks = column.rechunk(8 << 20, 1 << 20, &mut ctx)?;
    drop(column);
    let Some(codec) = compressor else {
        return Ok(blocks.into_array());
    };
    let mut encoded = Vec::new();
    for block in blocks.iter_chunks() {
        encoded.push(codec.compress(block, &mut ctx)?);
    }
    if encoded.len() == 1 {
        return Ok(encoded.remove(0));
    }
    Ok(ChunkedArray::try_new(encoded, dtype)?.into_array())
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// Transfer eligible dictionaries directly and compress decoded columns.
    Auto,
    /// Decode all columns and write flat arrays for comparison.
    Arrow,
    /// Leave direct literal codes unpacked for comparison.
    U32,
    /// Decode all columns and use the standard Vortex writer.
    Stock,
}

pub(crate) enum OutputColumn {
    Direct(Dictionary),
    Arrow(&'static str),
}

impl OutputColumn {
    pub(crate) fn new(column: EncodedColumn, pack: bool, limit: u64) -> Result<Self> {
        let dict = match column {
            EncodedColumn::Arrow(reason) => return Ok(Self::Arrow(reason)),
            EncodedColumn::RunEnd {
                values,
                ends,
                codes,
            } => Dictionary::runs(values, ends, codes, limit)?,
            EncodedColumn::Packed { values, codes } => {
                // Check the physical segment before expanding deferred runs.
                let width = if pack {
                    Some(codes.packed_width()?)
                } else {
                    None
                };
                Dictionary::literals(values, codes.rows(), width, limit, || codes.expand())?
            }
        };
        Ok(Self::Direct(dict))
    }
}

fn verify(restored: ArrayRef, plans: &[Vec<OutputColumn>], session: &VortexSession) -> Result<()> {
    let mut ctx = session.create_execution_ctx();
    let mut groups = restored.to_array_iterator();
    for columns in plans {
        let group = groups.next().context("missing group")??;
        for (i, p) in columns.iter().enumerate() {
            if let OutputColumn::Direct(dict) = p {
                // Stock layouts can split a decoded group into multiple structs.
                let fields = group.as_opt::<Struct>().context("missing struct")?;
                dict.verify(fields.unmasked_field(i), &mut ctx)?;
            }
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
    mode: Mode,
) -> Result<(ArrayRef, Vec<OutputColumn>)> {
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
    let policy = match mode {
        Mode::Arrow | Mode::Stock => Policy::ForceArrow,
        Mode::Auto | Mode::U32 => Policy::PreserveDictionary,
    };
    let decisions = plan_columns(&group, policy, |column| {
        OutputColumn::new(column, mode != Mode::U32, u64::from(u32::MAX))
    })?;
    let projected: Vec<_> = decisions
        .iter()
        .enumerate()
        .filter_map(|(i, column)| matches!(column, OutputColumn::Arrow(_)).then_some(i))
        .collect();
    let mut decoded = fallback(source, metadata, session, g, &projected, rows, mode)?.into_iter();
    let mut fields = vec![];
    for (i, p) in decisions.iter().enumerate() {
        let array = match p {
            OutputColumn::Direct(dict) => {
                let array = dict.array(&mut ctx)?;
                ensure!(
                    dictionary::fits_segment(&array, session, u64::from(u32::MAX))?,
                    "dictionary segment too large"
                );
                array
            }
            OutputColumn::Arrow(_) => decoded.next().context("missing Arrow column")?,
        };
        ensure!(array.len() == rows, "column length mismatch");
        fields.push((schema.field(i).name().as_str(), array));
    }
    Ok((StructArray::from_fields(&fields)?.into_array(), decisions))
}

/// Paths selected in group and schema order, and time through the staged write.
pub struct Report {
    pub decisions: Vec<String>,
    pub write_seconds: f64,
}

// Keep the per-tree buffer limit local to one column of one block. The
// caller compresses ordinary fields before handing over the encoded arrays.
pub(crate) fn column_layout() -> Arc<StructStrategy> {
    let column = Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
    Arc::new(StructStrategy::new(column.clone(), column))
}

/// Convert nonempty flat Parquet groups and publish only after readback.
/// Existing destinations are never replaced.
pub fn convert(
    input: impl AsRef<std::path::Path>,
    output: impl AsRef<std::path::Path>,
    mode: Mode,
) -> Result<Report> {
    Ok(run(input.as_ref(), Some(output.as_ref()), mode)?.0)
}

/// Measure automatic conversion and readback without publishing a Vortex file.
/// The second return value is the staged file length in bytes.
pub fn explain(input: impl AsRef<std::path::Path>) -> Result<(Report, u64)> {
    run(input.as_ref(), None, Mode::Auto)
}

fn run(
    input: &std::path::Path,
    output: Option<&std::path::Path>,
    mode: Mode,
) -> Result<(Report, u64)> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let start = Instant::now();
    let mut file = File::open(input)?;
    let parquet =
        ParquetMetaDataReader::decode_metadata(&crate::read_parquet_footer_for_arrow(&mut file)?)?;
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
        let (group, decisions) = convert_group(&source, &metadata, &props, &session, g, mode)?;
        let rows = group.len();
        groups.push(group);
        plans.push(decisions);
        splits.push(splits.last().unwrap() + rows as u64);
    }
    let array = ChunkedArray::try_new(groups, dtype.clone())?.into_array();
    ensure!(
        i64::try_from(array.len())? == metadata.metadata().file_metadata().num_rows(),
        "file row count mismatch"
    );
    let mut bytes = ByteBufferMut::empty();
    let mut writer = session.write_options();
    if mode != Mode::Stock {
        writer = writer.with_strategy(column_layout());
    }
    runtime.block_on(writer.write(&mut bytes, array.to_array_stream()))?;
    let mut staged = match output {
        Some(path) => tempfile::NamedTempFile::new_in(path.parent().context("output path")?)?,
        None => tempfile::NamedTempFile::new()?,
    };
    let size = u64::try_from(bytes.len())?;
    staged
        .write_all(&bytes)
        .context("writing staged Vortex file")?;
    let elapsed = start.elapsed().as_secs_f64();
    drop(bytes);
    let file = runtime.block_on(session.open_options().open_path(staged.path()))?;
    let restored = runtime.block_on(
        file.scan()?
            .with_natural_splits(Arc::from(splits))
            .into_array_stream()?
            .read_all(),
    )?;
    ensure!(restored.dtype() == &dtype, "Vortex schema mismatch");
    ensure!(
        i64::try_from(restored.len())? == metadata.metadata().file_metadata().num_rows(),
        "Vortex row count mismatch"
    );
    verify(restored, &plans, &session)?;
    if let Some(output) = output {
        staged.persist_noclobber(output)?;
    }
    let mut decisions = Vec::new();
    for (g, group) in plans.iter().enumerate() {
        for (i, p) in group.iter().enumerate() {
            let reason = match p {
                OutputColumn::Direct(dict) => dict.description(),
                OutputColumn::Arrow(reason) => format!("Arrow {reason}"),
            };
            let name = schema.field(i).name();
            if output.is_some() {
                decisions.push(format!("{g} {name} {reason}"));
            } else {
                let source = metadata.metadata().row_group(g).column(i);
                decisions.push(format!(
                    "group={g} column={i} path={name:?} source_codec={:?} source={:?} source_bytes={} selected={reason}",
                    source.compression(),
                    source.encodings().collect::<Vec<_>>(),
                    source.compressed_size(),
                ));
            }
        }
    }
    Ok((
        Report {
            decisions,
            write_seconds: elapsed,
        },
        size,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::{array::arrays::BoolArray, arrow::ExecuteArrowExt};

    #[test]
    fn long_arrow_column_fits_vortex_buffer_limit() -> Result<()> {
        let session = VortexSession::default();
        let batch = BoolArray::from_iter([true, false]).into_array();
        let column = join_batches(vec![batch; 1 << 16], None, &session)?;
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

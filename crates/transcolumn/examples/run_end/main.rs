//! Experimental per-column Parquet to Vortex conversion for flat schemas.
mod runs;
use anyhow::{Context, Result, ensure};
use arrow_array::{StringViewArray, UInt32Array};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder},
    },
    file::reader::{FileReader, SerializedFileReader},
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
    layout::layouts::{chunked::writer::ChunkedLayoutStrategy, flat::writer::FlatLayoutStrategy},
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
    let mut reader = builder
        .with_projection(projection)
        .with_row_groups(vec![g])
        .with_batch_size(rows)
        .build()?;
    let batch = reader.next().context("missing Arrow rows")??;
    ensure!(
        batch.num_rows() == rows && reader.next().is_none(),
        "Arrow row count mismatch"
    );
    batch
        .columns()
        .iter()
        .zip(batch.schema().fields())
        .map(|(array, field)| {
            Ok(session
                .arrow()
                .from_arrow_array(array.clone(), field.as_ref())?)
        })
        .collect()
}

fn verify_indices(
    child: &ArrayRef,
    expected: &[u32],
    ctx: &mut vortex::array::ExecutionCtx,
) -> Result<()> {
    let actual = child.clone().execute_arrow(None, ctx)?;
    ensure!(
        actual
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("expected UInt32")?
            .values()
            .as_ref()
            == expected,
        "physical indices changed"
    );
    Ok(())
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
                verify_indices(rle.ends(), ends, &mut ctx)?;
                rle.values()
            } else {
                field
            };
            let dict = encoded.as_opt::<Dict>().context("lost Dict")?;
            verify_indices(dict.codes(), &column.codes, &mut ctx)?;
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

fn convert_group(
    source: &File,
    reader: &SerializedFileReader<File>,
    metadata: &ArrowReaderMetadata,
    session: &VortexSession,
    g: usize,
    force: bool,
) -> Result<(ArrayRef, Vec<Plan>)> {
    let schema = metadata.schema();
    let mut ctx = session.create_execution_ctx();
    let group = reader.get_row_group(g)?;
    let rows = usize::try_from(group.metadata().num_rows())?;
    ensure!(
        rows > 0 && group.num_columns() == schema.fields().len(),
        "expected nonempty flat groups"
    );
    let mut decisions = vec![];
    let mut projected = vec![];
    for i in 0..group.num_columns() {
        let choice = if force {
            Plan::Arrow("forced")
        } else {
            plan(group.as_ref(), i)?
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
    let source = File::open(input)?;
    let reader = SerializedFileReader::new(source.try_clone()?)?;
    let metadata = ArrowReaderMetadata::load(&source, Default::default())?;
    let schema = metadata.schema();
    let dtype = session.arrow().from_arrow_schema(schema)?;
    let mut groups = vec![];
    let mut plans = vec![];
    let mut splits = vec![0u64];
    for g in 0..reader.num_row_groups() {
        let (group, decisions) = convert_group(&source, &reader, &metadata, &session, g, force)?;
        let rows = group.len();
        groups.push(group);
        plans.push(decisions);
        splits.push(splits.last().unwrap() + rows as u64);
    }
    let array = ChunkedArray::try_new(groups, dtype)?.into_array();
    ensure!(
        i64::try_from(array.len())? == reader.metadata().file_metadata().num_rows(),
        "file row count mismatch"
    );
    let mut bytes = ByteBufferMut::empty();
    let writer = session
        .write_options()
        .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
            FlatLayoutStrategy::default(),
        )));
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

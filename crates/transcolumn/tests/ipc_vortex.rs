#![cfg(all(feature = "ipc", feature = "vortex"))]

#[cfg(target_os = "linux")]
#[path = "ipc_vortex/measure.rs"]
mod measure;
#[path = "ipc_vortex/stream.rs"]
mod stream;

use std::{
    fs::{self, File},
    path::Path,
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    DictionaryArray, Int16Array, Int32Array, RecordBatch, RunArray, StringArray, UInt8Array,
    cast::AsArray,
    types::{Int16Type, Int64Type, UInt8Type},
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Schema};
use transcolumn::{ipc_to_vortex, vortex_to_ipc};
use vortex::{
    VortexSessionDefault,
    array::{
        IntoArray,
        arrays::{
            Dict, RunEnd, Struct, StructArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt, struct_::StructArrayExt,
        },
    },
    arrow::ArrowSessionExt,
    file::{OpenOptionsSessionExt, WriteOptionsSessionExt},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::{
        layouts::{chunked::writer::ChunkedLayoutStrategy, flat::writer::FlatLayoutStrategy},
        scan::split_by::SplitBy,
    },
    session::VortexSession,
};

fn batch() -> Result<RecordBatch> {
    let dict = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from(vec![Some(2), None, Some(0), Some(1), Some(2), Some(0)]),
        Arc::new(StringArray::from(vec![
            Some("юг"),
            None,
            Some("北"),
            Some("unused"),
        ])),
    )?;
    // Equal adjacent values still have a meaningful physical boundary.
    let runs = RunArray::<Int16Type>::try_new(
        &Int16Array::from(vec![2, 3, 4, 6]),
        &Int32Array::from(vec![Some(7), None, Some(7), Some(7)]),
    )?;
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("place", Arc::new(dict) as arrow_array::ArrayRef, true),
        ("count", Arc::new(runs), true),
        ("id", Arc::new(Int32Array::from_iter_values(0..6)), false),
    ])?;
    let schema = Schema::new_with_metadata(
        batch.schema().fields().clone(),
        std::collections::HashMap::from([("source".to_string(), "test".to_string())]),
    );
    Ok(batch.with_schema(Arc::new(schema))?)
}

fn read(path: &Path) -> Result<Vec<RecordBatch>> {
    Ok(FileReader::try_new(File::open(path)?, None)?.collect::<Result<_, _>>()?)
}

#[test]
fn ipc_preserves_codes_unused_values_and_run_boundaries_across_slices() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("in.arrow");
    let vx = dir.path().join("out.vortex");
    let dst = dir.path().join("out.arrow");
    let data = batch()?;
    let mut writer = FileWriter::try_new(File::create(&src)?, &data.schema())?;
    writer.write(&data)?;
    writer.write(&data.slice(1, 4))?;
    writer.finish()?;
    ipc_to_vortex(&src, &vx)?;

    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().open_path(&vx))?;
    assert_eq!(file.row_count(), 10);
    assert_eq!(
        file.dtype(),
        &session.arrow().from_arrow_schema(&data.schema())?
    );
    let groups = file
        .scan()?
        .with_split_by(SplitBy::Layout)
        .into_array_iter(&runtime)?;
    for group in groups {
        let group = group?;
        let rows = group.as_opt::<Struct>().unwrap();
        let dict = rows.unmasked_field(0).as_opt::<Dict>().unwrap();
        assert_eq!(dict.values().len(), 4);
        assert_eq!(dict.codes().len(), rows.len());
        let runs = rows.unmasked_field(1).as_opt::<RunEnd>().unwrap();
        assert_eq!(runs.ends().len(), 4);
    }

    vortex_to_ipc(&vx, &dst)?;
    let expected = read(&src)?;
    let actual = read(&dst)?;
    assert_eq!(actual, expected);
    for (original, restored) in expected.iter().zip(&actual) {
        assert_eq!(original.schema(), restored.schema());
        let codes = |b: &RecordBatch| b.column(0).as_dictionary::<UInt8Type>().clone();
        assert_eq!(codes(original).values(), codes(restored).values());
        assert_eq!(codes(original).keys(), codes(restored).keys());
        let ends = |b: &RecordBatch| {
            b.column(1)
                .as_run::<Int16Type>()
                .run_ends()
                .values()
                .to_vec()
        };
        assert_eq!(ends(original), ends(restored));
    }
    assert!(ipc_to_vortex(&src, &vx).is_err());
    assert!(vortex_to_ipc(&vx, &dst).is_err());
    assert_eq!(read(&dst)?, expected);
    Ok(())
}

#[test]
fn empty_file_keeps_encoded_schema() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("empty.arrow");
    let vx = dir.path().join("out.vortex");
    let dst = dir.path().join("out.arrow");
    let schema = batch()?.schema();
    FileWriter::try_new(File::create(&src)?, &schema)?.finish()?;
    ipc_to_vortex(src, &vx)?;
    vortex_to_ipc(vx, &dst)?;
    let reader = FileReader::try_new(File::open(dst)?, None)?;
    assert_eq!(reader.schema(), schema);
    assert_eq!(reader.num_batches(), 0);
    Ok(())
}

// Create a file with no IPC schema hint using the Vortex writer directly.
fn native_file(path: &Path, domains: &[[i32; 2]]) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let chunk = |domain: &[i32; 2]| -> Result<_> {
        let dict = DictionaryArray::<Int16Type>::try_new(
            Int16Array::from(vec![Some(1), None, Some(0), Some(1)]),
            Arc::new(Int32Array::from(domain.to_vec())),
        )?;
        let data = batch()?;
        let runs = session
            .arrow()
            .from_arrow_array(data.column(1).clone(), true)?;
        let codes = session.arrow().from_arrow_array(Arc::new(dict), true)?;
        Ok(StructArray::from_fields(&[("d", codes), ("r", runs.slice(1..5)?)])?.into_array())
    };
    let mut writer = session
        .write_options()
        .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
            FlatLayoutStrategy::default(),
        )))
        .blocking(&runtime)
        .writer(File::create(path)?, chunk(&domains[0])?.dtype().clone());
    for domain in domains {
        writer.push(chunk(domain)?)?;
    }
    writer.finish()?;
    Ok(())
}

fn convert_native(domains: &[[i32; 2]]) -> Result<Vec<RecordBatch>> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("native.vortex");
    let dst = dir.path().join("native.arrow");
    native_file(&src, domains)?;
    vortex_to_ipc(src, &dst)?;
    let groups = read(&dst)?;
    assert_eq!(groups.len(), domains.len());
    Ok(groups)
}

#[test]
fn native_file_keeps_one_domain_and_rebases_sliced_runs() -> Result<()> {
    let groups = convert_native(&[[10, 20], [10, 20]])?;
    for group in groups {
        let dict = group.column(0).as_dictionary::<Int16Type>();
        assert_eq!(
            dict.keys(),
            &Int16Array::from(vec![Some(1), None, Some(0), Some(1)])
        );
        assert_eq!(
            dict.values().as_ref(),
            &Int32Array::from(vec![10, 20]) as &dyn arrow_array::Array
        );
        let runs = group.column(1).as_run::<Int64Type>();
        assert_eq!(runs.run_ends().values(), &[1, 2, 3, 4]);
        assert_eq!(
            runs.values().as_ref(),
            &Int32Array::from(vec![Some(7), None, Some(7), Some(7)]) as &dyn arrow_array::Array
        );
    }
    Ok(())
}

#[test]
fn local_dictionaries_cannot_reinterpret_earlier_codes() -> Result<()> {
    let groups = convert_native(&[[10, 20], [20, 10]])?;
    for (group, (a, b)) in groups.iter().zip([(10, 20), (20, 10)]) {
        assert_eq!(group.schema().field(0).data_type(), &DataType::Int32);
        assert_eq!(
            group.column(0).as_ref(),
            &Int32Array::from(vec![Some(b), None, Some(a), Some(b)]) as &dyn arrow_array::Array
        );
        assert_eq!(
            group.column(1).as_run::<Int64Type>().run_ends().values(),
            &[1, 2, 3, 4]
        );
    }
    Ok(())
}

#[test]
fn replacement_dictionary_is_rejected_before_reading_batches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("duplicate.arrow");
    let dst = dir.path().join("duplicate.vortex");
    let data = batch()?;
    let codes = data.column(0);
    let two = RecordBatch::try_from_iter([("a", codes.clone()), ("b", codes.clone())])?;
    let mut bytes = vec![];
    {
        let mut writer = FileWriter::try_new(&mut bytes, &two.schema())?;
        writer.write(&two)?;
        writer.finish()?;
    }
    // Make the second base dictionary claim the first dictionary's ID.
    let trailer = bytes.len() - 10;
    let size = arrow_ipc::reader::read_footer_length(bytes[trailer..].try_into()?)?;
    let footer = arrow_ipc::root_as_footer(&bytes[trailer - size..trailer])?;
    let block = footer.dictionaries().unwrap().get(1);
    let start = block.offset() as usize + 8;
    let dict = arrow_ipc::root_as_message(&bytes[start..])?
        .header_as_dictionary_batch()
        .unwrap();
    assert_eq!(dict.id(), 1);
    let id = start
        + dict._tab.loc()
        + usize::from(dict._tab.vtable().get(arrow_ipc::DictionaryBatch::VT_ID));
    bytes[id..id + 8].fill(0);
    fs::write(&src, bytes)?;
    let error = ipc_to_vortex(src, &dst).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("replacement of IPC dictionary 0")
    );
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn null_run_values_are_not_silently_filled_with_zero() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("null.arrow");
    let dst = dir.path().join("null.vortex");
    let column = batch()?.column(1).clone();
    let data = RecordBatch::try_from_iter_with_nullable([("r", column, false)])?;
    let mut writer = FileWriter::try_new(File::create(&src)?, &data.schema())?;
    writer.write(&data)?;
    writer.finish()?;
    let error = ipc_to_vortex(src, &dst).unwrap_err();
    assert!(error.to_string().contains("NULL in non-nullable field r"));
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn invalid_input_is_not_published() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("bad");
    let dst = dir.path().join("out");
    fs::write(&src, b"ARROW1bad trailer")?;
    assert!(ipc_to_vortex(&src, &dst).is_err());
    assert!(!dst.exists());
    assert!(vortex_to_ipc(&src, &dst).is_err());
    assert!(!dst.exists());
    Ok(())
}

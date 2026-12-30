use std::{fs, io::Write, path::Path, process::Command, sync::Arc};

use anyhow::Result;
use arrow_array::{
    ArrayRef, BinaryArray, DictionaryArray, Float64Array, Int32Array, RecordBatch,
    RecordBatchIterator, RecordBatchReader, RunArray, StringArray, UInt8Array, UInt64Array,
    cast::AsArray,
    types::{Float64Type, Int32Type, UInt8Type},
};
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use transcolumn::{
    open_vortex,
    routing::{Adapter, Format, Options, Route, Writer},
    write_vortex,
};
use vortex::{
    VortexSessionDefault,
    array::arrays::{Dict, RunEnd, Struct, dict::DictArraySlotsExt, struct_::StructArrayExt},
    arrow::ArrowSessionExt,
    encodings::fastlanes::BitPacked,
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

fn schema() -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, false),
            Field::new("city", DataType::Utf8, true).with_metadata([("language", "mixed")]),
            Field::new("bytes", DataType::Binary, true),
            Field::new("value", DataType::Float64, true),
        ],
        [("source", "independent")],
    ))
}

fn data(start: i32) -> Result<RecordBatch, ArrowError> {
    let city = StringArray::from(vec![Some("東京\0Омск"), None, Some(""), Some("north")]);
    let bytes = BinaryArray::from(vec![
        Some(&b"\xff\0"[..]),
        Some(&b""[..]),
        None,
        Some(&b"long binary value"[..]),
    ]);
    let values = Float64Array::from(vec![
        Some(-0.0),
        None,
        Some(1.25),
        Some(f64::from_bits(0x7ff8_0000_0000_1234)),
    ]);
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from_iter_values(start..start + 4)),
            Arc::new(city),
            Arc::new(bytes),
            Arc::new(values),
        ],
    )
}

fn source(_: &Path) -> Result<Box<dyn RecordBatchReader>> {
    let batches = [data(0), Ok(RecordBatch::new_empty(schema())), data(4)];
    Ok(Box::new(RecordBatchIterator::new(batches, schema())))
}

#[test]
fn independent_endpoints_preserve_values_metadata_and_empty_schema() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("data.vortex");
    let sink = dir.path().join("ids");
    let adapter = Format::Adapter(Adapter {
        name: "test stream",
        reader: Some(source),
        writer: Some(Writer::Adapter {
            check_schema: |actual| {
                assert_eq!(actual, schema().as_ref());
                Ok(())
            },
            write: |mut batches, file| {
                for start in [0, 4] {
                    let batch = batches.next().unwrap()?;
                    assert_eq!(batch, data(start)?);
                    let values = batch.column(3).as_primitive::<Float64Type>();
                    assert_eq!(values.value(0).to_bits(), (-0.0f64).to_bits());
                    assert_eq!(values.value(3).to_bits(), 0x7ff8_0000_0000_1234);
                    writeln!(file, "{start}")?;
                }
                assert!(batches.next().is_none());
                Ok(())
            },
        }),
    });
    let plan = adapter
        .to(Format::Vortex)?
        .plan("unused", Options::default())?;
    assert_eq!(plan.route(), Route::Arrow);
    plan.execute(&output)?;
    let plan = Format::Vortex
        .to(adapter)?
        .plan(&output, Options::default())?;
    assert_eq!(plan.route(), Route::Arrow);
    plan.execute(&sink)?;
    assert_eq!(fs::read_to_string(sink)?, "0\n4\n");
    let empty = dir.path().join("empty.vortex");
    write_vortex(RecordBatchIterator::new([], schema()), &empty)?;
    let mut reader = open_vortex(&empty)?;
    assert_eq!(reader.schema(), schema());
    assert!(reader.next().is_none());
    Ok(())
}

#[test]
fn encoded_stream_keeps_local_dictionaries_and_runs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("encoded.vortex");
    let first = super::batch()?;
    let mut columns = first.columns().to_vec();
    columns[0] = Arc::new(DictionaryArray::<UInt8Type>::try_new(
        first.column(0).as_dictionary::<UInt8Type>().keys().clone(),
        Arc::new(StringArray::from(vec!["new", "dictionary", "values"])),
    )?);
    let second = RecordBatch::try_new(first.schema(), columns)?;
    let batches = RecordBatchIterator::new([Ok(first.clone()), Ok(second.clone())], first.schema());
    write_vortex(batches, &path)?;
    let reader = open_vortex(path)?;
    assert_eq!(reader.schema(), first.schema());
    assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, [first, second]);
    Ok(())
}

#[test]
fn splitting_a_large_encoded_block_keeps_its_domain_and_rebases_runs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("large.vortex");
    let rows = 200_001;
    let dictionary = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from_iter_values((0..rows).map(|i| (i % 2) as u8)),
        Arc::new(StringArray::from(vec!["x", "y", "unused"])),
    )?;
    let runs =
        RunArray::<Int32Type>::try_new(&Int32Array::from(vec![rows]), &Int32Array::from(vec![17]))?;
    let batch = RecordBatch::try_from_iter([
        ("d", Arc::new(dictionary.clone()) as ArrayRef),
        ("r", Arc::new(runs)),
    ])?;
    write_vortex(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &path,
    )?;
    let mut offset = 0;
    for part in open_vortex(path)? {
        let part = part?;
        assert!(part.num_rows() <= 100_000);
        let dict = part.column(0).as_dictionary::<UInt8Type>();
        assert_eq!(dict.values(), dictionary.values());
        assert_eq!(
            dict.keys(),
            &dictionary.keys().slice(offset, part.num_rows())
        );
        let runs = part.column(1).as_run::<Int32Type>();
        assert_eq!(runs.run_ends().values(), &[part.num_rows() as i32]);
        offset += part.num_rows();
    }
    assert_eq!(offset, rows as usize);
    Ok(())
}

#[test]
fn incompatible_late_encoding_stops_reading_and_prevents_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("conflict.vortex");
    let output = dir.path().join("unpublished.vortex");
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let encoded = super::batch()?.project(&[0])?;
    let plain = RecordBatch::try_from_iter_with_nullable([(
        "place",
        Arc::new(StringArray::from(vec!["ordinary"])) as ArrayRef,
        true,
    )])?;
    let schema = encoded.schema();
    let message = IpcDataGenerator {}.schema_to_bytes_with_dictionary_tracker(
        &schema,
        &mut DictionaryTracker::new(true),
        &Default::default(),
    );
    let mut writer = session
        .write_options()
        .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
            FlatLayoutStrategy::default(),
        )))
        .with_metadata_segment("transcolumn.arrow.schema", message.ipc_message)
        .blocking(&runtime)
        .writer(
            fs::File::create(&input)?,
            session.arrow().from_arrow_schema(&schema)?,
        );
    for batch in [&encoded, &plain, &encoded] {
        writer.push(
            session
                .arrow()
                .from_arrow_record_batch(batch.clone(), batch.schema_ref())?,
        )?;
    }
    writer.finish()?;
    let mut stream = open_vortex(&input)?;
    assert_eq!(stream.next().unwrap()?, encoded);
    let err = stream.next().unwrap().unwrap_err();
    assert!(err.to_string().contains("place"), "{err}");
    assert!(stream.next().is_none());
    let plan = Format::Vortex
        .to(Format::Vortex)?
        .plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::VortexEncodings);
    let err = plan.execute(output).unwrap_err();
    assert!(format!("{err:#}").contains("place"), "{err:#}");
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn parquet_keeps_run_ends_packed_codes_and_compressed_fallback_on_disk() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    let output = dir.path().join("output.vortex");
    let n = 32768;
    let cities =
        StringArray::from_iter((0..n).map(|i| (i % 7 != 0).then(|| format!("town-{}", i % 53))));
    let data = RecordBatch::try_from_iter_with_nullable([
        (
            "runs",
            Arc::new(StringArray::from(vec!["a"; n])) as ArrayRef,
            false,
        ),
        (
            "packed",
            Arc::new(StringArray::from_iter_values(
                ["x", "y"].into_iter().cycle().take(n),
            )),
            false,
        ),
        ("city", Arc::new(cities), true),
    ])?;
    let props = parquet::file::properties::WriterProperties::builder()
        .set_data_page_row_count_limit(n)
        .build();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        fs::File::create(&input)?,
        data.schema(),
        Some(props),
    )?;
    writer.write(&data)?;
    writer.close()?;
    let plan = Format::Parquet
        .to(Format::Vortex)?
        .plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::VortexColumns);
    assert_eq!(
        plan.execute(&output)?,
        [
            "0 runs RunEnd 1",
            "0 packed BitPacked 1",
            "0 city Arrow nullable"
        ]
    );

    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().open_path(&output))?;
    let mut blocks = file
        .scan()?
        .with_split_by(SplitBy::Layout)
        .into_array_iter(&runtime)?;
    let block = blocks.next().unwrap()?;
    let fields = block.as_opt::<Struct>().unwrap();
    assert!(fields.unmasked_field(0).is::<RunEnd>());
    let packed = fields.unmasked_field(1).as_opt::<Dict>().unwrap();
    assert!(packed.codes().is::<BitPacked>());
    assert!(fields.unmasked_field(2).is::<Dict>());
    assert!(blocks.next().is_none());
    let batch = open_vortex(output)?.next().unwrap()?;
    for (original, decoded) in data.columns().iter().zip(batch.columns()) {
        assert!(
            original
                .as_string::<i32>()
                .iter()
                .eq(decoded.as_string_view().iter())
        );
    }
    Ok(())
}

#[test]
fn late_failure_removes_an_already_started_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("aborted.vortex");
    // Feed 16 MiB of high-entropy words, in independent 256 KiB buffers.
    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::UInt64, false)]));
    let values = (0..64u64).map(|block| {
        let words = UInt64Array::from_iter_values(
            (block * 32768..(block + 1) * 32768).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        RecordBatch::try_new(schema.clone(), vec![Arc::new(words)])
    });
    let batches = values.chain(std::iter::once_with(|| {
        let staged = fs::read_dir(dir.path())?.next().unwrap()?;
        let bytes = staged.metadata()?.len();
        assert!(bytes > 5 << 20, "only {bytes} staged before EOF");
        assert!(!output.exists());
        Err(ArrowError::ComputeError("broken input".into()))
    }));
    let error =
        write_vortex(RecordBatchIterator::new(batches, schema.clone()), &output).unwrap_err();
    assert!(format!("{error:#}").contains("broken input"), "{error:#}");
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

#[test]
#[ignore = "requires python3 with PyArrow and vortex-data"]
fn independent_vortex_data() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_vortex(source(dir.path())?, dir.path().join("data.vortex"))?;
    write_vortex(
        RecordBatchIterator::new([], schema()),
        dir.path().join("empty.vortex"),
    )?;
    let status = Command::new("python3")
        .arg("-c")
        .arg(include_str!("vortex_data.py"))
        .current_dir(dir.path())
        .status()?;
    assert!(status.success());
    for (name, rows) in [("native", 160000), ("native_empty", 0)] {
        let mut reader = open_vortex(dir.path().join(format!("{name}.vortex")))?;
        assert_eq!(reader.schema().field(0).data_type(), &DataType::Utf8View);
        assert_eq!(reader.schema().field(1).data_type(), &DataType::BinaryView);
        let mut offset = 0;
        for batch in &mut reader {
            let batch = batch?;
            assert!(batch.num_rows() <= 100_000);
            let cities = batch.column(0).as_string_view();
            let bytes = batch.column(1).as_binary_view();
            for (city, bytes) in cities.iter().zip(bytes.iter()) {
                assert_eq!(city, [Some("北"), None, Some("")][offset % 3]);
                assert_eq!(
                    bytes,
                    [None, Some(&b"\xff\0"[..]), Some(&b""[..])][offset % 3]
                );
                offset += 1;
            }
        }
        assert_eq!(offset, rows);
    }
    Ok(())
}

use std::{
    fs::{self, File},
    path::Path,
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    ArrayRef, Decimal128Array, Int32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    StringArray, UInt8Array,
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    basic::{Compression as Codec, Encoding},
    file::reader::{FileReader as _, SerializedFileReader},
};
use transcolumn::{
    Compression,
    routing::{Adapter, Format, Options, Route, Writer},
};

fn snappy_options() -> Options {
    Options {
        compression: Some(Compression::Snappy),
        #[cfg(feature = "pg-copy-arrow")]
        copy: None,
        #[cfg(feature = "clickhouse-native")]
        native_revision: None,
    }
}

#[test]
fn directions_and_parameters_follow_the_build() -> Result<()> {
    use Format::*;
    assert!(Parquet.to(Parquet)?.accepts_compression());
    assert!(Parquet.to(Orc).is_err());
    assert_eq!(Orc.to(IpcFile).is_ok(), cfg!(feature = "orc"));
    assert_eq!(Orc.to(Parquet).is_ok(), cfg!(feature = "orc"));
    assert_eq!(IpcFile.to(Vortex).is_ok(), cfg!(feature = "vortex"));
    assert_eq!(Vortex.to(Parquet).is_ok(), cfg!(feature = "vortex"));
    assert_eq!(Parquet.to(Vortex).is_ok(), cfg!(feature = "vortex"));
    assert_eq!(
        PostgresCopy.to(Parquet).is_ok(),
        cfg!(feature = "pg-copy-parquet")
    );
    let conversion = Parquet.to(IpcFile)?;
    assert!(!conversion.accepts_compression());
    for format in [Parquet, IpcFile, ClickHouseNative] {
        assert_eq!(
            format.to(ClickHouseNative).is_ok(),
            cfg!(feature = "clickhouse-native")
        );
        assert_eq!(
            ClickHouseNative.to(format).is_ok(),
            cfg!(feature = "clickhouse-native")
        );
    }
    let error = conversion.plan("missing", snappy_options()).err().unwrap();
    assert!(error.to_string().contains("compression"), "{error:#}");
    Ok(())
}

// A byte file with a single UInt8 column. No destination-specific code.
fn bytes(path: &Path) -> Result<Box<dyn RecordBatchReader>> {
    let schema = Arc::new(Schema::new_with_metadata(
        vec![Field::new("n", DataType::UInt8, false).with_metadata([("unit", "count")])],
        [("source", "bytes")],
    ));
    let values = UInt8Array::from(fs::read(path)?);
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)])?;
    Ok(Box::new(RecordBatchIterator::new(
        [Ok(batch.slice(0, 2)), Ok(batch.slice(2, 1))],
        schema,
    )))
}

#[test]
fn a_single_reader_adds_two_real_outputs_and_preserves_metadata() -> Result<()> {
    let source = Format::Adapter(Adapter {
        name: "byte file",
        reader: Some(bytes),
        writer: None,
    });
    assert!(Format::IpcFile.to(source).is_err());
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("values");
    fs::write(&input, [0, 255, 42])?;
    let expected = bytes(&input)?.collect::<Result<Vec<_>, _>>()?;
    for target in [Format::Parquet, Format::IpcFile] {
        let path = dir.path().join(format!("{target:?}"));
        let plan = source.to(target)?.plan(&input, Options::default())?;
        assert_eq!(plan.route(), Route::Arrow);
        assert!(plan.route().reason().contains("RecordBatch"));
        plan.execute(&path)?;
        let reader = target.reader().unwrap()(&path)?;
        assert_eq!(reader.schema(), expected[0].schema());
        assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, expected);
        let original = fs::read(&path)?;
        assert!(
            source
                .to(target)?
                .plan(&input, Options::default())?
                .execute(&path)
                .is_err()
        );
        assert_eq!(fs::read(path)?, original);
    }
    Ok(())
}

fn make_ipc(path: &Path, data: &RecordBatch) -> Result<()> {
    let mut writer = FileWriter::try_new(File::create(path)?, &data.schema())?;
    writer.write(data)?;
    writer.finish()?;
    Ok(())
}

#[test]
fn schema_selects_reuse_or_arrow_then_encoded_pages_take_priority() -> Result<()> {
    use Format::*;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("data.arrow");
    let source = dir.path().join("source.parquet");
    let compressed = dir.path().join("compressed.parquet");
    let output = dir.path().join("result.arrow");
    let data = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
        (
            "city",
            Arc::new(StringArray::from(vec![Some("Рим"), None, Some("")])),
        ),
    ])?;
    let conversion = IpcFile.to(Parquet)?;
    assert_eq!(conversion.preferred_route(), Route::Utf8Buffers);
    make_ipc(&input, &data.project(&[0])?)?;
    assert_eq!(
        conversion.plan(&input, Options::default())?.route(),
        Route::Arrow
    );
    make_ipc(&input, &data)?;
    let plan = conversion.plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::Utf8Buffers);
    plan.execute(&source)?;

    #[cfg(feature = "vortex")]
    {
        let vortex = IpcFile.to(Vortex)?;
        assert_eq!(vortex.preferred_route(), Route::VortexEncodings);
        assert_eq!(
            vortex.plan(&input, Options::default())?.route(),
            Route::Arrow
        );
    }

    let plan = Parquet.to(Parquet)?.plan(&source, snappy_options())?;
    assert_eq!(plan.route(), Route::ParquetPages);
    plan.execute(&compressed)?;
    let parquet = SerializedFileReader::new(File::open(&compressed)?)?;
    let city = parquet.metadata().row_group(0).column(1);
    assert_eq!(city.compression(), Codec::SNAPPY);
    assert!(
        city.encodings()
            .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
    );

    let copied = dir.path().join("copied.parquet");
    Parquet
        .to(Parquet)?
        .plan(&compressed, Options::default())?
        .execute(&copied)?;
    let copy = SerializedFileReader::new(File::open(&copied)?)?;
    assert_eq!(
        copy.metadata().row_group(0).column(1).compression(),
        Codec::SNAPPY
    );
    let plan = Parquet.to(IpcFile)?.plan(&copied, Options::default())?;
    assert_eq!(plan.route(), Route::Arrow);
    plan.execute(&output)?;
    let batches = FileReader::try_new(File::open(output)?, None)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(batches, [data]);
    Ok(())
}

#[test]
fn unsupported_semantics_corruption_and_io_are_terminal() -> Result<()> {
    use Format::*;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("unused");
    let conversion = IpcFile.to(Parquet)?;
    let error = conversion.plan(&input, Options::default()).err().unwrap();
    assert_eq!(
        error.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::NotFound
    );
    let field = Field::new("address", DataType::Int32, true)
        .with_metadata([("ARROW:extension:name", "app.address")]);
    let schema = Schema::new(vec![field]);
    FileWriter::try_new(File::create(&input)?, &schema)?.finish()?;
    let error = conversion.plan(&input, Options::default()).err().unwrap();
    assert!(error.to_string().contains("extension"), "{error:#}");

    let data =
        RecordBatch::try_from_iter([("s", Arc::new(StringArray::from(vec!["ok"])) as ArrayRef)])?;
    let mut bytes = Vec::new();
    let mut writer = FileWriter::try_new(&mut bytes, &data.schema())?;
    let mut offsets = Vec::new();
    for _ in 0..3 {
        offsets.push(writer.get_ref().len());
        writer.write(&data)?;
    }
    writer.finish()?;
    bytes[offsets[1]..offsets[1] + 16].fill(0);
    fs::write(&input, bytes)?;
    let mut reader = IpcFile.reader().unwrap()(&input)?;
    assert_eq!(reader.next().unwrap()?, data);
    assert!(reader.next().unwrap().is_err());
    assert!(reader.next().is_none());
    let plan = conversion.plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::Utf8Buffers);
    let error = plan.execute(&output).unwrap_err();
    assert!(error.to_string().contains("batch 1"), "{error:#}");

    // The page-preserving route must not reinterpret even a readable IPC file.
    make_ipc(&input, &data)?;
    let error = Parquet
        .to(Parquet)?
        .plan(&input, Options::default())?
        .execute(&output)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("expected unencrypted Parquet"),
        "{error:#}"
    );
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[cfg(feature = "vortex")]
#[test]
fn vortex_keeps_the_specialized_planners_column_decisions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("data.parquet");
    let batch = RecordBatch::try_from_iter_with_nullable([
        (
            "city",
            Arc::new(StringArray::from(vec!["Rome"; 32])) as ArrayRef,
            false,
        ),
        ("n", Arc::new(Int32Array::from(vec![Some(1); 32])), true),
    ])?;
    make_parquet(&input, &[batch])?;
    let plan = Format::Parquet
        .to(Format::Vortex)?
        .plan(input, Options::default())?;
    assert_eq!(plan.route(), Route::VortexColumns);
    let decisions = plan.execute(dir.path().join("out.vortex"))?;
    assert_eq!(decisions, ["0 city RunEnd 1", "0 n Arrow nullable"]);
    Ok(())
}

fn make_parquet(path: &Path, batches: &[RecordBatch]) -> Result<()> {
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(File::create(path)?, batches[0].schema(), None)?;
    for batch in batches {
        writer.write(batch)?;
        writer.flush()?;
    }
    writer.close()?;
    Ok(())
}

#[test]
fn malformed_parquet_decimal_stops_even_a_custom_sink() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("prices.parquet");
    let output = dir.path().join("counts");
    let batch = |value| -> Result<_> {
        let column = Decimal128Array::from(vec![value]).with_precision_and_scale(3, 0)?;
        Ok(RecordBatch::try_from_iter([(
            "price",
            Arc::new(column) as ArrayRef,
        )])?)
    };
    make_parquet(&input, &[batch(1)?, batch(1000)?, batch(3)?])?;
    let sink = Format::Adapter(Adapter {
        name: "batch lengths",
        reader: None,
        writer: Some(Writer::Adapter {
            check_schema: |_| Ok(()),
            write: |mut batches, file| {
                use std::io::Write;
                writeln!(file, "{}", batches.next().unwrap()?.num_rows())?;
                let error = batches.next().unwrap().unwrap_err();
                assert!(batches.next().is_none());
                Err(error.into())
            },
        }),
    });
    let plan = Format::Parquet.to(sink)?.plan(&input, Options::default())?;
    let error = plan.execute(&output).unwrap_err();
    assert!(error.to_string().contains("price"), "{error:#}");
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[cfg(feature = "orc")]
#[test]
fn orc_uses_its_direct_string_writer() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("data.orc");
    let output = dir.path().join("out.parquet");
    fs::write(&input, include_bytes!("../fixtures/direct.orc"))?;
    let plan = Format::Orc
        .to(Format::Parquet)?
        .plan(input, Options::default())?;
    assert_eq!(plan.route(), Route::OrcStrings);
    plan.execute(&output)?;
    let parquet = SerializedFileReader::new(File::open(output)?)?;
    assert!(
        parquet
            .metadata()
            .row_group(0)
            .column(0)
            .encodings()
            .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
    );
    Ok(())
}

#[cfg(feature = "pg-copy-parquet")]
#[test]
fn copy_requires_its_external_schema_and_batch_limit() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("data.copy");
    fs::write(&input, include_bytes!("../fixtures/pg_copy.bin"))?;
    let conversion = Format::PostgresCopy.to(Format::Parquet)?;
    assert!(conversion.requires_copy_schema());
    assert!(conversion.plan(&input, Options::default()).is_err());
    let schema = Arc::new(Schema::new(vec![
        Field::new("number", DataType::Int32, true),
        Field::new("text", DataType::Utf8, true),
        Field::new("binary", DataType::Binary, true),
    ]));
    let options = Options {
        copy: Some((schema, 2)),
        ..Default::default()
    };
    let plan = conversion.plan(&input, options)?;
    assert_eq!(plan.route(), Route::Arrow);
    let output = dir.path().join("data.parquet");
    plan.execute(&output)?;
    let parquet = SerializedFileReader::new(File::open(output)?)?;
    assert_eq!(parquet.metadata().file_metadata().num_rows(), 3);
    Ok(())
}

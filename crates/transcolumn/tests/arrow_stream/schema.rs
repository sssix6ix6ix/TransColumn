use std::{
    fs::{self, File},
    io::Cursor,
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    ArrayRef, BinaryArray, Decimal128Array, Int64Array, RecordBatch, RecordBatchIterator,
    UInt64Array,
};
use arrow_ipc::{
    reader::{FileReader, StreamReader},
    writer::FileWriter,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use parquet::arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder};
use transcolumn::arrow_stream::Target;

fn reject_schema(target: Target, schema: Schema, reason: &str) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let field = schema.field(0);
    let source = RecordBatchIterator::new(
        std::iter::from_fn(|| panic!("read before schema check")),
        Arc::new(schema.clone()),
    );
    let error = target
        .write_file(
            source,
            dir.path().join("out"),
            |_, _| -> Result<FileWriter<File>> { panic!("opened unsupported schema") },
        )
        .unwrap_err()
        .to_string();
    for detail in [
        field.name(),
        &field.data_type().to_string(),
        &target.to_string(),
        reason,
    ] {
        assert!(error.contains(detail), "missing {detail:?} in {error}");
    }
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

#[test]
fn rejects_ambiguous_and_lossy_schemas_before_open() -> Result<()> {
    let column = Field::new("n", DataType::Int32, true);
    for target in [Target::IpcFile, Target::Parquet] {
        reject_schema(
            target,
            Schema::new(vec![column.clone(), column.clone()]),
            "duplicate",
        )?;
        for ty in [
            DataType::Decimal32(10, 2),
            DataType::Decimal64(0, 0),
            DataType::Decimal128(3, 4),
            DataType::Decimal256(77, 0),
        ] {
            reject_schema(
                target,
                Schema::new(vec![Field::new("price", ty, true)]),
                "decimal",
            )?;
        }
        let empty_zone = DataType::Timestamp(TimeUnit::Second, Some("".into()));
        reject_schema(
            target,
            Schema::new(vec![Field::new("at", empty_zone, true)]),
            "time zone",
        )?;
    }
    let pair = Field::new_struct("pair", vec![column.clone(), column.clone()], true);
    reject_schema(Target::IpcFile, Schema::new(vec![pair]), "duplicate")?;
    let extension = column.with_metadata([("ARROW:extension:name", "app.id")]);
    let schema = Schema::new(vec![extension]);
    Target::IpcFile.check_schema(&schema)?;
    reject_schema(Target::Parquet, schema, "extension")?;
    Ok(())
}

#[test]
fn ipc_preserves_precision_nesting_and_metadata_while_flat_targets_refuse_loss() -> Result<()> {
    for bytes in [
        include_bytes!("../fixtures/precision.arrow").as_slice(),
        include_bytes!("../fixtures/nested.arrow").as_slice(),
    ] {
        let original = FileReader::try_new(Cursor::new(bytes), None)?;
        let schema = original.schema();
        let batches = original.collect::<Result<Vec<_>, _>>()?;
        for (i, field) in schema.fields().iter().enumerate() {
            let projected = schema.project(&[i])?;
            let allowed = matches!(
                field.data_type(),
                DataType::Decimal128(..)
                    | DataType::Timestamp(
                        TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond,
                        _
                    )
            );
            assert_eq!(
                Target::Parquet.check_schema(&projected).is_ok(),
                allowed,
                "{field}"
            );
            #[cfg(feature = "vortex")]
            reject_schema(Target::Vortex, projected, "Vortex")?;
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("out.arrow");
        let source = FileReader::try_new(Cursor::new(bytes), None)?;
        Target::IpcFile.write_file(source, &path, |file, schema| {
            Ok(FileWriter::try_new(file, &schema)?)
        })?;
        let reader = super::open_input(&path)?;
        assert_eq!(reader.schema(), schema);
        assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, batches);
    }
    Ok(())
}

#[test]
fn parquet_keeps_numeric_limits_binary_nulls_and_empty_table_schema() -> Result<()> {
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("i", DataType::Int64, false),
            Field::new("u", DataType::UInt64, false),
            Field::new("blob", DataType::Binary, true).with_metadata([("kind", "raw")]),
            Field::new("amount", DataType::Decimal128(38, 6), true),
        ],
        [("source", "schema test")],
    ));
    let limit = 10_i128.pow(38) - 1;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![i64::MIN, 0, i64::MAX])),
            Arc::new(UInt64Array::from(vec![u64::MAX, 0, 1])),
            Arc::new(BinaryArray::from(vec![
                Some(b"\0\xff".as_slice()),
                None,
                Some(b""),
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(-limit), None, Some(limit)])
                    .with_precision_and_scale(38, 6)?,
            ),
        ],
    )?;
    for batches in [vec![], vec![batch]] {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.parquet");
        let source = RecordBatchIterator::new(batches.iter().cloned().map(Ok), schema.clone());
        Target::Parquet.write_file(source, &out, |file, schema| {
            Ok(ArrowWriter::try_new(file, schema, None)?)
        })?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(out)?)?;
        // parquet-rs exposes schema metadata on the builder only.
        assert_eq!(reader.schema(), &schema);
        let read = reader.build()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(read.len(), batches.len());
        for (actual, expected) in read.iter().zip(batches) {
            assert_eq!(actual.columns(), expected.columns());
        }
    }
    Ok(())
}

#[test]
fn changed_dictionary_or_order_is_rejected_without_publishing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("in.arrows");
    let original = include_bytes!("../fixtures/enum.arrows");
    fs::write(&input, original)?;
    let first = StreamReader::try_new(File::open(&input)?, None)?
        .next()
        .unwrap()?;
    let ordered = Arc::new(Schema::new(vec![
        first.schema().field(0).clone().with_dict_is_ordered(true),
    ]));
    let changed = RecordBatch::try_new(ordered, first.columns().to_vec())?;
    let out = dir.path().join("out.arrow");
    for second in [
        changed,
        StreamReader::try_new(File::open(&input)?, None)?
            .nth(1)
            .unwrap()?,
    ] {
        let source =
            RecordBatchIterator::new([Ok(first.clone()), Ok(second)].into_iter(), first.schema());
        let error = Target::IpcFile
            .write_file(source, &out, |file, schema| {
                Ok(FileWriter::try_new(file, &schema)?)
            })
            .unwrap_err()
            .to_string();
        for detail in ["batch 1", "color", "Dictionary", "IPC", "dictionary"] {
            assert!(error.contains(detail), "{error}");
        }
        assert_eq!(fs::read(&input)?, original);
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[test]
fn late_precision_and_schema_errors_remove_the_staged_output() -> Result<()> {
    let amount = |value| -> Result<_> {
        let array = Decimal128Array::from(vec![value]).with_precision_and_scale(2, 0)?;
        Ok(RecordBatch::try_from_iter([(
            "amount",
            Arc::new(array) as ArrayRef,
        )])?)
    };
    let first = amount(99)?;
    let field = first.schema().field(0).clone();
    let changed = [
        field.clone().with_name("renamed"),
        field.clone().with_nullable(!field.is_nullable()),
        field.clone().with_metadata([("currency", "EUR")]),
        field.with_data_type(DataType::Decimal128(2, 1)),
    ];
    for second in changed
        .into_iter()
        .map(|field| RecordBatch::new_empty(Arc::new(Schema::new(vec![field]))))
        .chain([amount((1_i128 << 32) + 1)?])
    {
        let dir = tempfile::tempdir()?;
        let source =
            RecordBatchIterator::new([Ok(first.clone()), Ok(second)].into_iter(), first.schema());
        let error = Target::Parquet
            .write_file(source, dir.path().join("out"), |file, schema| {
                Ok(ArrowWriter::try_new(file, schema, None)?)
            })
            .unwrap_err()
            .to_string();
        for detail in ["batch 1", "amount", "Decimal128", "Parquet"] {
            assert!(error.contains(detail), "{error}");
        }
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn ipc_footer_metadata_cannot_be_silently_lost_in_parquet() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("metadata.arrow");
    let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
    let mut writer = FileWriter::try_new(File::create(&input)?, &schema)?;
    writer.write_metadata("coordinate_system", "local");
    writer.finish()?;
    let bytes = fs::read(&input)?;
    let error = transcolumn::ipc_to_parquet(&input, dir.path().join("output.parquet")).unwrap_err();
    assert!(error.to_string().contains("footer metadata"), "{error:#}");
    assert_eq!(fs::read(&input)?, bytes);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn schema_changes_in_an_empty_late_batch_are_not_ignored() -> Result<()> {
    let zone = Some("America/New_York".into());
    let at = Field::new(
        "at",
        DataType::Timestamp(TimeUnit::Microsecond, zone.clone()),
        true,
    );
    let id = Field::new("id", DataType::UInt64, false);
    let fields = vec![at.clone(), id.clone()];
    let schema = Arc::new(Schema::new(fields.clone()));
    let changed = [
        Schema::new(vec![id.clone(), at.clone()]),
        Schema::new(vec![
            at.clone()
                .with_data_type(DataType::Timestamp(TimeUnit::Microsecond, None)),
            id.clone(),
        ]),
        Schema::new(vec![
            at.with_data_type(DataType::Timestamp(TimeUnit::Millisecond, zone)),
            id,
        ]),
        Schema::new_with_metadata(fields, [("source", "other")]),
    ];
    for incoming in changed {
        let dir = tempfile::tempdir()?;
        let source = RecordBatchIterator::new(
            [schema.clone(), Arc::new(incoming)]
                .into_iter()
                .map(|s| Ok(RecordBatch::new_empty(s))),
            schema.clone(),
        );
        let error = Target::IpcFile
            .write_file(source, dir.path().join("out.arrow"), |file, schema| {
                Ok(FileWriter::try_new(file, &schema)?)
            })
            .unwrap_err();
        assert!(error.to_string().contains("batch 1"), "{error:#}");
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn decimal_checks_respect_sliced_lists_and_runs() -> Result<()> {
    use arrow_array::{Array, Int16Array, ListArray, RunArray, types::Int16Type};
    use arrow_buffer::OffsetBuffer;

    let amounts = Decimal128Array::from(vec![-100, 99, 100]).with_precision_and_scale(2, 0)?;
    let ends = Int16Array::from(vec![1, 2, 3]);
    let runs = RunArray::<Int16Type>::try_new(&ends, &amounts)?;
    let list = ListArray::new(
        Arc::new(Field::new("item", amounts.data_type().clone(), true)),
        OffsetBuffer::from_lengths([1, 1, 1]),
        Arc::new(amounts),
        None,
    );
    for column in [Arc::new(list) as ArrayRef, Arc::new(runs)] {
        let batch = RecordBatch::try_from_iter([("amounts", column)])?;
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("sliced.arrow");
        let write = |start| {
            let source = RecordBatchIterator::new(
                std::iter::once(Ok(batch.slice(start, 1))),
                batch.schema(),
            );
            Target::IpcFile.write_file(source, &out, |file, schema| {
                Ok(FileWriter::try_new(file, &schema)?)
            })
        };
        for start in [0, 2] {
            let error = write(start).unwrap_err();
            assert!(error.to_string().contains("amounts"), "{error:#}");
            assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        }
        write(1)?;
        assert_eq!(super::open_input(&out)?.next().unwrap()?, batch.slice(1, 1));
    }
    Ok(())
}

#[test]
fn required_run_end_values_only_check_the_selected_runs() -> Result<()> {
    use arrow_array::{Int16Array, RunArray, types::Int16Type};

    let runs = RunArray::<Int16Type>::try_new(
        &Int16Array::from(vec![1, 4, 5]),
        &Int64Array::from(vec![None, Some(7), None]),
    )?;
    let batch =
        RecordBatch::try_from_iter_with_nullable([("count", Arc::new(runs) as ArrayRef, false)])?;
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("runs.arrow");
    let write = |start, len| {
        let source =
            RecordBatchIterator::new(std::iter::once(Ok(batch.slice(start, len))), batch.schema());
        Target::IpcFile.write_file(source, &out, |file, schema| {
            Ok(FileWriter::try_new(file, &schema)?)
        })
    };
    for start in [0, 3] {
        let error = write(start, 2).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("NULL in non-nullable field count"),
            "{error:#}"
        );
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    write(2, 1)?;
    assert_eq!(super::open_input(&out)?.next().unwrap()?, batch.slice(2, 1));
    Ok(())
}

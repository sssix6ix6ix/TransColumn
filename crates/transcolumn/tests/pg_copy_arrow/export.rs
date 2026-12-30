use std::{fs, sync::Arc};

use anyhow::Result;
use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use transcolumn::pg_copy::{CopyType, binary_copy_reader, write_binary_copy};

use super::{HEADER, SAMPLE, schema};

const FIXED: &[(&str, CopyType)] = &[
    ("n", CopyType::Integer),
    ("big", CopyType::Bigint),
    ("flag", CopyType::Boolean),
    ("id", CopyType::Uuid),
];

#[test]
fn export_matches_postgres_bytes_across_batch_boundaries() -> Result<()> {
    let data = include_bytes!("../fixtures/pg_copy.bin");
    let variable = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int32, true),
        Field::new("city", DataType::Utf8, true),
        Field::new("bytes", DataType::Binary, true),
    ]));
    let columns = [
        ("n", CopyType::Integer),
        ("city", CopyType::Text),
        ("bytes", CopyType::Bytea),
    ];
    for (input, fields, target) in [
        (SAMPLE, schema(), FIXED),
        (&data[..], variable, &columns[..]),
    ] {
        for size in [1, 3, usize::MAX] {
            let dir = tempfile::tempdir()?;
            let output = dir.path().join("table.copy");
            let reader = binary_copy_reader(input, fields.clone(), size)?;
            write_binary_copy(reader, &output, target)?;
            assert_eq!(fs::read(output)?, input);
        }
    }
    Ok(())
}

#[test]
fn unannotated_fixed_binary_is_uuid_in_explicit_target_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("uuid.copy");
    let source = super::batches(10)?.pop().unwrap();
    // Reconstruct the fields from the physical arrays without Arrow metadata.
    let batch = RecordBatch::try_from_iter(
        FIXED
            .iter()
            .zip(source.columns())
            .map(|(&(name, _), array)| (name, array.clone())),
    )?;
    assert!(batch.schema_ref().field(3).extension_type_name().is_none());
    let slices = [Ok(batch.slice(0, 3)), Ok(batch.slice(3, 7))];
    write_binary_copy(
        RecordBatchIterator::new(slices, batch.schema()),
        &output,
        FIXED,
    )?;
    assert_eq!(fs::read(output)?, SAMPLE);
    Ok(())
}

#[test]
fn empty_stream_and_empty_batches_each_produce_one_header_and_trailer() -> Result<()> {
    for batches in [vec![], vec![Ok(RecordBatch::new_empty(schema()))]] {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("empty.copy");
        write_binary_copy(RecordBatchIterator::new(batches, schema()), &output, FIXED)?;
        assert_eq!(fs::read(output)?, [HEADER, &[255, 255]].concat());
    }
    Ok(())
}

fn assert_rejected(dir: &tempfile::TempDir, result: Result<()>, expected: &str) {
    let error = result.unwrap_err();
    assert!(format!("{error:#}").contains(expected), "{error:#}");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0, "{error:#}");
}

#[test]
fn invalid_copy_schemas_fail_before_reading() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("invalid.copy");
    let int = |name| Field::new(name, DataType::Int32, true);
    let invalid = |fields, columns: &[(&str, CopyType)], expected: &str| {
        let batches = std::iter::from_fn(|| panic!("read before validation"));
        let source = RecordBatchIterator::new(batches, Arc::new(Schema::new(fields)));
        assert_rejected(&dir, write_binary_copy(source, &output, columns), expected);
    };
    let columns = [("x", CopyType::Integer), ("y", CopyType::Integer)];
    invalid(vec![int("y"), int("x")], &columns, "column 1");
    invalid(vec![int("x")], &columns, "COPY columns");
    invalid(vec![int("x"), int("x")], &[columns[0]; 2], "duplicate");
    invalid(
        vec![Field::new("x", DataType::Int64, true)],
        &columns[..1],
        "Int64",
    );
    invalid(
        vec![
            Field::new("x", DataType::FixedSizeBinary(16), true)
                .with_metadata([("ARROW:extension:name", "not.uuid")]),
        ],
        &[("x", CopyType::Uuid)],
        "extension",
    );
    invalid(
        vec![int("x")],
        &vec![columns[0]; i16::MAX as usize + 1],
        "too many",
    );
    Ok(())
}

#[test]
fn late_read_schema_and_text_failures_discard_the_entire_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("late.copy");
    let text = |name: &str, value: &str| {
        RecordBatch::try_from_iter([(name, Arc::new(StringArray::from(vec![value])) as ArrayRef)])
    };
    let first = text("city", "Привет")?;
    for (last, reason) in [
        (
            Err(ArrowError::ParseError("late failure".into())),
            "late failure",
        ),
        (Ok(text("other", "test")?), "differs"),
        (Ok(text("city", "bad\0text")?), "NUL"),
    ] {
        let reader = RecordBatchIterator::new([Ok(first.clone()), last], first.schema());
        let result = write_binary_copy(reader, &output, &[("city", CopyType::Text)]);
        assert_rejected(&dir, result, reason);
    }
    Ok(())
}

#[test]
fn existing_copy_file_is_never_replaced() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("existing.copy");
    fs::write(&output, b"keep")?;
    let source = binary_copy_reader(SAMPLE, schema(), 1)?;
    let error = write_binary_copy(source, &output, FIXED).unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error:#}");
    assert_eq!(fs::read(output)?, b"keep");
    Ok(())
}

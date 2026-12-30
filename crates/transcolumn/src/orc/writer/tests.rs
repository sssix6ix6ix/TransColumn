use super::*;
use std::{
    fs::{self, File},
    io,
    sync::Arc,
};

use arrow_array::{
    ArrayRef, Decimal128Array, RecordBatchIterator, StringArray, TimestampSecondArray,
    cast::AsArray,
};
use arrow_schema::TimeUnit;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::tempdir;

fn source(batch: RecordBatch) -> impl RecordBatchReader {
    let schema = batch.schema();
    RecordBatchIterator::new([Ok(batch)], schema)
}

fn options(rows: usize) -> OrcWriteOptions {
    OrcWriteOptions {
        stripe_rows: rows,
        ..OrcWriteOptions::default()
    }
}

fn strings(values: Vec<Option<&str>>) -> Result<RecordBatch> {
    let array: ArrayRef = Arc::new(StringArray::from(values));
    Ok(RecordBatch::try_from_iter([("текст", array)])?)
}

#[test]
fn stripe_boundaries_cross_batches_and_literal_runs() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("out.orc");
    let parquet = dir.path().join("out.parquet");
    // Neither the bitmap nor the literal runs align with these slices.
    let values = [Some(""), Some("ёж"), None, Some("x\0y")];
    let batch = strings(values.into_iter().cycle().take(2061).collect())?;
    let parts = [(0, 2), (2, 0), (2, 1501), (1503, 558)];
    let batches = parts.map(|(start, count)| Ok(batch.slice(start, count)));
    let reader = RecordBatchIterator::new(batches, batch.schema());
    write_orc(reader, &output, options(1029))?;

    let (footer, _, end) = crate::orc::footer(&mut File::open(&output)?)?;
    assert_eq!(footer.header_length, Some(3));
    assert_eq!(footer.content_length, Some(end - 3));
    assert_eq!(footer.rows, Some(2061));
    assert_eq!(
        footer.stripes.iter().map(|s| s.rows).collect::<Vec<_>>(),
        [Some(1029), Some(1029), Some(3)]
    );
    // Exercise the existing, independent ORC STRING reader.
    crate::orc_to_parquet(&output, &parquet)?;
    let read = ParquetRecordBatchReaderBuilder::try_new(File::open(parquet)?)?.build()?;
    let mut start = 0;
    for part in read {
        let part = part?;
        assert_eq!(part, batch.slice(start, part.num_rows()));
        start += part.num_rows();
    }
    assert_eq!(start, batch.num_rows());
    Ok(())
}

#[test]
fn pending_stripe_releases_input_buffers_before_the_next_read() -> Result<()> {
    let dir = tempdir()?;
    let first = strings(vec![Some("one")])?;
    let second = strings(vec![Some("two")])?;
    let schema = first.schema();
    let bytes = first.column(0).as_string::<i32>().values().clone();
    let batches = std::iter::once(Ok(first)).chain(std::iter::once_with(|| {
        assert_eq!(bytes.strong_count(), 1);
        Ok(second)
    }));
    write_orc(
        RecordBatchIterator::new(batches, schema),
        dir.path().join("out.orc"),
        options(2),
    )
}

#[test]
fn empty_stream_keeps_schema_and_emits_no_stripes() -> Result<()> {
    let dir = tempdir()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("amount", DataType::Decimal128(38, 12), true),
        Field::new(
            "instant",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            true,
        ),
        Field::new("wall", DataType::Timestamp(TimeUnit::Second, None), true),
    ]));
    for count in 0..=1 {
        let output = dir.path().join(format!("{count}.orc"));
        let empty = (0..count).map(|_| Ok(RecordBatch::new_empty(schema.clone())));
        write_orc(
            RecordBatchIterator::new(empty, schema.clone()),
            &output,
            options(4),
        )?;
        let (footer, _, end) = crate::orc::footer(&mut File::open(output)?)?;
        assert_eq!(end, 3);
        assert!(footer.stripes.is_empty());
        assert_eq!(footer.rows, Some(0));
        assert_eq!(footer.types[0].names, ["amount", "instant", "wall"]);
        assert_eq!(footer.types[1].precision, Some(38));
        assert_eq!(footer.types[1].scale, Some(12));
        assert_eq!(footer.types[2].kind, Some(18));
        assert_eq!(footer.types[3].kind, Some(9));
    }
    Ok(())
}

#[test]
fn preflight_rejects_invalid_options_and_fields_before_staging_or_reading() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("missing").join("out.orc");
    let check = |options: OrcWriteOptions, ty, reason: &str| {
        let schema = Arc::new(Schema::new(vec![Field::new("bad", ty, true)]));
        let batches = std::iter::from_fn(|| panic!("unexpected read"));
        let reader = RecordBatchIterator::new(batches, schema);
        let error = write_orc(reader, &output, options).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
        if options.validate().is_ok() {
            assert!(error.contains("bad"), "{error}");
        }
    };
    check(options(0), DataType::Int8, "ORC stripe_rows");
    check(options(MAX_ROWS + 1), DataType::Int8, "ORC stripe_rows");
    check(
        OrcWriteOptions {
            compression: Compression::Snappy,
            ..options(1)
        },
        DataType::Int8,
        "Snappy",
    );
    check(options(1), DataType::UInt64, "UInt64");
    check(options(1), DataType::Decimal128(3, -1), "negative");
    check(options(1), DataType::Decimal128(39, 1), "precision");
    check(
        options(1),
        DataType::Timestamp(TimeUnit::Millisecond, Some("Europe/Berlin".into())),
        "UTC",
    );
    assert!(schema_footer(&Schema::empty()).is_err());
    let field = Field::new("dup", DataType::Boolean, true);
    assert!(schema_footer(&Schema::new(vec![field.clone(), field])).is_err());
    Ok(())
}

#[test]
fn invalid_values_and_late_source_errors_discard_partial_output() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("out.orc");
    let decimals = Decimal128Array::from(vec![0, 100]).with_precision_and_scale(2, 1)?;
    let times = TimestampSecondArray::from(vec![0, i64::MAX]);
    for array in [Arc::new(decimals) as ArrayRef, Arc::new(times) as ArrayRef] {
        let batch = RecordBatch::try_from_iter([("x", array)])?;
        let error = write_orc(source(batch), &output, options(1)).unwrap_err();
        assert!(
            format!("{error:#}").contains("ORC field \"x\""),
            "{error:#}"
        );
        assert!(!output.exists());
    }
    let batch = strings(vec![Some("first")])?;
    for late in [
        Err(ArrowError::IpcError("read failure".into())),
        Ok(RecordBatch::new_empty(Arc::new(Schema::empty()))),
    ] {
        let reader = RecordBatchIterator::new([Ok(batch.clone()), late], batch.schema());
        assert!(write_orc(reader, &output, options(1)).is_err());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    fs::write(&output, b"existing")?;
    assert!(write_orc(source(batch), &output, options(1)).is_err());
    assert_eq!(fs::read(&output)?, b"existing");
    Ok(())
}

struct FailingFile {
    file: File,
    fail_stripe: bool,
}

impl Write for FailingFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.fail_stripe && bytes == b"last" {
            return Err(io::Error::other("last stripe failed"));
        }
        self.file.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("final flush failed"))
    }
}

#[test]
fn last_stripe_and_close_failures_leave_no_file() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("out.orc");
    for (fail_stripe, reason) in [(true, "last stripe failed"), (false, "final flush failed")] {
        let batch = strings(vec![Some("one"), None, Some("last")])?;
        let error = arrow_stream::write_file(source(batch), &output, |file, schema| {
            let footer = schema_footer(&schema)?;
            Writer::new(FailingFile { file, fail_stripe }, schema, footer, 2)
        })
        .unwrap_err();
        assert!(format!("{error:#}").contains(reason), "{error:#}");
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn historical_dates_declare_the_proleptic_gregorian_calendar() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("date.orc");
    let dates = arrow_array::Date32Array::from(vec![-171664]); // 1500-01-01
    let batch = RecordBatch::try_from_iter([("day", Arc::new(dates) as ArrayRef)])?;
    write_orc(source(batch), &output, options(1))?;
    let (footer, _, _) = crate::orc::footer(&mut File::open(output)?)?;
    assert_eq!(footer.calendar, Some(2)); // CalendarKind.PROLEPTIC_GREGORIAN
    Ok(())
}

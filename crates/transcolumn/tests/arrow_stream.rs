#![cfg(feature = "ipc")]

use std::{
    cell::Cell,
    fs::{self, File},
    path::Path,
    sync::{Arc, Weak},
    time::Duration,
};

use anyhow::Result;
use arrow_array::{
    BooleanArray, RecordBatch, RecordBatchIterator, RecordBatchWriter, StringArray, UInt64Array,
};
use arrow_ipc::{
    reader::FileReader,
    writer::{FileWriter, StreamWriter},
};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use transcolumn::arrow_stream::write_file;

#[test]
fn schema_only_and_sliced_batches_round_trip() -> Result<()> {
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("flag", DataType::Boolean, true),
            Field::new("city", DataType::Utf8, true).with_metadata([("lang", "ru")]),
        ],
        [("origin", "test")],
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(BooleanArray::from(vec![
                Some(false),
                None,
                Some(true),
                Some(false),
                Some(true),
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("before"),
                Some("Омск"),
                None,
                Some(""),
                Some("Осло"),
                Some("after"),
            ])),
        ],
    )?;
    let slices = vec![
        batch.slice(1, 3),
        RecordBatch::new_empty(schema.clone()),
        batch.slice(4, 1),
    ];
    for batches in [vec![], slices] {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.arrow");
        let source = RecordBatchIterator::new(batches.iter().cloned().map(Ok), schema.clone());
        write_file(source, &out, |file, declared| {
            assert_eq!(declared, schema);
            Ok(FileWriter::try_new(file, &declared)?)
        })?;
        let reader = FileReader::try_new(File::open(out)?, None)?;
        assert_eq!(reader.schema(), schema);
        assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, batches);
    }
    Ok(())
}

struct SlowWriter<'a> {
    inner: StreamWriter<File>,
    ready: &'a Cell<bool>,
}

impl RecordBatchWriter for SlowWriter<'_> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        std::thread::sleep(Duration::from_millis(1));
        self.inner.write(batch)?;
        self.ready.set(true);
        Ok(())
    }

    fn close(self) -> Result<(), ArrowError> {
        self.inner.close()
    }
}

fn stream_to_slow_writer(count: usize) -> Result<()> {
    const ROWS: usize = 16_384;
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out.arrows");
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
    let ready = Cell::new(false);
    let mut previous = Weak::new();
    let batches = (1..=count).map(|i| {
        assert!(ready.replace(false), "unexpected read of batch {i}");
        assert!(previous.upgrade().is_none(), "previous batch retained");
        let values = Arc::new(UInt64Array::from(vec![i as u64; ROWS]));
        previous = Arc::downgrade(&values);
        RecordBatch::try_new(schema.clone(), vec![values])
    });
    let source = RecordBatchIterator::new(batches, schema.clone());
    write_file(source, &out, |file, schema| {
        ready.set(true);
        Ok(SlowWriter {
            inner: StreamWriter::try_new(file, &schema)?,
            ready: &ready,
        })
    })?;
    assert!(ready.get());
    assert!(fs::metadata(out)?.len() >= (count * ROWS * 8) as u64);
    Ok(())
}

#[test]
fn slow_writer_limits_reads() -> Result<()> {
    stream_to_slow_writer(4)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "run each size in its own process with --ignored --exact --nocapture"]
fn peak_rss() -> Result<()> {
    let count = std::env::var("TRANSCOLUMN_BATCHES")?.parse()?;
    stream_to_slow_writer(count)?;
    let status = fs::read_to_string("/proc/self/status")?;
    let peak = status.lines().find(|s| s.starts_with("VmHWM:")).unwrap();
    println!("{count} batches, {peak}");
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    Open,
    Read,
    Schema,
    Write,
    Close,
    Publish,
}

struct FaultWriter<'a> {
    inner: FileWriter<File>,
    out: &'a Path,
    fault: Fault,
}

impl RecordBatchWriter for FaultWriter<'_> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        assert!(!self.out.try_exists()?);
        self.inner.write(batch)?;
        if self.fault == Fault::Write {
            return Err(std::io::Error::other("injected write error").into());
        }
        Ok(())
    }

    fn close(self) -> Result<(), ArrowError> {
        assert!(!self.out.try_exists()?);
        self.inner.close()?;
        match self.fault {
            Fault::Close => Err(std::io::Error::other("injected close error").into()),
            Fault::Publish => Ok(fs::write(self.out, b"concurrent file")?),
            _ => Ok(()),
        }
    }
}

fn open_input(input: &Path) -> Result<FileReader<File>> {
    Ok(FileReader::try_new(File::open(input)?, None)?)
}

#[test]
fn failures_clean_up_before_return_and_allow_retry() -> Result<()> {
    let original = include_bytes!("fixtures/nested.arrow");
    for (fault, message) in [
        (Fault::Open, "opening"),
        (Fault::Read, "reading Arrow batch 1"),
        (Fault::Schema, "schema"),
        (Fault::Write, "writing Arrow batch 0"),
        (Fault::Close, "closing"),
        (Fault::Publish, "publishing"),
    ] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.arrow");
        let out = dir.path().join("out.arrow");
        fs::write(&input, original)?;
        let reader = open_input(&input)?;
        let schema = reader.schema();
        let batches = reader.enumerate().map(|(i, batch)| match (i, fault) {
            (_, Fault::Open) => panic!("reader advanced before writer opened"),
            (1, Fault::Read) => Err(std::io::Error::other("injected read error").into()),
            (1, Fault::Schema) => Ok(RecordBatch::new_empty(Arc::new(Schema::empty()))),
            (1, Fault::Write) => panic!("reader advanced after write error"),
            _ => batch,
        });
        let source = RecordBatchIterator::new(batches, schema);
        let error = write_file(source, &out, |file, schema| {
            let inner = FileWriter::try_new(file, &schema)?;
            if fault == Fault::Open {
                anyhow::bail!("injected error after header");
            }
            Ok(FaultWriter {
                inner,
                out: &out,
                fault,
            })
        })
        .unwrap_err();
        assert!(error.to_string().contains(message), "{error:#}");
        if fault == Fault::Publish {
            assert_eq!(fs::read(&out)?, b"concurrent file");
            fs::remove_file(&out)?;
        }
        assert_eq!(fs::read(&input)?, original);
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        write_file(open_input(&input)?, &out, |file, schema| {
            Ok(FileWriter::try_new(file, &schema)?)
        })?;
        assert_eq!(
            open_input(&out)?.collect::<Result<Vec<_>, _>>()?,
            open_input(&input)?.collect::<Result<Vec<_>, _>>()?
        );
        assert_eq!(fs::read(&input)?, original);
    }
    Ok(())
}

#[test]
fn existing_file_and_directory_are_rejected_before_reading() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.arrow");
    let original = include_bytes!("fixtures/nested.arrow");
    fs::write(&input, original)?;
    for destination in [input.as_path(), dir.path()] {
        let result = write_file(
            open_input(&input)?,
            destination,
            |_, _| -> Result<FileWriter<File>> { panic!("writer opened for existing destination") },
        );
        assert!(result.is_err());
    }
    assert_eq!(fs::read(input)?, original);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[path = "arrow_stream/schema.rs"]
mod schema;

#[path = "arrow_stream/routing.rs"]
mod routing;

#[path = "arrow_stream/json_lines.rs"]
mod json_lines;

#[path = "arrow_stream/delimited.rs"]
mod delimited;

fn write_text_import(
    reader: impl arrow_array::RecordBatchReader,
    path: &Path,
    format: transcolumn::routing::Format,
) -> Result<()> {
    use parquet::arrow::ArrowWriter;
    use transcolumn::{arrow_stream::Target, routing::Format};
    match format {
        Format::Parquet => Target::Parquet.write_file(reader, path, |file, schema| {
            Ok(ArrowWriter::try_new(file, schema, None)?)
        }),
        Format::IpcFile => Target::IpcFile.write_file(reader, path, |file, schema| {
            Ok(FileWriter::try_new(file, &schema)?)
        }),
        _ => unreachable!(),
    }
}

fn invalid_text_schemas() -> impl Iterator<Item = Arc<Schema>> {
    let x = Field::new("x", DataType::Int64, true);
    [
        vec![x.clone(), x.clone()],
        vec![Field::new("x", DataType::Float64, true)],
        vec![Field::new("x", DataType::Binary, true)],
        vec![Field::new("x", DataType::List(Arc::new(x.clone())), true)],
        vec![Field::new("x", DataType::Decimal128(3, 4), true)],
        vec![Field::new("x", DataType::Decimal128(3, -1), true)],
        vec![x.with_metadata([("ARROW:extension:name", "opaque")])],
    ]
    .into_iter()
    .map(|fields| Arc::new(Schema::new(fields)))
}

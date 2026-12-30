use std::{
    fs::{self, File},
    path::Path,
    process::Command,
    sync::{Arc, Weak},
};

use anyhow::Result;
use arrow_array::{
    Array, BinaryArray, RecordBatch, RecordBatchIterator, RecordBatchReader, RecordBatchWriter,
    StringArray,
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::{Compression as Codec, Encoding},
    file::reader::{FileReader as _, SerializedFileReader},
};
use transcolumn::{
    Compression, arrow_stream::write_file, convert, open_ipc, open_parquet, write_ipc,
    write_parquet,
};

// The sink knows nothing about either file format, including for schema-only files.
struct Compare<'a>(&'a [RecordBatch]);

impl RecordBatchWriter for Compare<'_> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        let (expected, rest) = self.0.split_first().expect("unexpected extra batch");
        assert_eq!(batch, expected);
        self.0 = rest;
        Ok(())
    }

    fn close(self) -> Result<(), ArrowError> {
        assert!(self.0.is_empty(), "missing batches");
        Ok(())
    }
}

#[test]
fn readers_feed_an_independent_sink_in_file_order() -> Result<()> {
    let data = super::batch()?;
    let schema = data.schema();
    let batches = [data.clone(), data.slice(0, 0), data.slice(1, 2)];
    let groups = [data.slice(0, 8192), data.slice(8192, 3), data.slice(1, 2)];
    for empty in [false, true] {
        let dir = tempfile::tempdir()?;
        let ipc = dir.path().join("input.arrow");
        let parquet = dir.path().join("input.parquet");
        let mut arrow = FileWriter::try_new(File::create(&ipc)?, &schema)?;
        let mut pq = ArrowWriter::try_new(File::create(&parquet)?, schema.clone(), None)?;
        let input = if empty { &[][..] } else { &batches[..] };
        for batch in input {
            arrow.write(batch)?;
            pq.write(batch)?;
            pq.flush()?;
        }
        arrow.finish()?;
        pq.close()?;
        write_file(open_ipc(ipc)?, dir.path().join("ipc"), |_, declared| {
            assert_eq!(declared, schema);
            Ok(Compare(input))
        })?;
        write_file(
            open_parquet(parquet)?,
            dir.path().join("pq"),
            |_, declared| {
                assert_eq!(declared, schema);
                Ok(Compare(if empty { &[] } else { &groups }))
            },
        )?;
    }
    Ok(())
}

#[test]
fn readers_do_not_materialize_the_later_blocks() -> Result<()> {
    fn truncate_after_first(
        mut reader: impl RecordBatchReader,
        path: &Path,
        first: &RecordBatch,
    ) -> Result<()> {
        assert_eq!(reader.next().unwrap()?, *first);
        File::options().write(true).open(path)?.set_len(0)?;
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
        Ok(())
    }

    let dir = tempfile::tempdir()?;
    let ipc = dir.path().join("input.arrow");
    let parquet = dir.path().join("input.parquet");
    // The last block is larger than the file reader's read-ahead buffer.
    let last = super::batch()?;
    let first = last.slice(0, 1);
    let source = || RecordBatchIterator::new([Ok(first.clone()), Ok(last.clone())], last.schema());
    write_ipc(source(), &ipc)?;
    write_parquet(source(), &parquet)?;
    truncate_after_first(open_ipc(&ipc)?, &ipc, &first)?;
    truncate_after_first(open_parquet(&parquet)?, &parquet, &first)
}

fn values() -> Result<RecordBatch> {
    let schema = Schema::new_with_metadata(
        vec![
            Field::new("city", DataType::Utf8, true).with_metadata([("language", "ru")]),
            Field::new("payload", DataType::Binary, true),
        ],
        [("source", "external")],
    );
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("Москва"),
                None,
                Some(""),
                Some("a\0b"),
            ])),
            Arc::new(BinaryArray::from(vec![
                None,
                Some(&b""[..]),
                Some(b"\xff\0"),
                Some(b"abc"),
            ])),
        ],
    )?)
}

fn write_tables(dir: &Path, empty: bool) -> Result<()> {
    let data = values()?;
    let parts = if empty {
        &[][..]
    } else {
        &[(0, 1), (1, 0), (1, 3)][..]
    };
    let source = || {
        let data = &data;
        let mut previous: Option<Weak<dyn Array>> = None;
        let batches = parts.iter().map(move |&(start, rows)| {
            assert!(
                previous.as_ref().and_then(Weak::upgrade).is_none(),
                "previous batch retained"
            );
            let batch = data.slice(start, rows);
            previous = Some(Arc::downgrade(batch.column(0)));
            Ok(batch)
        });
        RecordBatchIterator::new(batches, data.schema())
    };
    write_ipc(source(), dir.join("out.arrow"))?;
    write_parquet(source(), dir.join("out.parquet"))
}

#[test]
fn parquet_recompression_does_not_decode_arrow_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("input.parquet");
    let output = dir.path().join("output.parquet");
    let data = values()?.project(&[0])?;
    let batches = RecordBatchIterator::new([Ok(data.clone())], data.schema());
    write_parquet(batches, &source)?;
    // Introduce invalid UTF-8 in the page body only. Recompression operates on
    // encoded pages and does not interpret or repair the column's values.
    let mut bytes = fs::read(&source)?;
    let text = "Москва".as_bytes();
    let index = bytes.windows(text.len()).position(|w| w == text).unwrap();
    bytes[index] = 0xff;
    fs::write(&source, bytes)?;
    assert!(open_parquet(&source)?.next().unwrap().is_err());
    convert(&source, &output, Compression::Snappy)?;
    let page = |path: &Path, codec| -> Result<_> {
        let reader = SerializedFileReader::new(File::open(path)?)?;
        assert_eq!(
            reader.metadata().row_group(0).column(0).compression(),
            codec
        );
        let mut pages = reader.get_row_group(0)?.get_column_page_reader(0)?;
        Ok(pages.get_next_page()?.unwrap().buffer().clone())
    };
    assert_eq!(
        page(&source, Codec::UNCOMPRESSED)?,
        page(&output, Codec::SNAPPY)?
    );
    Ok(())
}

#[test]
fn writers_accept_a_borrowing_source_and_release_each_batch() -> Result<()> {
    let data = values()?;
    for empty in [false, true] {
        let dir = tempfile::tempdir()?;
        write_tables(dir.path(), empty)?;
        let ipc = FileReader::try_new(File::open(dir.path().join("out.arrow"))?, None)?;
        assert_eq!(ipc.schema(), data.schema());
        let pq =
            ParquetRecordBatchReaderBuilder::try_new(File::open(dir.path().join("out.parquet"))?)?;
        assert_eq!(pq.schema(), &data.schema());
        let groups = pq.metadata().row_groups();
        if empty {
            assert_eq!(ipc.num_batches(), 0);
            assert!(groups.is_empty());
        } else {
            assert_eq!(
                ipc.collect::<Result<Vec<_>, _>>()?,
                [data.slice(0, 1), data.slice(1, 0), data.slice(1, 3)]
            );
            assert_eq!(
                groups.iter().map(|g| g.num_rows()).collect::<Vec<_>>(),
                [1, 3]
            );
            for group in groups {
                assert!(
                    group
                        .column(0)
                        .encodings()
                        .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
                );
            }
            let batch = pq.build()?.next().unwrap()?.with_schema(data.schema())?;
            assert_eq!(batch, data);
        }
    }
    Ok(())
}

#[test]
fn both_writers_reject_a_late_schema_change_without_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let data = values()?;
    let changed = data.project(&[1, 0])?.slice(0, 0);
    let source =
        || RecordBatchIterator::new([Ok(data.clone()), Ok(changed.clone())], data.schema());
    for result in [
        write_ipc(source(), dir.path().join("out.arrow")),
        write_parquet(source(), dir.path().join("out.parquet")),
    ] {
        let error = result.unwrap_err();
        assert!(error.to_string().contains("batch 1"), "{error:#}");
    }
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

#[test]
#[ignore = "requires python3, PyArrow and DuckDB"]
fn independent_python_readers() -> Result<()> {
    for empty in [false, true] {
        let dir = tempfile::tempdir()?;
        write_tables(dir.path(), empty)?;
        let status = Command::new("python3")
            .arg("-c")
            .arg(include_str!("endpoints.py"))
            .arg(if empty { "empty" } else { "data" })
            .current_dir(dir.path())
            .status()?;
        assert!(status.success());
    }
    Ok(())
}

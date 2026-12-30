#![cfg(all(feature = "ipc", feature = "lance"))]

use anyhow::Result;
use arrow_array::{
    BinaryArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, UInt8Array,
};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use std::{
    fs::{self, File},
    path::Path,
    sync::Arc,
};
use transcolumn::{lance::FILE, routing::Format};

// Generated independently by scripts/lance-table-check.py with pylance 15.
const MIXED: &[u8] = include_bytes!("fixtures/lance-table.lance");

fn expected(n: i32) -> Result<RecordBatch> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("raw", DataType::Binary, true),
        Field::new("missing", DataType::Int64, true),
        Field::new("tag", DataType::UInt8, false),
    ]);
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..n)),
            Arc::new(Float64Array::from_iter(
                (0..n).map(|i| (i % 6 != 0).then_some(-f64::from(i) * 0.125)),
            )),
            Arc::new(StringArray::from_iter((0..n).map(|i| match i % 3 {
                0 => None,
                1 => Some(String::new()),
                _ => Some(format!("Ж🌏{i}\0")),
            }))),
            Arc::new(BinaryArray::from_iter((0..n).map(|i| match i % 3 {
                0 => Some(vec![]),
                1 => None,
                _ => Some([&[255, 0][..], &i.to_le_bytes()].concat()),
            }))),
            Arc::new(Int64Array::new_null(n as usize)),
            Arc::new(UInt8Array::from(vec![254; n as usize])),
        ],
    )?)
}

fn verify(format: Format, path: &Path, expected: &RecordBatch) -> Result<()> {
    let reader = format.reader().unwrap()(path)?;
    assert_eq!(reader.schema(), expected.schema());
    let mut offset = 0;
    for batch in reader {
        let batch = batch?;
        assert_eq!(batch, expected.slice(offset, batch.num_rows()));
        offset += batch.num_rows();
    }
    assert_eq!(offset, expected.num_rows());
    Ok(())
}

fn convert(source: Format, target: Format, input: &Path, output: &Path) -> Result<()> {
    source
        .to(target)?
        .plan(input, Default::default())?
        .execute(output)?;
    Ok(())
}

#[test]
fn independent_pages_and_disjoint_chunk_boundaries() -> Result<()> {
    let root = tempfile::tempdir()?;
    let source = root.path().join("input");
    fs::write(&source, MIXED)?;
    let expected = expected(1025)?;
    verify(FILE, &source, &expected)?;
    for fmt in [Format::IpcFile, Format::Parquet] {
        let middle = root.path().join(fmt.to_string());
        let output = middle.with_extension("lance");
        convert(FILE, fmt, &source, &middle)?;
        verify(fmt, &middle, &expected)?;
        convert(fmt, FILE, &middle, &output)?;
        verify(FILE, &output, &expected)?;
        let before = fs::read(&output)?;
        assert!(convert(fmt, FILE, &middle, &output).is_err());
        assert_eq!(fs::read(&output)?, before);
    }
    assert_eq!(fs::read(&source)?, MIXED);
    Ok(())
}

#[test]
fn empty_and_sliced_batches_preserve_schema_and_row_order() -> Result<()> {
    for n in [0, 2049] {
        let root = tempfile::tempdir()?;
        let (input, output) = (root.path().join("input"), root.path().join("output"));
        let batch = expected(n)?;
        let mut writer = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
        writer.write(&batch.slice(0, 0))?;
        if n > 0 {
            writer.write(&batch.slice(0, 3))?;
            writer.write(&batch.slice(3, batch.num_rows() - 3))?;
        }
        writer.finish()?;
        convert(Format::IpcFile, FILE, &input, &output)?;
        verify(FILE, &output, &batch)?;
    }
    Ok(())
}

#[test]
fn reject_unsupported_inputs_at_planning_time() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("input");
    let conversion = FILE.to(Format::IpcFile)?;
    assert!(conversion.plan(root.path(), Default::default()).is_err());
    for cut in [0, 39, MIXED.len() - 1] {
        fs::write(&path, &MIXED[..cut])?;
        assert!(conversion.plan(&path, Default::default()).is_err());
    }
    for offset in [MIXED.len() - 6, MIXED.len() - 40, 0] {
        let mut bytes = MIXED.to_vec();
        bytes[offset..offset + 4].fill(0xff);
        fs::write(&path, &bytes)?;
        assert!(conversion.plan(&path, Default::default()).is_err());
    }
    let vector = DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 3);
    let schema = Schema::new(vec![Field::new("v", vector, false)]);
    FileWriter::try_new(File::create(&path)?, &schema)?.finish()?;
    assert!(
        Format::IpcFile
            .to(FILE)?
            .plan(&path, Default::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn malformed_last_page_leaves_no_output() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("input");
    let output = root.path().join("output");
    let data = StringArray::from_iter_values(std::iter::repeat_n("a", 1024).chain(["final"]));
    let batch = RecordBatch::try_from_iter([("s", Arc::new(data) as arrow_array::ArrayRef)])?;
    let mut writer = FileWriter::try_new(File::create(&path)?, &batch.schema())?;
    writer.write(&batch)?;
    writer.finish()?;
    convert(Format::IpcFile, FILE, &path, &output)?;
    let bytes = fs::read(&output)?;
    let pos = bytes.windows(5).position(|w| w == b"final").unwrap();
    // Final single-row mini-block: header, two offsets, UTF-8 payload.
    for index in [pos - 14, pos - 4, pos] {
        let mut broken = bytes.clone();
        broken[index] = 0xff;
        fs::write(&output, &broken)?;
        let mut reader = FILE.reader().unwrap()(&output)?;
        assert_eq!(reader.next().unwrap()?.num_rows(), 1024);
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
        for fmt in [Format::IpcFile, Format::Parquet] {
            let destination = root.path().join("result");
            assert!(convert(FILE, fmt, &output, &destination).is_err());
            assert!(!destination.exists());
            assert_eq!(fs::read(&output)?, broken);
        }
    }
    Ok(())
}

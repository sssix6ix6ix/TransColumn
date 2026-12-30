use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
    process::Command,
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    FixedSizeListArray, RecordBatch, RecordBatchIterator, RecordBatchReader, RecordBatchWriter,
    types::Int32Type,
};
use arrow_ipc::reader::FileReader;
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use transcolumn::{
    matrix::{ByteOrder, Layout, Order, Reader, Writer},
    open_ipc, write_ipc,
};

use super::{BITS, LIST};

fn layout(element: DataType, shape: [usize; 2]) -> Result<Layout> {
    Layout::try_new(element, shape, Order::RowMajor, ByteOrder::Little)
}

fn restore(reader: impl RecordBatchReader, expected: &Layout, bytes: &[u8]) -> Result<()> {
    let mut output = Vec::new();
    let mut writer = Writer::try_new(&mut output, reader.schema(), "embedding", None)?;
    assert_eq!(writer.layout(), expected);
    for batch in reader {
        writer.write(&batch?)?;
    }
    writer.close()?;
    assert_eq!(output, bytes);
    Ok(())
}

fn round_trips(directory: &Path) -> Result<()> {
    for shape in [[5, 3], [0, 3], [5, 0], [0, 0]] {
        let [rows, width] = shape;
        let layout = layout(DataType::Float32, shape)?;
        let bytes: Vec<_> = BITS
            .into_iter()
            .flatten()
            .cycle()
            .take(rows * width)
            .flat_map(u32::to_le_bytes)
            .collect();
        let reader = || Reader::try_new(&bytes[..], "embedding", layout.clone(), 2);
        let path = directory.join(format!("{rows}x{width}"));
        let ipc = path.with_extension("arrow");
        let parquet = path.with_extension("parquet");
        write_ipc(reader()?, &ipc)?;
        reader()?.write_parquet(&parquet)?;
        let lengths = open_ipc(&ipc)?
            .map(|b| b.map(|b| b.num_rows()))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(lengths, if rows == 0 { vec![] } else { vec![2, 2, 1] });
        restore(open_ipc(ipc)?, &layout, &bytes)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(parquet)?)?
            .with_batch_size(1)
            .build()?;
        restore(reader, &layout, &bytes)?;
    }
    Ok(())
}

#[test]
fn whole_rows_survive_ipc_and_parquet_with_different_batch_boundaries() -> Result<()> {
    round_trips(tempfile::tempdir()?.path())
}

#[test]
#[ignore = "requires python3, PyArrow and NumPy"]
fn independent_python_readers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    round_trips(dir.path())?;
    let status = Command::new("python3")
        .arg("-c")
        .arg(include_str!("matrix.py"))
        .current_dir(dir.path())
        .status()?;
    assert!(status.success());
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "run each size in its own process with --ignored --exact --nocapture"]
fn peak_rss() -> Result<()> {
    let batches = std::env::var("TRANSCOLUMN_BATCHES")?.parse::<usize>()?;
    let layout = layout(DataType::Float32, [batches.checked_mul(1024).unwrap(), 32])?;
    let bytes = layout.byte_range(0, layout.shape()[0])?.len();
    let source = std::io::repeat(42).take(bytes as u64);
    let reader = Reader::try_new(source, "embedding", layout, 1024)?;
    let mut sink = Writer::try_new(std::io::sink(), reader.schema(), "embedding", None)?;
    for batch in reader {
        sink.write(&batch?)?;
    }
    sink.close()?;
    let status = std::fs::read_to_string("/proc/self/status")?;
    let peak = status.lines().find(|s| s.starts_with("VmHWM:")).unwrap();
    println!("{batches} batches, {peak}");
    Ok(())
}

#[test]
fn explicit_row_count_reads_the_pyarrow_fixture_and_sliced_batches() -> Result<()> {
    let mut reader = FileReader::try_new(Cursor::new(LIST), None)?;
    let batch = reader.next().unwrap()?;
    assert!(Writer::try_new(Vec::new(), reader.schema(), "embedding", None).is_err());
    let mut output = Vec::new();
    let mut writer = Writer::try_new(&mut output, reader.schema(), "embedding", Some(1))?;
    assert_eq!(writer.layout(), &layout(DataType::Float32, [1, 3])?);
    writer.write(&batch.slice(0, 0))?;
    writer.write(&batch.slice(1, 1))?;
    writer.close()?;
    let expected: Vec<_> = BITS[1].into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(output, expected);
    Ok(())
}

#[test]
fn numeric_types_keep_exact_bytes_including_float_payloads_and_signed_zero() -> Result<()> {
    use DataType::*;
    let dir = tempfile::tempdir()?;
    for ty in [
        Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32, Float64,
    ] {
        let width = ty.primitive_width().unwrap();
        let mut bytes = vec![0; width];
        bytes.extend_from_slice(&i64::MIN.to_le_bytes()[8 - width..]);
        bytes.extend_from_slice(&[0xff; 8][..width]);
        bytes.extend_from_slice(&[0x7f; 8][..width]);
        let path = dir.path().join(ty.to_string());
        let layout = layout(ty, [2, 2])?;
        let reader = || Reader::try_new(&bytes[..], "embedding", layout.clone(), 1);
        write_ipc(reader()?, path.with_extension("arrow"))?;
        restore(open_ipc(path.with_extension("arrow"))?, &layout, &bytes)?;
        reader()?.write_parquet(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        restore(reader, &layout, &bytes)?;
    }
    Ok(())
}

#[test]
fn dimensions_offsets_and_order_are_checked_before_reading() -> Result<()> {
    use DataType::*;
    assert!(layout(Boolean, [0, 0]).is_err());
    assert!(layout(Date32, [1, 3]).is_err());
    assert!(layout(Int32, [0, i32::MAX as usize + 1]).is_err());
    assert!(layout(Float64, [usize::MAX / 8 + 1, 1]).is_err());
    assert!(Layout::try_new(Int32, [2, 3], Order::ColumnMajor, ByteOrder::Little).is_err());
    assert!(Layout::try_new(Int32, [2, 3], Order::RowMajor, ByteOrder::Big).is_err());
    let matrix = layout(Int32, [3, 2])?;
    assert_eq!(matrix.byte_range(1, 2)?, 8..24);
    assert!(matrix.byte_range(2, 2).is_err());
    assert!(matrix.byte_range(1, usize::MAX).is_err());
    assert!(Reader::try_new(&[][..], "v", matrix, 0).is_err());
    Ok(())
}

#[test]
fn partial_reads_consume_whole_rows_and_cannot_publish_a_shorter_matrix() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let out = directory.path().join("output.parquet");
    let mut bytes = &b"abcdef"[..];
    let matrix = layout(DataType::UInt8, [3, 2])?;
    let mut reader = Reader::try_new(&mut bytes, "v", matrix, 2)?;
    assert_eq!(reader.next().unwrap()?.num_rows(), 2);
    assert!(reader.write_parquet(&out).is_err());
    assert!(!out.exists());
    assert_eq!(bytes, b"ef");
    Ok(())
}

#[test]
fn malformed_payload_or_missing_last_batch_is_not_published() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("output");
    let matrix = layout(DataType::UInt8, [3, 2])?;
    let reader = |n| Reader::try_new(&b"abcdef!"[..n], "v", matrix.clone(), 2);
    for size in [5, 7] {
        assert!(write_ipc(reader(size)?, &out).is_err());
        assert!(reader(size)?.write_parquet(&out).is_err());
        assert!(!out.exists());
    }

    let mut source = reader(6)?;
    let schema = source.schema();
    let first = source.next().unwrap()?;
    let short = RecordBatchIterator::new([Ok(first)].into_iter(), schema);
    let error = transcolumn::arrow_stream::write_file(short, &out, |file, schema| {
        Writer::try_new(file, schema, "v", None)
    })
    .unwrap_err();
    assert!(format!("{error:#}").contains("expected 3 matrix rows"));
    assert!(!out.exists());

    std::fs::write(&out, b"existing")?;
    assert!(reader(6)?.write_parquet(&out).is_err());
    assert_eq!(std::fs::read(out)?, b"existing");
    Ok(())
}

#[test]
fn only_an_unambiguous_named_column_is_exported() -> Result<()> {
    let matrix = layout(DataType::UInt8, [1, 2])?;
    let first = Reader::try_new(&b"NO"[..], "other", matrix.clone(), 1)?
        .next()
        .unwrap()?;
    let last = Reader::try_new(&b"OK"[..], "chosen", matrix, 1)?
        .next()
        .unwrap()?;
    let fields = [
        first.schema().field(0).clone(),
        last.schema().field(0).clone(),
    ];
    let schema = Arc::new(Schema::new(fields.to_vec()));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![first.column(0).clone(), last.column(0).clone()],
    )?;
    assert!(Writer::try_new(Vec::new(), schema.clone(), "absent", None).is_err());
    let duplicate = Arc::new(Schema::new(vec![fields[1].clone(), fields[1].clone()]));
    assert!(Writer::try_new(Vec::new(), duplicate, "chosen", None).is_err());
    assert!(Writer::try_new(Vec::new(), schema.clone(), "chosen", Some(2)).is_err());
    let mut bytes = Vec::new();
    let mut writer = Writer::try_new(&mut bytes, schema, "chosen", None)?;
    writer.write(&batch)?;
    writer.close()?;
    assert_eq!(bytes, b"OK");
    Ok(())
}

#[test]
fn missing_width_invalid_metadata_or_extension_cannot_supply_the_layout() {
    let list = DataType::FixedSizeList(Arc::new(Field::new_list_field(DataType::UInt16, true)), 2);
    let field = Field::new("v", list, true);
    for invalid in [
        Field::new("v", DataType::UInt16, false),
        Field::new("v", DataType::new_list(DataType::UInt16, false), false),
        field
            .clone()
            .with_metadata([("transcolumn.matrix.order", "F")]),
        field
            .clone()
            .with_metadata([("transcolumn.matrix.byte_order", "big")]),
        field
            .clone()
            .with_metadata([("transcolumn.matrix.rows", "-1")]),
        field.with_metadata([("ARROW:extension:name", "opaque")]),
    ] {
        let schema = Arc::new(Schema::new(vec![invalid]));
        assert!(Writer::try_new(Vec::new(), schema, "v", Some(2)).is_err());
    }
}

#[test]
fn null_rows_and_null_elements_are_not_replaced_by_zeros() -> Result<()> {
    for (row, message) in [
        (None, "NULL matrix row"),
        (Some([None]), "NULL matrix element"),
    ] {
        let values =
            FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>([Some([Some(1)]), row], 1);
        let batch = RecordBatch::try_from_iter([("v", Arc::new(values) as _)])?;
        let mut bytes = Vec::new();
        let mut writer = Writer::try_new(&mut bytes, batch.schema(), "v", Some(2))?;
        let error = writer.write(&batch).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        assert!(bytes.is_empty());
    }
    Ok(())
}

#[test]
fn schema_changes_and_extra_rows_are_rejected_even_at_zero_width() -> Result<()> {
    let batch = |ty| -> Result<_> {
        let mut reader = Reader::try_new(&[][..], "v", layout(ty, [1, 0])?, 1)?;
        Ok(reader.next().unwrap()?)
    };
    let first = batch(DataType::UInt16)?;
    let mut writer = Writer::try_new(Vec::new(), first.schema(), "v", None)?;
    writer.write(&first)?;
    assert!(writer.write(&batch(DataType::Int16)?).is_err());
    assert!(writer.write(&first).is_err());
    Ok(())
}

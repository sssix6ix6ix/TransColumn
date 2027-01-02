#![cfg(feature = "ipc")]

use std::{
    fs::{self, File},
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{ArrayRef, Decimal128Array, Int32Array, RecordBatch, StringArray};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Field, Schema};
use parquet::file::reader::{FileReader as _, SerializedFileReader};
use transcolumn::{ipc_to_parquet, parquet_to_ipc};

#[path = "ipc/endpoints.rs"]
mod endpoints;

fn batch() -> Result<RecordBatch> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("city", DataType::Utf8, true),
    ]);
    let cities = StringArray::from_iter((0..8195).map(|i| match i % 3 {
        0 => Some("Москва"),
        1 => None,
        _ => Some(""),
    }));
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8195)),
            Arc::new(cities),
        ],
    )?)
}

#[test]
fn multiple_groups_split_into_ordered_batches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source.arrow");
    let parquet = dir.path().join("out.parquet");
    let output = dir.path().join("out.arrow");
    let data = batch()?;
    let mut writer = FileWriter::try_new(File::create(&input)?, &data.schema())?;
    writer.write(&data)?;
    writer.write(&data.slice(0, 0))?;
    writer.write(&data.slice(5, 2))?;
    writer.finish()?;

    ipc_to_parquet(&input, &parquet)?;
    let file = SerializedFileReader::new(File::open(&parquet)?)?;
    assert_eq!(file.num_row_groups(), 2);
    assert_eq!(file.metadata().row_group(0).num_rows(), 8195);
    assert_eq!(file.metadata().row_group(1).num_rows(), 2);
    parquet_to_ipc(&parquet, &output)?;
    let reader = FileReader::try_new(File::open(&output)?, None)?;
    assert_eq!(reader.schema(), data.schema());
    assert_eq!(
        reader.collect::<Result<Vec<_>, _>>()?,
        [data.slice(0, 8192), data.slice(8192, 3), data.slice(5, 2),]
    );

    let saved = fs::read(&output)?;
    assert!(parquet_to_ipc(&parquet, &output).is_err());
    assert_eq!(fs::read(&output)?, saved);
    assert!(ipc_to_parquet(&input, &parquet).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 3);
    Ok(())
}

fn two_batches() -> Result<(Vec<u8>, usize)> {
    let data = batch()?;
    let mut writer = FileWriter::try_new(Vec::new(), &data.schema())?;
    writer.write(&data)?;
    let second = writer.get_ref().len();
    writer.write(&data)?;
    Ok((writer.into_inner()?, second))
}

fn assert_ipc_error(bytes: Vec<u8>, message: &str) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source.arrow");
    let output = dir.path().join("out.parquet");
    fs::write(&input, bytes)?;
    let error = ipc_to_parquet(input, &output).unwrap_err();
    assert!(error.to_string().contains(message), "{error:#}");
    assert!(!output.exists());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn invalid_decimal_after_a_valid_group_is_not_truncated_or_published() -> Result<()> {
    // The physical Parquet writer would otherwise narrow 2^32 + 1 to 1.
    for (p, invalid) in [
        (2, (1i128 << 32) + 1),
        (12, 1 - (1i128 << 64)),
        (38, 10i128.pow(38)),
    ] {
        let batch = |coefficient| -> Result<_> {
            let column = Decimal128Array::from(vec![Some(coefficient), None])
                .with_precision_and_scale(p, 0)?;
            Ok(RecordBatch::try_from_iter([(
                "amount",
                Arc::new(column) as ArrayRef,
            )])?)
        };
        let first = batch(-1)?;
        let mut writer = FileWriter::try_new(Vec::new(), &first.schema())?;
        writer.write(&first)?;
        writer.write(&batch(invalid)?)?;
        assert_ipc_error(writer.into_inner()?, "amount")?;
    }
    Ok(())
}

#[test]
fn decimal_outside_parquet_precision_is_not_published_as_ipc() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("invalid.parquet");
    let output = dir.path().join("output.arrow");
    // 1000 fits the physical INT32 but violates DECIMAL(3, 0).
    let values = Decimal128Array::from(vec![1000]).with_precision_and_scale(3, 0)?;
    let batch = RecordBatch::try_from_iter([("price", Arc::new(values) as ArrayRef)])?;
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(File::create(&input)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    let err = parquet_to_ipc(input, &output).unwrap_err();
    assert!(err.to_string().contains("price"), "{err:#}");
    assert!(!output.exists());
    Ok(())
}

#[test]
fn broken_second_batch_does_not_publish_first_group() -> Result<()> {
    let (mut bytes, second) = two_batches()?;
    // Corrupt the second message, leaving the schema and footer index intact.
    bytes[second..second + 16].fill(0);
    assert_ipc_error(bytes, "IPC batch 1")
}

#[test]
fn ipc_block_cannot_extend_into_the_footer() -> Result<()> {
    let (mut bytes, _) = two_batches()?;
    let trailer = bytes.len() - 10;
    let size = arrow_ipc::reader::read_footer_length(bytes[trailer..].try_into()?)?;
    let index = &mut bytes[trailer - size..trailer];
    let footer = arrow_ipc::root_as_footer(index).unwrap();
    let block = footer.recordBatches().unwrap().get(0);
    let pos = index
        .windows(block.0.len())
        .position(|w| w == block.0)
        .unwrap();
    // The first eight bytes of an IPC block are its little-endian offset.
    index[pos..pos + 8].copy_from_slice(&((trailer - size) as i64).to_le_bytes());
    assert_ipc_error(bytes, "invalid IPC block range")
}

#[test]
fn invalid_inputs_do_not_publish_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("broken");
    let output = dir.path().join("out");
    fs::write(&input, b"ARROW1\0\0\xff\xff\xff\x7fARROW1")?;
    assert!(ipc_to_parquet(&input, &output).is_err());
    assert!(parquet_to_ipc(&input, &output).is_err());
    assert!(!output.exists());

    let unsupported = Schema::new(vec![Field::new_list(
        "items",
        Field::new("item", DataType::Int32, true),
        true,
    )]);
    FileWriter::try_new(File::create(&input)?, &unsupported)?.finish()?;
    assert!(ipc_to_parquet(input, &output).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn utf8_dispatch_is_per_column_and_keeps_null_bytes_out_of_parquet() -> Result<()> {
    use parquet::basic::Encoding;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("text.arrow");
    let parquet = dir.path().join("text.parquet");
    let output = dir.path().join("roundtrip.arrow");
    let data = StringArray::from(vec!["A", "hidden-null-range", "", "東京"]);
    let reserved = StringArray::new(
        data.offsets().clone(),
        data.values().clone(),
        Some(vec![true, false, true, true].into()),
    );
    let normal = StringArray::from(vec![Some("A"), None, Some(""), Some("東京")]);
    let batch = RecordBatch::try_from_iter([
        ("direct", Arc::new(normal) as arrow_array::ArrayRef),
        ("fallback", Arc::new(reserved) as arrow_array::ArrayRef),
    ])?;
    let mut writer = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
    writer.write(&batch)?;
    writer.finish()?;
    ipc_to_parquet(&input, &parquet)?;
    let file = SerializedFileReader::new(File::open(&parquet)?)?;
    let group = file.metadata().row_group(0);
    let delta = Encoding::DELTA_LENGTH_BYTE_ARRAY;
    assert!(group.column(0).encodings().any(|e| e == delta));
    assert!(!group.column(1).encodings().any(|e| e == delta));
    let hidden = b"hidden-null-range";
    assert!(
        !fs::read(&parquet)?
            .windows(hidden.len())
            .any(|w| w == hidden)
    );
    parquet_to_ipc(&parquet, &output)?;
    let reader = FileReader::try_new(File::open(&output)?, None)?;
    assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, [batch]);
    Ok(())
}

#[path = "ipc/dictionary.rs"]
mod dictionary;

use std::{
    fs::{self, File},
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    Array, ArrayRef, BinaryArray, DictionaryArray, Int8Array, RecordBatch, RecordBatchIterator,
    StringArray, UInt64Array,
    cast::AsArray,
    types::{Int8Type, UInt64Type},
};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    arrow::ArrowWriter,
    basic::Encoding,
    column::page::Page,
    encodings::rle::RleDecoder,
    file::reader::{FileReader as _, SerializedFileReader},
};
use transcolumn::{
    arrow_stream::Target,
    ipc_to_parquet, open_ipc, open_parquet, parquet_to_ipc,
    routing::{Format, Options, Route},
    write_parquet,
};

fn strings(keys: Vec<Option<i8>>, values: StringArray) -> Result<RecordBatch> {
    let column = DictionaryArray::<Int8Type>::try_new(Int8Array::from(keys), Arc::new(values))?;
    Ok(RecordBatch::try_from_iter_with_nullable([(
        "city",
        Arc::new(column) as ArrayRef,
        true,
    )])?)
}

#[test]
fn sliced_values_and_keys_keep_page_order_and_unused_entries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("slice.parquet");
    let labels = StringArray::from(vec!["before", "x", "", "unused", "y", "after"]);
    let batch = strings(
        vec![Some(2), Some(3), None, Some(1), Some(0), Some(2)],
        labels.slice(1, 4),
    )?;
    let slice = batch.slice(1, 4);
    let source = RecordBatchIterator::new([Ok(slice.clone())].into_iter(), slice.schema());
    write_parquet(source, &path)?;

    let reader = SerializedFileReader::new(File::open(&path)?)?;
    let mut pages = reader.get_row_group(0)?.get_column_page_reader(0)?;
    let Some(Page::DictionaryPage {
        buf,
        num_values: 4,
        encoding: Encoding::PLAIN,
        ..
    }) = pages.get_next_page()?
    else {
        panic!("missing PLAIN dictionary");
    };
    assert_eq!(&buf[..], b"\x01\0\0\0x\0\0\0\0\x06\0\0\0unused\x01\0\0\0y");
    let Some(Page::DataPage {
        buf,
        num_values: 4,
        encoding: Encoding::RLE_DICTIONARY,
        ..
    }) = pages.get_next_page()?
    else {
        panic!("missing dictionary codes");
    };
    let width_at = 4 + u32::from_le_bytes(buf[..4].try_into()?) as usize;
    assert_eq!(buf[width_at], 2);
    let mut decoder = RleDecoder::new(buf[width_at]);
    decoder.set_data(buf.slice(width_at + 1..))?;
    let mut codes = [0u32; 3];
    assert_eq!(decoder.get_batch(&mut codes)?, 3);
    assert_eq!(codes, [3, 1, 0]);
    assert!(pages.get_next_page()?.is_none());
    assert_eq!(open_parquet(path)?.next().unwrap()?, slice);
    Ok(())
}

#[test]
fn multiple_groups_keep_binary_and_text_codes_alongside_ordinary_utf8() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source.arrow");
    let output = dir.path().join("out.parquet");
    let restored = dir.path().join("back.arrow");
    let binary = DictionaryArray::<UInt64Type>::try_new(
        UInt64Array::from(vec![2, 1, 2, 0]),
        Arc::new(BinaryArray::from(vec![b"".as_slice(), b"\xff", b"data"])),
    )?;
    let strings = strings(
        vec![Some(2), None, Some(1), Some(2)],
        StringArray::from(vec!["unused", "", "north"]),
    )?;
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("city", strings.column(0).clone(), true),
        ("bytes", Arc::new(binary) as ArrayRef, false),
        (
            "label",
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef,
            false,
        ),
    ])?;
    let mut writer = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
    writer.write(&batch)?;
    writer.write(&batch.slice(0, 0))?;
    writer.write(&batch)?;
    writer.finish()?;
    let plan = Format::IpcFile
        .to(Format::Parquet)?
        .plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::ParquetDictionary);
    plan.execute(&output)?;
    let reader = SerializedFileReader::new(File::open(&output)?)?;
    assert_eq!(reader.num_row_groups(), 2);
    for i in 0..2 {
        let group = reader.metadata().row_group(i);
        for column in &group.columns()[..2] {
            assert!(column.dictionary_page_offset().is_some());
            assert!(column.encodings().any(|e| e == Encoding::RLE_DICTIONARY));
        }
        assert!(
            group
                .column(2)
                .encodings()
                .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
        );
    }
    parquet_to_ipc(output, &restored)?;
    let read = open_ipc(restored)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(read, [batch.clone(), batch]);
    assert_eq!(
        read[1]["city"].as_dictionary::<Int8Type>().keys().value(0),
        2
    );
    Ok(())
}

#[test]
fn all_null_indices_can_use_an_empty_dictionary_across_pages() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("nulls.parquet");
    let batch = strings(vec![None; 25_000], StringArray::new_null(0))?;
    let schema = batch.schema();
    write_parquet(
        RecordBatchIterator::new([Ok(batch)].into_iter(), schema),
        &path,
    )?;
    // parquet-rs can supply an unused empty value when reconstructing
    // all-NULL batches. Check the exact cardinality on the wire.
    let reader = SerializedFileReader::new(File::open(&path)?)?;
    let mut pages = reader.get_row_group(0)?.get_column_page_reader(0)?;
    assert!(matches!(
        pages.get_next_page()?,
        Some(Page::DictionaryPage { num_values: 0, .. })
    ));
    assert_eq!(pages.count(), 2);
    let mut rows = 0;
    for result in open_parquet(&path)? {
        let batch = result?;
        let dictionary = batch["city"].as_dictionary::<Int8Type>();
        assert_eq!(dictionary.keys().null_count(), batch.num_rows());
        rows += batch.num_rows();
    }
    assert_eq!(rows, 25_000);
    Ok(())
}

#[test]
fn check_schema_rejects_ordered_and_unsupported_dictionaries() {
    use DataType::*;
    for (key, value, ordered) in [
        (Int8, Utf8, true),
        (Int32, LargeBinary, false),
        (Int32, Int32, false),
        (Float64, Binary, false),
    ] {
        let field = Field::new("bad", Dictionary(Box::new(key), Box::new(value)), true)
            .with_dict_is_ordered(ordered);
        let err = Target::Parquet
            .check_schema(&Schema::new(vec![field]))
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("unordered Utf8 or Binary dictionary")
        );
    }
}

#[test]
fn invalid_entries_and_excess_cardinality_are_rejected() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out.parquet");
    for (values, reason) in [
        (
            StringArray::from(vec![Some("ok"), None]),
            "NULL dictionary entry",
        ),
        (
            StringArray::from(vec!["a", "a", "b"]),
            "duplicate dictionary entry",
        ),
        (
            StringArray::from_iter_values((0..128).map(|i| i.to_string())),
            "dictionary too large",
        ),
    ] {
        let batch = strings(vec![Some(0)], values)?;
        let schema = batch.schema();
        let source = RecordBatchIterator::new([Ok(batch)].into_iter(), schema);
        let error = write_parquet(source, &out).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(reason) && message.contains("city"),
            "{message}"
        );
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn corrupt_late_indices_never_publish_or_replace_a_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("bad.arrow");
    let out = dir.path().join("out.parquet");
    let batch = strings(
        vec![Some(2), Some(3), Some(1), Some(3), Some(2), Some(1)],
        StringArray::from(vec!["a", "b", "c", "d"]),
    )?;
    let mut writer = FileWriter::try_new(Vec::new(), &batch.schema())?;
    writer.write(&batch)?;
    writer.write(&batch)?;
    let mut bytes = writer.into_inner()?;
    let pos = bytes
        .windows(6)
        .rposition(|s| s == [2, 3, 1, 3, 2, 1])
        .unwrap();
    for code in [255, 4] {
        bytes[pos] = code;
        fs::write(&input, &bytes)?;
        let error = ipc_to_parquet(&input, &out).unwrap_err();
        assert!(format!("{error:#}").contains("batch 1"), "{error:#}");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    fs::write(&out, b"saved")?;
    assert!(ipc_to_parquet(&input, &out).is_err());
    assert_eq!(fs::read(&out)?, b"saved");
    Ok(())
}

#[test]
fn external_groups_with_replaced_dictionaries_cannot_be_one_ipc_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("groups.parquet");
    let output = dir.path().join("out.arrow");
    let batch = |s| strings(vec![Some(0)], StringArray::from(vec![s]));
    let first = batch("red")?;
    let mut writer = ArrowWriter::try_new(File::create(&input)?, first.schema(), None)?;
    writer.write(&first)?;
    writer.flush()?;
    writer.write(&batch("blue")?)?;
    writer.close()?;
    let error = parquet_to_ipc(&input, &output).unwrap_err();
    assert!(
        format!("{error:#}").contains("replacement dictionary"),
        "{error:#}"
    );
    assert!(!output.exists());
    Ok(())
}

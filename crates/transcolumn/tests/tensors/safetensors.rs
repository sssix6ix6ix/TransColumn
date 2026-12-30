use std::{
    fs::{self, File},
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    FixedSizeListArray, Int32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    types::Int32Type,
};
use arrow_ipc::reader::FileReader;
use parquet::arrow::ArrowWriter;
use serde_json::json;
use transcolumn::{
    open_ipc,
    safetensors::{from_ipc, from_parquet, open, write},
    write_ipc,
};

use super::{LIST, SAFE, safe_payload};

fn container(header: &str, data: &[u8]) -> Vec<u8> {
    [
        &(header.len() as u64).to_le_bytes()[..],
        header.as_bytes(),
        data,
    ]
    .concat()
}

fn check_output(
    path: &Path,
    tensor: &str,
    dtype: &str,
    shape: [usize; 2],
    expected: &[u8],
) -> Result<()> {
    let bytes = fs::read(path)?;
    let len = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    assert_eq!(len % 8, 0);
    let (header, data) = bytes[8..].split_at(len);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(header)?,
        json!({(tensor): {"dtype":dtype, "shape":shape, "data_offsets":[0,expected.len()]}})
    );
    assert_eq!(data, expected);
    Ok(())
}

fn export_both(ipc: &Path, parquet: &Path, tensor: &str, column: &str) -> Result<[PathBuf; 2]> {
    let one = ipc.with_extension("safetensors");
    let two = parquet.with_extension("safetensors");
    from_ipc(ipc, &one, tensor, column)?;
    from_parquet(parquet, &two, tensor, column, 2)?;
    Ok([one, two])
}

fn round_trip(bytes: &[u8], dtype: &str, shape: [usize; 2], expected: &[u8]) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("source");
    let ipc = dir.path().join("ipc");
    let parquet = dir.path().join("parquet");
    fs::write(&source, bytes)?;
    let reader = || open(&source, "embedding", "values", 1);
    write_ipc(reader()?, &ipc)?;
    reader()?.write_parquet(&parquet)?;
    assert_eq!(open_ipc(&ipc)?.count(), shape[0]);
    let name = "layer.\"вес\"";
    for dest in export_both(&ipc, &parquet, name, "values")? {
        check_output(&dest, name, dtype, shape, expected)?;
        assert_eq!(
            open(&dest, name, "value", 2)?.schema().field(0).name(),
            "value"
        );
    }
    assert_eq!(fs::read(source)?, bytes);
    Ok(())
}

#[test]
fn only_named_tensor_round_trips_with_original_float_bits() -> Result<()> {
    round_trip(SAFE, "F32", [2, 3], safe_payload(SAFE)?)
}

#[test]
fn every_numeric_dtype_keeps_its_width_sign_and_payload() -> Result<()> {
    for (dtype, size) in [
        ("U8", 1),
        ("I8", 1),
        ("U16", 2),
        ("I16", 2),
        ("F16", 2),
        ("U32", 4),
        ("I32", 4),
        ("F32", 4),
        ("U64", 8),
        ("I64", 8),
        ("F64", 8),
    ] {
        let payload: Vec<_> = [0x80, 0xff, 0, 0x7f]
            .into_iter()
            .cycle()
            .take(size * 6)
            .collect();
        let header =
            json!({"embedding":{"dtype":dtype,"shape":[3,2],"data_offsets":[0,payload.len()]}});
        round_trip(
            &container(&header.to_string(), &payload),
            dtype,
            [3, 2],
            &payload,
        )?;
    }
    Ok(())
}

#[test]
fn empty_axes_and_unsorted_neighbors_do_not_change_the_selected_range() -> Result<()> {
    for shape in [[0, 3], [3, 0], [0, 0], [3, 2]] {
        let selected = &b"abcdef"[..shape[0] * shape[1]];
        let end = 2 + selected.len();
        let header = json!({
            "__metadata__":{"comment":"source"},
            "after":{"dtype":"BOOL","shape":[],"data_offsets":[end,end+1]},
            "before":{"dtype":"BF16","shape":[1,1,1],"data_offsets":[0,2]},
            "embedding":{"dtype":"U8","shape":shape,"data_offsets":[2,end]},
            "empty":{"dtype":"F4","shape":[0],"data_offsets":[2,2]},
        });
        let data = [&[42, 42][..], selected, &[1]].concat();
        round_trip(
            &container(&header.to_string(), &data),
            "U8",
            shape,
            selected,
        )?;
    }
    Ok(())
}

#[test]
fn external_tables_supply_the_row_count_and_allow_column_selection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let ipc = dir.path().join("ipc");
    let parquet = dir.path().join("parquet");
    let batch = FileReader::try_new(Cursor::new(LIST), None)?
        .next()
        .unwrap()?;
    let batch = RecordBatch::try_from_iter([
        (
            "other",
            Arc::new(Int32Array::from(vec![None, Some(4)])) as _,
        ),
        ("chosen", batch.column(0).clone()),
    ])?;
    let batches = [batch.slice(0, 1), batch.slice(1, 0), batch.slice(1, 1)];
    let mut writer = ArrowWriter::try_new(File::create(&parquet)?, batch.schema(), None)?;
    for batch in &batches {
        writer.write(batch)?;
        writer.flush()?;
    }
    writer.close()?;
    let source = RecordBatchIterator::new(batches.into_iter().map(Ok), batch.schema());
    write_ipc(source, &ipc)?;
    for dest in export_both(&ipc, &parquet, "tensor", "chosen")? {
        check_output(&dest, "tensor", "F32", [2, 3], safe_payload(SAFE)?)?;
    }
    let out = dir.path().join("invalid");
    for column in ["other", "absent", ""] {
        assert!(from_ipc(&ipc, &out, "x", column).is_err());
        assert!(from_parquet(&parquet, &out, "x", column, 1).is_err());
        assert!(!out.exists());
    }
    assert!(from_parquet(&parquet, &out, "x", "chosen", 0).is_err());
    assert!(!out.exists());
    Ok(())
}

#[test]
fn bad_header_or_range_is_rejected_before_reading_any_batch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let reject = |bytes: &[u8]| -> Result<()> {
        fs::write(&input, bytes)?;
        assert!(
            open(&input, "x", "values", 1).is_err(),
            "accepted {bytes:?}"
        );
        assert_eq!(fs::read(&input)?, bytes);
        Ok(())
    };
    let valid = r#"{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]}"#;
    for header in [
        format!(r#"{{"x":{valid},"\u0078":{valid}}}"#),
        format!(r#"{{"x":{valid}}} garbage"#),
        format!(r#"{{"x":{valid},"__metadata__":{{"key":3}}}}"#),
        format!(r#"{{"x":{valid},"__metadata__":{{}},"__metadata__":{{}}}}"#),
    ] {
        reject(&container(&header, b"ab"))?;
    }
    for header in [
        format!(r#"{{"x":{valid},"bad":{{"dtype":"I8","shape":[3],"data_offsets":[1,4]}}}}"#),
        format!(r#"{{"x":{valid},"bad":{{"dtype":"U8","shape":[1],"data_offsets":[3,4]}}}}"#),
        format!(r#"{{"x":{valid},"bad":{{"dtype":"F32","shape":[1],"data_offsets":[2,4]}}}}"#),
        format!(r#"{{"x":{valid},"bad":{{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}}}"#),
        format!(r#"{{"x":{valid},"bad":{{"dtype":"F4","shape":[3],"data_offsets":[2,4]}}}}"#),
        format!(r#"{{"x":{valid},"bad":{{"dtype":"unknown","shape":[2],"data_offsets":[2,4]}}}}"#),
        format!(r#"{{"x":{valid}}}"#),
    ] {
        reject(&container(&header, b"abcd"))?;
    }
    for descriptor in [
        r#"{"dtype":"I8","dtype":"U8","shape":[2,2],"data_offsets":[0,4]}"#,
        r#"{"dtype":"I8","shape":[4],"data_offsets":[0,4]}"#,
        r#"{"dtype":"I8","shape":[1,2,2],"data_offsets":[0,4]}"#,
        r#"{"dtype":"BOOL","shape":[2,2],"data_offsets":[0,4]}"#,
        r#"{"dtype":"BF16","shape":[2,1],"data_offsets":[0,4]}"#,
        r#"{"dtype":"U32","shape":[2,2],"data_offsets":[0,4]}"#,
        r#"{"dtype":"U8","shape":[2,2],"data_offsets":[0,18446744073709551615]}"#,
        r#"{"dtype":"U8","shape":[9223372036854775810,2],"data_offsets":[0,4]}"#,
        r#"{"dtype":"U8","shape":[2,2],"data_offsets":[-1,3]}"#,
        r#"{"dtype":"U8","shape":[2,2],"data_offsets":[4,0]}"#,
    ] {
        reject(&container(&format!(r#"{{"x":{descriptor}}}"#), b"abcd"))?;
    }
    reject(&container(
        r#"{"x":{"dtype":"U8","shape":[0,2147483648],"data_offsets":[0,0]}}"#,
        b"",
    ))?;
    let good = container(&format!(r#"{{"x":{valid}}}"#), b"ab");
    for end in 0..good.len() {
        reject(&good[..end])?;
    }
    reject(&u64::MAX.to_le_bytes())?;
    Ok(())
}

#[test]
fn invalid_names_and_existing_paths_cannot_publish_or_clobber_a_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let out = dir.path().join("output");
    fs::write(&input, SAFE)?;
    let reader = || open(&input, "embedding", "v", 1);
    for name in ["", "__metadata__"] {
        assert!(open(&input, name, "v", 1).is_err());
        assert!(write(reader()?, &out, name, "v", None).is_err());
    }
    assert!(open(&input, "missing", "v", 1).is_err());
    assert!(open(&input, "embedding", "", 1).is_err());
    assert!(open(&input, "embedding", "v", 0).is_err());
    assert!(write(reader()?, &out, "x", "v", Some(1)).is_err());
    assert!(!out.exists());
    for existing in [input.as_path(), dir.path()] {
        assert!(write(reader()?, existing, "x", "v", None).is_err());
        assert!(write_ipc(reader()?, existing).is_err());
        assert!(reader()?.write_parquet(existing).is_err());
    }
    assert_eq!(fs::read(input)?, SAFE);
    Ok(())
}

#[test]
fn late_nulls_and_wrong_declared_count_discard_the_staged_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out");
    let valid = Some([Some(1), Some(2)]);
    for (last, rows, message) in [
        (None, 3, "NULL matrix row"),
        (Some([Some(1), None]), 3, "NULL matrix element"),
        (valid, 4, "expected 4 matrix rows, got 3"),
    ] {
        let data = [valid, valid, last];
        let values = FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(data, 2);
        let batch = RecordBatch::try_from_iter([("v", Arc::new(values) as _)])?;
        let batches = (0..3).map(|i| Ok(batch.slice(i, 1)));
        let source = RecordBatchIterator::new(batches, batch.schema());
        let error = write(source, &out, "x", "v", Some(rows)).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
        assert_eq!(dir.path().read_dir()?.count(), 0);
    }
    Ok(())
}

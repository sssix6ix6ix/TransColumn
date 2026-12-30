use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Result;
use arrow_array::{
    FixedSizeListArray, RecordBatch, RecordBatchIterator, RecordBatchReader, RecordBatchWriter,
    types::Int32Type,
};
use serde_json::{Value, json};
use transcolumn::{
    matrix, open_ipc, write_ipc,
    zarr::table::{from_ipc, from_parquet, open, to_ipc, to_parquet, write},
};

fn metadata(zstd: bool) -> Value {
    let mut meta = json!({
        "zarr_format": 3, "node_type": "array", "shape": [5, 3], "data_type": "int16",
        "chunk_grid": {"name":"regular", "configuration":{"chunk_shape":[3, 2]}},
        "chunk_key_encoding": {"name":"default", "configuration":{"separator":"/"}},
        "fill_value": -9, "codecs": [{"name":"bytes","configuration":{"endian":"little"}}],
        "attributes": {"source":"test"}, "dimension_names": ["rows", null],
        "storage_transformers": []
    });
    if zstd {
        meta["codecs"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"zstd","configuration":{"level":3,"checksum":false}}));
    }
    meta
}

fn put(root: &Path, meta: &Value) -> Result<()> {
    fs::write(root.join("zarr.json"), serde_json::to_vec(meta)?)?;
    Ok(())
}

fn encoded(bytes: &[u8], zstd: bool) -> Result<Vec<u8>> {
    Ok(if zstd {
        zstd::encode_all(bytes, 3)?
    } else {
        bytes.to_vec()
    })
}

fn fixture(root: &Path, zstd: bool) -> Result<()> {
    fs::create_dir_all(root.join("c/0"))?;
    fs::create_dir(root.join("c/1"))?;
    put(root, &metadata(zstd))?;
    for (path, values) in [
        ("0/0", [0, 1, 3, 4, 6, 7]),
        ("1/0", [9, 10, 12, 13, 99, 99]),
        ("1/1", [11, 99, 14, 99, 99, 99]),
    ] {
        let bytes = values.map(i16::to_le_bytes);
        fs::write(
            root.join("c").join(path),
            encoded(bytes.as_flattened(), zstd)?,
        )?;
    }
    Ok(())
}

fn payload(reader: impl RecordBatchReader) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let mut out = matrix::Writer::try_new(&mut data, reader.schema(), "v", None)?;
    for batch in reader {
        out.write(&batch?)?;
    }
    out.close()?;
    Ok(data)
}

fn round_trip(input: &Path, dir: &Path, expected: &[u8]) -> Result<[PathBuf; 2]> {
    let ipc = dir.join("in.arrow");
    let parquet = dir.join("in.parquet");
    let one = dir.join("one");
    let two = dir.join("two");
    to_ipc(input, &ipc, "v", 2)?;
    to_parquet(input, &parquet, "v", 4)?;
    assert_eq!(payload(open_ipc(&ipc)?)?, expected);
    from_ipc(&ipc, &one, "v", [4, 2])?;
    from_parquet(&parquet, &two, "v", [4, 2], 3)?;
    Ok([one, two])
}

#[test]
fn sparse_edges_and_crossing_batches_round_trip_through_both_formats() -> Result<()> {
    let expected = [0, 1, -9, 3, 4, -9, 6, 7, -9, 9, 10, 11, 12, 13, 14].map(i16::to_le_bytes);
    for zstd in [false, true] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("group/selected");
        fixture(&input, zstd)?;
        for root in round_trip(&input, dir.path(), expected.as_flattened())? {
            assert_eq!(payload(open(&root, "v", 3)?)?, expected.as_flattened());
            let meta: Value = serde_json::from_slice(&fs::read(root.join("zarr.json"))?)?;
            assert_eq!(meta["shape"], json!([5, 3]));
            assert_eq!(meta["data_type"], "int16");
            assert_eq!(
                meta["chunk_grid"]["configuration"]["chunk_shape"],
                json!([4, 2])
            );
            let edge = [14, 0, 0, 0, 0, 0, 0, 0].map(i16::to_le_bytes);
            assert_eq!(fs::read(root.join("c/1/1"))?, edge.as_flattened());
        }
        assert!(!input.join("c/0/1").exists());
    }
    Ok(())
}

#[test]
fn missing_chunks_keep_the_declared_numeric_fill() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (dtype, fill, bytes) in [
        ("int8", json!(-128), vec![128]),
        ("int16", json!(-32768), vec![0, 128]),
        ("int32", json!(i32::MAX), i32::MAX.to_le_bytes().to_vec()),
        ("int64", json!(i64::MIN), i64::MIN.to_le_bytes().to_vec()),
        ("uint8", json!(255), vec![255]),
        ("uint16", json!(65535), vec![255, 255]),
        ("uint32", json!(u32::MAX), u32::MAX.to_le_bytes().to_vec()),
        ("uint64", json!(u64::MAX), u64::MAX.to_le_bytes().to_vec()),
        ("float16", json!(1.5), vec![0, 62]),
        ("float32", json!(-0.0), (-0.0_f32).to_le_bytes().to_vec()),
        (
            "float64",
            json!("Infinity"),
            f64::INFINITY.to_le_bytes().to_vec(),
        ),
        ("float64", json!("NaN"), f64::NAN.to_le_bytes().to_vec()),
    ] {
        let mut meta = metadata(false);
        meta["data_type"] = json!(dtype);
        meta["fill_value"] = fill;
        if bytes.len() == 1 {
            meta["codecs"] = json!([{"name":"bytes"}]);
        }
        put(dir.path(), &meta)?;
        assert_eq!(payload(open(dir.path(), "v", 4)?)?, bytes.repeat(15));
    }
    Ok(())
}

#[test]
fn empty_axes_are_valid_in_both_directions() -> Result<()> {
    for shape in [[0, 3], [5, 0], [0, 0]] {
        let dir = tempfile::tempdir()?;
        let mut meta = metadata(true);
        meta["shape"] = json!(shape);
        let input = dir.path().join("empty");
        fs::create_dir(&input)?;
        put(&input, &meta)?;
        for root in round_trip(&input, dir.path(), &[])? {
            let result: Value = serde_json::from_slice(&fs::read(root.join("zarr.json"))?)?;
            assert_eq!(result["shape"], json!(shape));
            assert_eq!(root.join("c").read_dir()?.count(), 0);
        }
    }
    Ok(())
}

#[test]
fn unsupported_layouts_and_invalid_fills_fail_before_data_is_read() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (key, value) in [
        ("/zarr_format", json!(2)),
        ("/node_type", json!("group")),
        ("/shape", json!([2])),
        ("/shape", json!([u64::MAX, 2])),
        ("/chunk_grid/configuration/chunk_shape", json!([1, 0])),
        (
            "/chunk_grid/configuration/chunk_shape",
            json!([u64::MAX, 2]),
        ),
        ("/chunk_grid/name", json!("rectilinear")),
        ("/chunk_key_encoding/name", json!("v2")),
        ("/chunk_key_encoding/configuration/separator", json!("..")),
        ("/fill_value", json!(32768)),
        ("/fill_value", json!(-32769)),
        ("/fill_value", json!(1.5)),
        ("/data_type", json!("bool")),
        ("/codecs/0/name", json!("transpose")),
        ("/codecs/0/configuration/endian", json!("big")),
        ("/codecs/1/name", json!("unknown")),
        ("/codecs/1/configuration/checksum", json!("yes")),
        ("/storage_transformers", json!([{"name":"unknown"}])),
    ] {
        let mut meta = metadata(true);
        *meta.pointer_mut(key).unwrap() = value;
        put(dir.path(), &meta)?;
        assert!(open(dir.path(), "v", 1).is_err(), "accepted {meta}");
    }
    Ok(())
}

#[test]
fn damaged_final_chunks_never_become_fill_or_publish_files() -> Result<()> {
    for zstd in [false, true] {
        let dir = tempfile::tempdir()?;
        fixture(dir.path(), zstd)?;
        let file = dir.path().join("c/1/1");
        let out = dir.path().join("result");
        let mut trailing = fs::read(&file)?;
        trailing.push(0);
        for bytes in [
            vec![],
            vec![23],
            encoded(&[1; 11], zstd)?,
            encoded(&[1; 13], zstd)?,
            trailing,
        ] {
            fs::write(&file, &bytes)?;
            let mut reader = open(dir.path(), "v", 3)?;
            assert_eq!(reader.next().unwrap()?.num_rows(), 3);
            assert!(reader.next().unwrap().is_err());
            assert!(reader.next().is_none());
            assert!(write_ipc(open(dir.path(), "v", 3)?, &out).is_err());
            assert!(open(dir.path(), "v", 3)?.write_parquet(&out).is_err());
            assert!(!out.exists());
            assert_eq!(fs::read(&file)?, bytes);
        }
    }
    Ok(())
}

#[test]
fn a_late_null_or_wrong_row_count_discards_every_staged_chunk() -> Result<()> {
    let valid = Some([Some(1), Some(2)]);
    for (last, rows) in [(None, 3), (Some([Some(3), None]), 3), (valid, 4)] {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out");
        let values =
            FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>([valid, valid, last], 2);
        let batch = RecordBatch::try_from_iter([("v", Arc::new(values) as _)])?;
        // A complete first batch writes two physical chunks before the failure.
        let batches = [Ok(batch.slice(0, 2)), Ok(batch.slice(2, 1))];
        let source = RecordBatchIterator::new(batches.into_iter(), batch.schema());
        assert!(write(source, &out, "v", [2, 1], Some(rows)).is_err());
        assert_eq!(dir.path().read_dir()?.count(), 0);
    }
    Ok(())
}

#[test]
fn occupied_group_and_invalid_arguments_do_not_change_any_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let array = dir.path().join("array");
    fixture(&array, false)?;
    let missing = array.join("c/0/1");
    assert!(to_ipc(&array, &missing, "v", 2).is_err());
    assert!(to_parquet(&array, &missing, "v", 2).is_err());
    assert!(!missing.exists());
    let dest = dir.path().join("group");
    fs::create_dir(&dest)?;
    let group = br#"{"zarr_format":3,"node_type":"group"}"#;
    fs::write(dest.join("zarr.json"), group)?;
    let source = || open(&array, "v", 1);
    assert!(write(source()?, &dest, "v", [1, 1], None).is_err());
    assert_eq!(fs::read(dest.join("zarr.json"))?, group);
    assert_eq!(dest.read_dir()?.count(), 1);
    assert!(open(&array, "", 1).is_err());
    assert!(open(&array, "v", 0).is_err());
    let out = dir.path().join("out");
    for (column, chunks) in [("v", [0, 1]), ("v", [2, usize::MAX]), ("missing", [1, 1])] {
        assert!(write(source()?, &out, column, chunks, None).is_err());
        assert!(!out.exists());
    }
    Ok(())
}

#[test]
fn declared_zstd_checksum_must_be_present_and_valid() -> Result<()> {
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    let mut meta = metadata(true);
    meta["codecs"][1]["configuration"]["checksum"] = json!(true);
    put(dir.path(), &meta)?;
    fs::create_dir_all(dir.path().join("c/1"))?;
    let chunk = dir.path().join("c/1/1");
    fs::write(&chunk, encoded(&[0; 12], true)?)?;
    assert!(payload(open(dir.path(), "v", 2)?).is_err());
    let mut encoder = zstd::Encoder::new(Vec::new(), 3)?;
    encoder.include_checksum(true)?;
    encoder.write_all(&[0; 12])?;
    let mut bytes = encoder.finish()?;
    fs::write(&chunk, &bytes)?;
    assert_eq!(payload(open(dir.path(), "v", 2)?)?.len(), 30);
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&chunk, &bytes)?;
    assert!(payload(open(dir.path(), "v", 2)?).is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn dangling_chunk_link_is_not_absent() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path(), false)?;
    std::os::unix::fs::symlink("missing", dir.path().join("c/0/1"))?;
    assert!(payload(open(dir.path(), "v", 2)?).is_err());
    Ok(())
}

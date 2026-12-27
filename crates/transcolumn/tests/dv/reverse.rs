use super::*;
use transcolumn::dv::{DataFile, DeltaTarget, PuffinVector, to_delta};

const FILE: DataFile<'static> = DataFile {
    uri: "file:///table/2.parquet",
    version: "generation-1",
    rows: 136,
};
const SOURCE: PuffinVector<'static> = PuffinVector {
    format_version: 3,
    data_file: FILE,
    data_file_format: "PARQUET",
    has_other_deletes: false,
    file: PUFFIN,
    offset: 114,
    length: 39,
    cardinality: 32,
};
const TARGET: DeltaTarget<'static> = DeltaTarget {
    data_file: FILE,
    min_reader_version: 3,
    min_writer_version: 7,
    reader_features: &["deletionVectors"],
    writer_features: &["deletionVectors"],
    enable_deletion_vectors: true,
    has_deletion_vector: false,
};
const ORDER: [std::ops::Range<u64>; 3] = [0..60, 60..120, 120..136];

#[test]
fn delta_descriptor_points_to_the_original_iceberg_record() -> Result<()> {
    let (prefix, blobs) = puffin(PUFFIN)?;
    let expected = [vec![], SPARSE.to_vec(), (100..132).collect()];
    assert_eq!(blobs.len(), expected.len());
    for (i, blob) in blobs.iter().enumerate() {
        let file = DataFile {
            uri: blob["properties"]["referenced-data-file"].as_str().unwrap(),
            rows: [136, ROWS, 136][i],
            ..FILE
        };
        let count = [0, 7, 32][i];
        let source = PuffinVector {
            data_file: file,
            offset: [4, 24, 114][i],
            length: [20, 90, 39][i],
            cardinality: count,
            ..SOURCE
        };
        let target = DeltaTarget {
            data_file: file,
            ..TARGET
        };
        let output = to_delta(source, target, &[0..60, 60..file.rows])?;
        let dv = &output.descriptor;
        let id = z85::decode(dv["pathOrInlineDv"].as_str().unwrap())?;
        let uuid = uuid::Uuid::from_slice(&id)?;
        assert_eq!(output.file_name, format!("deletion_vector_{uuid}.bin"));
        assert_eq!(dv["storageType"], "u");
        assert_eq!(dv["offset"], 1);
        assert_eq!(dv["sizeInBytes"], source.length - 8);
        assert_eq!(dv["cardinality"], count);
        let frame = delta_frame(&output.bytes, dv)?;
        assert_eq!(frame, puffin_frame(prefix, blob)?);
        assert_eq!(output.bytes.len(), frame.len() + 1);
        let deleted = positions(payload(frame)?, count, file.rows)?;
        assert!(deleted.iter().eq(expected[i].iter().copied()));
    }
    if let Some(python) = std::env::var_os("TRANSCOLUMN_DELTA_PYTHON") {
        check_delta_table(python)?;
    }
    Ok(())
}

#[test]
fn preserves_the_external_record_across_a_round_trip() -> Result<()> {
    use transcolumn::dv::{DeltaVector, Storage, to_puffin};
    let input = DeltaVector {
        data_file: FILE,
        storage: Storage::External {
            file: DELTA,
            offset: 111,
        },
        size_in_bytes: 96,
        cardinality: 32,
    };
    let source = PuffinVector {
        file: &to_puffin(input, FILE, &ORDER)?,
        offset: 4,
        length: 104,
        ..SOURCE
    };
    let output = to_delta(source, TARGET, &ORDER)?;
    assert_eq!(
        delta_frame(&output.bytes, &output.descriptor)?,
        &DELTA[111..]
    );
    Ok(())
}

#[test]
fn requires_delta_write_support_and_an_unchanged_parquet_file() {
    let reject = |change: fn(&mut DeltaTarget), reason: &str| {
        let mut target = TARGET;
        change(&mut target);
        let err = to_delta(SOURCE, target, &ORDER).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    };
    reject(|t| t.min_reader_version = 2, "minReaderVersion");
    reject(|t| t.min_writer_version = 6, "minWriterVersion");
    reject(|t| t.min_writer_version = 8, "minWriterVersion");
    reject(|t| t.reader_features = &[], "readerFeatures");
    reject(|t| t.writer_features = &[], "writerFeatures");
    reject(
        |t| t.writer_features = &["deletionVectors", "columnMapping"],
        "writerFeatures",
    );
    reject(
        |t| t.enable_deletion_vectors = false,
        "delta.enableDeletionVectors",
    );
    reject(|t| t.has_deletion_vector = true, "existing");
    reject(
        |t| t.data_file.uri = "file:///table/other.parquet",
        "data file",
    );
    reject(|t| t.data_file.version = "generation-2", "version");
    reject(|t| t.data_file.rows += 1, "row count");
    assert!(to_delta(SOURCE, TARGET, &[60..136, 0..60]).is_err());
}

#[test]
fn requires_one_live_iceberg_dv_matching_the_manifest() {
    let reject = |change: fn(&mut PuffinVector), reason: &str| {
        let mut source = SOURCE;
        change(&mut source);
        let err = to_delta(source, TARGET, &ORDER).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    };
    reject(|s| s.format_version = 2, "Iceberg");
    reject(|s| s.data_file_format = "ORC", "PARQUET");
    reject(|s| s.has_other_deletes = true, "other deletes");
    reject(|s| s.offset = 24, "location");
    reject(|s| s.length = 38, "location");
    reject(|s| s.cardinality = 31, "cardinality");
}

// Retain the Iceberg writer's records while changing the footer under test.
fn with_blobs(blobs: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = puffin(PUFFIN)?.0.to_vec();
    let json = serde_json::to_vec(&json!({"blobs": blobs}))?;
    bytes.extend(b"PFA1");
    bytes.extend(json.as_slice());
    bytes.extend((json.len() as u32).to_le_bytes());
    bytes.extend([0; 4]);
    bytes.extend(b"PFA1");
    Ok(bytes)
}

#[test]
fn rejects_ambiguous_or_unsupported_blobs_and_corrupt_records() -> Result<()> {
    let convert = |file: &[u8]| to_delta(PuffinVector { file, ..SOURCE }, TARGET, &ORDER);
    let (_, original) = puffin(PUFFIN)?;
    for (key, value) in [
        ("type", json!("other")),
        ("fields", json!([1])),
        ("compression-codec", json!("zstd")),
        ("offset", json!(u64::MAX)),
        ("length", json!(u64::MAX)),
        ("snapshot-id", json!(5)),
        ("sequence-number", json!(8)),
        (
            "properties",
            json!({"cardinality": "32", "referenced-data-file": "file:///table/1.parquet"}),
        ),
    ] {
        let mut blobs = original.clone();
        blobs[2][key] = value;
        assert!(convert(&with_blobs(&blobs)?).is_err(), "{key}");
    }
    let mut duplicate = original.clone();
    duplicate[0]["properties"]["referenced-data-file"] = json!(FILE.uri);
    assert!(convert(&with_blobs(&duplicate)?).is_err());
    let mut overlap = original.clone();
    overlap[1]["length"] = json!(91);
    assert!(convert(&with_blobs(&overlap)?).is_err());
    for end in 0..PUFFIN.len() {
        assert!(convert(&PUFFIN[..end]).is_err());
    }
    for byte in [
        0,
        117,
        118,
        152,
        153,
        PUFFIN.len() - 12,
        PUFFIN.len() - 8,
        PUFFIN.len() - 1,
    ] {
        let mut data = PUFFIN.to_vec();
        data[byte] ^= 1;
        assert!(convert(&data).is_err(), "byte {byte}");
    }
    Ok(())
}

#[test]
fn checks_rows_and_count_against_the_bitmap_even_when_metadata_agrees() -> Result<()> {
    let short = DataFile { rows: 131, ..FILE };
    let source = PuffinVector {
        data_file: short,
        ..SOURCE
    };
    let target = DeltaTarget {
        data_file: short,
        ..TARGET
    };
    let err = to_delta(source, target, &[0..60, 60..131]).unwrap_err();
    assert!(err.to_string().contains("outside data file"), "{err}");

    let (_, mut blobs) = puffin(PUFFIN)?;
    blobs[2]["properties"]["cardinality"] = json!("31");
    let source = PuffinVector {
        file: &with_blobs(&blobs)?,
        cardinality: 31,
        ..SOURCE
    };
    let err = to_delta(source, TARGET, &ORDER).unwrap_err();
    assert!(err.to_string().contains("cardinality mismatch"), "{err}");
    Ok(())
}

// Optional independent reader, enabled by the commands in scripts/dv-fixtures.
fn check_delta_table(python: std::ffi::OsString) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let reader = || {
        let mut cmd = std::process::Command::new(&python);
        cmd.arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../scripts/dv-fixtures/check_delta.py"
        ))
        .arg(dir.path());
        cmd
    };
    let result = reader().stderr(std::process::Stdio::inherit()).output()?;
    ensure!(result.status.success(), "could not prepare Delta data file");
    let identity: Value = serde_json::from_slice(&result.stdout)?;
    let file = DataFile {
        uri: identity["uri"].as_str().unwrap(),
        version: identity["version"].as_str().unwrap(),
        rows: identity["rows"].as_u64().unwrap(),
    };
    // Bind the real Iceberg run container to the temporary Parquet file.
    let (_, mut blobs) = puffin(PUFFIN)?;
    blobs[2]["properties"]["referenced-data-file"] = json!(file.uri);
    let source = PuffinVector {
        file: &with_blobs(&blobs)?,
        data_file: file,
        ..SOURCE
    };
    let output = to_delta(
        source,
        DeltaTarget {
            data_file: file,
            ..TARGET
        },
        &ORDER,
    )?;
    std::fs::write(dir.path().join(output.file_name), output.bytes)?;
    let status = reader()
        .arg(identity.to_string())
        .arg(output.descriptor.to_string())
        .status()?;
    ensure!(status.success(), "Delta table reader failed");
    Ok(())
}

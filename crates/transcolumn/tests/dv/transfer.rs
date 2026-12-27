use super::*;
use transcolumn::dv::{DataFile, DeltaVector, Storage, to_puffin};

const FILE: DataFile<'static> = DataFile {
    uri: "file:///table/1.parquet",
    version: "immutable-object-v1",
    rows: ROWS,
};

fn source(dv: &Value) -> DeltaVector<'_> {
    let storage = match dv["storageType"].as_str().unwrap() {
        "i" => Storage::Inline(dv["pathOrInlineDv"].as_str().unwrap()),
        "p" | "u" => Storage::External {
            file: DELTA,
            offset: dv["offset"].as_u64().unwrap().try_into().unwrap(),
        },
        _ => unreachable!(),
    };
    DeltaVector {
        data_file: FILE,
        storage,
        size_in_bytes: dv["sizeInBytes"].as_u64().unwrap().try_into().unwrap(),
        cardinality: dv["cardinality"].as_u64().unwrap(),
    }
}

#[test]
fn copies_original_records_and_wraps_inline_payloads() -> Result<()> {
    let delta = descriptors()?;
    let tmp = tempfile::tempdir()?;
    let expected = [vec![], SPARSE.to_vec(), (100..132).collect()];
    for (i, [external, embedded]) in delta.as_chunks::<2>().0.iter().enumerate() {
        let uri = format!("file:///table/{i}.parquet");
        let file = DataFile {
            uri: &uri,
            rows: [136, ROWS, 136][i],
            ..FILE
        };
        let order = [0..42, 42..file.rows];
        let convert = |dv: &Value| {
            to_puffin(
                DeltaVector {
                    data_file: file,
                    ..source(dv)
                },
                file,
                &order,
            )
        };
        let bytes = convert(external)?;
        let (prefix, blobs) = puffin(&bytes)?;
        assert_eq!(blobs.len(), 1);
        let blob = &blobs[0];
        assert_eq!(blob["offset"], 4);
        assert_eq!(blob["snapshot-id"], -1);
        assert_eq!(blob["sequence-number"], -1);
        assert_eq!(blob["properties"]["referenced-data-file"], file.uri);
        let count = expected[i].len() as u64;
        assert_eq!(blob["properties"]["cardinality"], count.to_string());
        let frame = puffin_frame(prefix, blob)?;
        assert_eq!(frame, delta_frame(DELTA, external)?);
        let tree = positions(payload(frame)?, count, file.rows)?;
        assert!(tree.iter().eq(expected[i].iter().copied()));
        assert_eq!(convert(embedded)?, bytes);
        std::fs::write(tmp.path().join(format!("{i}.puffin")), bytes)?;
    }
    // Optional interop run documented in scripts/dv-fixtures/README.md.
    if let Some(cp) = std::env::var_os("TRANSCOLUMN_DV_READER_CP") {
        let status = std::process::Command::new("java")
            .arg("-cp")
            .arg(cp)
            .arg("org.apache.iceberg.deletes.CheckVisible")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dv"))
            .arg(tmp.path())
            .status()?;
        assert!(status.success());
    }
    Ok(())
}

#[test]
fn same_length_does_not_authorize_reordering_or_rebinding() -> Result<()> {
    let descriptors = descriptors()?;
    let dv = source(&descriptors[2]);
    for order in [
        vec![],
        vec![1..ROWS, 0..1],
        vec![0..4, 2..ROWS],
        vec![0..1, 2..ROWS],
        vec![0..42, 42..ROWS - 1],
    ] {
        assert!(to_puffin(dv, FILE, &order).is_err());
    }
    for target in [
        DataFile {
            uri: "file:///table/2.parquet",
            ..FILE
        },
        DataFile {
            version: "rewritten",
            ..FILE
        },
        DataFile {
            rows: ROWS + 1,
            ..FILE
        },
    ] {
        assert!(to_puffin(dv, target, &[0..42, 42..ROWS]).is_err());
    }
    let missing = DataFile {
        version: "",
        ..FILE
    };
    assert!(
        to_puffin(
            DeltaVector {
                data_file: missing,
                ..dv
            },
            missing,
            &[0..42, 42..ROWS]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn refuses_corruption_and_invalid_positions_before_copy() -> Result<()> {
    let descriptors = descriptors()?;
    let dv = source(&descriptors[2]);
    let order = [0..42, 42..ROWS];
    let small = DataFile {
        rows: ROWS - 1,
        ..FILE
    };
    assert!(
        to_puffin(
            DeltaVector {
                data_file: small,
                ..dv
            },
            small,
            &[0..42, 42..ROWS - 1]
        )
        .is_err()
    );
    for invalid in [
        DeltaVector {
            cardinality: 6,
            ..dv
        },
        DeltaVector {
            size_in_bytes: 81,
            ..dv
        },
        DeltaVector {
            size_in_bytes: u32::MAX,
            ..dv
        },
        DeltaVector {
            storage: Storage::External {
                file: DELTA,
                offset: u32::MAX,
            },
            ..dv
        },
        DeltaVector {
            storage: Storage::External {
                file: &DELTA[..110],
                offset: 21,
            },
            ..dv
        },
        DeltaVector {
            size_in_bytes: 81,
            ..source(&descriptors[3])
        },
        DeltaVector {
            size_in_bytes: 83,
            ..source(&descriptors[3])
        },
        DeltaVector {
            cardinality: 1,
            ..source(&descriptors[1])
        },
    ] {
        assert!(to_puffin(invalid, FILE, &order).is_err());
    }
    for byte in [0, 24, 25, 110] {
        let mut file = DELTA.to_vec();
        file[byte] ^= 1;
        let storage = Storage::External {
            file: &file,
            offset: 21,
        };
        assert!(to_puffin(DeltaVector { storage, ..dv }, FILE, &order).is_err());
    }
    Ok(())
}

// Supply a correct frame even for damaged portable data, so CRC alone can't
// make a negative test pass.
fn copy_payload(data: &[u8], count: u64) -> Result<Vec<u8>> {
    copy_with_rows(data, count, ROWS)
}

fn copy_with_rows(data: &[u8], count: u64, rows: u64) -> Result<Vec<u8>> {
    let size_in_bytes = u32::try_from(data.len())?;
    let mut file = vec![1];
    file.extend(size_in_bytes.to_be_bytes());
    file.extend(data);
    file.extend(crc32fast::hash(data).to_be_bytes());
    let dv = DeltaVector {
        data_file: DataFile { rows, ..FILE },
        cardinality: count,
        size_in_bytes,
        storage: Storage::External {
            file: &file,
            offset: 1,
        },
    };
    let full = 0..rows;
    to_puffin(dv, dv.data_file, std::slice::from_ref(&full))
}

#[test]
fn single_run_without_offsets_checks_last_row_and_sparse_key_limit() -> Result<()> {
    let (prefix, blobs) = puffin(PUFFIN)?;
    let frame = puffin_frame(prefix, &blobs[2])?;
    let mut data = payload(frame)?.to_vec();
    let output = copy_with_rows(&data, 32, 132)?;
    let (prefix, blobs) = puffin(&output)?;
    assert_eq!(puffin_frame(prefix, &blobs[0])?, frame);
    assert!(copy_with_rows(&data, 32, 131).is_err());
    data[12..16].copy_from_slice(&65535u32.to_le_bytes());
    assert!(copy_with_rows(&data, 32, 1 << 48).is_ok());
    data[12..16].copy_from_slice(&65536u32.to_le_bytes());
    assert!(copy_with_rows(&data, 32, 1 << 49).is_err());
    Ok(())
}

#[test]
fn validates_mixed_containers_and_their_offsets_in_place() -> Result<()> {
    let mut tree = RoaringTreemap::new();
    tree.insert_range(100..132);
    tree.extend((65536..75536).step_by(2));
    tree.extend([2 << 16, 3 << 16, ROWS - 1]);
    tree.optimize();
    let mut data = 1681511377u32.to_le_bytes().to_vec();
    tree.serialize_into(&mut data)?;
    // Four containers in key 0: one run, a bitset and two arrays.
    assert_eq!(&data[16..21], &[0x3b, 0x30, 3, 0, 1]);
    let output = copy_payload(&data, tree.len())?;
    let (prefix, blobs) = puffin(&output)?;
    let copied = payload(puffin_frame(prefix, &blobs[0])?)?;
    assert_eq!(copied, data);
    assert_eq!(positions(copied, tree.len(), ROWS)?, tree);

    // Magic, map count, cookie, run flags, key, first offset, run length,
    // bitset population, second high key. Keep the declared cardinality.
    for byte in [0, 4, 16, 20, 25, 37, 57, 59, data.len() - 22] {
        let mut bad = data.clone();
        bad[byte] ^= 1;
        assert!(copy_payload(&bad, tree.len()).is_err(), "byte {byte}");
    }
    data.push(0);
    assert!(copy_payload(&data, tree.len()).is_err());
    Ok(())
}

#[test]
fn rejects_duplicate_array_positions_and_truncated_maps_with_valid_crc() -> Result<()> {
    let delta = descriptors()?;
    let mut data = inline(&delta[5], ROWS)?;
    for end in 0..data.len() {
        assert!(copy_payload(&data[..end], 32).is_err());
    }
    // Last two low words were 130 and 131.
    let index = data.len() - 2;
    data[index] = 130;
    assert!(copy_payload(&data, 32).is_err());
    Ok(())
}

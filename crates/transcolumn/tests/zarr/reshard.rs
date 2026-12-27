use anyhow::Result;
use serde_json::{Value, json};
use std::{fs, io::Cursor, path::PathBuf};
use transcolumn::zarr::{ShardLayout, reshard};

use super::{END, END_META, START, START_META};

fn source(meta: &[u8], shard: &[u8]) -> Result<(tempfile::TempDir, PathBuf)> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("src");
    fs::create_dir_all(root.join("c/1"))?;
    fs::write(root.join("zarr.json"), meta)?;
    fs::write(root.join("c/1/0"), shard)?;
    Ok((dir, root))
}

#[test]
fn splits_and_combines_shards_preserving_fill_and_every_encoded_byte() -> Result<()> {
    for (meta, data) in [(START_META, START), (END_META, END)] {
        let (dir, src) = source(meta, data)?;
        let split = dir.path().join("split");
        let joined = dir.path().join("joined");
        let mut target: Value = serde_json::from_slice(meta)?;
        target["chunk_grid"]["configuration"]["chunk_shape"] = json!([2, 2]);
        let config = &mut target["codecs"][0]["configuration"];
        config["index_location"] = json!("start");
        config["index_codecs"] = json!([
            {"name":"bytes","configuration":{"endian":"big"}}, {"name":"crc32c"}
        ]);
        let target = serde_json::to_vec(&target)?;
        let stats = reshard(&src, &split, &target)?;
        assert_eq!(
            (
                stats.copied_chunks,
                stats.decoded_chunks,
                stats.written_shards
            ),
            (3, 0, 3)
        );
        assert_eq!(fs::read(split.join("zarr.json"))?, target);
        // Entirely absent source shard and an empty inner chunk both mean fill.
        assert!(!split.join("c/0").exists());
        assert!(!split.join("c/1").exists());
        assert!(!split.join("c/2/1").exists());
        let original = ShardLayout::from_json(meta)?;
        let original_index = original.read_index(&mut Cursor::new(data), &[1, 0])?;
        let mut copied = 0;
        for coord in [[0, 0], [1, 0], [1, 1]] {
            let bytes = fs::read(split.join(format!("c/{}/{}", 2 + coord[0], coord[1])))?;
            let range = original_index.chunk_range(&coord)?.unwrap();
            let raw = &data[range.start as usize..range.end as usize];
            // Independent check of the 16-byte pair, CRC32C and absolute offset.
            assert_eq!(&bytes[..8], &20u64.to_be_bytes());
            assert_eq!(&bytes[8..16], &(raw.len() as u64).to_be_bytes());
            assert_eq!(&bytes[16..20], &crc32c::crc32c(&bytes[..16]).to_le_bytes());
            assert_eq!(&bytes[20..], raw);
            copied += raw.len() as u64;
        }
        assert_eq!(stats.copied_bytes, copied);
        let stats = reshard(&split, &joined, meta)?;
        assert_eq!((stats.copied_chunks, stats.written_shards), (3, 1));
        assert_eq!(fs::read(joined.join("zarr.json"))?, meta);
        let bytes = fs::read(joined.join("c/1/0"))?;
        let joined_index = original.read_index(&mut Cursor::new(&bytes), &[1, 0])?;
        assert_eq!(joined_index.chunk_range(&[0, 1])?, None);
        for coord in [[0, 0], [1, 0], [1, 1]] {
            let a = original_index.chunk_range(&coord)?.unwrap();
            let b = joined_index.chunk_range(&coord)?.unwrap();
            assert_eq!(
                &data[a.start as usize..a.end as usize],
                &bytes[b.start as usize..b.end as usize]
            );
        }
        assert_eq!(fs::read(src.join("c/1/0"))?, data);
    }
    Ok(())
}

#[test]
fn incompatible_array_or_inner_encoding_leaves_no_output() -> Result<()> {
    let (dir, src) = source(END_META, END)?;
    let out = dir.path().join("out");
    for (field, replacement) in [
        ("/shape", json!([8, 3])),
        ("/data_type", json!("uint16")),
        ("/fill_value", json!(0)),
        ("/codecs/0/configuration/chunk_shape", json!([2, 1])),
        (
            "/codecs/0/configuration/codecs/0/configuration/endian",
            json!("little"),
        ),
        (
            "/codecs/0/configuration/codecs/1/configuration/level",
            json!(1),
        ),
        (
            "/codecs/0/configuration/codecs/1",
            json!({"name":"gzip","configuration":{"level":1}}),
        ),
    ] {
        let mut metadata: Value = serde_json::from_slice(END_META)?;
        *metadata.pointer_mut(field).unwrap() = replacement;
        assert!(
            reshard(&src, &out, &serde_json::to_vec(&metadata)?).is_err(),
            "{field}"
        );
        assert!(!out.exists());
    }
    Ok(())
}

#[test]
fn distinct_numeric_attributes_are_rejected_before_publication() -> Result<()> {
    let template = std::str::from_utf8(END_META)?;
    let metadata = |number: &str| {
        template.replace(
            r#""attributes": {}"#,
            &format!(r#""attributes": {{"calibration":[{{"gain":{number}}}]}}"#),
        )
    };
    let mut published = Vec::new();
    for (before, after) in [
        ("9007199254740992.0", "9007199254740993.0"),
        ("9007199254740992.0", "9007199254740992.1"),
        ("1.00000000000000001", "1.00000000000000002"),
        ("-0.0", "0.0"),
    ] {
        let (dir, src) = source(metadata(before).as_bytes(), END)?;
        let out = dir.path().join("out");
        if reshard(&src, &out, metadata(after).as_bytes()).is_ok() || out.exists() {
            published.push((before, after));
        }
    }
    assert!(published.is_empty(), "published changes: {published:?}");
    let attrs = r#""attributes": {}"#;
    let before = template.replace(attrs, r#""attributes": {"x": [1, -0.0], "y": "a"}"#);
    let after = template.replace(attrs, r#""attributes":{"y":"\u0061","x":[1,-0.0]}"#);
    let (dir, src) = source(before.as_bytes(), END)?;
    reshard(&src, dir.path().join("result"), after.as_bytes())?;
    Ok(())
}

#[test]
fn rejects_corrupt_input_nested_destinations_and_collisions() -> Result<()> {
    let (dir, src) = source(END_META, END)?;
    let out = dir.path().join("out");
    assert!(reshard(&src, src.join("nested"), END_META).is_err());
    assert!(!src.join("nested").exists());
    fs::create_dir(&out)?;
    fs::write(out.join("keep"), b"untouched")?;
    assert!(reshard(&src, &out, END_META).is_err());
    assert_eq!(fs::read(out.join("keep"))?, b"untouched");
    fs::write(src.join("c/1/0"), &END[..END.len() - 1])?;
    assert!(reshard(&src, dir.path().join("bad"), END_META).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    Ok(())
}

#[test]
fn sparse_array_preserves_signed_zero_without_materializing_fill() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("empty");
    let out = dir.path().join("result");
    let mut meta: Value = serde_json::from_slice(END_META)?;
    meta["shape"] = json!([u64::MAX, 3]);
    meta["data_type"] = json!("float64");
    meta["fill_value"] = json!(-0.0);
    fs::create_dir(&src)?;
    fs::write(src.join("zarr.json"), serde_json::to_vec(&meta)?)?;
    meta["chunk_grid"]["configuration"]["chunk_shape"] = json!([2, 4]);
    let target = serde_json::to_vec(&meta)?;
    meta["fill_value"] = json!(0.0);
    assert!(reshard(&src, &out, &serde_json::to_vec(&meta)?).is_err());
    assert!(!out.exists());
    let stats = reshard(&src, &out, &target)?;
    assert_eq!(stats, Default::default());
    assert_eq!(fs::read_dir(&out)?.count(), 1);
    assert_eq!(fs::read(out.join("zarr.json"))?, target);
    Ok(())
}

#[test]
fn dot_keys_skip_padding_and_address_the_second_index_block() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("array");
    let out = dir.path().join("result");
    let mut meta: Value = serde_json::from_slice(START_META)?;
    meta["chunk_key_encoding"]["configuration"]["separator"] = json!(".");
    // Shrink the logical edge: local (1, 1) still has bytes, but is padding.
    meta["shape"] = json!([7, 2]);
    fs::create_dir(&src)?;
    fs::write(src.join("zarr.json"), serde_json::to_vec(&meta)?)?;
    fs::write(src.join("c.1.0"), START)?;
    // Full target grid [4, 200], with visible entries in slots 400 and 600.
    meta["chunk_grid"]["configuration"]["chunk_shape"] = json!([8, 400]);
    let target = serde_json::to_vec(&meta)?;
    let stats = reshard(&src, &out, &target)?;
    assert_eq!((stats.copied_chunks, stats.copied_bytes), (2, 16));
    let layout = ShardLayout::from_json(&target)?;
    let bytes = fs::read(out.join("c.0.0"))?;
    let index = layout.read_index(&mut Cursor::new(&bytes), &[0, 0])?;
    assert_eq!(index.chunk_range(&[0, 0])?, None);
    assert_eq!(index.chunk_range(&[2, 0])?, Some(12800..12808));
    assert_eq!(index.chunk_range(&[3, 0])?, Some(12808..12816));
    assert_eq!(&bytes[12800..], &START[96..112]);
    Ok(())
}

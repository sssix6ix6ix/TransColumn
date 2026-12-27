//! Compare the records produced by the Delta and Iceberg writers.
//! Regenerate both files and cross-read the records with scripts/dv-fixtures/Generate.java.
use anyhow::{Context, Result, ensure};
use roaring::RoaringTreemap;
use serde_json::{Value, json};

#[cfg(feature = "dv")]
#[path = "dv/positions.rs"]
mod position_deletes;
#[cfg(feature = "dv")]
#[path = "dv/reverse.rs"]
mod reverse;
#[cfg(feature = "dv")]
#[path = "dv/transfer.rs"]
mod transfer;

const DELTA: &[u8] =
    include_bytes!("fixtures/dv/deletion_vector_00000000-0000-4000-8000-000000000056.bin");
const PUFFIN: &[u8] = include_bytes!("fixtures/dv/dv.puffin");
const SPARSE: [u64; 7] = [
    0,
    2,
    65_536,
    4_294_967_295,
    4_294_967_296,
    4_294_967_303,
    4_294_967_304,
];
const ROWS: u64 = 4_294_967_305;

fn descriptors() -> Result<Vec<Value>> {
    Ok(serde_json::from_str(include_str!(
        "fixtures/dv/delta.json"
    ))?)
}

fn number(value: &Value) -> Result<usize> {
    Ok(value
        .as_u64()
        .context("unsigned size or offset")?
        .try_into()?)
}

fn range<'a>(bytes: &'a [u8], desc: &Value, length: usize) -> Result<&'a [u8]> {
    let start = number(&desc["offset"])?;
    let end = start.checked_add(length).context("offset overflow")?;
    bytes.get(start..end).context("truncated record")
}

fn delta_frame<'a>(file: &'a [u8], dv: &Value) -> Result<&'a [u8]> {
    ensure!(matches!(dv["storageType"].as_str(), Some("p" | "u")));
    ensure!(file.first() == Some(&1) && number(&dv["offset"])? >= 1);
    let size = number(&dv["sizeInBytes"])?;
    range(file, dv, size.checked_add(8).context("size overflow")?)
}

fn inline(dv: &Value, rows: u64) -> Result<Vec<u8>> {
    ensure!(dv["storageType"] == "i" && dv.get("offset").is_none());
    let size = number(&dv["sizeInBytes"])?;
    let mut data = z85::decode(dv["pathOrInlineDv"].as_str().context("Z85 text")?)?;
    ensure!(data.len() == size.checked_next_multiple_of(4).context("size overflow")?);
    ensure!(data[size..].iter().all(|&b| b == 0), "invalid Z85 padding");
    data.truncate(size);
    // A trailing zero can belong to Roaring or to Z85 padding. Only a full
    // parse can distinguish a short descriptor from the correct one.
    let count = dv["cardinality"].as_u64().context("cardinality")?;
    if size == 0 {
        ensure!(count == 0);
    } else {
        positions(&data, count, rows)?;
    }
    Ok(data)
}

// Only uncompressed PFA1 footers and blobs are present in these samples.
fn puffin(file: &[u8]) -> Result<(&[u8], Vec<Value>)> {
    ensure!(file.len() >= 20 && file.starts_with(b"PFA1") && file.ends_with(b"PFA1"));
    let (prefix, tail) = file.split_at(file.len() - 12);
    ensure!(tail[4..8] == [0; 4], "unsupported footer flags");
    let size = u32::from_le_bytes(tail[..4].try_into()?) as usize;
    let start = prefix.len().checked_sub(size).context("footer length")?;
    ensure!(start >= 8 && &prefix[start - 4..start] == b"PFA1");
    let metadata: Value = serde_json::from_slice(&prefix[start..])?;
    let blobs = metadata["blobs"].as_array().context("missing blobs")?;
    Ok((&file[..start - 4], blobs.clone()))
}

fn puffin_frame<'a>(prefix: &'a [u8], blob: &Value) -> Result<&'a [u8]> {
    ensure!(blob["type"] == "deletion-vector-v1" && blob["fields"] == json!([2147483645]));
    ensure!(blob.get("compression-codec").is_none() && number(&blob["offset"])? >= 4);
    range(prefix, blob, number(&blob["length"])?)
}

fn payload(frame: &[u8]) -> Result<&[u8]> {
    ensure!(frame.len() >= 8, "truncated frame");
    let size = u32::from_be_bytes(frame[..4].try_into()?) as usize;
    ensure!(size == frame.len() - 8, "length mismatch");
    let (data, crc) = frame[4..].split_at(size);
    ensure!(
        crc32fast::hash(data) == u32::from_be_bytes(crc.try_into()?),
        "CRC mismatch"
    );
    Ok(data)
}

fn positions(data: &[u8], cardinality: u64, rows: u64) -> Result<RoaringTreemap> {
    ensure!(
        data.starts_with(&1681511377u32.to_le_bytes()),
        "portable magic"
    );
    let mut input = &data[4..];
    let result = RoaringTreemap::deserialize_from(&mut input)?;
    ensure!(input.is_empty(), "trailing bitmap bytes");
    ensure!(result.len() == cardinality, "cardinality mismatch");
    ensure!(
        result.max().is_none_or(|last| last < rows),
        "position outside data file"
    );
    Ok(result)
}

#[test]
fn independent_writers_agree_on_positions_and_framing() -> Result<()> {
    let delta = descriptors()?;
    let (prefix, blobs) = puffin(PUFFIN)?;
    assert_eq!((delta.len(), blobs.len()), (6, 3));
    let cases = [vec![], SPARSE.to_vec(), (100..132).collect()];
    for (i, expected) in cases.iter().enumerate() {
        let dv = &delta[2 * i];
        let blob = &blobs[i];
        assert_eq!(dv["storageType"], ["u", "p", "u"][i]);
        let path = dv["pathOrInlineDv"].as_str().unwrap();
        if i == 1 {
            assert_eq!(
                path,
                "file:///table/deletion_vector_00000000-0000-4000-8000-000000000056.bin"
            );
        } else {
            assert_eq!(
                z85::decode(path)?,
                0x00000000_0000_4000_8000_000000000056u128.to_be_bytes()
            );
        }
        assert_eq!(dv["offset"], [1, 21, 111][i]);
        assert_eq!(blob["offset"], [4, 24, 114][i]);
        assert_eq!(
            blob["properties"]["referenced-data-file"],
            format!("file:///table/{i}.parquet")
        );
        let a = delta_frame(DELTA, dv)?;
        let b = puffin_frame(prefix, blob)?;
        // Iceberg optimizes the consecutive positions into a run container.
        assert_eq!((a.len(), b.len()), [(20, 20), (90, 90), (104, 39)][i]);
        assert_eq!(a == b, i != 2);
        if i == 2 {
            // Magic (4), number of bitmaps (8) and high key (4) precede the cookie.
            assert_eq!(payload(a)?[16..18], 12346u16.to_le_bytes());
            assert_eq!(payload(b)?[16..18], 12347u16.to_le_bytes());
        }
        let count = expected.len() as u64;
        assert_eq!(dv["cardinality"], count);
        assert_eq!(blob["properties"]["cardinality"], count.to_string());
        for frame in [a, b] {
            let tree = positions(payload(frame)?, count, ROWS)?;
            assert!(tree.iter().eq(expected.iter().copied()));
        }
    }
    Ok(())
}

#[test]
fn inline_skips_framing_and_empty_sentinel_has_no_bitmap() -> Result<()> {
    let delta = descriptors()?;
    assert!(inline(&delta[1], 0)?.is_empty());
    assert!(positions(payload(delta_frame(DELTA, &delta[0])?)?, 0, 0)?.is_empty());
    for [external, embedded] in delta.as_chunks::<2>().0.iter().skip(1) {
        let data = inline(embedded, ROWS)?;
        assert_eq!(data, payload(delta_frame(DELTA, external)?)?);
        assert_eq!(embedded["cardinality"], external["cardinality"]);
    }
    let mut bad = delta[3].clone();
    for size in [81, 83, 85, u64::MAX] {
        bad["sizeInBytes"] = json!(size);
        assert!(inline(&bad, ROWS).is_err());
    }
    Ok(())
}

#[test]
fn position_equal_to_row_count_is_out_of_bounds() -> Result<()> {
    let data = inline(&descriptors()?[3], ROWS)?;
    let tree = positions(&data, 7, ROWS)?;
    assert_eq!(tree.max(), Some(ROWS - 1));
    assert!(positions(&data, 7, ROWS - 1).is_err());
    assert!(positions(&data, 6, ROWS).is_err());
    let mut native = data.clone();
    native[..4].copy_from_slice(&1681511376u32.to_le_bytes());
    assert!(positions(&native, 7, ROWS).is_err());
    assert!(positions(&data[..data.len() - 1], 7, ROWS).is_err());
    Ok(())
}

#[test]
fn reject_corrupt_length_crc_and_truncation() -> Result<()> {
    let (prefix, blobs) = puffin(PUFFIN)?;
    let dv = &descriptors()?[4];
    for frame in [delta_frame(DELTA, dv)?, puffin_frame(prefix, &blobs[2])?] {
        for end in 0..frame.len() {
            assert!(payload(&frame[..end]).is_err());
        }
        for (byte, reason) in [
            (3, "length mismatch"),
            (4, "CRC mismatch"),
            (frame.len() - 1, "CRC mismatch"),
        ] {
            let mut damaged = frame.to_vec();
            damaged[byte] ^= 1;
            assert_eq!(payload(&damaged).unwrap_err().to_string(), reason);
        }
    }
    let mut wrong = descriptors()?[2].clone();
    wrong["sizeInBytes"] = json!(90);
    assert!(payload(delta_frame(DELTA, &wrong)?).is_err());
    let mut blob = blobs[1].clone();
    blob["length"] = json!(82);
    assert!(payload(puffin_frame(prefix, &blob)?).is_err());
    Ok(())
}

#[test]
fn ranges_cannot_escape_the_file_or_enter_the_footer() -> Result<()> {
    let delta = descriptors()?[4].clone();
    let mut bad = DELTA.to_vec();
    bad[0] = 2;
    assert!(delta_frame(&bad, &delta).is_err());
    assert!(delta_frame(&DELTA[..DELTA.len() - 1], &delta).is_err());
    for (field, value) in [
        ("offset", 0),
        ("offset", u64::MAX),
        ("sizeInBytes", u64::MAX),
    ] {
        let mut invalid = delta.clone();
        invalid[field] = json!(value);
        assert!(delta_frame(DELTA, &invalid).is_err());
    }
    let (prefix, blobs) = puffin(PUFFIN)?;
    let mut blob = blobs[2].clone();
    blob["length"] = json!(40);
    assert!(puffin_frame(prefix, &blob).is_err());
    for end in 0..PUFFIN.len() {
        assert!(puffin(&PUFFIN[..end]).is_err());
    }
    let mut damaged = PUFFIN.to_vec();
    let tail = damaged.len() - 12;
    damaged[tail..tail + 4].fill(255);
    assert!(puffin(&damaged).is_err());
    Ok(())
}

#![cfg(feature = "zarr")]

#[path = "zarr/reshard.rs"]
mod reshard;
#[cfg(feature = "ipc")]
#[path = "zarr/table.rs"]
mod table;

use anyhow::Result;
use serde_json::{Value, json};
use std::io::{Cursor, Read, Seek, SeekFrom};
use transcolumn::zarr::{Endian, IndexLocation, ShardLayout};

const START_META: &[u8] = include_bytes!("fixtures/zarr/start/zarr.json");
const START: &[u8] = include_bytes!("fixtures/zarr/start/c/1/0");
const END_META: &[u8] = include_bytes!("fixtures/zarr/end/zarr.json");
const END: &[u8] = include_bytes!("fixtures/zarr/end/c/1/0");

/// Fail if parsing requests any payload bytes.
struct IndexOnly<'a> {
    shard: Cursor<&'a [u8]>,
    start: u64,
    end: u64,
}

impl Seek for IndexOnly<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.shard.seek(pos)
    }
}

impl Read for IndexOnly<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let pos = self.shard.position();
        assert!(buf.len() <= 8192);
        assert!(pos >= self.start && pos + buf.len() as u64 <= self.end);
        self.shard.read(buf)
    }
}

#[test]
fn reads_only_the_index_and_preserves_the_full_edge_stride() -> Result<()> {
    for (meta, bytes, start, end, location, endian) in [
        (START_META, START, 0, 96, IndexLocation::Start, Endian::Big),
        (END_META, END, 51, 151, IndexLocation::End, Endian::Little),
    ] {
        let layout = ShardLayout::from_json(meta)?;
        assert_eq!(layout.shape(), [7, 3]);
        assert_eq!(layout.shard_shape(), [4, 6]);
        assert_eq!(layout.chunk_shape(), [2, 2]);
        assert_eq!(layout.chunks_per_shard(), [2, 3]);
        assert_eq!(layout.index_location(), location);
        assert_eq!(layout.index_endian(), endian);
        assert_eq!(
            layout.index_codecs().len(),
            if location == IndexLocation::Start {
                1
            } else {
                2
            }
        );
        let mut input = IndexOnly {
            shard: Cursor::new(bytes),
            start,
            end,
        };
        let index = layout.read_index(&mut input, &[1, 0])?;
        assert_eq!(index.visible_chunks(), [2, 2]);
        assert_eq!(index.chunk_range(&[0, 1])?, None);
        assert!(index.chunk_range(&[0, 2]).is_err());
        assert!(index.chunk_range(&[1]).is_err());
        assert!(index.chunk_range(&[u64::MAX, 0]).is_err());
        let expected = [[1, 2, 3, 4], [5, 6, -1, -1], [7, -1, -1, -1]];
        for (coord, values) in [[0, 0], [1, 0], [1, 1]].iter().zip(expected) {
            let range = index.chunk_range(coord)?.unwrap();
            let raw = &bytes[range.start as usize..range.end as usize];
            let codecs = layout.codecs();
            assert_eq!(codecs[0].name, "bytes");
            if location == IndexLocation::Start {
                assert_eq!(codecs.len(), 1);
                assert_eq!(layout.chunk_endian(), Some(Endian::Little));
                assert_eq!(raw, values.map(i16::to_le_bytes).as_flattened());
            } else {
                assert_eq!(layout.chunk_endian(), Some(Endian::Big));
                assert_eq!(codecs[1].name, "zstd");
                assert_eq!(codecs[1].configuration["level"], 3);
                assert_eq!(
                    zstd::bulk::decompress(raw, 8)?,
                    values.map(i16::to_be_bytes).as_flattened()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_the_whole_index_on_any_invalid_entry() -> Result<()> {
    let layout = ShardLayout::from_json(START_META)?;
    for (slot, offset, length) in [
        (0, 95, 8), // overlaps the index
        (0, 96, 0),
        (0, 96, 7), // wrong fixed-width size
        (0, u64::MAX, 8),
        (0, 96, u64::MAX),
        (0, u64::MAX - 2, 8),
        (4, 113, 8), // past EOF
        (4, 111, 8), // overlaps the preceding chunk
        (5, 0, 8),   // even a slot outside the array must be validated
    ] {
        let mut shard = START.to_vec();
        shard[slot * 16..slot * 16 + 8].copy_from_slice(&offset.to_be_bytes());
        shard[slot * 16 + 8..slot * 16 + 16].copy_from_slice(&length.to_be_bytes());
        assert!(
            layout.read_index(&mut Cursor::new(shard), &[1, 0]).is_err(),
            "slot {slot} {offset}+{length}"
        );
    }
    assert!(
        layout
            .read_index(&mut Cursor::new(&START[..95]), &[1, 0])
            .is_err()
    );
    for coord in [&[2, 0][..], &[0, 1], &[0], &[u64::MAX, 0]] {
        assert!(layout.read_index(&mut Cursor::new(START), coord).is_err());
    }
    Ok(())
}

#[test]
fn validates_end_boundary_and_checksum_even_when_offsets_look_valid() -> Result<()> {
    let mut metadata: Value = serde_json::from_slice(END_META)?;
    metadata["codecs"][0]["configuration"]
        .as_object_mut()
        .unwrap()
        .remove("index_location");
    let layout = ShardLayout::from_json(&serde_json::to_vec(&metadata)?)?;
    assert_eq!(layout.index_location(), IndexLocation::End);
    let mut shard = END.to_vec();
    shard[51..67].fill(0xff); // A legal missing entry, but the CRC is stale.
    assert!(
        layout
            .read_index(&mut Cursor::new(&shard), &[1, 0])
            .is_err()
    );
    // Extend the last frame into the index without overlapping any other frame.
    shard[51 + 4 * 16 + 8..51 + 5 * 16].copy_from_slice(&18u64.to_le_bytes());
    let crc = crc32c::crc32c(&shard[51..147]);
    shard[147..].copy_from_slice(&crc.to_le_bytes());
    assert!(layout.read_index(&mut Cursor::new(shard), &[1, 0]).is_err());
    Ok(())
}

#[test]
fn allows_out_of_order_chunks_gaps_and_an_index_with_no_data() -> Result<()> {
    let layout = ShardLayout::from_json(START_META)?;
    let mut shard = START.to_vec();
    shard[0..8].copy_from_slice(&112u64.to_be_bytes());
    shard[48..64].fill(0xff);
    shard[64..72].copy_from_slice(&96u64.to_be_bytes());
    let index = layout.read_index(&mut Cursor::new(shard), &[1, 0])?;
    assert_eq!(index.chunk_range(&[0, 0])?, Some(112..120));
    assert_eq!(index.chunk_range(&[1, 0])?, None);
    assert_eq!(index.chunk_range(&[1, 1])?, Some(96..104));
    let empty = layout.read_index(&mut Cursor::new([0xff; 96]), &[0, 0])?;
    assert_eq!(empty.chunk_range(&[1, 1])?, None);
    Ok(())
}

#[test]
fn rejects_invalid_grids_unsupported_codecs_and_size_overflow() -> Result<()> {
    let original: Value = serde_json::from_slice(START_META)?;
    for (field, value) in [
        ("/zarr_format", json!(2)),
        ("/node_type", json!("group")),
        ("/shape", json!([7])),
        ("/chunk_grid/name", json!("irregular")),
        ("/chunk_grid/configuration/chunk_shape", json!([0, 6])),
        (
            "/chunk_grid/configuration/chunk_shape",
            json!([1u64 << 62, 6]),
        ),
        ("/codecs/0/name", json!("bytes")),
        ("/codecs/0/configuration/chunk_shape", json!([2, 0])),
        ("/codecs/0/configuration/chunk_shape", json!([2, 4])),
        ("/codecs/0/configuration/chunk_shape", json!([2])),
        ("/codecs/0/configuration/index_location", json!("middle")),
        (
            "/codecs/0/configuration/index_codecs/0/configuration/endian",
            json!("other"),
        ),
        (
            "/codecs/0/configuration/index_codecs",
            json!([{"name":"gzip"}]),
        ),
        ("/codecs/0/configuration/codecs", json!([])),
        ("/codecs/0/configuration/codecs/0/configuration", json!({})),
        ("/storage_transformers", json!([{"name":"unknown"}])),
    ] {
        let mut meta = original.clone();
        *meta.pointer_mut(field).unwrap() = value;
        assert!(
            ShardLayout::from_json(&serde_json::to_vec(&meta)?).is_err(),
            "{meta}"
        );
    }
    Ok(())
}

#[test]
fn an_inner_checksum_alone_is_not_a_compressed_chunk() -> Result<()> {
    let mut meta: Value = serde_json::from_slice(START_META)?;
    meta["codecs"][0]["configuration"]["codecs"] = json!([
        {"name":"bytes", "configuration":{"endian":"little"}},
        {"name":"gzip", "configuration":{"level":1}},
        {"name":"crc32c"}
    ]);
    let layout = ShardLayout::from_json(&serde_json::to_vec(&meta)?)?;
    let mut shard = START.to_vec();
    shard[8..16].copy_from_slice(&4u64.to_be_bytes());
    assert!(layout.read_index(&mut Cursor::new(shard), &[1, 0]).is_err());
    Ok(())
}

#[test]
fn large_big_endian_index_uses_bounded_reads_and_one_little_endian_crc() -> Result<()> {
    let mut meta: Value = serde_json::from_slice(START_META)?;
    meta["shape"] = json!([17, 11, 5]);
    meta["chunk_grid"]["configuration"]["chunk_shape"] = meta["shape"].clone();
    let config = &mut meta["codecs"][0]["configuration"];
    config["chunk_shape"] = json!([1, 1, 1]);
    config["index_codecs"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"crc32c"}));
    let layout = ShardLayout::from_json(&serde_json::to_vec(&meta)?)?;
    let size = 17 * 11 * 5 * 16;
    let mut shard = vec![0xff; size];
    let start = (size + 4) as u64;
    shard[size - 16..size - 8].copy_from_slice(&start.to_be_bytes());
    shard[size - 8..].copy_from_slice(&2u64.to_be_bytes());
    shard.extend(crc32c::crc32c(&shard).to_le_bytes());
    shard.extend([42, 0]);
    let mut input = IndexOnly {
        shard: Cursor::new(&shard),
        start: 0,
        end: start,
    };
    let index = layout.read_index(&mut input, &[0, 0, 0])?;
    assert_eq!(index.chunk_range(&[16, 10, 4])?, Some(start..start + 2));
    Ok(())
}

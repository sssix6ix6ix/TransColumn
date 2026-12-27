#![cfg(feature = "lance")]

use anyhow::Result;
use transcolumn::lance::{Fallback, Representation, inspect_i32};

// Six pages written by pylance 15.0.0. scripts/lance-check.py reproduces
// the inputs and reads the very same file through LanceFileReader.
const FILE: &[u8] = include_bytes!("fixtures/int32.lance");

#[test]
fn mixed_pages_expose_only_independently_addressable_values() -> Result<()> {
    let blocks = inspect_i32(FILE)?;
    assert_eq!(blocks.len(), 7);
    assert_eq!(blocks.iter().map(|b| b.stored_bytes).sum::<usize>(), 4276);
    assert_eq!(blocks[0].rows, 0..1024);
    assert_eq!(
        blocks[0].representation,
        Representation::InlineBitpacking {
            bits: 10,
            packed: 76..1356,
        }
    );
    // The final slot group stores 1024 physical slots but only one live row.
    assert_eq!(blocks[1].rows, 1024..1025);
    assert_eq!(
        blocks[1].representation,
        Representation::InlineBitpacking {
            bits: 11,
            packed: 1372..2780,
        }
    );
    assert_eq!(blocks[2].rows, 1025..1049);
    let Representation::Flat { values } = &blocks[2].representation else {
        panic!("expected Flat")
    };
    let recovered: Vec<_> = FILE[values.clone()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect();
    assert_eq!(recovered, [i32::MIN, 123456, i32::MAX, -7].repeat(6));
    assert_eq!(blocks[3].representation, Representation::Constant(None));
    assert_eq!(blocks[3].null_count, Some(4));
    assert_eq!(blocks[4].representation, Representation::Constant(Some(5)));
    assert_eq!(blocks[4].null_count, Some(0));
    for block in &blocks[5..] {
        assert_eq!(
            block.representation,
            Representation::ReadValues(Fallback::DefinitionLevels)
        );
        assert_eq!(block.null_count, None);
    }
    assert_eq!(blocks[6].rows, 1364..3765);
    Ok(())
}

#[test]
fn rejects_invalid_footer_schema_and_page_ranges() {
    for n in [0, 39, 40, 71, 72, FILE.len() - 1] {
        assert!(inspect_i32(&FILE[..n]).is_err());
    }
    for from_end in [72, 64, 56, 48, 40, 32, 24, 16, 8] {
        let mut changed = FILE.to_owned();
        let pos = FILE.len() - from_end;
        changed[pos..pos + 8].fill(0xff);
        assert!(inspect_i32(&changed).is_err(), "offset -{from_end}");
    }
    for (original, replacement) in [
        (&b"int32"[..], &b"int64"[..]),
        (b"PageLayout", b"OtherThing"),
        (b"\x0a\x02\x00\x40", b"\x0a\x02\x00\x04"), // data overlaps index
        (b"\x28\x81\x08", b"\x28\x82\x08"),         // missing row between pages
    ] {
        let mut changed = FILE.to_owned();
        let pos = changed
            .windows(original.len())
            .position(|b| b == original)
            .unwrap();
        changed[pos..pos + original.len()].copy_from_slice(replacement);
        assert!(inspect_i32(&changed).is_err(), "{original:?}");
    }
}

#[test]
fn version_must_agree_with_the_mini_block_index_width() {
    let mut changed = FILE.to_owned();
    changed[FILE.len() - 6] = 1;
    assert!(inspect_i32(&changed).is_err());
}

#[test]
fn rejects_inconsistent_mini_block_headers_and_counts() {
    for (pos, byte) in [
        (0, 0x10),  // end marker before the final chunk
        (0, 0x1b),  // more rows than the page
        (4, 0x1a),  // final count does not match the remaining row
        (7, 0xff),  // size exceeds the data buffer
        (64, 1),    // levels on an all-valid page
        (66, 0),    // payload length disagrees with packed width
        (72, 33),   // width exceeds Int32
        (2882, 95), // truncated flat values
    ] {
        let mut changed = FILE.to_owned();
        changed[pos] = byte;
        assert!(inspect_i32(&changed).is_err(), "offset {pos}");
    }
}

#![cfg(feature = "fsst")]

use anyhow::Result;
use lance_fsst::fsst::FsstDecompressor;
use transcolumn::fsst::{Block, Mode, Page, Path, to_lance};
use vortex_fsst_codec::Symbol;

fn check(page: &Page<'_>, rows: &[&[u8]]) -> Result<()> {
    let decoder = FsstDecompressor::try_new(&page.table)?;
    let (bytes, offsets) = decoder.decompress_into(&page.codes, &page.offsets)?;
    assert_eq!(offsets.len(), rows.len() + 1);
    assert_eq!(offsets[0], 0);
    assert_eq!(offsets[rows.len()] as usize, bytes.len());
    for (pair, row) in offsets.windows(2).zip(rows) {
        assert_eq!(&bytes[pair[0] as usize..pair[1] as usize], *row);
    }
    Ok(())
}

#[cfg(feature = "vortex")]
#[test]
fn actual_vortex_array_reads_through_lance() -> Result<()> {
    use vortex::{
        VortexSessionDefault,
        array::{IntoArray, VortexSessionExecute, arrays::VarBinViewArray},
        encodings::fsst::{fsst_compress, fsst_train_compressor},
        session::VortexSession,
    };

    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let strings = ["Привет, мир", "東京", "", "é\0🐋", "東京"].repeat(1000);
    let input = VarBinViewArray::from_iter_str(&strings).into_array();
    let compressor = fsst_train_compressor(&input, &mut ctx)?;
    let encoded = fsst_compress(&input, &compressor, &mut ctx)?;
    let block = Block::try_from(&encoded)?;
    assert!(!block.symbols.is_empty());
    let page = to_lance(&[block], Mode::Auto)?;
    assert_eq!(page.path, Path::Borrowed);
    assert_eq!(page.codes.as_ptr(), encoded.codes_bytes().as_ptr());
    assert_eq!(page.offsets, block.offsets);
    let expected: Vec<_> = strings.iter().map(|s| s.as_bytes()).collect();
    check(&page, &expected)?;
    let full = to_lance(&[block], Mode::Reencode)?;
    assert_eq!(full.path, Path::Reencoded);
    check(&full, &expected)?;

    let nullable = VarBinViewArray::from_iter_nullable_str([Some(""), None]).into_array();
    let encoded = fsst_compress(&nullable, &compressor, &mut ctx)?;
    assert!(Block::try_from(&encoded).is_err());
    Ok(())
}

#[test]
fn all_slots_are_available_but_255_is_always_an_escape() -> Result<()> {
    let symbols: Vec<_> = (0..255).map(Symbol::from_u8).collect();
    let block = Block {
        symbols: &symbols,
        symbol_lengths: &[1; 255],
        codes: &[0, 254, 255, 255],
        offsets: &[0, 1, 4],
        lengths: &[1, 2],
    };
    let page = to_lance(&[block], Mode::Auto)?;
    assert_eq!(page.table[0], 255);
    check(&page, &[b"\0", b"\xfe\xff"])
}

#[test]
fn offsets_are_rebased_and_escapes_do_not_claim_table_entries() -> Result<()> {
    let symbols = [Symbol::from_slice(b"abcdefgh"), Symbol::from_u8(b'x')];
    let first = Block {
        symbols: &symbols,
        symbol_lengths: &[8, 1],
        codes: &[33, 0, 255, 1, 255, 255, 55],
        offsets: &[1, 1, 6],
        lengths: &[0, 10],
    };
    let other = [Symbol::from_u8(b'b'), Symbol::from_u8(b'y')];
    let last = Block {
        symbols: &other,
        symbol_lengths: &[1, 1],
        codes: &[42, 42, 1],
        offsets: &[2, 3, 3],
        lengths: &[1, 0],
    };
    let page = to_lance(&[first, last], Mode::Auto)?;
    assert_eq!(page.path, Path::Concatenated);
    assert_eq!(page.codes.as_ref(), &[0, 255, 1, 255, 255, 1]);
    assert_eq!(page.offsets, [0, 0, 5, 6, 6]);
    check(&page, &[b"", b"abcdefgh\x01\xff", b"y", b""])
}

#[test]
fn conflicting_codes_require_separate_pages_or_reencoding() -> Result<()> {
    let symbols = [Symbol::from_slice(b"abcdefgh")];
    let codes = vec![0; 4096];
    let a = Block {
        symbols: &symbols,
        symbol_lengths: &[8],
        codes: &codes,
        offsets: &[0, 4096],
        lengths: &[32768],
    };
    let b = Block {
        symbol_lengths: &[3],
        lengths: &[12288],
        ..a
    };
    let rows = [b"abcdefgh".repeat(4096), b"abc".repeat(4096)];
    for (block, row) in [a, b].into_iter().zip(&rows) {
        let page = to_lance(&[block], Mode::Auto)?;
        assert_eq!(page.path, Path::Borrowed);
        check(&page, &[row])?;
    }
    let page = to_lance(&[a, b], Mode::Auto)?;
    assert_eq!(page.path, Path::Reencoded);
    check(&page, &[&rows[0], &rows[1]])?;
    let tiny = Block {
        codes: &[0],
        offsets: &[0, 1],
        lengths: &[8],
        ..a
    };
    let plain = to_lance(&[tiny], Mode::Reencode)?;
    assert_eq!(plain.path, Path::Plain);
    check(&plain, &[b"abcdefgh"])
}

#[test]
fn rejects_malformed_rows_and_tables_before_both_paths() -> Result<()> {
    let symbols = [Symbol::from_u8(b'x')];
    let block = Block {
        symbols: &symbols,
        symbol_lengths: &[1],
        codes: &[0, 0],
        offsets: &[0, 1, 2],
        lengths: &[1, 1],
    };
    for bad in [
        Block {
            codes: &[255, 0],
            ..block
        },
        Block {
            codes: &[1, 0],
            ..block
        },
        Block {
            offsets: &[-1, 1, 2],
            ..block
        },
        Block {
            offsets: &[0, 2, 1],
            lengths: &[2, 0],
            ..block
        },
        Block {
            offsets: &[0, 1, 3],
            ..block
        },
        Block {
            offsets: &[0, 1],
            ..block
        },
        Block {
            lengths: &[0, 2],
            ..block
        },
        Block {
            symbol_lengths: &[0],
            ..block
        },
        Block {
            symbol_lengths: &[9],
            ..block
        },
        Block {
            symbol_lengths: &[],
            ..block
        },
    ] {
        for mode in [Mode::Auto, Mode::Reencode] {
            assert!(to_lance(&[block, bad], mode).is_err());
        }
    }
    let empty = Block {
        codes: &[],
        offsets: &[0],
        lengths: &[],
        ..block
    };
    check(&to_lance(&[empty], Mode::Auto)?, &[])
}

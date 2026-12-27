//! Transfer non-null Vortex FSST strings into Lance's FSST codec buffers.
//! This operates before Lance's variable-width mini-block framing.
use anyhow::{Context, Result, ensure};
use lance_fsst::fsst::{FSST_SYMBOL_TABLE_SIZE, compress_into};
use std::borrow::Cow;
use vortex_fsst_codec::{Decompressor, Symbol};

const ESCAPE: u8 = 255;
const SLOTS: usize = ESCAPE as usize;
const MAX_BYTES: usize = 64 << 20;
const MAX_ROWS: usize = 1 << 20;

/// Active symbol prefix and row buffers from a non-null Vortex FSST array.
/// Offsets count encoded bytes and may select a slice of the backing buffer.
/// Lengths count original bytes. String validity and type are external to the codec.
#[derive(Clone, Copy)]
pub struct Block<'a> {
    pub symbols: &'a [Symbol],
    pub symbol_lengths: &'a [u8],
    pub codes: &'a [u8],
    pub offsets: &'a [i32],
    pub lengths: &'a [i32],
}

/// The three buffers passed to Lance's FSST decoder for one page.
pub struct Page<'a> {
    pub table: Vec<u8>,
    pub codes: Cow<'a, [u8]>,
    pub offsets: Vec<i32>,
    pub path: Path,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Path {
    Borrowed,
    Concatenated,
    Reencoded,
    /// The Lance encoder disabled FSST for a small input.
    Plain,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Auto,
    /// Decode and train a new Lance table even if all codes are compatible.
    Reencode,
}

#[cfg(feature = "vortex")]
impl<'a> TryFrom<&'a vortex::encodings::fsst::FSSTArray> for Block<'a> {
    type Error = anyhow::Error;

    fn try_from(array: &'a vortex::encodings::fsst::FSSTArray) -> Result<Self> {
        use vortex::{
            array::{
                ArrayRef,
                arrays::Primitive,
                dtype::{DType, Nullability, PType},
            },
            encodings::fsst::FSSTArraySlotsExt,
        };
        fn ints(array: &ArrayRef) -> Result<&[i32]> {
            let values = array
                .as_opt::<Primitive>()
                .context("expected primitive FSST child")?;
            ensure!(
                values.ptype() == PType::I32 && array.is_host(),
                "expected host i32 values"
            );
            Ok(values.data().as_slice::<i32>())
        }
        ensure!(
            array.dtype() == &DType::Utf8(Nullability::NonNullable)
                && array.codes_bytes_handle().is_on_host(),
            "expected a non-nullable UTF-8 array with host codes"
        );
        Ok(Self {
            symbols: array.symbols(),
            symbol_lengths: array.symbol_lengths(),
            codes: array.codes_bytes().as_slice(),
            offsets: ints(array.codes_offsets())?,
            lengths: ints(array.uncompressed_lengths())?,
        })
    }
}

// Only codes actually used by two blocks have to agree. A literal following
// 0xff is never a code, even when its byte happens to index the table.
struct Plan {
    mapping: [Option<(u64, u8)>; SLOTS],
    conflict: bool,
    rows: usize,
    encoded: usize,
    decoded: usize,
}

impl Plan {
    fn check(&mut self, block: Block<'_>) -> Result<()> {
        let n = block.symbols.len();
        ensure!(
            n <= SLOTS
                && block.symbol_lengths.len() == n
                && block.symbol_lengths.iter().all(|len| (1..=8).contains(len)),
            "invalid FSST symbol table"
        );
        ensure!(
            block.lengths.len() <= MAX_ROWS - self.rows,
            "too many FSST rows"
        );
        self.rows += block.lengths.len();
        ensure!(
            block.offsets.len() == block.lengths.len() + 1,
            "invalid FSST offset count"
        );
        let codes = block.span()?;
        ensure!(
            codes.len() <= 2 * MAX_BYTES - self.encoded,
            "too many FSST codes"
        );
        self.encoded += codes.len();
        let mut used = [false; SLOTS];
        for (pair, &len) in block.offsets.windows(2).zip(block.lengths) {
            let row = block
                .codes
                .get(pair[0] as usize..pair[1] as usize)
                .context("invalid FSST row offsets")?;
            let len = usize::try_from(len)?;
            ensure!(len <= MAX_BYTES - self.decoded, "FSST page too large");
            ensure!(row.len() <= 2 * len, "oversized FSST row");
            ensure!(
                decoded_len(row, block.symbol_lengths, &mut used)? == len,
                "incorrect FSST row length"
            );
            self.decoded += len;
        }
        for (i, seen) in used.into_iter().enumerate().take(n) {
            if seen {
                let entry = block.entry(i);
                self.conflict |= *self.mapping[i].get_or_insert(entry) != entry;
            }
        }
        Ok(())
    }

    fn table(&self, template: Block<'_>) -> Vec<u8> {
        // Lance 15, little endian. Terminator and suffix limit are encoder
        // hints. The decoder uses the magic, the enabled flag and the count.
        let n = template.symbols.len();
        let mut table = vec![0; FSST_SYMBOL_TABLE_SIZE];
        let header = 0x4653_5354_0100_0000_u64 | n as u64;
        table[..8].copy_from_slice(&header.to_le_bytes());
        for i in 0..n {
            let (word, len) = self.mapping[i].unwrap_or_else(|| template.entry(i));
            table[8 + i * 8..16 + i * 8].copy_from_slice(&word.to_le_bytes());
            table[8 + n * 8 + i] = len;
        }
        table
    }
}

fn decoded_len(row: &[u8], lengths: &[u8], used: &mut [bool; SLOTS]) -> Result<usize> {
    let mut bytes = row.iter();
    let mut len = 0;
    while let Some(&code) = bytes.next() {
        if code == ESCAPE {
            bytes.next().context("FSST escape crosses row boundary")?;
            len += 1;
        } else {
            let index = usize::from(code);
            len += usize::from(*lengths.get(index).context("unknown FSST code")?);
            used[index] = true;
        }
    }
    Ok(len)
}

impl<'a> Block<'a> {
    fn span(self) -> Result<&'a [u8]> {
        let first = *self.offsets.first().context("missing FSST offsets")?;
        let last = *self.offsets.last().unwrap();
        self.codes
            .get(first as usize..last as usize)
            .context("invalid FSST range")
    }

    fn entry(self, i: usize) -> (u64, u8) {
        let len = self.symbol_lengths[i];
        let mask = u64::MAX >> (8 * (8 - len));
        (self.symbols[i].to_u64() & mask, len)
    }

    fn decode(self) -> Result<Vec<u8>> {
        let n = self.symbols.len();
        let mut symbols = [Symbol::ZERO; SLOTS];
        let mut lengths = [0; SLOTS];
        symbols[..n].copy_from_slice(self.symbols);
        lengths[..n].copy_from_slice(self.symbol_lengths);
        Ok(Decompressor::new(&symbols, &lengths).decompress(self.span()?))
    }
}

/// Assemble one page, preserving row order. With incompatible mappings, pass
/// each block separately to keep the original streams in distinct pages.
/// Limits per call are 2^20 rows and 64 MiB of uncompressed data.
pub fn to_lance<'a>(blocks: &[Block<'a>], mode: Mode) -> Result<Page<'a>> {
    let template = blocks
        .iter()
        .max_by_key(|b| b.symbols.len())
        .context("expected an FSST block")?;
    let mut plan = Plan {
        mapping: [None; SLOTS],
        conflict: false,
        rows: 0,
        encoded: 0,
        decoded: 0,
    };
    for &block in blocks {
        plan.check(block)?;
    }
    if plan.conflict || mode == Mode::Reencode {
        return reencode(blocks, &plan);
    }
    let mut offsets = Vec::with_capacity(plan.rows + 1);
    offsets.push(0);
    for block in blocks {
        let base = *offsets.last().unwrap();
        offsets.extend(
            block.offsets[1..]
                .iter()
                .map(|&o| base + (o - block.offsets[0])),
        );
    }
    let (codes, path) = if let [block] = blocks {
        (Cow::Borrowed(block.span()?), Path::Borrowed)
    } else {
        let mut joined = Vec::with_capacity(plan.encoded);
        for block in blocks {
            joined.extend_from_slice(block.span()?);
        }
        (Cow::Owned(joined), Path::Concatenated)
    };
    Ok(Page {
        table: plan.table(*template),
        codes,
        offsets,
        path,
    })
}

fn reencode<'a>(blocks: &[Block<'a>], plan: &Plan) -> Result<Page<'a>> {
    let mut values = Vec::with_capacity(plan.decoded);
    let mut offsets = Vec::with_capacity(plan.rows + 1);
    offsets.push(0);
    for block in blocks {
        values.extend_from_slice(&block.decode()?);
        for &length in block.lengths {
            offsets.push(offsets.last().unwrap() + length);
        }
    }
    ensure!(values.len() == plan.decoded, "incorrect FSST page length");
    let mut table = vec![0; FSST_SYMBOL_TABLE_SIZE];
    let (codes, offsets) = compress_into(&mut table, &values, &offsets)?;
    let path = if table[3] == 0 {
        Path::Plain
    } else {
        Path::Reencoded
    };
    Ok(Page {
        table,
        codes: Cow::Owned(codes),
        offsets,
        path,
    })
}

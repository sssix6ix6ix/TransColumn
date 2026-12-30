//! Standalone Lance files. With the `ipc` feature, `FILE` reads and writes
//! flat 2.2 tables. The separate Int32 inspector supports 2.1 and 2.2.
//! All inspection ranges are half-open and refer to the original file.
#[cfg(feature = "ipc")]
mod table;
#[cfg(feature = "ipc")]
pub use table::FILE;
#[cfg(feature = "lance-delta")]
mod delta;
#[cfg(feature = "lance-delta")]
pub use delta::write_delta_i32;

mod file;
mod mini;
mod proto;

use anyhow::{Context, Result, bail, ensure};
use prost::Message;
use proto::{Layout, PageLayout};
use std::ops::Range;

const ALL_VALID: i32 = 1;
const NULLABLE: i32 = 3;
const MAX_BLOCKS: usize = 1 << 20;

/// A mini-block, an inline constant, or a whole page needing a Lance reader.
#[derive(Debug, PartialEq)]
pub struct Block {
    pub page: usize,
    pub rows: Range<u64>,
    pub representation: Representation,
    /// Bytes in page buffers, including the mini-block index and padding
    /// within the chunk. Excludes the footer and alignment between buffers.
    pub stored_bytes: usize,
    /// Unknown when the definition levels would have to be decoded.
    pub null_count: Option<u64>,
}

#[derive(Debug, PartialEq)]
pub enum Representation {
    /// Little-endian signed Int32 values, excluding alignment padding.
    Flat { values: Range<usize> },
    /// FastLanes payload for 1024 slots. The row range excludes tail padding.
    InlineBitpacking { bits: u32, packed: Range<usize> },
    /// None denotes an all-NULL page.
    Constant(Option<i32>),
    /// No directly usable Int32 buffer. Read this row range through Lance.
    ReadValues(Fallback),
}

#[derive(Debug, PartialEq)]
pub enum Fallback {
    DefinitionLevels,
    Dictionary,
    Rle,
    OtherEncoding,
}

/// Locate encoded blocks without materializing values. The input may be a
/// memory-mapped file. Unsupported page encodings never expose payload ranges.
pub fn inspect_i32(bytes: &[u8]) -> Result<Vec<Block>> {
    inspect(file::parse(bytes)?)
}

fn inspect(file: file::File<'_>) -> Result<Vec<Block>> {
    let nullable = file.schema.fields[0].nullable;
    let mut blocks = Vec::new();
    let mut next_row = 0;
    let mut previous_end = 0;
    for (page, meta) in file.column.pages.into_iter().enumerate() {
        ensure!(
            meta.rows > 0 && meta.priority == next_row,
            "invalid Lance page order"
        );
        let start = next_row;
        next_row = start
            .checked_add(meta.rows)
            .filter(|&n| n <= file.rows)
            .context("invalid Lance page length")?;
        ensure!(
            meta.offsets.len() == meta.sizes.len(),
            "unpaired Lance buffers"
        );
        let mut buffers = Vec::new();
        let mut stored_bytes = 0;
        for (offset, size) in meta.offsets.into_iter().zip(meta.sizes) {
            let span = file::range(offset, size, file.data.len())?;
            ensure!(
                span.start >= previous_end,
                "overlapping or unordered Lance buffers"
            );
            previous_end = span.end;
            stored_bytes += span.len();
            buffers.push(span);
        }
        let encoding = file::direct(meta.encoding, "lance.encodings21.PageLayout")?;
        let layout = PageLayout::decode(encoding.as_slice())?
            .layout
            .context("missing Lance layout")?;
        let mut block = Block {
            page,
            rows: start..next_row,
            representation: Representation::ReadValues(Fallback::OtherEncoding),
            stored_bytes,
            null_count: None,
        };
        match layout {
            Layout::Mini(layout) => {
                ensure!(
                    layout.large == (file.minor_version == 2),
                    "mini-block index width does not match Lance version"
                );
                mini::inspect(file.data, layout, &buffers, block, nullable, &mut blocks)
                    .with_context(|| format!("Lance page {page}"))?;
                continue;
            }
            Layout::Constant(c) if buffers.is_empty() => {
                ensure!(
                    c.repetitions == 0 && c.definitions == 0,
                    "missing constant levels"
                );
                let value = match (c.layers.as_slice(), c.inline) {
                    ([ALL_VALID], Some(v)) if file.minor_version == 2 => Some(i32::from_le_bytes(
                        v.try_into().ok().context("invalid Lance Int32 constant")?,
                    )),
                    ([NULLABLE], None) if nullable => None,
                    _ => bail!("invalid Lance constant"),
                };
                block.representation = Representation::Constant(value);
                block.null_count = Some(if value.is_none() { meta.rows } else { 0 });
            }
            Layout::Constant(_) | Layout::FullZip(_) => {
                ensure!(!buffers.is_empty(), "missing Lance page data")
            }
            Layout::Blob(_) => bail!("unexpected Lance blob"),
        }
        ensure!(blocks.len() < MAX_BLOCKS, "too many Lance blocks");
        blocks.push(block);
    }
    ensure!(next_row == file.rows, "incorrect Lance row count");
    Ok(blocks)
}

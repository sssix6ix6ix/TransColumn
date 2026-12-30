use super::{
    ALL_VALID, Block, Fallback, MAX_BLOCKS, NULLABLE, Representation,
    proto::{Codec, Mini},
};
use anyhow::{Context, Result, bail, ensure};
use std::ops::Range;

fn word(bytes: &[u8]) -> u32 {
    match bytes {
        [a, b] => u16::from_le_bytes([*a, *b]).into(),
        _ => u32::from_le_bytes(bytes.try_into().unwrap()),
    }
}

fn fallback(layout: &Mini, nullable: bool) -> Result<Option<Fallback>> {
    let values = layout
        .values
        .as_ref()
        .context("missing mini-block encoding")?;
    match layout.layers.as_slice() {
        [NULLABLE] if nullable && layout.definition.is_some() => {
            return Ok(Some(Fallback::DefinitionLevels));
        }
        [ALL_VALID] if layout.definition.is_none() => {}
        _ => bail!("invalid Lance Int32 definition levels"),
    }
    if layout.dictionary.is_some() || layout.dictionary_size != 0 {
        return Ok(Some(Fallback::Dictionary));
    }
    Ok(match &values.codec {
        Some(Codec::Flat(w) | Codec::InlineBitpacking(w)) => {
            ensure!(w.bits == 32, "invalid Lance Int32 width");
            w.compression.as_ref().map(|_| Fallback::OtherEncoding)
        }
        Some(Codec::Rle(_)) => Some(Fallback::Rle),
        Some(Codec::Variable(_)) | None => Some(Fallback::OtherEncoding),
    })
}

pub(super) fn inspect(
    data: &[u8],
    layout: Mini,
    buffers: &[Range<usize>],
    mut page: Block,
    nullable: bool,
    blocks: &mut Vec<Block>,
) -> Result<()> {
    ensure!(
        layout.items == page.rows.end - page.rows.start
            && layout.repetition.is_none()
            && layout.repetition_depth == 0,
        "expected flat Lance mini-blocks"
    );
    ensure!(
        buffers.len() >= 2 && layout.buffers > 0,
        "missing mini-block buffers"
    );
    ensure!(blocks.len() < MAX_BLOCKS, "too many Lance blocks");
    if let Some(reason) = fallback(&layout, nullable)? {
        page.null_count = (layout.layers == [ALL_VALID]).then_some(0);
        page.representation = Representation::ReadValues(reason);
        blocks.push(page);
        return Ok(());
    }
    ensure!(
        layout.buffers == 1 && buffers.len() == 2,
        "unexpected mini-block buffers"
    );
    let packed = matches!(
        layout.values.and_then(|v| v.codec),
        Some(Codec::InlineBitpacking(_))
    );
    let width = if layout.large { 4 } else { 2 };
    let index = &data[buffers[0].clone()];
    walk(
        index,
        width,
        page.rows,
        buffers[1].clone(),
        MAX_BLOCKS - blocks.len(),
        |rows, span| {
            let representation = payload(
                &data[span.clone()],
                span.start,
                width,
                rows.end - rows.start,
                packed,
            )?;
            blocks.push(Block {
                page: page.page,
                rows,
                representation,
                stored_bytes: width + span.len(),
                null_count: Some(0),
            });
            Ok(())
        },
    )
}

// The inspector borrows spans from a slice, the table reader from a file.
pub(super) fn walk(
    index: &[u8],
    width: usize,
    page: Range<u64>,
    data: Range<usize>,
    limit: usize,
    mut visit: impl FnMut(Range<u64>, Range<usize>) -> Result<()>,
) -> Result<()> {
    let mut pos = data.start;
    let mut row = page.start;
    let count = index.len() / width;
    ensure!(
        count > 0 && count <= limit && index.len().is_multiple_of(width),
        "invalid mini-block index size"
    );
    for (i, entry) in index.chunks_exact(width).enumerate() {
        // The low nibble is log2(rows), or zero for the final remainder.
        // The upper bits store the number of 8-byte units minus one.
        let entry = word(entry);
        let log = entry & 15;
        let rows = if log == 0 {
            ensure!(i + 1 == count, "early end of Lance mini-blocks");
            page.end - row
        } else {
            1 << log
        };
        ensure!(
            rows > 0 && rows <= page.end - row,
            "invalid mini-block row count"
        );
        let len = ((entry >> 4) as usize + 1) * 8;
        ensure!(len <= data.end - pos, "truncated Lance mini-block");
        visit(row..row + rows, pos..pos + len)?;
        row += rows;
        pos += len;
    }
    ensure!(
        pos == data.end && row == page.end,
        "incomplete Lance mini-block coverage"
    );
    Ok(())
}

fn payload(
    chunk: &[u8],
    pos: usize,
    width: usize,
    rows: u64,
    packed: bool,
) -> Result<Representation> {
    // No levels and a single value buffer. The header occupies 8 bytes
    // including padding for both the 16-bit and 32-bit length variants.
    ensure!(chunk[..2] == [0, 0], "unexpected mini-block levels");
    let size = word(&chunk[2..2 + width]) as usize;
    ensure!(
        size >= 4 && size <= chunk.len() - 8 && chunk.len() - 8 - size < 8,
        "invalid mini-block payload size"
    );
    let start = pos + 8;
    if packed {
        let bits = word(&chunk[8..12]);
        ensure!(
            rows <= 1024 && bits <= 32 && size == 4 + 128 * bits as usize,
            "invalid Lance bitpacked payload"
        );
        Ok(Representation::InlineBitpacking {
            bits,
            packed: start + 4..start + size,
        })
    } else {
        ensure!(
            rows.checked_mul(4) == Some(size as u64),
            "invalid Lance flat payload"
        );
        Ok(Representation::Flat {
            values: start..start + size,
        })
    }
}

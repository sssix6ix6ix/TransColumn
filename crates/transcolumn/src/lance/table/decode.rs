use super::{
    ROWS,
    read::{Chunk, Levels},
};
use anyhow::{Context, Result, ensure};
use arrow_array::{
    ArrayRef, BinaryArray, StringArray, make_array, new_empty_array, new_null_array,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer};
use arrow_schema::DataType;
use std::{ops::Range, sync::Arc};

// FastLanes stores 1024 slots in parallel lanes. Each lane packs one word
// of each 128-byte stripe. Invert the permutation also used by the Int32
// reference in scripts/lance-check.py. Padding rows never reach Arrow.
fn unpack(out: &mut Vec<u8>, bytes: &[u8], width: usize, bits: usize, count: usize) -> Result<()> {
    let word = width * 8;
    ensure!(
        bits <= word && bytes.len() == 128 * bits && count <= ROWS,
        "invalid Lance bitpacked size"
    );
    let start = out.len();
    out.resize(start + count * width, 0);
    let out = &mut out[start..];
    if bits == 0 {
        return Ok(());
    }
    let lanes = 128 / width;
    for lane in 0..lanes {
        let mut pending = 0u128;
        let mut available = 0;
        let mut pos = lane * width;
        for row in 0..word {
            if available < bits {
                let mut next = [0; 8];
                next[..width].copy_from_slice(&bytes[pos..pos + width]);
                pending |= u128::from(u64::from_le_bytes(next)) << available;
                pos += 128;
                available += word;
            }
            let index = [0, 64, 32, 96, 16, 80, 48, 112][row / 8] + 128 * (row % 8) + lane;
            if index < count {
                let value = pending & ((1u128 << bits) - 1);
                out[index * width..(index + 1) * width]
                    .copy_from_slice(&value.to_le_bytes()[..width]);
            }
            pending >>= bits;
            available -= bits;
        }
    }
    Ok(())
}

fn inline(mut bytes: &[u8], width: usize, rows: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(rows * width);
    for start in (0..rows).step_by(ROWS) {
        let mut buf = [0; 8];
        buf[..width].copy_from_slice(bytes.get(..width).context("short Lance packed header")?);
        let bits = usize::try_from(u64::from_le_bytes(buf))?;
        ensure!(bits <= width * 8, "invalid Lance packed width");
        let end = width + 128 * bits;
        let payload = bytes.get(width..end).context("short Lance packed data")?;
        unpack(&mut out, payload, width, bits, ROWS.min(rows - start))?;
        bytes = &bytes[end..];
    }
    ensure!(bytes.is_empty(), "excess Lance packed data");
    Ok(out)
}

fn one_bit(data: &[u8], rows: usize) -> Result<Vec<u8>> {
    let full = rows / ROWS * 128;
    let tail = rows % ROWS;
    ensure!(
        data.len() == full + tail * 2 || data.len() == rows.div_ceil(ROWS) * 128,
        "invalid Lance level buffer"
    );
    // Writers can either keep a short tail uncompressed or pad and pack it.
    let (packed, rest) = data.split_at(if data.len() == full + tail * 2 {
        full
    } else {
        data.len()
    });
    let mut out = Vec::with_capacity(rows * 2);
    for (i, block) in packed.as_chunks::<128>().0.iter().enumerate() {
        unpack(&mut out, block, 2, 1, ROWS.min(rows - i * ROWS))?;
    }
    out.extend_from_slice(rest);
    Ok(out)
}

fn definitions(codec: Levels, data: &[u8], rows: usize) -> Result<NullBuffer> {
    let mut valid = Vec::with_capacity(rows);
    let mut add = |level: &[u8], count: usize| -> Result<()> {
        ensure!(
            matches!(level, [0, 0] | [1, 0]) && count > 0 && count <= rows - valid.len(),
            "invalid Lance definition"
        );
        valid.extend(std::iter::repeat_n(level[0] == 0, count));
        Ok(())
    };
    match codec {
        Levels::Inline => {
            for level in inline(data, 2, rows)?.as_chunks::<2>().0 {
                add(level, 1)?;
            }
        }
        Levels::Packed => {
            for level in one_bit(data, rows)?.as_chunks::<2>().0 {
                add(level, 1)?;
            }
        }
        Levels::Runs => {
            let bytes = u64::from_le_bytes(*data.first_chunk().context("short Lance run header")?);
            let size = usize::try_from(bytes)?;
            ensure!(
                size % 2 == 0 && size <= 2 * rows && data.len() == 8 + size + size / 2,
                "invalid Lance run lengths"
            );
            let (values, counts) = data[8..].split_at(size);
            for (level, count) in values.as_chunks::<2>().0.iter().zip(counts) {
                add(level, *count as usize)?;
            }
        }
        Levels::Flat => {
            ensure!(data.len() == 2 * rows, "invalid Lance definition size");
            for level in data.as_chunks::<2>().0 {
                add(level, 1)?;
            }
        }
        Levels::None => unreachable!(),
    }
    ensure!(valid.len() == rows, "incomplete Lance definitions");
    Ok(valid.into())
}

fn variable(
    ty: &DataType,
    rows: usize,
    bytes: &[u8],
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let base = (rows + 1) * 4;
    let header = bytes.get(..base).context("missing Lance offsets")?;
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut last = base;
    for entry in header.as_chunks::<4>().0 {
        let offset = u32::from_le_bytes(*entry) as usize;
        ensure!(
            offset >= last && offset <= bytes.len(),
            "invalid Lance byte range"
        );
        offsets.push((offset - base) as i32);
        last = offset;
    }
    ensure!(
        offsets[0] == 0 && bytes.len() - last < 8,
        "inconsistent Lance offsets"
    );
    let offsets = OffsetBuffer::new(offsets.into());
    let data = Buffer::from_slice_ref(&bytes[base..last]);
    if ty == &DataType::Utf8 {
        Ok(Arc::new(StringArray::try_new(offsets, data, nulls)?))
    } else {
        Ok(Arc::new(BinaryArray::try_new(offsets, data, nulls)?))
    }
}

fn fixed(ty: &DataType, rows: usize, bytes: &[u8], nulls: Option<NullBuffer>) -> Result<ArrayRef> {
    ensure!(
        ty.primitive_width().map(|w| w * rows) == Some(bytes.len()),
        "invalid Lance value size"
    );
    let data = new_empty_array(ty)
        .to_data()
        .into_builder()
        .len(rows)
        .buffers(vec![Buffer::from_slice_ref(bytes)])
        .nulls(nulls)
        .build()?;
    Ok(make_array(data))
}

pub(super) fn array(
    ty: &DataType,
    rows: usize,
    chunk: Chunk,
    load: impl FnOnce(Range<usize>) -> Result<Vec<u8>>,
) -> Result<ArrayRef> {
    let (data, levels, packed) = match chunk {
        Chunk::Constant(None) => return Ok(new_null_array(ty, rows)),
        Chunk::Constant(Some(value)) => return fixed(ty, rows, &value.repeat(rows), None),
        Chunk::Mini {
            span,
            levels,
            packed,
        } => (load(span)?, levels, packed),
    };
    // One buffer and no repetitions. Both headers occupy eight bytes once
    // padded. Definition levels precede the aligned value payload.
    let count = u16::from_le_bytes(data[..2].try_into()?) as usize;
    let (size_pos, start, nulls) = if matches!(levels, Levels::None) {
        ensure!(count == 0, "unexpected Lance levels");
        (2, 8, None)
    } else {
        ensure!(count == rows, "invalid Lance definition count");
        let size = u16::from_le_bytes(data[2..4].try_into()?) as usize;
        let defs = data
            .get(8..8 + size)
            .context("truncated Lance definitions")?;
        (
            4,
            8 + size.next_multiple_of(8),
            Some(definitions(levels, defs, rows)?),
        )
    };
    let size = u32::from_le_bytes(data[size_pos..size_pos + 4].try_into()?) as usize;
    ensure!(
        start <= data.len() && size <= data.len() - start && data.len() - start - size < 8,
        "invalid Lance payload size"
    );
    let bytes = &data[start..start + size];
    if packed {
        let width = ty.primitive_width().context("invalid packed type")?;
        fixed(ty, rows, &inline(bytes, width, rows)?, nulls)
    } else if ty.primitive_width().is_some() {
        fixed(ty, rows, bytes, nulls)
    } else {
        variable(ty, rows, bytes, nulls)
    }
}

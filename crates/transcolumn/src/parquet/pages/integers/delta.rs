use anyhow::{Context, Result, ensure};

use super::bits::{pack, put_unsigned, unpack, unsigned};

// Deltas wrap at the *physical* width, including unsigned logical types.
// Sign-extend each INT32 back to i64 before comparing signed deltas.
fn narrow(value: i64, width: usize) -> i64 {
    if width == 4 {
        i64::from(value as i32)
    } else {
        value
    }
}

fn signed(data: &mut &[u8], width: usize) -> Result<i64> {
    let n = unsigned(data)?;
    let value = (n >> 1) as i64 ^ -((n & 1) as i64);
    ensure!(
        narrow(value, width) == value,
        "integer outside physical range"
    );
    Ok(value)
}

fn put_signed(out: &mut Vec<u8>, value: i64) {
    put_unsigned(out, ((value << 1) ^ (value >> 63)) as u64);
}

pub(super) fn decode(
    mut data: &[u8],
    count: usize,
    width: usize,
    out: &mut Vec<i64>,
) -> Result<()> {
    decode_stream(&mut data, count, width, out)?;
    ensure!(data.is_empty(), "trailing delta data");
    Ok(())
}

// BYTE_ARRAY pages concatenate one or two DELTA_BINARY_PACKED streams
// with the raw payload, without storing the stream lengths separately.
pub(super) fn decode_stream(
    data: &mut &[u8],
    count: usize,
    width: usize,
    out: &mut Vec<i64>,
) -> Result<()> {
    visit_stream(data, count, width, |value| {
        out.push(value);
        Ok(())
    })
}

pub(in crate::parquet::pages) fn visit_stream(
    data: &mut &[u8],
    count: usize,
    width: usize,
    mut visit: impl FnMut(i64) -> Result<()>,
) -> Result<()> {
    if count == 0 && data.is_empty() {
        return Ok(());
    }
    let block = usize::try_from(unsigned(data)?)?;
    let minis = usize::try_from(unsigned(data)?)?;
    ensure!(
        block > 0
            && block.is_multiple_of(128)
            && minis > 0
            && block.is_multiple_of(minis)
            && (block / minis).is_multiple_of(32),
        "invalid delta block dimensions"
    );
    let mini = block / minis;
    ensure!(
        unsigned(data)? == count as u64,
        "incorrect delta value count"
    );
    let mut value = signed(data, width)?;
    if count != 0 {
        visit(value)?;
    }
    let mut remaining = count.saturating_sub(1);
    while remaining > 0 {
        let min = signed(data, width)?;
        let widths = data.split_off(..minis).context("truncated delta widths")?;
        for &bits in widths {
            if remaining == 0 {
                // Widths for unused mini-blocks need not be zero.
                break;
            }
            ensure!(usize::from(bits) <= width * 8, "invalid delta width");
            let n = remaining.min(mini);
            for offset in unpack(data, bits, mini, n)? {
                let delta = min.wrapping_add(offset as i64);
                value = narrow(value.wrapping_add(delta), width);
                visit(value)?;
            }
            remaining -= n;
        }
    }
    Ok(())
}

pub(super) fn encode(values: &[i64], width: usize, block: usize, minis: usize, out: &mut Vec<u8>) {
    let mini = block / minis;
    let mut previous = values.first().copied().unwrap_or_default();
    put_unsigned(out, block as u64);
    put_unsigned(out, minis as u64);
    put_unsigned(out, values.len() as u64);
    put_signed(out, previous);

    let mut deltas = Vec::with_capacity(block);
    for chunk in values.get(1..).unwrap_or_default().chunks(block) {
        deltas.clear();
        let mut min = i64::MAX;
        for &value in chunk {
            let delta = narrow(value.wrapping_sub(previous), width);
            min = min.min(delta);
            deltas.push(delta);
            previous = value;
        }
        put_signed(out, min);
        let widths = out.len();
        out.resize(widths + minis, 0);
        for (i, group) in deltas.chunks(mini).enumerate() {
            let offsets = group.iter().map(|d| d.wrapping_sub(min) as u64);
            let max = offsets.clone().max().unwrap();
            let bits = (u64::BITS - max.leading_zeros()) as u8;
            out[widths + i] = bits;
            pack(out, bits, mini, offsets);
        }
    }
}

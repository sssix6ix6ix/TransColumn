use anyhow::{Context, Result, bail, ensure};

pub(super) fn unsigned(data: &mut &[u8]) -> Result<u64> {
    let mut n = 0;
    for shift in (0..64).step_by(7) {
        let b = *data.split_off_first().context("truncated integer")?;
        ensure!(shift < 63 || b <= 1, "varint overflow");
        n |= u64::from(b & 127) << shift;
        if b < 128 {
            return Ok(n);
        }
    }
    bail!("invalid varint")
}

pub(super) fn put_unsigned(out: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

// Both hybrid literals and delta mini-blocks are little-endian bit streams
// with whole groups of eight values. Ignore the last group's unused slots.
pub(super) fn unpack<'a>(
    data: &mut &'a [u8],
    bits: u8,
    slots: usize,
    count: usize,
) -> Result<impl Iterator<Item = u64> + 'a> {
    ensure!(
        bits <= 64 && count <= slots && slots.is_multiple_of(8),
        "invalid bit packing"
    );
    let len = (slots / 8)
        .checked_mul(bits.into())
        .context("packed length overflow")?;
    let mut bytes = data
        .split_off(..len)
        .context("truncated bit stream")?
        .iter();
    let mut buffer = 0u128;
    let mut buffered = 0;
    let mask = (1u128 << bits) - 1;
    Ok((0..count).map(move |_| {
        while buffered < bits {
            // The complete padded range was checked before making the iterator.
            buffer |= u128::from(*bytes.next().unwrap()) << buffered;
            buffered += 8;
        }
        let value = buffer & mask;
        buffer >>= bits;
        buffered -= bits;
        value as u64
    }))
}

pub(super) fn pack(out: &mut Vec<u8>, bits: u8, slots: usize, values: impl Iterator<Item = u64>) {
    if bits == 0 {
        return;
    }
    let end = out.len() + (slots / 8) * usize::from(bits);
    let mut buffer = 0u128;
    let mut buffered = 0;
    for value in values {
        buffer |= u128::from(value) << buffered;
        buffered += bits;
        if buffered >= 64 {
            out.extend_from_slice(&(buffer as u64).to_le_bytes());
            buffer >>= 64;
            buffered -= 64;
        }
    }
    out.extend_from_slice(&buffer.to_le_bytes()[..usize::from(buffered.div_ceil(8))]);
    out.resize(end, 0);
}

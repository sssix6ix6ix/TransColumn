//! ORC byte RLE (PRESENT) and unsigned integer RLE (LENGTH and dictionary DATA).
use anyhow::{Context, Result, ensure};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use prost::encoding::decode_varint;

fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    input.split_off(..count).context("truncated ORC RLE run")
}

fn byte(input: &mut &[u8]) -> Result<u8> {
    Ok(take(input, 1)?[0])
}

// Byte runs expand to a big-endian bit stream. Arrow bitmaps are little-endian.
pub(super) fn present(mut input: &[u8], rows: usize) -> Result<NullBuffer> {
    let size = rows.div_ceil(8);
    let mut map = Vec::with_capacity(size);
    while !input.is_empty() {
        let header = byte(&mut input)? as i8;
        if header < 0 {
            let literal = take(&mut input, header.unsigned_abs() as usize)?;
            map.extend(literal.iter().map(|b| b.reverse_bits()));
        } else {
            let value = byte(&mut input)?.reverse_bits();
            map.resize(map.len() + header as usize + 3, value);
        }
        ensure!(map.len() <= size, "excess ORC PRESENT bytes");
    }
    ensure!(map.len() == size, "short ORC PRESENT stream");
    Ok(NullBuffer::new(arrow_buffer::BooleanBuffer::new(
        map.into(),
        0,
        rows,
    )))
}

const WIDTHS: [usize; 32] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28,
    30, 32, 40, 48, 56, 64,
];

fn big_endian(input: &mut &[u8], bytes: usize) -> Result<u64> {
    Ok(take(input, bytes)?
        .iter()
        .fold(0, |v, &b| (v << 8) | u64::from(b)))
}

// Each packed section is byte-aligned, with padding at its low end.
fn unpack(input: &mut &[u8], width: usize, out: &mut [u64]) -> Result<()> {
    let mut bits = 0;
    let mut acc = 0u128;
    let mask = (1u128 << width) - 1;
    for value in out {
        while bits < width {
            acc = acc << 8 | u128::from(byte(input)?);
            bits += 8;
        }
        bits -= width;
        *value = ((acc >> bits) & mask) as u64;
    }
    Ok(())
}

fn v1(input: &mut &[u8], header: i8, run: &mut [u64]) -> Result<()> {
    if header < 0 {
        for value in run {
            *value = decode_varint(input)?;
        }
    } else {
        let delta = i128::from(byte(input)? as i8);
        let base = i128::from(decode_varint(input)?);
        for (i, value) in run.iter_mut().enumerate() {
            *value = (base + delta * i as i128).try_into()?;
        }
    }
    Ok(())
}

fn delta(input: &mut &[u8], width: usize, run: &mut [u64]) -> Result<()> {
    let first = decode_varint(input)?;
    let raw = decode_varint(input)?;
    let step = ((raw >> 1) as i64) ^ -((raw & 1) as i64);
    run[0] = first;
    if width == 1 {
        // Width code 0 denotes a fixed delta, including a constant run.
        for i in 1..run.len() {
            run[i] = run[i - 1]
                .checked_add_signed(step)
                .context("invalid fixed ORC delta")?;
        }
    } else {
        ensure!(run.len() >= 2, "missing ORC delta base");
        run[1] = first
            .checked_add_signed(step)
            .context("invalid ORC delta base")?;
        unpack(input, width, &mut run[2..])?;
        for i in 2..run.len() {
            run[i] = if step < 0 {
                run[i - 1].checked_sub(run[i])
            } else {
                run[i - 1].checked_add(run[i])
            }
            .context("invalid ORC delta")?;
        }
    }
    Ok(())
}

fn patches(
    input: &mut &[u8],
    run: &mut [u64],
    width: usize,
    patch: usize,
    header: u8,
) -> Result<()> {
    let gap = usize::from(header >> 5) + 1;
    let count = usize::from(header & 31);
    let packed = WIDTHS
        .into_iter()
        .find(|&w| w >= gap + patch)
        .context("invalid ORC patch width")?;
    ensure!(count > 0 && patch + width <= 64, "invalid ORC patch list");
    let mut entries = [0; 31];
    unpack(input, packed, &mut entries[..count])?;
    let mut index = 0;
    let mut continued = false;
    for &entry in &entries[..count] {
        let skip = entry >> patch;
        ensure!(skip < 1 << gap, "invalid ORC patch gap");
        index += skip as usize;
        let high = entry & ((1 << patch) - 1);
        continued = skip == 255 && high == 0;
        if !continued {
            let value = run.get_mut(index).context("ORC patch outside run")?;
            *value |= high << width;
        }
    }
    ensure!(!continued, "unterminated ORC patch gap");
    Ok(())
}

fn patched_base(input: &mut &[u8], width: usize, run: &mut [u64]) -> Result<()> {
    let header = byte(input)?;
    let base_bytes = usize::from(header >> 5) + 1;
    let patch = WIDTHS[usize::from(header & 31)];
    let list = byte(input)?;
    let raw = big_endian(input, base_bytes)?;
    let sign = 1 << (base_bytes * 8 - 1);
    let base = if raw & sign == 0 {
        i128::from(raw)
    } else {
        -i128::from(raw ^ sign)
    };
    unpack(input, width, run)?;
    patches(input, run, width, patch, list)?;
    for v in run {
        *v = (base + i128::from(*v)).try_into()?;
    }
    Ok(())
}

fn decode_run(input: &mut &[u8], v2: bool, buf: &mut [u64; 512]) -> Result<usize> {
    let h = byte(input)?;
    if !v2 {
        let n = if h < 128 {
            h as usize + 3
        } else {
            256 - h as usize
        };
        v1(input, h as i8, &mut buf[..n])?;
        return Ok(n);
    }
    if h >> 6 == 0 {
        let n = usize::from(h & 7) + 3;
        buf[..n].fill(big_endian(input, usize::from(h >> 3) + 1)?);
        return Ok(n);
    }
    let n = ((usize::from(h & 1) << 8) | usize::from(byte(input)?)) + 1;
    let width = WIDTHS[usize::from((h >> 1) & 31)];
    match h >> 6 {
        1 => unpack(input, width, &mut buf[..n])?,
        2 => patched_base(input, width, &mut buf[..n])?,
        _ => delta(input, width, &mut buf[..n])?,
    }
    Ok(n)
}

// Keep one run across batch boundaries. Both LENGTH and dictionary DATA
// must consume exactly the expected number of integers, including the last run.
pub(super) struct Integers<'a> {
    input: &'a [u8],
    v2: bool,
    run: [u64; 512],
    next: usize,
    count: usize,
}

impl<'a> Integers<'a> {
    pub(super) fn new(input: &'a [u8], v2: bool) -> Self {
        Self {
            input,
            v2,
            run: [0; 512],
            next: 0,
            count: 0,
        }
    }

    pub(super) fn read(&mut self) -> Result<u64> {
        if self.next == self.count {
            self.count = decode_run(&mut self.input, self.v2, &mut self.run)?;
            self.next = 0;
        }
        let value = self.run[self.next];
        self.next += 1;
        Ok(value)
    }

    pub(super) fn exhausted(&self) -> bool {
        self.next == self.count && self.input.is_empty()
    }
}

pub(super) fn offsets(
    input: &[u8],
    v2: bool,
    rows: usize,
    valid: Option<&NullBuffer>,
) -> Result<OffsetBuffer<i32>> {
    let mut lengths = Integers::new(input, v2);
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut end = 0i32;
    offsets.push(end);
    for i in 0..rows {
        if valid.is_none_or(|v| v.is_valid(i)) {
            end = end
                .checked_add(i32::try_from(lengths.read()?)?)
                .context("ORC DATA exceeds i32 offsets")?;
        }
        offsets.push(end);
    }
    ensure!(lengths.exhausted(), "excess ORC LENGTH values");
    Ok(OffsetBuffer::new(offsets.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_skip_nulls_and_preserve_empty_strings() -> Result<()> {
        // Decreasing V1 run [2, 1, 0] followed by literals [0, 130].
        let map = present(&[0xff, 0xec], 6)?;
        assert_eq!(
            offsets(&[0, 255, 2, 254, 0, 130, 1], false, 6, Some(&map))?.as_ref(),
            &[0, 2, 3, 3, 3, 3, 133]
        );
        let repeated = present(&[0, 0x81], 24)?;
        assert_eq!(repeated.null_count(), 18);
        assert!(repeated.is_valid(7) && repeated.is_valid(8));
        Ok(())
    }

    #[test]
    fn all_v2_run_kinds_and_byte_padding() -> Result<()> {
        // Short repeat, 2-bit direct, patched base (index 2, high bits 3),
        // fixed decreasing delta, then variable delta [1, 2, 5, 7].
        let input = [
            0, 5, 0x42, 2, 0x6c, 0x82, 3, 1, 0x21, 1, 0x1b, 0xb0, 0xc0, 2, 4, 1, 0xc2, 3, 1, 2,
            0xe0,
        ];
        let expected = [5, 5, 5, 1, 2, 3, 1, 2, 15, 4, 4, 3, 2, 1, 2, 5, 7];
        let actual = offsets(&input, true, expected.len(), None)?;
        assert_eq!(
            actual.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>(),
            expected
        );
        for end in 0..input.len() {
            assert!(offsets(&input[..end], true, expected.len(), None).is_err());
        }
        Ok(())
    }

    #[test]
    fn malformed_lengths_and_present_are_errors() {
        assert!(present(&[255], 1).is_err());
        assert!(present(&[0, 0], 1).is_err());
        assert!(offsets(&[0, 255, 1], false, 3, None).is_err());
        assert!(offsets(&[255, 128], false, 1, None).is_err());
        assert!(offsets(&[0, 0], true, 2, None).is_err());
        assert!(offsets(&[0xc0, 2, 1, 1], true, 3, None).is_err());
        assert!(offsets(&[0x82, 1, 1, 0x21, 1, 0x1b, 0xb0], true, 2, None).is_err());
        assert!(offsets(&[0x18, 0x7f, 0xff, 0xff, 0xff], true, 3, None).is_err());
    }
}

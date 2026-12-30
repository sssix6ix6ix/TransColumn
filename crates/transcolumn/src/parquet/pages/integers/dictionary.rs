use std::collections::HashMap;

use anyhow::{Context, Result, ensure};

use super::bits::{pack, put_unsigned, unpack, unsigned};

pub(super) fn decode<T: Clone>(
    mut data: &[u8],
    mut count: usize,
    dict: &[T],
    out: &mut Vec<T>,
) -> Result<()> {
    if count == 0 && data.is_empty() {
        return Ok(());
    }
    let bits = *data.split_off_first().context("missing dictionary width")?;
    ensure!(bits <= 32, "invalid dictionary width");
    while count > 0 {
        let header = u32::try_from(unsigned(&mut data)?)?;
        let len = (header >> 1) as usize;
        ensure!(len != 0, "empty dictionary run");
        if header & 1 == 0 {
            ensure!(len <= count, "excess dictionary run");
            let n = usize::from(bits.div_ceil(8));
            let mut bytes = [0; 4];
            bytes[..n].copy_from_slice(data.split_off(..n).context("truncated dictionary run")?);
            let id = u32::from_le_bytes(bytes);
            ensure!(
                u64::from(id) < (1u64 << bits),
                "dictionary index exceeds width"
            );
            let value = dict
                .get(id as usize)
                .context("invalid dictionary index")?
                .clone();
            out.extend(std::iter::repeat_n(value, len));
            count -= len;
        } else {
            ensure!(len <= count.div_ceil(8), "excess dictionary literals");
            let slots = len.checked_mul(8).context("dictionary length overflow")?;
            let n = slots.min(count);
            for id in unpack(&mut data, bits, slots, n)? {
                out.push(
                    dict.get(id as usize)
                        .context("invalid dictionary index")?
                        .clone(),
                );
            }
            count -= n;
        }
    }
    ensure!(data.is_empty(), "trailing dictionary data");
    Ok(())
}

pub(super) struct Dictionary {
    pub entries: Vec<u8>,
    pub distinct: usize,
    ids: Vec<u32>,
    bits: u8,
}

impl Dictionary {
    pub(super) fn build<T: Eq + std::hash::Hash + Copy>(
        values: impl Iterator<Item = T>,
        append: impl Fn(T, &mut Vec<u8>) -> Option<()>,
    ) -> Option<Self> {
        let mut entries = Vec::new();
        let mut ids = Vec::new();
        let mut map = HashMap::new();
        for value in values {
            let next = map.len() as u32;
            let id = *map.entry(value).or_insert(next);
            if id == next {
                append(value, &mut entries)?;
            }
            ids.push(id);
        }
        let bits = (usize::BITS - map.len().checked_sub(1)?.leading_zeros()).max(1) as u8;
        Some(Self {
            entries,
            ids,
            bits,
            distinct: map.len(),
        })
    }

    pub(super) fn encode(&self, start: usize, count: usize, out: &mut Vec<u8>) {
        out.push(self.bits);
        let ids = &self.ids[start..start + count];
        let mut literals = 0;
        let mut pos = 0;
        while pos + 8 <= count {
            let id = ids[pos];
            if ids[pos..pos + 8].iter().all(|&n| n == id) {
                self.literals(&ids[literals..pos], out);
                let mut end = pos + 8;
                while end < count && ids[end] == id {
                    end += 1;
                }
                put_unsigned(out, ((end - pos) as u64) << 1);
                out.extend_from_slice(&id.to_le_bytes()[..self.bits.div_ceil(8) as usize]);
                pos = end;
                literals = end;
            } else {
                pos += 8;
            }
        }
        self.literals(&ids[literals..], out);
    }

    fn literals(&self, ids: &[u32], out: &mut Vec<u8>) {
        if !ids.is_empty() {
            let groups = ids.len().div_ceil(8);
            put_unsigned(out, (groups as u64) << 1 | 1);
            pack(
                out,
                self.bits,
                groups * 8,
                ids.iter().copied().map(u64::from),
            );
        }
    }
}

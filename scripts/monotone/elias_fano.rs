use super::{Encoded, STRIDE};

pub struct EliasFano {
    len: usize,
    width: u32,
    low: Vec<u64>,
    high: Vec<u64>,
    select: Vec<usize>,
}

impl EliasFano {
    // Combine packed low bits with the position of the i-th one.
    fn value(&self, i: usize, position: usize) -> u64 {
        let high = (position - i) as u64;
        if self.width == 0 {
            return high;
        }
        let bit = i * self.width as usize;
        let shift = bit % 64;
        let mut low = self.low[bit / 64] >> shift;
        if shift + self.width as usize > 64 {
            low |= self.low[bit / 64 + 1] << (64 - shift);
        }
        (high << self.width) | (low & ((1 << self.width) - 1))
    }
}

impl Encoded for EliasFano {
    const NAME: &str = "Elias-Fano";

    fn encode(ids: &[u64]) -> Option<Self> {
        if !ids.is_sorted() {
            return None;
        }
        let len = ids.len();
        let max = ids.last().copied().unwrap_or(0);
        let width = (max / len.max(1) as u64).checked_ilog2().unwrap_or(0);
        let low_bits = len.checked_mul(width as usize)?;
        let high_bits = len.checked_add((max >> width) as usize)?;
        let mut low = vec![0; low_bits.div_ceil(64)];
        let mut high = vec![0; high_bits.div_ceil(64)];
        let mut select = Vec::with_capacity(len.div_ceil(STRIDE));
        for (i, &id) in ids.iter().enumerate() {
            let position = (id >> width) as usize + i;
            high[position / 64] |= 1 << (position % 64);
            if i % STRIDE == 0 {
                select.push(position);
            }
            if width > 0 {
                let bit = i * width as usize;
                let shift = bit % 64;
                let bits = id & ((1 << width) - 1);
                low[bit / 64] |= bits << shift;
                if shift + width as usize > 64 {
                    low[bit / 64 + 1] |= bits >> (64 - shift);
                }
            }
        }
        Some(Self {
            len,
            width,
            low,
            high,
            select,
        })
    }

    fn decode(&self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.len);
        for (i, mut word) in self.high.iter().copied().enumerate() {
            while word != 0 {
                ids.push(self.value(ids.len(), 64 * i + word.trailing_zeros() as usize));
                word &= word - 1;
            }
        }
        ids
    }

    fn get_id(&self, i: usize) -> u64 {
        let start = self.select[i / STRIDE];
        let mut rank = i % STRIDE;
        let mut k = start / 64;
        let mut word = self.high[k] & (u64::MAX << (start % 64));
        loop {
            let ones = word.count_ones() as usize;
            if rank < ones {
                for _ in 0..rank {
                    word &= word - 1;
                }
                return self.value(i, k * 64 + word.trailing_zeros() as usize);
            }
            rank -= ones;
            k += 1;
            word = self.high[k];
        }
    }

    fn bytes(&self) -> (usize, usize) {
        (
            4 + 8 * (self.low.len() + self.high.len()),
            8 * self.select.len(),
        )
    }
}

#[test]
fn equal_values_occupy_distinct_high_bits() {
    let ef = EliasFano::encode(&[2, 2, 5, 16]).unwrap();
    assert_eq!(ef.width, 2);
    assert_eq!(ef.low, [0b00_01_10_10]);
    assert_eq!(ef.high, [0b1000_1011]);
    assert_eq!(ef.select, [0]);
}

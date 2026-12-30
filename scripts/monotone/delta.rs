use super::{Encoded, STRIDE};

trait Stream: Default {
    const NAME: &str;
    fn bytes(&self) -> usize;
    // Return the offset at which this block starts.
    fn push_block(&mut self, gaps: &[u64]) -> Option<usize>;
    fn read(&self, start: usize, offset: usize, count: usize) -> impl Iterator<Item = u64>;
}

pub struct Delta<S> {
    stream: S,
    restart: Vec<(usize, u64)>,
    len: usize,
}

impl<S: Stream> Encoded for Delta<S> {
    const NAME: &str = S::NAME;

    fn encode(ids: &[u64]) -> Option<Self> {
        let mut stream = S::default();
        let mut restart = Vec::with_capacity(ids.len().div_ceil(STRIDE));
        let mut gaps = [0; STRIDE];
        let mut prev = 0;
        for block in ids.chunks(STRIDE) {
            let base = prev;
            for (gap, &id) in gaps.iter_mut().zip(block) {
                *gap = id.checked_sub(prev)?;
                prev = id;
            }
            restart.push((stream.push_block(&gaps[..block.len()])?, base));
        }
        Some(Self {
            stream,
            restart,
            len: ids.len(),
        })
    }

    fn decode(&self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.len);
        let mut id = 0;
        for gap in self.stream.read(0, 0, self.len) {
            id += gap;
            ids.push(id);
        }
        ids
    }

    fn get_id(&self, i: usize) -> u64 {
        let block = i / STRIDE;
        let (offset, base) = self.restart[block];
        base + self
            .stream
            .read(block * STRIDE, offset, i % STRIDE + 1)
            .sum::<u64>()
    }

    fn bytes(&self) -> (usize, usize) {
        (self.stream.bytes(), 16 * self.restart.len())
    }
}

// High nibble selects (count, width). The zero-bit selectors emit zeros.
const MODES: [(usize, u32); 16] = [
    (240, 0),
    (120, 0),
    (60, 1),
    (30, 2),
    (20, 3),
    (15, 4),
    (12, 5),
    (10, 6),
    (8, 7),
    (7, 8),
    (6, 10),
    (5, 12),
    (4, 15),
    (3, 20),
    (2, 30),
    (1, 60),
];

#[derive(Default)]
pub struct Simple8b(Vec<u64>);

impl Stream for Simple8b {
    const NAME: &str = "Simple8b";

    fn bytes(&self) -> usize {
        self.0.len() * 8
    }

    fn push_block(&mut self, mut gaps: &[u64]) -> Option<usize> {
        let offset = self.0.len();
        while !gaps.is_empty() {
            let mode = MODES.iter().position(|&(n, bits)| {
                n <= gaps.len() && gaps[..n].iter().all(|&d| d < (1 << bits))
            })?;
            let (n, bits) = MODES[mode];
            let mut word = (mode as u64) << 60;
            for (i, &gap) in gaps[..n].iter().enumerate() {
                word |= gap << (i as u32 * bits);
            }
            self.0.push(word);
            gaps = &gaps[n..];
        }
        Some(offset)
    }

    fn read(&self, _: usize, offset: usize, count: usize) -> impl Iterator<Item = u64> {
        self.0[offset..]
            .iter()
            .flat_map(|&word| {
                let (n, bits) = MODES[(word >> 60) as usize];
                let mask = (1 << bits) - 1;
                (0..n).map(move |i| (word >> (i as u32 * bits)) & mask)
            })
            .take(count)
    }
}

#[derive(Default)]
pub struct StreamVByte {
    controls: Vec<u8>,
    data: Vec<u8>,
}

impl Stream for StreamVByte {
    const NAME: &str = "StreamVByte";

    fn bytes(&self) -> usize {
        self.controls.len() + self.data.len()
    }

    fn push_block(&mut self, gaps: &[u64]) -> Option<usize> {
        let offset = self.data.len();
        for group in gaps.chunks(4) {
            let mut control = 0;
            for (i, &gap) in group.iter().enumerate() {
                let v = u32::try_from(gap).ok()?;
                let len = 4 - (v.leading_zeros() / 8).min(3) as usize;
                control |= ((len - 1) as u8) << (2 * i);
                self.data.extend_from_slice(&v.to_le_bytes()[..len]);
            }
            self.controls.push(control);
        }
        Some(offset)
    }

    fn read(&self, start: usize, mut offset: usize, count: usize) -> impl Iterator<Item = u64> {
        self.controls[start / 4..]
            .iter()
            .flat_map(|&ctrl| (0..4).map(move |i| 1 + ((ctrl >> (2 * i)) & 3) as usize))
            .take(count)
            .map(move |len| {
                let bytes = &self.data[offset..offset + len];
                offset += len;
                match *bytes {
                    [a] => u64::from(a),
                    [a, b] => u16::from_le_bytes([a, b]) as u64,
                    [a, b, c] => u32::from_le_bytes([a, b, c, 0]) as u64,
                    [a, b, c, d] => u32::from_le_bytes([a, b, c, d]) as u64,
                    _ => unreachable!(),
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_table_and_payload_order() {
        for (mode, (n, bits)) in MODES.into_iter().enumerate() {
            let max = (1 << bits) - 1;
            let mut stream = Simple8b::default();
            stream.push_block(&vec![max; n]).unwrap();
            assert_eq!(
                stream.0,
                [(mode as u64) << 60 | ((1 << (n as u32 * bits)) - 1)]
            );
            assert!(stream.read(0, 0, n).eq(std::iter::repeat_n(max, n)));
        }
        let mut stream = Simple8b::default();
        stream.push_block(&[5, 9]).unwrap();
        assert_eq!(stream.0, [(14 << 60) | (9 << 30) | 5]);
    }

    #[test]
    fn split_controls_and_little_endian_payload() {
        let mut stream = StreamVByte::default();
        stream
            .push_block(&[0, 256, 65536, 0x12345678, 255])
            .unwrap();
        assert_eq!(stream.controls, [0b11_10_01_00, 0]);
        assert_eq!(stream.data, [0, 0, 1, 0, 0, 1, 0x78, 0x56, 0x34, 0x12, 255]);
    }
}

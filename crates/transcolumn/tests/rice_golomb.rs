//! CFF-94. Compare encoded value streams, without wrappers or page compression.
#![cfg(feature = "ipc")]

use std::{hint::black_box, process::Command, time::Instant};

use bytes::Bytes;
use parquet::{
    data_type::Int32Type,
    decoding::{Decoder, DeltaBitPackDecoder},
    encoding::{DeltaBitPackEncoder, Encoder},
    util::bit_util::{BitReader, BitWriter},
};

fn parquet_encode(input: &[i32]) -> Bytes {
    let mut encoder = DeltaBitPackEncoder::<Int32Type>::new();
    encoder.put(input).unwrap();
    encoder.flush_buffer().unwrap()
}

fn parquet_decode(data: Bytes) -> Vec<i32> {
    let mut decoder = DeltaBitPackDecoder::<Int32Type>::new();
    decoder.set_data(data, 0).unwrap();
    let mut output = vec![0; decoder.values_left()];
    assert_eq!(decoder.get(&mut output).unwrap(), output.len());
    output
}

// The same stream works for Rice (m = 2^k) and general Golomb divisors.
// Restrict the search to small deltas. Compare one divisor per stream
// with one per 128 deltas, the default Parquet i32 block size.
const RICE: &[u32] = &[1, 2, 4, 8, 16, 32];
const ESCAPE: u32 = 31;
const BLOCK: usize = 128;

#[derive(Clone, Copy)]
struct Code {
    m: u32,
    k: u32,
    cutoff: u32,
}

impl Code {
    fn new(m: u32) -> Self {
        let k = m.ilog2();
        Self {
            m,
            k,
            cutoff: (2 << k) - m,
        }
    }

    fn split(self, x: u32) -> (u32, u32) {
        if self.m.is_power_of_two() {
            (x >> self.k, x & (self.m - 1))
        } else {
            (x / self.m, x % self.m)
        }
    }

    fn bits(self, x: u32) -> u64 {
        let (q, r) = self.split(x);
        if q >= ESCAPE {
            return u64::from(ESCAPE + 32);
        }
        u64::from(q + 1 + self.k + u32::from(r >= self.cutoff))
    }

    fn write(self, writer: &mut BitWriter, x: u32) {
        let (q, r) = self.split(x);
        if q >= ESCAPE {
            // The 31st zero replaces the terminator. Never emit a huge unary run.
            writer.put_value(0, ESCAPE as usize);
            writer.put_value(u64::from(x), 32);
            return;
        }
        writer.put_value(1 << q, q as usize + 1);
        // BitWriter is LSB first. Emit the k-bit prefix before the optional bit.
        if r < self.cutoff {
            writer.put_value(u64::from(r), self.k as usize);
        } else {
            let long = u64::from(r + self.cutoff);
            writer.put_value(long >> 1, self.k as usize);
            writer.put_value(long & 1, 1);
        }
    }

    fn read(self, reader: &mut BitReader) -> Option<u32> {
        let mut q = 0;
        while reader.get_value::<u32>(1)? == 0 {
            q += 1;
            if q == ESCAPE {
                return reader.get_value(32);
            }
        }
        let mut r = reader.get_value::<u32>(self.k as usize)?;
        if r >= self.cutoff {
            r = (r << 1) + reader.get_value::<u32>(1)? - self.cutoff;
        }
        Some(q * self.m + r)
    }
}

fn choose(candidates: &[u32], deltas: &[u32]) -> Code {
    candidates
        .iter()
        .copied()
        .map(Code::new)
        .min_by_key(|code| deltas.iter().map(|&x| code.bits(x)).sum::<u64>())
        .unwrap()
}

fn zigzag_deltas(values: &[i32]) -> Vec<u32> {
    values
        .windows(2)
        .map(|pair| {
            let d = pair[1].wrapping_sub(pair[0]);
            ((d << 1) ^ (d >> 31)) as u32
        })
        .collect()
}

fn encode(values: &[i32], candidates: &[u32], local: bool) -> Bytes {
    let mut writer = BitWriter::new(values.len());
    writer.put_vlq_int(values.len() as u64);
    writer.put_zigzag_vlq_int(i64::from(values.first().copied().unwrap_or_default()));
    writer.put_value(u64::from(local), 8);
    let deltas = zigzag_deltas(values);
    for block in deltas.chunks(if local { BLOCK } else { usize::MAX }) {
        let code = choose(candidates, block);
        writer.put_value(u64::from(code.m), 8);
        for &x in block {
            code.write(&mut writer, x);
        }
    }
    writer.consume().into()
}

fn decode(data: Bytes) -> Option<Vec<i32>> {
    let len = data.len();
    let mut reader = BitReader::new(data);
    let n = usize::try_from(reader.get_vlq_int().ok()??).ok()?;
    let mut current = i32::try_from(reader.get_zigzag_vlq_int().ok()??).ok()?;
    let span = match reader.get_value::<u32>(8)? {
        0 => usize::MAX,
        1 => BLOCK,
        _ => return None,
    };
    // At least one bit per delta, even when m = 1.
    if n > len.checked_mul(8)? {
        return None;
    }
    let mut values = vec![0; n];
    if let Some((first, tail)) = values.split_first_mut() {
        *first = current;
        for block in tail.chunks_mut(span) {
            let m = reader.get_value::<u32>(8)?;
            if m == 0 {
                return None;
            }
            let code = Code::new(m);
            for value in block {
                let x = code.read(&mut reader)?;
                let delta = (x >> 1) as i32 ^ -((x & 1) as i32);
                current = current.wrapping_add(delta);
                *value = current;
            }
        }
    }
    (reader.get_byte_offset() == len).then_some(values)
}

fn synthetic() -> Vec<i32> {
    let mut state = 42u32;
    let mut value = 0i32;
    let mut values = vec![value];
    for _ in 0..65_536 {
        // Count nonzero pairs of random bits before the first zero pair.
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let pairs = (state | (state >> 1)) & 0x5555_5555;
        let step = (pairs | 0xaaaa_aaaa).trailing_ones() as i32 / 2;
        let delta = if state >> 31 == 0 { step } else { -step };
        value = value.wrapping_add(delta);
        values.push(value);
    }
    values
}

fn with_outliers(values: &[i32]) -> Vec<i32> {
    // A square wave adds +/- 2^29 to precisely every 1024th difference.
    values
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if i & 1024 == 0 {
                x
            } else {
                x.wrapping_add(1 << 29)
            }
        })
        .collect()
}

fn word_offsets() -> Vec<i32> {
    let source = Command::new("git")
        .args(["show", "9af116b23caf7522ce2ca4b0f4b98fb51fbaac80:README.md"])
        .output()
        .unwrap();
    assert!(source.status.success(), "fetch the README revision first");
    let data = source.stdout;
    let offsets = (0..data.len())
        .filter(|&i| {
            !data[i].is_ascii_whitespace() && (i == 0 || data[i - 1].is_ascii_whitespace())
        })
        .map(|i| i32::try_from(i).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), 14470);
    offsets
}

fn ns_per_value<T>(n: usize, mut operation: impl FnMut() -> T) -> f64 {
    black_box(operation());
    let repeats = 2_000_000_usize.div_ceil(n);
    let mut samples = [0.0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..repeats {
            black_box(operation());
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / (n * repeats) as f64;
    }
    samples.sort_by(f64::total_cmp);
    samples[3]
}

fn measure(
    name: &str,
    values: &[i32],
    encode: impl Fn(&[i32]) -> Bytes,
    decode: impl Fn(Bytes) -> Vec<i32>,
) {
    let data = encode(values);
    assert_eq!(decode(data.clone()), values);
    let write = ns_per_value(values.len(), || encode(black_box(values)));
    let read = ns_per_value(values.len(), || decode(black_box(data.clone())));
    println!(
        "{name:15} {:7} bytes {write:6.2} {read:6.2} ns/value",
        data.len()
    );
}

#[test]
#[ignore = "release measurement, needs the pinned Git revision"]
fn benchmark() {
    let small = synthetic();
    let words = word_offsets();
    let inputs = [
        ("small", &small),
        ("small + jumps", &with_outliers(&small)),
        ("words", &words),
        ("words + jumps", &with_outliers(&words)),
    ];
    let golomb = (1..=32).collect::<Vec<_>>();
    for (name, values) in inputs {
        println!("{name} n={}", values.len());
        measure("Parquet", values, parquet_encode, parquet_decode);
        for (codec, candidates) in [("Rice", RICE), ("Golomb", &golomb)] {
            let deltas = zigzag_deltas(values);
            let code = choose(candidates, &deltas);
            let escapes = deltas.iter().filter(|&&x| x / code.m >= ESCAPE).count();
            let unary_bits = deltas
                .iter()
                .map(|&x| u64::from(x / code.m) + 1)
                .sum::<u64>();
            println!(
                "global m={} escapes={escapes} uncapped_unary_bits={unary_bits}",
                code.m
            );
            for local in [false, true] {
                let span = if local { "128" } else { "global" };
                measure(
                    &format!("{codec} {span}"),
                    values,
                    |data| encode(data, candidates, local),
                    |data| decode(data).unwrap(),
                );
            }
        }
    }
}

#[test]
fn extremes_and_block_boundaries() {
    let mut input = [i32::MIN, i32::MAX, 0, -1, 1, i32::MIN, 0]
        .into_iter()
        .cycle()
        .take(258)
        .collect::<Vec<_>>();
    let golomb = (1..=32).collect::<Vec<_>>();
    for _ in 0..2 {
        for n in [0, 1, 2, 7, 128, 129, 130, 257, 258] {
            let values = &input[..n];
            assert_eq!(parquet_decode(parquet_encode(values)), values);
            for candidates in [RICE, &golomb] {
                for local in [false, true] {
                    let data = encode(values, candidates, local);
                    assert_eq!(decode(data).unwrap(), values);
                }
            }
        }
        input.fill(0);
    }
}

#[test]
fn truncated_remainder_and_escape_boundary() {
    for m in 1..=32 {
        let code = Code::new(m);
        let mut writer = BitWriter::new(0);
        let inputs = (0..=(ESCAPE + 1) * m).chain([u32::MAX]);
        let mut bits = 0;
        for x in inputs.clone() {
            code.write(&mut writer, x);
            bits += code.bits(x);
        }
        let bytes = writer.consume();
        assert_eq!(bytes.len() as u64, bits.div_ceil(8));
        let mut reader = BitReader::from(bytes);
        for x in inputs {
            assert_eq!(code.read(&mut reader), Some(x));
        }
    }
}

#[test]
fn reject_missing_data_and_zero_divisor() {
    let data = encode(&[0, i32::MIN, 1], RICE, false);
    for n in 0..data.len() {
        assert!(decode(data.slice(..n)).is_none());
    }
    let mut bad = data.to_vec();
    bad[3] = 0;
    assert!(decode(bad.into()).is_none());
}

#[test]
fn known_codes_in_lsb_first_bytes() {
    // m=3, x=0..5: 10 110 111 010 0110 0111 (in order of transmission).
    // m=4, x=0..3: 100 110 101 111.
    for (m, n, bytes) in [(3, 6, &[0xed, 0x32, 0x07][..]), (4, 4, &[0x59, 0x0f])] {
        let mut writer = BitWriter::new(0);
        for x in 0..n {
            Code::new(m).write(&mut writer, x);
        }
        assert_eq!(writer.consume(), bytes);
    }
}

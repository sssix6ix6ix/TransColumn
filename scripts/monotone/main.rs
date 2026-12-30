//! In-memory experiment on generated inputs. No file format or external decoder.
#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
compile_error!("The CPU clock and index byte counts assume Linux x86-64 LP64");

mod delta;
mod elias_fano;
#[cfg(test)]
mod tests;

use delta::{Delta, Simple8b, StreamVByte};
use elias_fano::EliasFano;
use std::hint::black_box;

// Fits a full Simple8b run and an integral number of Stream VByte control bytes.
const STRIDE: usize = 240;

// Sparse positions in scripts/dv-fixtures/Generate.java, also checked by
// crates/transcolumn/tests/deletion_vectors.rs.
const SPARSE: [u64; 7] = [
    0,
    2,
    65_536,
    4_294_967_295,
    4_294_967_296,
    4_294_967_303,
    4_294_967_304,
];

trait Encoded: Sized {
    const NAME: &str;
    fn encode(ids: &[u64]) -> Option<Self>;
    fn decode(&self) -> Vec<u64>;
    // Only called for a valid ordinal.
    fn get_id(&self, i: usize) -> u64;
    // Buffer lengths in bytes, excluding common external row count and allocator overhead.
    fn bytes(&self) -> (usize, usize); // data, index
}

impl Encoded for Vec<u64> {
    const NAME: &str = "u64";

    fn encode(ids: &[u64]) -> Option<Self> {
        Some(ids.to_vec())
    }

    fn decode(&self) -> Vec<u64> {
        self.clone()
    }

    fn get_id(&self, i: usize) -> u64 {
        self[i]
    }

    fn bytes(&self) -> (usize, usize) {
        (8 * self.len(), 0)
    }
}

// POSIX clock() reports process CPU in millionths of a second.
fn cpu_us() -> i64 {
    unsafe extern "C" {
        fn clock() -> std::os::raw::c_long;
    }
    // SAFETY: On Linux x86-64 clock_t is long and clock takes no arguments.
    let ticks = unsafe { clock() };
    assert!(ticks >= 0, "CPU clock unavailable");
    ticks
}

fn median_ns<T>(runs: usize, operations: usize, mut f: impl FnMut() -> T) -> f64 {
    black_box(f());
    let mut times = [0; 7];
    for elapsed in &mut times {
        let start = cpu_us();
        for _ in 0..runs {
            black_box(f());
        }
        *elapsed = cpu_us() - start;
    }
    times.sort_unstable();
    times[3] as f64 * 1000.0 / (runs * operations) as f64
}

fn checked_encode<C: Encoded>(ids: &[u64]) -> C {
    let data = C::encode(ids).unwrap();
    assert_eq!(data.decode(), ids);
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(data.get_id(i), id, "{} at {i}", C::NAME);
    }
    data
}

fn compare<C: Encoded>(case: &str, ids: &[u64], queries: &[usize]) {
    let data = checked_encode::<C>(ids);
    let encode = median_ns(16, ids.len(), || C::encode(black_box(ids)).unwrap());
    let decode = median_ns(16, ids.len(), || black_box(&data).decode());
    let lookup = median_ns(2, queries.len(), || {
        let data = black_box(&data);
        black_box(queries)
            .iter()
            .map(|&i| data.get_id(i))
            .fold(0u64, u64::wrapping_add)
    });
    let (bytes, index) = data.bytes();
    println!(
        "{case}\t{}\t{}\t{index}\t{encode:.2}\t{decode:.2}\t{lookup:.2}",
        C::NAME,
        bytes + index
    );
}

fn main() {
    const N: usize = 131_072;
    let mut state = 102u32;
    let queries: Vec<_> = (0..65_536)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> (32 - N.ilog2())) as usize
        })
        .collect();

    println!("case\tcodec\tbytes\tindex_bytes\tencode_ns/id\tdecode_ns/id\tget_ns/query");
    for (case, ids) in [
        ("dense", (100..100 + N as u64).collect::<Vec<_>>()),
        (
            "gaps",
            (0..N)
                .map(|i| SPARSE[i % SPARSE.len()] + (i / SPARSE.len()) as u64 * 4_294_967_305)
                .collect(),
        ),
        ("repeats", (0..N as u64).map(|i| i / 256).collect()),
    ] {
        compare::<Vec<u64>>(case, &ids, &queries);
        compare::<Delta<Simple8b>>(case, &ids, &queries);
        compare::<Delta<StreamVByte>>(case, &ids, &queries);
        compare::<EliasFano>(case, &ids, &queries);
    }
}

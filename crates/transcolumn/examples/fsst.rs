//! Linux, single-threaded. Measure conversion of two Vortex-style FSST blocks.
//! Input generation and the independent Lance read are outside the timed loop.
use anyhow::{Context, Result, bail, ensure};
use lance_fsst::fsst::FsstDecompressor;
use std::{fs, hint::black_box, time::Instant};
use transcolumn::fsst::{Block, Mode, Page, Path, to_lance};
use vortex_fsst_codec::Compressor;

const REPEATS: usize = 20;
const ROWS: usize = 65536;

struct Input {
    rows: Vec<String>,
    compressor: Compressor,
    codes: Vec<u8>,
    offsets: Vec<i32>,
    lengths: Vec<i32>,
}

impl Input {
    fn new(prefix: &str) -> Self {
        let rows: Vec<_> = (0..128)
            .map(|i| format!("{prefix}/{i:03}/products/details?region=eu&lang=ru"))
            .collect();
        let compressor = Compressor::train(&rows.iter().map(|s| s.as_bytes()).collect());
        let compressed: Vec<_> = rows
            .iter()
            .map(|s| compressor.compress(s.as_bytes()))
            .collect();
        let mut codes = Vec::new();
        let mut offsets = vec![0];
        let mut lengths = Vec::new();
        for i in 0..ROWS {
            let j = i % rows.len();
            codes.extend_from_slice(&compressed[j]);
            offsets.push(codes.len() as i32);
            lengths.push(rows[j].len() as i32);
        }
        Self {
            rows,
            compressor,
            codes,
            offsets,
            lengths,
        }
    }

    fn block(&self) -> Block<'_> {
        Block {
            symbols: self.compressor.symbol_table(),
            symbol_lengths: self.compressor.symbol_lengths(),
            codes: &self.codes,
            offsets: &self.offsets,
            lengths: &self.lengths,
        }
    }
}

fn verify(page: &Page<'_>, inputs: &[&Input]) -> Result<()> {
    let reader = FsstDecompressor::try_new(&page.table)?;
    let (values, offsets) = reader.decompress_into(&page.codes, &page.offsets)?;
    ensure!(offsets.len() == ROWS * inputs.len() + 1);
    for (i, pair) in offsets.windows(2).enumerate() {
        let rows = &inputs[i / ROWS].rows;
        ensure!(
            &values[pair[0] as usize..pair[1] as usize] == rows[i % ROWS % rows.len()].as_bytes()
        );
    }
    Ok(())
}

fn cpu_ns() -> Result<u64> {
    let stat = fs::read_to_string("/proc/self/schedstat")?;
    Ok(stat
        .split_whitespace()
        .next()
        .context("missing Linux CPU time")?
        .parse()?)
}

fn main() -> Result<()> {
    let case = std::env::args()
        .nth(1)
        .context("expected shared, full, conflict or split")?;
    let (other, mode, path) = match case.as_str() {
        "shared" => (false, Mode::Auto, Path::Concatenated),
        "full" => (false, Mode::Reencode, Path::Reencoded),
        "conflict" => (true, Mode::Auto, Path::Reencoded),
        "split" => (true, Mode::Auto, Path::Borrowed),
        _ => bail!("expected shared, full, conflict or split"),
    };
    let first = "https://example.org/catalog/customer";
    let second = if other {
        "https://samples.net/profile/merchant"
    } else {
        first
    };
    let a = Input::new(first);
    let b = Input::new(second);
    let blocks = [a.block(), b.block()];
    let batch = if path == Path::Borrowed { 1 } else { 2 };
    let convert = || {
        blocks
            .chunks(batch)
            .map(|part| to_lance(part, mode))
            .collect::<Result<Vec<_>>>()
    };
    drop(black_box(convert()?));
    let cpu = cpu_ns()?;
    let start = Instant::now();
    for _ in 0..REPEATS {
        drop(black_box(convert()?));
    }
    let wall = start.elapsed().as_secs_f64() * 1000.0 / REPEATS as f64;
    let cpu = (cpu_ns()? - cpu) as f64 / 1e6 / REPEATS as f64;
    let status = fs::read_to_string("/proc/self/status")?;
    let peak = status
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))
        .context("missing peak RSS")?;
    let pages = convert()?;
    let mut output = 0;
    for (page, inputs) in pages.iter().zip([&a, &b].chunks(batch)) {
        ensure!(
            page.path == path,
            "unexpected conversion path {:?}",
            page.path
        );
        verify(page, inputs)?;
        output += page.codes.len() + page.table.len() + page.offsets.len() * 4;
    }
    println!(
        "{case} {path:?} codes={} output={output} wall_ms={wall:.3} cpu_ms={cpu:.3} peak={}",
        a.codes.len() + b.codes.len(),
        peak.trim()
    );
    Ok(())
}

//! Single-thread Linux measurements. Return a fresh result for untimed verification.
use anyhow::{Context, Result};
use std::{fs, hint::black_box, time::Instant};

fn cpu_ns() -> Result<u64> {
    let stat = fs::read_to_string("/proc/self/schedstat")?;
    Ok(stat
        .split_whitespace()
        .next()
        .context("missing Linux CPU time")?
        .parse()?)
}

pub fn run<T>(repeats: usize, mut convert: impl FnMut() -> Result<T>) -> Result<(T, String)> {
    drop(black_box(convert()?));
    let cpu = cpu_ns()?;
    let start = Instant::now();
    for _ in 0..repeats {
        drop(black_box(convert()?));
    }
    let wall = start.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
    let cpu = (cpu_ns()? - cpu) as f64 / 1e6 / repeats as f64;
    let status = fs::read_to_string("/proc/self/status")?;
    let peak = status
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))
        .context("missing peak RSS")?;
    let stats = format!("wall_ms={wall:.3} cpu_ms={cpu:.3} peak={}", peak.trim());
    Ok((convert()?, stats))
}

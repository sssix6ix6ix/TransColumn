//! Measure complete output selection on Linux. See scripts/parquet-operation-check.py.
use std::{env, fs, path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use transcolumn::{
    Compression,
    parquet_optimization::{IntegerBudget, Mode, Operation, Options, optimize},
};

fn counter(status: &str, name: &str) -> Result<u64> {
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix(name))
        .and_then(|value| value.split_whitespace().next())
        .with_context(|| format!("missing {name} in /proc"))?;
    Ok(value.parse()?)
}

fn io_bytes() -> Result<(u64, u64)> {
    let io = fs::read_to_string("/proc/self/io")?;
    Ok((counter(&io, "rchar:")?, counter(&io, "wchar:")?))
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let (operation, compression) = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("convert") => (Operation::Convert, Some(Compression::Zstd)),
        Some("merge") => (Operation::Merge, None),
        Some("compact") => {
            let target_bytes = args
                .next()
                .and_then(|s| s.into_string().ok())
                .context("expected target bytes")?
                .parse()?;
            (Operation::Compact { target_bytes }, None)
        }
        _ => bail!("expected convert, merge or compact"),
    };
    let mut budget = IntegerBudget::default();
    let mode = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("fast") => Mode::Fast,
        Some("balanced") => Mode::Balanced,
        Some("smallest") => Mode::Smallest,
        Some("zero") => {
            budget.max_trial_bytes = Some(0);
            Mode::Balanced
        }
        _ => bail!("expected fast, balanced, smallest or zero"),
    };
    let options = Options {
        mode,
        compression,
        ..Options::default()
    };
    let output = args.next().context("expected output")?;
    let inputs: Vec<_> = args.map(PathBuf::from).collect();
    let (r, w) = io_bytes()?;
    let start = Instant::now();
    let report = optimize(&inputs, output, operation, options, None, budget)?;
    let elapsed = start.elapsed();
    let (read, written) = io_bytes()?;
    println!(
        "{}",
        serde_json::json!({
            "outcome": format!("{:?}", report.outcome),
            "baseline_bytes": report.baseline_bytes,
            "candidate_bytes": report.candidate_bytes,
            "written_bytes": report.written_bytes,
            "baseline_parts": report.baseline_parts,
            "candidate_parts": report.candidate_parts,
            "written_parts": report.written_parts,
            "seconds": elapsed.as_secs_f64(),
            "read_chars": read - r,
            "written_chars": written - w,
        })
    );
    Ok(())
}

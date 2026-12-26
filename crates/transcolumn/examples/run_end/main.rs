use anyhow::{Context, Result, ensure};
use transcolumn::parquet_to_vortex::{Mode, convert};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input = args.next().context("expected INPUT.parquet")?;
    let output = args.next().context("expected OUTPUT.vortex")?;
    let mode = match args.next().as_deref() {
        None => Mode::Auto,
        Some("--arrow") => Mode::Arrow,
        Some("--u32") => Mode::U32,
        Some("--stock") => Mode::Stock,
        Some(flag) => anyhow::bail!("unknown option {flag}"),
    };
    ensure!(args.next().is_none(), "unexpected argument");
    let report = convert(input, output, mode)?;
    for line in report.decisions {
        println!("{line}");
    }
    println!("seconds {}", report.write_seconds);
    Ok(())
}

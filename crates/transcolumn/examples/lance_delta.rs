//! Try the all-Flat Int32 path on one standalone Lance file.
use anyhow::{Context, Result, ensure};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().context("expected a Lance input path")?;
    let output = args.next().context("expected a Parquet output path")?;
    let option = args.next();
    ensure!(
        option.as_ref().is_none_or(|arg| arg == "--measure") && args.next().is_none(),
        "expected only input, output and optional --measure"
    );
    transcolumn::lance::write_delta_i32(&std::fs::read(input)?, output)?;
    if option.is_some() {
        let status = std::fs::read_to_string("/proc/self/status")?;
        let peak = status.lines().find_map(|s| s.strip_prefix("VmHWM:"));
        println!("{}", peak.context("missing Linux peak RSS")?.trim());
    }
    Ok(())
}

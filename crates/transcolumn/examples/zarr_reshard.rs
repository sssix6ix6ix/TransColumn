//! Move encoded chunks using a destination zarr.json, reporting physical work.
use anyhow::{Context, Result, bail};
use serde_json::json;
use std::time::Instant;
use transcolumn::zarr::reshard;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (args, measure) = match args.as_slice() {
        [paths @ .., flag] if flag == "--measure" && paths.len() == 3 => (paths, true),
        paths => (paths, false),
    };
    let [input, output, metadata] = args else {
        bail!("expected INPUT_DIRECTORY OUTPUT_DIRECTORY TARGET_ZARR_JSON [--measure]");
    };
    let start = Instant::now();
    let stats = reshard(input, output, &std::fs::read(metadata)?)?;
    let elapsed = start.elapsed();
    let mut report = json!({
        "copied_chunks": stats.copied_chunks,
        "decoded_chunks": stats.decoded_chunks,
        "copied_bytes": stats.copied_bytes,
        "written_shards": stats.written_shards,
    });
    if measure {
        // wait4 can include the Python parent's RSS before exec.
        let status = std::fs::read_to_string("/proc/self/status")?;
        let peak = status
            .lines()
            .find_map(|s| s.strip_prefix("VmHWM:"))
            .and_then(|s| s.split_whitespace().next())
            .context("missing Linux peak RSS")?;
        report["seconds"] = json!(elapsed.as_secs_f64());
        report["peak_rss_bytes"] = json!(peak.parse::<u64>()? * 1024);
    }
    println!("{report}");
    Ok(())
}

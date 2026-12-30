//! Compare integer encodings in all chunks or in a list of group:column pairs.
//! See scripts/parquet-integer-check.py for cross-reader checks and measurements.
use std::{env, fs, path::PathBuf, time::Instant};

use anyhow::{Context, Result};
use transcolumn::parquet_optimization::{Chunk, Encoding, Mode, Options, optimize_integers};

fn coordinates(pair: &str) -> Result<Chunk> {
    let (group, column) = pair.split_once(':').context("expected group:column")?;
    Ok(Chunk {
        row_group: group.parse()?,
        column: column.parse()?,
    })
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let output = args.next().context("expected output path")?;
    let selection = args
        .next()
        .context("expected all, balanced, smallest or group:column,...")?;
    let selection = selection.to_str().context("expected ASCII coordinates")?;
    let selected = match selection {
        "all" | "balanced" | "smallest" => None,
        list => Some(
            list.split(',')
                .map(coordinates)
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    let inputs = args.map(PathBuf::from).collect::<Vec<_>>();
    let options = Options {
        mode: if selection == "balanced" {
            Mode::Balanced
        } else {
            Mode::Smallest
        },
        ..Options::default()
    };
    let start = Instant::now();
    let report = optimize_integers(&inputs, output, options, selected.as_deref())?;
    if matches!(selection, "balanced" | "smallest") {
        let elapsed = start.elapsed();
        // Linux wait4 may include the Python parent's peak before exec.
        let status = fs::read_to_string("/proc/self/status")?;
        let peak = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .and_then(|s| s.split_whitespace().next())
            .context("missing peak RSS")?;
        println!(
            "{}",
            serde_json::json!({
                "mode": selection,
                "seconds": elapsed.as_secs_f64(),
                "peak_rss_bytes": peak.parse::<u64>()? * 1024,
                "decoded_chunks": report.values().filter(|c| c.decoded).count(),
                "sampled_values": report.values().map(|c| c.sampled_values).sum::<usize>(),
                "whole_trials": report.values().flat_map(|c| &c.trials).filter(|t| t.bytes.is_some()).count(),
                "trial_bytes": report.values().map(|c| c.trial_bytes).sum::<u64>(),
            })
        );
        return Ok(());
    }
    for (chunk, choice) in report {
        let encoding = match choice.encoding {
            None => "baseline",
            Some(Encoding::PLAIN) => "PLAIN",
            Some(Encoding::DELTA_BINARY_PACKED) => "DELTA_BINARY_PACKED",
            Some(Encoding::RLE_DICTIONARY) => "RLE_DICTIONARY",
            Some(_) => "other",
        };
        print!("{}:{} {encoding}", chunk.row_group, chunk.column);
        if let (Some(size), Some(minis)) = (choice.block_size, choice.mini_blocks) {
            print!(" {size}/{minis}");
        }
        if let Some(reason) = choice.skip_reason {
            print!(" {reason:?}");
        }
        println!(" {} -> {} bytes", choice.baseline_bytes, choice.bytes);
    }
    Ok(())
}

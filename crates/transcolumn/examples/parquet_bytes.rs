//! Compare complete files and expose per-column trials to parquet-bytes-check.py.
use std::env;

use anyhow::{Context, Result, bail};
use serde_json::json;
use transcolumn::parquet_optimization::{Encoding, Mode, Operation, Options, optimize};

fn name(encoding: Encoding) -> &'static str {
    match encoding {
        Encoding::PLAIN => "PLAIN",
        Encoding::RLE_DICTIONARY => "RLE_DICTIONARY",
        Encoding::DELTA_LENGTH_BYTE_ARRAY => "DELTA_LENGTH_BYTE_ARRAY",
        Encoding::DELTA_BYTE_ARRAY => "DELTA_BYTE_ARRAY",
        _ => "other",
    }
}

fn main() -> Result<()> {
    let [mode, input, output]: [std::ffi::OsString; 3] = env::args_os()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected MODE INPUT OUTPUT"))?;
    let mode = match mode.to_str().context("invalid mode")? {
        "fast" => Mode::Fast,
        "balanced" => Mode::Balanced,
        "smallest" => Mode::Smallest,
        _ => bail!("expected fast, balanced or smallest"),
    };
    let report = optimize(
        &[input],
        output,
        Operation::Merge,
        Options {
            mode,
            ..Default::default()
        },
        None,
        Default::default(),
    )?;
    let choices = report
        .choices
        .iter()
        .map(|(chunk, choice)| {
            let trials = choice
                .trials
                .iter()
                .map(|trial| (name(trial.encoding), trial.bytes))
                .collect::<Vec<_>>();
            json!({
                "group": chunk.row_group,
                "column": chunk.column,
                "chosen": choice.encoding.map(name).unwrap_or("baseline"),
                "skipped": choice.skip_reason.map(|reason| format!("{reason:?}")),
                "trials": trials,
            })
        })
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({
            "outcome":format!("{:?}", report.outcome),
            "baseline":report.baseline_bytes,
            "written":report.written_bytes,
            "choices":choices,
        })
    );
    Ok(())
}

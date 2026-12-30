//! Compare integer encodings in all chunks or in a list of group:column pairs.
//! See scripts/parquet-integer-check.py for cross-reader checks and measurements.
use std::{env, path::PathBuf};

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
    let selection = args.next().context("expected all or group:column,...")?;
    let selected = match selection.to_str().context("expected ASCII coordinates")? {
        "all" => None,
        list => Some(
            list.split(',')
                .map(coordinates)
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    let inputs = args.map(PathBuf::from).collect::<Vec<_>>();
    let options = Options {
        mode: Mode::Smallest,
        ..Options::default()
    };
    let report = optimize_integers(&inputs, output, options, selected.as_deref())?;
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

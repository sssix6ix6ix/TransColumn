//! Rewrite the middle column of the first and third row groups.
//! See scripts/parquet-selective-check.py for independent readers.
use std::{env, path::PathBuf};

use anyhow::{Context, Result};
use transcolumn::parquet_optimization::{Chunk, rewrite_byte_stream_split};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let output = args.next().context("expected output path")?;
    let inputs: Vec<_> = args.map(PathBuf::from).collect();
    let selected = [0, 2].map(|row_group| Chunk {
        row_group,
        column: 1,
    });
    for (chunk, outcome) in rewrite_byte_stream_split(&inputs, output, &selected)? {
        println!("{chunk:?} {outcome:?}");
    }
    Ok(())
}

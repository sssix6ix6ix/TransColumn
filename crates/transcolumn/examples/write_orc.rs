//! Write ORC stripes from either of the built-in Arrow batch readers.
use std::{env, path::Path};

use anyhow::{Context, Result, bail, ensure};
use transcolumn::{OrcWriteOptions, routing::Format, write_orc};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let format = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("parquet") => Format::Parquet,
        Some("ipc") => Format::IpcFile,
        _ => bail!("usage: write_orc parquet|ipc INPUT OUTPUT STRIPE_ROWS"),
    };
    let input = args.next().context("missing input path")?;
    let output = args.next().context("missing output path")?;
    let rows = args.next().context("missing stripe size in rows")?;
    ensure!(args.next().is_none(), "unexpected extra argument");
    let options = OrcWriteOptions {
        stripe_rows: rows.to_str().context("invalid stripe size")?.parse()?,
        ..Default::default()
    };
    let open = format.reader().context("reader unavailable")?;
    write_orc(open(Path::new(&input))?, output, options)
}

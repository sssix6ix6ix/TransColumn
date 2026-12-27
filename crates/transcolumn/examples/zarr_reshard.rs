//! Move encoded chunks using a destination zarr.json, reporting physical work.
use anyhow::{Result, bail};
use serde_json::json;
use transcolumn::zarr::reshard;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [input, output, metadata] = args.as_slice() else {
        bail!("expected INPUT_DIRECTORY OUTPUT_DIRECTORY TARGET_ZARR_JSON");
    };
    let stats = reshard(input, output, &std::fs::read(metadata)?)?;
    println!(
        "{}",
        json!({
            "copied_chunks": stats.copied_chunks,
            "decoded_chunks": stats.decoded_chunks,
            "copied_bytes": stats.copied_bytes,
            "written_shards": stats.written_shards,
        })
    );
    Ok(())
}

//! Run each writer in a fresh process so that the high-water marks are independent.
use std::{env, fs, process::Command, sync::Arc};

use anyhow::{Context, Result};
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use transcolumn::{open_vortex, write_vortex};
use vortex::{
    VortexSessionDefault,
    arrow::ArrowSessionExt,
    file::WriteOptionsSessionExt,
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    session::VortexSession,
};

const ROWS: u64 = 8192;

fn input(count: u64) -> impl RecordBatchReader {
    let schema = Arc::new(Schema::new(vec![
        Field::new("index", DataType::UInt64, false),
        Field::new("value", DataType::UInt64, false),
        Field::new("city", DataType::Utf8, true),
    ]));
    let batches = (0..count).map({
        let schema = schema.clone();
        move |block| {
            let rows = block * ROWS..(block + 1) * ROWS;
            let ids = UInt64Array::from_iter_values(rows.clone());
            let values = UInt64Array::from_iter_values(
                rows.clone().map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            );
            let cities = StringArray::from_iter(rows.map(|i| {
                (i % 7 != 0).then_some(["Paris", "Oslo", "Омск", "東京"][i as usize % 4])
            }));
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(ids), Arc::new(values), Arc::new(cities)],
            )
        }
    });
    RecordBatchIterator::new(batches, schema)
}

#[test]
#[ignore = "Linux peak RSS and file size comparison, run with --nocapture"]
fn compare_vortex_writers() -> Result<()> {
    let Ok(mode) = env::var("TRANSCOLUMN_VORTEX_WRITER") else {
        for count in [32, 256] {
            for mode in ["arrow", "stock"] {
                let status = Command::new(env::current_exe()?)
                    .args([
                        "--ignored",
                        "--exact",
                        "measure::compare_vortex_writers",
                        "--nocapture",
                    ])
                    .env("TRANSCOLUMN_VORTEX_WRITER", mode)
                    .env("TRANSCOLUMN_VORTEX_BATCHES", count.to_string())
                    .status()?;
                assert!(status.success());
            }
        }
        return Ok(());
    };
    let count = env::var("TRANSCOLUMN_VORTEX_BATCHES")?.parse()?;
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("measured.vortex");
    let source = input(count);
    if mode == "stock" {
        let runtime = SingleThreadRuntime::default();
        let session = VortexSession::default().with_handle(runtime.handle());
        let schema = source.schema();
        let dtype = session.arrow().from_arrow_schema(&schema)?;
        let file = fs::File::create(&output)?;
        let mut writer = session
            .write_options()
            .blocking(&runtime)
            .writer(&file, dtype);
        for batch in source {
            writer.push(session.arrow().from_arrow_record_batch(batch?, &schema)?)?;
        }
        writer.finish()?;
        file.sync_all()?;
    } else {
        write_vortex(source, &output)?;
    }
    let status = fs::read_to_string("/proc/self/status")?;
    let peak = status
        .lines()
        .find(|s| s.starts_with("VmHWM:"))
        .context("missing VmHWM")?;
    println!(
        "{mode} {count} batches, {} bytes, {peak}",
        fs::metadata(&output)?.len()
    );
    let mut rows = 0;
    for batch in open_vortex(&output)? {
        rows += batch?.num_rows() as u64;
    }
    assert_eq!(rows, count * ROWS);
    Ok(())
}

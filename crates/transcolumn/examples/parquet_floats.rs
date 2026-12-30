//! Feed the float interop check with optimizer decisions and separate ALP fixtures.
use std::{env, fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::Encoding as Physical,
    file::properties::WriterProperties,
};
use serde_json::json;
use transcolumn::{
    Compression,
    parquet_optimization::{Encoding, Mode, Operation, Options, optimize},
};

// Experimental fixture only. ALP is never a candidate for general readers.
// Use a single small batch so even a change to one NaN payload fails the probe.
fn probe(input: &Path, output: &Path) -> Result<()> {
    let read = |file| {
        ParquetRecordBatchReaderBuilder::try_new(file)?
            .with_batch_size(4096)
            .build()
    };
    let mut source = read(File::open(input)?)?;
    let batch = source.next().context("empty ALP probe")??;
    ensure!(source.next().is_none() && batch.num_columns() == 1);
    let expected = batch.column(0);
    ensure!(expected.null_count() == 0 && expected.offset() == 0);
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Physical::ALP)
        .build();
    let stage = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))?;
    let mut writer = ArrowWriter::try_new(stage.as_file(), batch.schema(), Some(props))?;
    writer.write(&batch)?;
    let meta = writer.close()?;
    ensure!(
        meta.row_group(0)
            .column(0)
            .encodings()
            .any(|e| e == Physical::ALP)
    );
    let mut check = read(stage.reopen()?)?;
    let decoded = check.next().context("missing ALP batch")??;
    ensure!(check.next().is_none() && decoded.num_rows() == batch.num_rows());
    let actual = decoded.column(0);
    ensure!(actual.data_type() == expected.data_type() && actual.null_count() == 0);
    ensure!(actual.offset() == 0 && actual.to_data().buffers() == expected.to_data().buffers());
    stage.persist_noclobber(output)?;
    Ok(())
}

fn name(encoding: Encoding) -> &'static str {
    match encoding {
        Encoding::BYTE_STREAM_SPLIT => "BYTE_STREAM_SPLIT",
        Encoding::PLAIN => "PLAIN",
        _ => "other",
    }
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let action = args.next().context("expected alp, snappy or zstd")?;
    let input = args.next().context("missing input file")?;
    let output = args.next().context("missing output file")?;
    if action == "alp" {
        ensure!(args.next().is_none());
        return probe(input.as_ref(), output.as_ref());
    }
    let compression = match action.to_str() {
        Some("snappy") => Compression::Snappy,
        Some("zstd") => Compression::Zstd,
        _ => bail!("expected snappy or zstd"),
    };
    let mode = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("smallest") => Mode::Smallest,
        Some("balanced") => Mode::Balanced,
        Some("fast") => Mode::Fast,
        _ => bail!("expected smallest, balanced or fast"),
    };
    ensure!(args.next().is_none());
    let options = Options {
        compression: Some(compression),
        mode,
        ..Default::default()
    };
    let report = optimize(
        &[input],
        output,
        Operation::Convert,
        options,
        None,
        Default::default(),
    )?;
    let chunks: Vec<_> = report
        .choices
        .iter()
        .map(|(chunk, choice)| {
            let trials: Vec<_> = choice
                .trials
                .iter()
                .map(|trial| (name(trial.encoding), trial.bytes))
                .collect();
            json!({
                "group": chunk.row_group,
                "column": chunk.column,
                "encoding": choice.encoding.map(name),
                "alp_exclusion": choice.alp_exclusion,
                "trials": trials,
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "outcome": format!("{:?}", report.outcome),
            "fast": report.baseline_bytes,
            "written": report.written_bytes,
            "choices": chunks,
        })
    );
    Ok(())
}

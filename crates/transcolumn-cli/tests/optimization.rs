use std::{
    fs::{self, File},
    path::Path,
    process::{Command, Output},
};

use parquet::{
    basic::Compression,
    data_type::Int32Type,
    file::{
        properties::WriterProperties,
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};

type Test = Result<(), Box<dyn std::error::Error>>;

fn fixture(path: &Path, rows: i32, codec: Compression) -> Test {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(codec)
        .build();
    let schema = parse_message_type("message data { REQUIRED INT32 id; }")?;
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    if rows != 0 {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        let values = (0..rows).map(|i| i + 123_456_789).collect::<Vec<_>>();
        column
            .typed::<Int32Type>()
            .write_batch(&values, None, None)?;
        column.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

fn run(root: &Path, args: &[&str], success: bool) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_transcolumn"))
        .current_dir(root)
        .env("TMPDIR", root)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.success(), success, "{args:?}: {output:?}");
    output
}

#[test]
fn preview_measures_without_publishing_and_predicts_selected_output() -> Test {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture(&root.join("input"), 32_768, Compression::UNCOMPRESSED)?;
    let output = run(
        root,
        &[
            "explain",
            "input",
            "--optimize",
            "balanced",
            "--compression",
            "snappy",
        ],
        true,
    );
    let plan = String::from_utf8(output.stdout)?;
    assert_eq!(root.read_dir()?.count(), 1);
    for label in [
        "group=0",
        "path=[\"id\"]",
        "source_codec=UNCOMPRESSED",
        "codec=SNAPPY",
        "source=[",
        "PLAIN",
        "selected=[DELTA_BINARY_PACKED]",
        "estimated_payload_bytes=",
        "measured_local_bytes=",
        "RLE_DICTIONARY",
        "skip=estimate did not beat leader",
    ] {
        assert!(plan.contains(label), "{label} missing in {plan}");
    }
    assert!(!plan.contains("123456789"));
    let output = run(
        root,
        &[
            "--timing",
            "convert",
            "input",
            "output",
            "--to",
            "parquet",
            "--optimize",
            "balanced",
            "--compression",
            "snappy",
        ],
        true,
    );
    let report = String::from_utf8(output.stderr)?;
    assert!(String::from_utf8(output.stdout)?.trim().parse::<f64>()? >= 0.);
    assert_eq!(
        plan.lines().next().unwrap(),
        format!("preview parquet {}", report.trim())
    );
    assert!(report.contains("changed=1 recoded=1"));
    assert!(report.contains("fallback=false"));
    let bytes = root.join("output").metadata()?.len();
    assert!(report.contains(&format!("measured_bytes={bytes} ")));
    let reader = SerializedFileReader::new(File::open(root.join("output"))?)?;
    assert_eq!(reader.metadata().file_metadata().num_rows(), 32_768);
    Ok(())
}

#[test]
fn optimized_operations_keep_per_chunk_codecs_and_count_all_parts() -> Test {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let input = root.join("input");
    fs::create_dir(&input)?;
    fixture(&input.join("a.parquet"), 8192, Compression::SNAPPY)?;
    fixture(&input.join("b.parquet"), 8192, Compression::UNCOMPRESSED)?;
    let merged = run(
        root,
        &[
            "merge",
            "input/a.parquet",
            "input/b.parquet",
            "-o",
            "both.parquet",
            "--optimize",
            "fast",
        ],
        true,
    );
    assert!(String::from_utf8(merged.stderr)?.contains("copied=2 changed=0"));
    let args = [
        "convert",
        "both.parquet",
        "out.parquet",
        "--optimize",
        "balanced",
    ];
    run(root, &args, true);
    let reader = SerializedFileReader::new(File::open(root.join("out.parquet"))?)?;
    assert_eq!(reader.num_row_groups(), 2);
    for (i, expected) in [Compression::SNAPPY, Compression::UNCOMPRESSED]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            reader.metadata().row_group(i).column(0).compression(),
            expected
        );
    }
    let bytes = fs::read(root.join("out.parquet"))?;
    run(root, &args, false);
    assert_eq!(fs::read(root.join("out.parquet"))?, bytes);
    let plan = run(
        root,
        &[
            "explain",
            "input",
            "--target-file-size",
            "1",
            "--optimize",
            "smallest",
        ],
        true,
    );
    assert!(!input.join("compacted").exists());
    let args = [
        "compact",
        "input",
        "--target-file-size",
        "1",
        "--optimize",
        "smallest",
    ];
    let result = run(root, &args, true);
    let summary = String::from_utf8(result.stderr)?;
    assert_eq!(
        String::from_utf8(plan.stdout)?.lines().next().unwrap(),
        format!("preview parquet {}", summary.trim())
    );
    assert!(summary.contains("parts=2"));
    let total = input
        .join("compacted")
        .read_dir()?
        .map(|f| f.unwrap().metadata().unwrap().len())
        .sum::<u64>();
    assert!(summary.contains(&format!("measured_bytes={total} ")));
    run(root, &args, false);
    Ok(())
}

#[test]
fn no_savings_reuses_fast_and_handles_empty_files() -> Test {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for n in [0, 1] {
        fixture(&root.join("source"), n, Compression::UNCOMPRESSED)?;
        let original = run(root, &["convert", "source", "original.parquet"], true);
        assert!(original.stderr.is_empty());
        let output = run(
            root,
            &[
                "convert",
                "source",
                "small.parquet",
                "--optimize",
                "smallest",
            ],
            true,
        );
        let report = String::from_utf8(output.stderr)?;
        assert!(report.contains("saved_bytes=0 "));
        assert!(report.contains("outcome=NoSavings fallback=true"));
        assert_eq!(
            fs::read(root.join("original.parquet"))?,
            fs::read(root.join("small.parquet"))?
        );
        fs::remove_file(root.join("original.parquet"))?;
        fs::remove_file(root.join("small.parquet"))?;
    }
    Ok(())
}

#[test]
fn rejects_inapplicable_options_without_creating_files() -> Test {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture(&root.join("input"), 1, Compression::SNAPPY)?;
    run(root, &["parquet-to-ipc", "input", "data.arrow"], true);
    for args in [
        &["convert", "input", "output.pq", "--optimize", "medium"][..],
        &[
            "convert",
            "input",
            "output.pq",
            "--optimize",
            "fast",
            "--to",
            "ipc",
        ],
        &["convert", "input", "out.vortex", "--optimize", "balanced"],
        &["convert", "data.arrow", "output.pq", "--optimize", "fast"],
        &[
            "convert",
            "input",
            "output.pq",
            "--optimize",
            "smallest",
            "--schema",
            "id:INTEGER",
        ],
        &["explain", "input", "--target-file-size", "1MB"],
        &["explain", "input", "input", "--compression", "snappy"],
        &["explain", "input", "--to", "vortex", "--optimize", "fast"],
        &[
            "explain",
            "input",
            "--to",
            "vortex",
            "--compression",
            "zstd",
        ],
        &["merge", "-o", "output.pq", "--optimize", "balanced"],
        &["compact", ".", "--optimize", "fast"],
        &["explain"],
    ] {
        let output = run(root, args, false);
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
        assert_eq!(root.read_dir()?.count(), 2);
    }
    Ok(())
}

#[test]
fn vortex_preview_keeps_its_own_decisions_and_accepts_no_parquet_trials() -> Test {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture(&root.join("input"), 1024, Compression::SNAPPY)?;
    let result = run(
        root,
        &["explain", "input", "--to", "vortex", "--timing"],
        true,
    );
    let plan = String::from_utf8(result.stderr)?;
    assert!(plan.contains("preview vortex measured_bytes="));
    assert!(plan.contains("group=0 column=0 path=\"id\" source_codec=SNAPPY"));
    assert!(plan.contains("selected="));
    assert!(!plan.contains("123456789"));
    assert!(String::from_utf8(result.stdout)?.trim().parse::<f64>()? >= 0.);
    assert_eq!(root.read_dir()?.count(), 1);
    Ok(())
}

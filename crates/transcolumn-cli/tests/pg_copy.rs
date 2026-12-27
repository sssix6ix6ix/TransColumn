use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::{Field, RowAccessor},
};
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

const SAMPLE: &[u8] = include_bytes!("../../transcolumn/tests/fixtures/pg_copy.bin");
const SCHEMA: &str = "id:integer, city:TEXT, payload:BYTEA";

fn command(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_transcolumn"));
    cmd.current_dir(root).arg("pg-copy-to-parquet");
    cmd
}

fn pipe(root: &Path, input: &[u8]) -> Output {
    let mut child = command(root)
        .args(["-", "out.parquet", "--schema", SCHEMA, "--batch-size", "2"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn stdin_preserves_order_nulls_and_empty_values() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let result = pipe(dir.path(), SAMPLE);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let parquet = SerializedFileReader::new(File::open(dir.path().join("out.parquet"))?)?;
    let rows = parquet.get_row_iter(None)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].get_int(0)?, 42);
    assert_eq!(rows[0].get_string(1)?, "Привет");
    assert_eq!(rows[0].get_bytes(2)?.data(), &[0, 255]);
    assert_eq!(rows[1].get_int(0)?, -7);
    assert_eq!(rows[1].get_string(1)?, "");
    assert_eq!(rows[1].get_column_iter().nth(2).unwrap().1, &Field::Null);
    assert_eq!(rows[2].get_column_iter().next().unwrap().1, &Field::Null);
    assert_eq!(rows[2].get_column_iter().nth(1).unwrap().1, &Field::Null);
    assert!(rows[2].get_bytes(2)?.data().is_empty());
    Ok(())
}

#[test]
fn empty_export_keeps_schema_and_never_overwrites() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let empty = [&SAMPLE[..19], &[255, 255]].concat();
    fs::write(root.join("empty.copy"), &empty)?;
    let args = ["empty.copy", "out.parquet", "--schema", SCHEMA];
    let first = command(root).args(args).output()?;
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let output = root.join("out.parquet");
    let file = SerializedFileReader::new(File::open(&output)?)?;
    assert_eq!(file.num_row_groups(), 0);
    let schema = file.metadata().file_metadata().schema_descr();
    assert_eq!(schema.num_columns(), 3);
    assert_eq!(schema.column(1).name(), "city");
    drop(file);
    fs::write(&output, b"keep")?;
    assert!(!command(root).args(args).output()?.status.success());
    assert_eq!(fs::read(output)?, b"keep");
    assert_eq!(fs::read(root.join("empty.copy"))?, empty);
    assert_eq!(fs::read_dir(root)?.count(), 2);
    Ok(())
}

#[test]
fn never_publishes_partial_output_after_a_full_batch() {
    let dir = tempfile::tempdir().unwrap();
    for end in [SAMPLE.len() - 3, SAMPLE.len() - 1] {
        let result = pipe(dir.path(), &SAMPLE[..end]);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("COPY"));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}

#[test]
fn infinity_after_a_complete_timestamp_batch_leaves_no_parquet()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut input = SAMPLE[..19].to_vec();
    for instant in [0, i64::MAX] {
        input.extend(1i16.to_be_bytes());
        input.extend(8i32.to_be_bytes());
        input.extend(instant.to_be_bytes());
    }
    input.extend((-1i16).to_be_bytes());
    fs::write(root.join("in.copy"), &input)?;
    let result = command(root)
        .args([
            "in.copy",
            "out.parquet",
            "--schema",
            "ts:timestamptz",
            "--batch-size",
            "1",
        ])
        .output()?;
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success());
    assert!(
        error.contains("row 2, column 1") && error.contains("infinity"),
        "{error}"
    );
    assert_eq!(fs::read(root.join("in.copy"))?, input);
    assert_eq!(fs::read_dir(root)?.count(), 1);
    Ok(())
}

#[test]
fn rejects_invalid_schema_and_batch_size() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("in.copy"), SAMPLE).unwrap();
    for args in [
        &[][..],
        &["--schema", "id:INTEGER,city:TEXT"],
        &["--schema", "id:INTEGER,id:TEXT,data:BYTEA"],
        &["--schema", "id:INTEGER,city:TEXT,:BYTEA"],
        &["--schema", "id:INTEGER,city:TEXT,data:UNKNOWN"],
        &["--schema", "id:INTEGER,city:TEXT,data"],
        &["--schema", SCHEMA, "--batch-size", "0"],
    ] {
        let result = command(root)
            .args(["in.copy", "out.parquet"])
            .args(args)
            .output()
            .unwrap();
        assert!(!result.status.success(), "{args:?}");
        assert_eq!(fs::read_dir(root).unwrap().count(), 1);
    }
}

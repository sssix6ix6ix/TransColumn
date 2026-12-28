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

fn check_invalid_second_row(
    schema: &str,
    values: [&[u8]; 2],
    reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut input = SAMPLE[..19].to_vec();
    for value in values {
        input.extend(1i16.to_be_bytes());
        input.extend((value.len() as i32).to_be_bytes());
        input.extend(value);
    }
    input.extend((-1i16).to_be_bytes());
    fs::write(root.join("in.copy"), &input)?;
    let result = command(root)
        .args([
            "in.copy",
            "out.parquet",
            "--schema",
            schema,
            "--batch-size",
            "1",
        ])
        .output()?;
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success());
    assert!(
        error.contains("row 2, column 1") && error.contains(reason),
        "{error}"
    );
    assert_eq!(fs::read(root.join("in.copy"))?, input);
    assert_eq!(fs::read_dir(root)?.count(), 1);
    Ok(())
}

#[test]
fn infinity_after_a_complete_timestamp_batch_leaves_no_parquet()
-> Result<(), Box<dyn std::error::Error>> {
    check_invalid_second_row(
        "ts:timestamptz",
        [&0i64.to_be_bytes(), &i64::MAX.to_be_bytes()],
        "infinity",
    )
}

#[test]
fn invalid_network_field_after_a_batch_leaves_no_file() -> Result<(), Box<dyn std::error::Error>> {
    check_invalid_second_row(
        "addr:inet",
        [&[2, 32, 0, 4, 192, 0, 2, 1], &[3, 64, 0, 16, 0]],
        "length",
    )?;
    check_invalid_second_row(
        "addr:macaddr",
        [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4, 5, 6, 7]],
        "length",
    )
}

#[test]
fn numeric_failure_after_full_batches_does_not_publish() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let input = include_bytes!("../../transcolumn/tests/fixtures/pg_copy_numeric.bin");
    fs::write(root.join("in.copy"), input)?;
    for (ty, row, reason) in [
        ("numeric(4, 2)", 3, "scale"),
        ("NUMERIC(13,5)", 4, "precision"),
    ] {
        let schema = format!("n:INTEGER,amount:{ty},exact:NUMERIC(38,38)");
        let result = command(root)
            .args([
                "in.copy",
                "out.parquet",
                "--schema",
                &schema,
                "--batch-size",
                "1",
            ])
            .output()?;
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(
            error.contains(&format!("row {row}, column 2")) && error.contains(reason),
            "{error}"
        );
        assert_eq!(fs::read_dir(root)?.count(), 1);
    }
    assert_eq!(fs::read(root.join("in.copy"))?, input);
    Ok(())
}

#[test]
fn numeric_requires_parquet_precision_and_scale_even_without_rows() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("in.copy"), [&SAMPLE[..19], &[255, 255]].concat()).unwrap();
    for ty in [
        "NUMERIC",
        "NUMERIC(1)",
        "NUMERIC(4,2",
        "NUMERIC(4,2,1)",
        "NUMERIC(0,0)",
        "NUMERIC(39,1)",
        "NUMERIC(2,3)",
        "NUMERIC(10,-1)",
    ] {
        let result = command(root)
            .args(["in.copy", "out.parquet", "--schema", &format!("x:{ty}")])
            .output()
            .unwrap();
        assert!(!result.status.success(), "{ty}");
        assert_eq!(fs::read_dir(root).unwrap().count(), 1);
    }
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

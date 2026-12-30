use parquet::{
    data_type::Int32Type,
    file::{
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use std::{fs::File, path::Path, process::Command};

fn run(dir: &Path, args: &[&str]) -> bool {
    Command::new(env!("CARGO_BIN_EXE_transcolumn"))
        .current_dir(dir)
        .args(args)
        .status()
        .unwrap()
        .success()
}

fn write_two_ids(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let schema = parse_message_type("message example { REQUIRED INT32 id; }")?;
    let mut writer = SerializedFileWriter::new(
        File::create(root.join("a.parquet"))?,
        schema.into(),
        Default::default(),
    )?;
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.unwrap();
    column
        .typed::<Int32Type>()
        .write_batch(&[1, 2], None, None)?;
    column.close()?;
    group.close()?;
    writer.close()?;
    Ok(())
}

fn rows(root: &Path, name: &str) -> parquet::errors::Result<Vec<parquet::record::Row>> {
    SerializedFileReader::new(File::open(root.join(name))?)?
        .get_row_iter(None)?
        .collect()
}

#[test]
fn standalone_lance_round_trip_through_ipc_and_parquet() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_two_ids(root)?;
    for (input, output, from, to) in [
        ("a.parquet", "first", "parquet", "lance"),
        ("first", "stream", "lance", "ipc"),
        ("stream", "second", "ipc", "lance"),
        ("second", "b.parquet", "lance", "parquet"),
    ] {
        assert!(run(
            root,
            &["convert", input, output, "--from", from, "--to", to]
        ));
    }
    assert_eq!(rows(root, "a.parquet")?, rows(root, "b.parquet")?);
    let dataset = root.join("dataset.lance");
    std::fs::create_dir(&dataset)?;
    assert!(!run(
        root,
        &[
            "convert",
            "stream",
            "dataset.lance",
            "--from",
            "ipc",
            "--to",
            "lance"
        ]
    ));
    assert!(dataset.read_dir()?.next().is_none());
    Ok(())
}

#[test]
fn commands_transform_local_files() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_two_ids(root)?;
    assert!(run(
        root,
        &[
            "convert",
            "a.parquet",
            "b.parquet",
            "--compression",
            "snappy"
        ]
    ));
    assert!(run(
        root,
        &["merge", "a.parquet", "b.parquet", "-o", "merged.pq"]
    ));
    assert!(run(root, &["compact", ".", "--target-file-size", "512MB"]));
    for name in ["merged.pq", "compacted/part-00000.parquet"] {
        let file = SerializedFileReader::new(File::open(root.join(name))?)?;
        assert_eq!(file.num_row_groups(), 2);
        let rows = file.get_row_iter(None)?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[..2], rows[2..]);
    }
    Ok(())
}

#[test]
fn no_arguments_prints_help_to_stdout() {
    let exe = env!("CARGO_BIN_EXE_transcolumn");
    let implicit = Command::new(exe).output().unwrap();
    let explicit = Command::new(exe).arg("--help").output().unwrap();
    assert!(implicit.status.success() && explicit.status.success());
    assert!(implicit.stderr.is_empty() && explicit.stderr.is_empty());
    assert!(!implicit.stdout.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&implicit.stdout),
        String::from_utf8_lossy(&explicit.stdout)
    );
}

#[test]
fn rejects_invalid_options() {
    for args in [
        &["compact", ".", "--target-file-size", "0MB"][..],
        &[
            "compact",
            ".",
            "--target-file-size",
            "18446744073709551615GB",
        ],
        &["convert", "a", "b", "--compression", "deflate"],
        &["convert", "a", "b", "--compression", "zlib"],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_transcolumn"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(2));
    }
}

#[test]
fn converts_native_both_ways_and_rejects_incompatible_flags() -> std::io::Result<()> {
    use std::fs;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let source = include_bytes!("../../transcolumn/tests/fixtures/clickhouse/two.native");
    fs::write(root.join("source"), source)?;
    for format in ["parquet", "ipc"] {
        let target = format!("from-{format}.native");
        assert!(run(
            root,
            &[
                "convert",
                "source",
                format,
                "--from",
                "clickhouse-native",
                "--to",
                format
            ]
        ));
        assert!(run(
            root,
            &[
                "convert",
                format,
                &target,
                "--from",
                format,
                "--to",
                "clickhouse-native",
                "--native-revision",
                "0"
            ]
        ));
        assert_eq!(fs::read(root.join(target))?, source);
    }
    for flags in [
        &[][..],
        &["--from", "clickhouse-native"],
        &["--to", "clickhouse-native"],
        &["--from", "ipc", "--to", "parquet"],
        &["--compression", "zstd", "--native-revision", "0"],
        &[
            "--compression",
            "zstd",
            "--from",
            "clickhouse-native",
            "--to",
            "parquet",
        ],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_transcolumn"))
            .current_dir(root)
            .args(["convert", "source", "out"])
            .args(flags)
            .output()?;
        assert_eq!(result.status.code(), Some(2), "{flags:?}");
        assert!(!root.join("out").exists());
    }
    let result = Command::new(env!("CARGO_BIN_EXE_transcolumn"))
        .current_dir(root)
        .args([
            "convert",
            "source",
            "out",
            "--from",
            "clickhouse-native",
            "--to",
            "ipc",
            "--native-revision",
            "1",
        ])
        .output()?;
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("revision 1"));
    assert!(!root.join("out").exists());
    Ok(())
}

#[test]
fn npy_uses_its_signature_and_default_values_column() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let original = include_bytes!("../../transcolumn/tests/fixtures/tensors/matrix.npy");
    std::fs::write(root.join("source"), original)?;
    assert!(run(root, &["convert", "source", "table.arrow"]));
    assert!(run(
        root,
        &["convert", "table.arrow", "copy.npy", "--column", "values"]
    ));
    assert_eq!(std::fs::read(root.join("copy.npy"))?, original);
    for (flag, value) in [("--tensor", "v"), ("--chunks", "2x3"), ("--from", "ipc")] {
        assert!(!run(root, &["convert", "source", "bad.arrow", flag, value]));
        assert!(!root.join("bad.arrow").exists());
    }
    Ok(())
}

#[test]
fn convert_selects_a_single_named_tensor() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let original = include_bytes!("../../transcolumn/tests/fixtures/tensors/matrix.safetensors");
    std::fs::write(root.join("source"), original)?;
    let convert = |from: &str, to: &str, input: &str, output: &str, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_transcolumn"))
            .current_dir(root)
            .args(["convert", input, output, "--from", from, "--to", to])
            .args(extra)
            .output()
    };
    for format in ["ipc", "parquet"] {
        let extract = ["--tensor", "embedding", "--column", "v"];
        let result = convert("safetensors", format, "source", format, &extract)?;
        assert!(result.status.success(), "{result:?}");
        let name = format!("out-{format}");
        let export = ["--tensor", "selected", "--column", "v"];
        let result = convert(format, "safetensors", format, &name, &export)?;
        assert!(result.status.success(), "{result:?}");
        let before = std::fs::read(root.join(&name))?;
        assert!(
            !convert(format, "safetensors", format, &name, &export)?
                .status
                .success()
        );
        assert_eq!(std::fs::read(root.join(&name))?, before);
        let output = format!("verify-{format}");
        assert!(
            convert(
                "safetensors",
                format,
                &name,
                &output,
                &["--tensor", "selected"]
            )?
            .status
            .success()
        );
    }
    for args in [
        &[][..],
        &["--tensor", ""],
        &["--column", "v"],
        &["--tensor", "missing"],
        &["--tensor", "aux"],
        &["--tensor", "embedding", "--native-revision", "0"],
    ] {
        assert!(
            !convert("safetensors", "ipc", "source", "bad", args)?
                .status
                .success()
        );
    }
    for (from, to) in [
        ("safetensors", "lance"),
        ("ipc", "avro"),
        ("ipc", "safetensors"),
    ] {
        assert!(
            !convert(from, to, "ipc", "bad", &["--tensor", "embedding"])?
                .status
                .success()
        );
    }
    assert!(!root.join("bad").exists());
    assert_eq!(std::fs::read(root.join("source"))?, original);
    Ok(())
}

#[test]
fn convert_zarr_uses_the_selected_array_and_explicit_output_chunks() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let source = include_bytes!("../../transcolumn/tests/fixtures/tensors/matrix.safetensors");
    std::fs::write(root.join("source"), source)?;
    assert!(run(
        root,
        &[
            "convert",
            "source",
            "table",
            "--from",
            "safetensors",
            "--to",
            "ipc",
            "--tensor",
            "embedding",
            "--column",
            "values"
        ]
    ));
    for (format, input, array) in [("ipc", "table", "weights"), ("parquet", "copy", "second")] {
        let args = [
            "convert", input, array, "--from", format, "--to", "zarr", "--chunks", "3x2",
        ];
        assert!(run(root, &args));
        let chunk = root.join(array).join("c/0/1");
        let bytes = std::fs::read(&chunk)?;
        assert_eq!(bytes.len(), 3 * 2 * 4);
        assert!(!run(root, &args));
        assert_eq!(std::fs::read(&chunk)?, bytes);
        let (target, name) = if format == "ipc" {
            ("parquet", "copy")
        } else {
            ("ipc", "end")
        };
        assert!(run(
            root,
            &["convert", array, name, "--from", "zarr", "--to", target]
        ));
    }
    assert_eq!(
        std::fs::read(root.join("weights/c/0/0"))?,
        std::fs::read(root.join("second/c/0/0"))?
    );
    for options in [
        &[][..],
        &["--chunks", "1x0"],
        &["--chunks", "1x2x3"],
        &["--chunks", "1x2", "--native-revision", "0"],
        &["--chunks", "1x2", "--tensor", "W"],
        &["--chunks", "1x2", "--column", "other"],
    ] {
        let mut args = vec!["convert", "table", "bad", "--from", "ipc", "--to", "zarr"];
        args.extend_from_slice(options);
        assert!(!run(root, &args));
    }
    assert!(!run(
        root,
        &[
            "convert", "weights", "bad", "--from", "zarr", "--to", "ipc", "--chunks", "1x2"
        ]
    ));
    let missing = "weights/c/0/1";
    std::fs::remove_file(root.join(missing))?;
    for format in ["ipc", "parquet"] {
        assert!(!run(
            root,
            &[
                "convert", "weights", missing, "--from", "zarr", "--to", format
            ]
        ));
        assert!(!root.join(missing).exists());
    }
    assert!(!root.join("bad").exists());
    Ok(())
}

fn convert(root: &Path, args: &[&str]) -> std::io::Result<std::process::Output> {
    Command::new(env!("CARGO_BIN_EXE_transcolumn"))
        .current_dir(root)
        .arg("convert")
        .args(args)
        .output()
}

#[test]
fn explicit_headerless_readers_accept_payloads_that_look_like_magic() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut matrix = *include_bytes!("../../transcolumn/tests/fixtures/tensors/matrix.safetensors");
    matrix
        .last_chunk_mut::<8>()
        .unwrap()
        .copy_from_slice(b"\x02\0\x02\0LANC");
    std::fs::write(root.join("weights"), matrix)?;
    let result = convert(
        root,
        &[
            "weights",
            "w.arrow",
            "--from",
            "safetensors",
            "--tensor",
            "embedding",
        ],
    )?;
    assert!(result.status.success(), "{result:?}");
    let result = convert(
        root,
        &["w.arrow", "out.safetensors", "--tensor", "embedding"],
    )?;
    assert!(result.status.success(), "{result:?}");
    assert!(std::fs::read(root.join("out.safetensors"))?.ends_with(&matrix[132..]));

    // A Native block with 79 columns, 82 rows and a 67-byte first column name.
    let mut native = vec![b'O', b'R'];
    for i in 0..b'O' {
        native.push(b'C');
        native.extend(format!("{i:067}").bytes());
        native.extend(b"\x05UInt8");
        native.extend([i; b'R' as usize]);
    }
    std::fs::write(root.join("source"), &native)?;
    let result = convert(root, &["source", "n.ipc", "--from", "clickhouse-native"])?;
    assert!(result.status.success(), "{result:?}");
    let result = convert(root, &["n.ipc", "result.native"])?;
    assert!(result.status.success(), "{result:?}");
    assert_eq!(std::fs::read(root.join("result.native"))?, native);
    Ok(())
}

#[test]
fn convert_ipc_parquet_with_independent_format_choices() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_two_ids(root)?;
    let original = std::fs::read(root.join("a.parquet"))?;
    for args in [
        &["a.parquet", "first.arrow"][..],
        &["first.arrow", "b.PQ"],
        &["b.PQ", "no-extension", "--to", "ipc"],
        &["no-extension", "c.parquet"],
        &["c.parquet", "rows.data", "--from", "parquet", "--to", "ipc"],
        &["rows.data", "d.parquet", "--from", "ipc"],
        &["d.parquet", "rows.ipc", "--from", "parquet"],
        &["rows.ipc", "explicit", "--from", "ipc", "--to", "parquet"],
    ] {
        let result = convert(root, args)?;
        assert!(
            result.status.success() && result.stdout.is_empty(),
            "{args:?}: {result:?}"
        );
    }
    let timed = convert(root, &["explicit", "timed.arrow", "--timing"])?;
    assert!(
        timed.status.success() && timed.stderr.is_empty(),
        "{timed:?}"
    );
    assert!(std::str::from_utf8(&timed.stdout)?.trim().parse::<f64>()? >= 0.0);
    assert!(std::fs::read(root.join("timed.arrow"))?.starts_with(b"ARROW1"));
    assert_eq!(rows(root, "a.parquet")?, rows(root, "explicit")?);
    assert_eq!(std::fs::read(root.join("a.parquet"))?, original);
    Ok(())
}

fn convert_ids(steps: &[&[&str]]) -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    write_two_ids(dir.path())?;
    for args in steps {
        let result = convert(dir.path(), args)?;
        assert!(result.status.success(), "{args:?}: {result:?}");
    }
    Ok(dir)
}

#[test]
fn compression_preserves_legacy_target_and_aliases() -> Result<(), Box<dyn std::error::Error>> {
    use parquet::basic::Compression;
    let dir = convert_ids(&[
        &["a.parquet", "legacy.arrow", "--compression", "LZ4_RAW"],
        &["legacy.arrow", "same.parquet", "--from", "parquet"],
        &["same.parquet", "data.vtx"],
        &["data.vtx", "result", "--compression", "NONE"],
        &[
            "result",
            "compressed",
            "--from",
            "parquet",
            "--to",
            "parquet",
            "--compression",
            "snappy",
        ],
    ])?;
    let root = dir.path();
    for (name, codec) in [
        ("legacy.arrow", Compression::LZ4_RAW),
        ("same.parquet", Compression::LZ4_RAW),
        ("result", Compression::UNCOMPRESSED),
        ("compressed", Compression::SNAPPY),
    ] {
        let file = SerializedFileReader::new(File::open(root.join(name))?)?;
        assert_eq!(file.metadata().row_group(0).column(0).compression(), codec);
        assert_eq!(file.metadata().file_metadata().num_rows(), 2);
    }
    Ok(())
}

#[test]
fn format_errors_give_reasons_without_publishing() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_two_ids(root)?;
    for name in ["unknown", "unknown.xyz"] {
        std::fs::write(root.join(name), b"unknown")?;
    }
    std::fs::write(
        root.join("source"),
        include_bytes!("../../transcolumn/tests/fixtures/pg_copy.bin"),
    )?;
    std::fs::write(root.join("truncated"), b"ARROW1")?;
    let before = std::fs::read_dir(root)?.count();
    for (args, diagnostic) in [
        (&["unknown", "out.arrow"][..], "--from"),
        (&["unknown.xyz", "out.arrow"], "--from"),
        (&["a.parquet", "out"], "--to"),
        (&["a.parquet", "out.xyz"], "--to"),
        (&["a.parquet", "out.parquet", "--from", "ipc"], "signature"),
        (
            &[
                "a.parquet",
                "out.ipc",
                "--to",
                "ipc",
                "--compression",
                "zstd",
            ],
            "--compression",
        ),
        (&["a.parquet", "out.ipc", "--schema", "x:integer"], "COPY"),
        (&["a.parquet", "out.ipc", "--batch-size", "2"], "--schema"),
        (&["source", "out.ipc"], "schema"),
        (
            &["truncated", "out.parquet", "--from", "parquet"],
            "signature",
        ),
        (
            &["truncated", "out.parquet", "--compression", "none"],
            "--compression",
        ),
    ] {
        let result = convert(root, args)?;
        assert!(!result.status.success() && result.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(diagnostic),
            "{args:?}: {result:?}"
        );
        assert_eq!(std::fs::read_dir(root)?.count(), before);
    }
    Ok(())
}

#[test]
fn copy_schema_and_read_limit_reach_the_selected_writer() -> Result<(), Box<dyn std::error::Error>>
{
    use parquet::record::RowAccessor;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let source = include_bytes!("../../transcolumn/tests/fixtures/pg_copy.bin");
    std::fs::write(root.join("input"), source)?;
    let schema = "id:INTEGER,city:TEXT,payload:BYTEA";
    let result = convert(
        root,
        &[
            "input",
            "data.arrow",
            "--schema",
            schema,
            "--batch-size",
            "1",
        ],
    )?;
    assert!(result.status.success(), "{result:?}");
    let result = convert(root, &["data.arrow", "out.pq"])?;
    assert!(result.status.success(), "{result:?}");
    let file = SerializedFileReader::new(File::open(root.join("out.pq"))?)?;
    assert_eq!(file.num_row_groups(), 3);
    let rows = file.get_row_iter(None)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows[0].get_int(0)?, 42);
    assert_eq!(rows[0].get_string(1)?, "Привет");
    assert_eq!(rows[1].get_string(1)?, "");
    assert!(rows[2].get_bytes(2)?.data().is_empty());
    std::fs::write(root.join("truncated"), &source[..source.len() - 1])?;
    let result = convert(
        root,
        &[
            "truncated",
            "bad.arrow",
            "--from",
            "pg-copy",
            "--schema",
            schema,
            "--batch-size",
            "1",
        ],
    )?;
    assert!(!result.status.success());
    assert!(!root.join("bad.arrow").exists());
    Ok(())
}

#[test]
fn convert_composes_adapters_by_signature_and_extension() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = convert_ids(&[
        &["a.parquet", "records", "--to", "avro"],
        &["records", "standalone", "--to", "lance"],
        &["standalone", "out.ndjson"],
    ])?;
    let root = dir.path();
    assert_eq!(
        std::fs::read(root.join("out.ndjson"))?,
        b"{\"id\":1}\n{\"id\":2}\n"
    );
    Ok(())
}

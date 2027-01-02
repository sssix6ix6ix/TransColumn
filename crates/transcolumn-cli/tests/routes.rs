//! End-to-end contract for the standard CLI build. Keep these expectations
//! independent of the planner, help text and generated documentation.

#[path = "routes/fixtures.rs"]
mod fixtures;

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use arrow_schema::{DataType, Field, Schema};
use transcolumn::routing::{
    Format, Options, Route,
    files::{FileFormat, FileFormat::*, FileOptions},
};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const FILES: &[(&str, FileFormat)] = &[
    ("parquet", Parquet),
    ("ipc", Ipc),
    ("orc", Orc),
    ("vortex", Vortex),
    ("pg-copy", PostgresCopy),
    ("avro", Avro),
    ("clickhouse-native", ClickHouseNative),
    ("lance", Lance),
    ("jsonl", JsonLines),
    ("hdf5", Hdf5),
    ("npy", Npy),
    ("safetensors", SafeTensors),
    ("zarr", Zarr),
];

fn name(format: FileFormat) -> &'static str {
    FILES.iter().find(|(_, f)| *f == format).unwrap().0
}

#[derive(Clone, Copy, Debug)]
struct Pair(FileFormat, FileFormat);

impl Pair {
    fn supported(self) -> bool {
        matches!(
            self,
            Self(Hdf5 | Npy | SafeTensors | Zarr, Ipc | Parquet)
                | Self(Ipc | Parquet, Hdf5 | Npy | SafeTensors | Zarr)
                | Self(
                    Parquet | Ipc | Vortex | ClickHouseNative | Lance | Avro | PostgresCopy | Orc,
                    Parquet | Ipc | Vortex | ClickHouseNative | Lance | Avro | JsonLines
                )
        )
    }

    fn matrix(self) -> bool {
        matches!(self.0, Hdf5 | Npy | SafeTensors | Zarr)
            || matches!(self.1, Hdf5 | Npy | SafeTensors | Zarr)
    }

    fn tensor(self) -> bool {
        self.0 == SafeTensors || self.1 == SafeTensors
    }

    fn source(self, root: &Path) -> PathBuf {
        if self.0 == Orc && self.1 != Parquet {
            return root.join("integers.orc");
        }
        let folder = if self.matrix() && matches!(self.0, Parquet | Ipc) {
            root.join("matrix")
        } else {
            root.to_owned()
        };
        folder.join(name(self.0))
    }

    fn api(self, input: &Path, output: &Path) -> Result {
        let options = FileOptions {
            dataset: [self.0, self.1]
                .contains(&Hdf5)
                .then(|| "/group/data".into()),
            tensor: self.tensor().then(|| "embedding".into()),
            column: self.matrix().then(|| "embedding".into()),
            chunks: (self.1 == Zarr).then_some([1, 3]),
            table: Options {
                copy: (self.0 == PostgresCopy).then(|| {
                    let field = Field::new("id", DataType::Int32, true);
                    (Schema::new(vec![field]).into(), 2)
                }),
                ..Default::default()
            },
        };
        let plan = options.plan(input, self.0, self.1)?;
        assert!(self.supported(), "unexpected plan for {self:?}");
        let expected = match self {
            Self(Parquet, Parquet) => Route::ParquetPages,
            Self(Orc, Parquet) => Route::OrcStrings,
            Self(Parquet, Vortex) => Route::VortexColumns,
            Self(Vortex, Ipc) => Route::VortexEncodings,
            _ => Route::Arrow,
        };
        assert_eq!(plan.route(), expected, "{self:?}");
        plan.execute(output)?;
        Ok(())
    }

    fn cli(self, input: &Path, output: &Path) -> Result {
        let mut cli = Command::new(env!("CARGO_BIN_EXE_transcolumn"));
        cli.arg("convert").arg(input).arg(output).args([
            "--from",
            name(self.0),
            "--to",
            name(self.1),
        ]);
        if self.0 == PostgresCopy {
            cli.args(["--schema", "id:INTEGER", "--batch-size", "2"]);
        }
        if self.matrix() {
            cli.args(["--column", "embedding"]);
        }
        if [self.0, self.1].contains(&Hdf5) {
            cli.args(["--dataset", "/group/data"]);
        }
        if self.tensor() {
            cli.args(["--tensor", "embedding"]);
        }
        if self.1 == Zarr {
            cli.args(["--chunks", "1x3"]);
        }
        let result = cli.output().unwrap();
        if !result.status.success() {
            let error = String::from_utf8_lossy(&result.stderr);
            assert!(
                matches!(result.status.code(), Some(1 | 2)),
                "{cli:?}: {error}"
            );
            return Err(error.into_owned().into());
        }
        Ok(())
    }

    fn exercise(self, input: &Path, success: bool) -> Result {
        for (interface, run) in ["API", "CLI"].into_iter().zip([Self::api, Self::cli]) {
            let dir = tempfile::tempdir()?;
            let output = dir.path().join("out");
            let result = run(self, input, &output);
            assert_eq!(result.is_ok(), success, "{interface} {self:?} {result:?}");
            if success {
                fixtures::check(self, input, &output)?;
                let existing = dir.path().join("existing");
                fs::write(&existing, b"keep")?;
                assert!(run(self, input, &existing).is_err(), "{interface} {self:?}");
                assert_eq!(fs::read(existing)?, b"keep", "{interface} {self:?}");
            } else {
                assert_eq!(fs::read_dir(dir.path())?.count(), 0, "{self:?}");
            }
        }
        Ok(())
    }
}

#[test]
fn registered_file_pairs_have_explicit_expectations() -> Result {
    assert_eq!(FileFormat::NAMES.len(), FILES.len());
    let dir = tempfile::tempdir()?;
    fixtures::setup(dir.path())?;
    for &entry @ (_, from) in FILES {
        assert!(FileFormat::NAMES.contains(&entry), "{entry:?}");
        for &(_, to) in FILES {
            let pair = Pair(from, to);
            pair.exercise(&pair.source(dir.path()), pair.supported())?;
        }
    }
    Ok(())
}

#[test]
fn table_pairs_match_the_file_contract_before_reading_any_data() {
    let builtins = [
        (Format::Parquet, Parquet),
        (Format::IpcFile, Ipc),
        (Format::Orc, Orc),
        (Format::Vortex, Vortex),
        (Format::PostgresCopy, PostgresCopy),
        (Format::ClickHouseNative, ClickHouseNative),
    ];
    assert_eq!(Format::ALL.len(), builtins.len());
    for (source, _) in builtins {
        assert!(
            Format::ALL
                .iter()
                .any(|f| std::mem::discriminant(f) == std::mem::discriminant(&source))
        );
    }
    // Also catch a new adapter pairing when the fixture's schema would have
    // prevented conversion despite the direction itself being available.
    let tables = [
        builtins.as_slice(),
        &[
            (transcolumn::avro::FORMAT, Avro),
            (transcolumn::lance::FILE, Lance),
            (transcolumn::json_lines::OUTPUT, JsonLines),
        ],
    ]
    .concat();
    for &(source, from) in &tables {
        for &(target, to) in &tables {
            assert_eq!(
                source.to(target).is_ok(),
                Pair(from, to).supported(),
                "{from:?} -> {to:?}"
            );
        }
    }
}

#[test]
fn copy_boundaries_include_empty_input_and_truncated_trailer() -> Result {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("copy");
    for &(_, to) in FILES {
        let pair = Pair(PostgresCopy, to);
        if !pair.supported() {
            continue;
        }
        fs::write(&input, fixtures::copy(&[]))?;
        for run in [Pair::api, Pair::cli] {
            let dest = tempfile::tempdir()?;
            let path = dest.path().join("result");
            run(pair, &input, &path)?;
            fixtures::check_table(to, &path, &[])?;
        }
        let mut truncated = fixtures::copy(fixtures::ROWS);
        truncated.pop();
        fs::write(&input, truncated)?;
        pair.exercise(&input, false)?;
    }
    Ok(())
}

#[test]
fn parquet_to_ipc_shares_delta_values_across_batches() -> Result {
    use arrow_array::{ArrayRef, BinaryArray, RecordBatch, StringArray};
    use arrow_ipc::reader::FileReader;
    use parquet::{
        arrow::ArrowWriter,
        basic::Encoding,
        file::properties::{WriterProperties, WriterVersion},
    };
    use std::{fs::File, sync::Arc};

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("strings.parquet");
        let strings =
            StringArray::from_iter((0..8195).map(|i| [Some(""), None, Some("你好")][i % 3]));
        let bytes =
            BinaryArray::from_iter((0..8195).map(|i| (i % 5 != 0).then_some([255, 0, i as u8])));
        let expected = RecordBatch::try_from_iter([
            ("text", Arc::new(strings) as ArrayRef),
            ("raw", Arc::new(bytes) as ArrayRef),
        ])?;
        let options = WriterProperties::builder()
            .set_writer_version(version)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY)
            .set_data_page_row_count_limit(16_384)
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(&input)?, expected.schema(), Some(options))?;
        writer.write(&expected)?;
        writer.close()?;

        // A single page spans both batches. The ordinary decoder would allocate
        // a separate values buffer for each of them.
        let batches =
            transcolumn::open_parquet(&input)?.collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(batches.len(), 2);
        for i in 0..2 {
            let values = |batch: &RecordBatch| batch.column(i).to_data().buffers()[1].as_ptr();
            assert_eq!(values(&batches[0]), values(&batches[1]));
        }
        for (name, run) in [
            ("api", Pair::api as fn(Pair, &Path, &Path) -> Result),
            ("cli", Pair::cli),
        ] {
            let output = dir.path().join(name);
            run(Pair(Parquet, Ipc), &input, &output)?;
            let actual = FileReader::try_new(File::open(&output)?, None)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            assert_eq!(actual, [expected.slice(0, 8192), expected.slice(8192, 3)]);
        }
    }
    Ok(())
}

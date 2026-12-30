use std::{
    fs::{self, File},
    io::Write,
    sync::Arc,
};

use anyhow::{Result, bail};
#[cfg(feature = "vortex")]
use arrow_array::cast::AsArray;
use arrow_array::{BinaryArray, Int32Array, RecordBatch, StringArray};
use arrow_ipc::reader::FileReader;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use transcolumn::routing::{Adapter, Format, Options, Route, Writer};

use super::{HEADER, SAMPLE, batches, schema};

// PostgreSQL 16.2 COPY TO STDOUT with TEXT and BYTEA, see README.
const VARIABLE: &[u8] = include_bytes!("../fixtures/pg_copy.bin");
const TARGETS: &[Format] = &[
    Format::IpcFile,
    #[cfg(feature = "vortex")]
    Format::Vortex,
];

fn cities() -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, true),
            Field::new("city", DataType::Utf8, true).with_metadata([("lang", "ru")]),
            Field::new("bytes", DataType::Binary, true),
        ],
        [("source", "PostgreSQL")],
    ))
}

fn options(schema: SchemaRef, size: usize) -> Options {
    Options {
        copy: Some((schema, size)),
        ..Default::default()
    }
}

fn check_output(target: Format, input: &[u8], expected: &RecordBatch, size: usize) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("input.copy");
    let output = dir.path().join("output");
    fs::write(&source, input)?;
    let conversion = Format::PostgresCopy.to(target)?;
    assert!(conversion.requires_copy_schema());
    let plan = conversion.plan(&source, options(expected.schema(), size))?;
    assert_eq!(plan.route(), Route::Arrow);
    plan.execute(&output)?;
    assert_eq!(fs::read(&source)?, input);
    #[cfg(feature = "vortex")]
    let output = if matches!(target, Format::Vortex) {
        let ipc = dir.path().join("readback.arrow");
        transcolumn::vortex_to_ipc(output, &ipc)?;
        ipc
    } else {
        output
    };
    let reader = FileReader::try_new(File::open(output)?, None)?;
    assert_eq!(reader.schema(), expected.schema());
    let mut start = 0;
    for batch in reader {
        let batch = batch?;
        let count = batch.num_rows();
        assert!(count > 0);
        if matches!(target, Format::IpcFile) {
            assert_eq!(count, size.min(expected.num_rows() - start));
        }
        assert_eq!(batch, expected.slice(start, count));
        start += count;
    }
    assert_eq!(start, expected.num_rows());
    Ok(())
}

#[test]
fn postgres_exports_keep_values_metadata_and_empty_tables() -> Result<()> {
    let fixed = batches(10)?.pop().unwrap();
    let variable = RecordBatch::try_new(
        cities(),
        vec![
            Arc::new(Int32Array::from(vec![Some(42), Some(-7), None])),
            Arc::new(StringArray::from(vec![Some("Привет"), Some(""), None])),
            Arc::new(BinaryArray::from(vec![
                Some(b"\0\xff".as_slice()),
                None,
                Some(b""),
            ])),
        ],
    )?;
    for size in [1, 3, usize::MAX] {
        check_output(Format::IpcFile, SAMPLE, &fixed, size)?;
        for &target in TARGETS {
            check_output(target, VARIABLE, &variable, size)?;
        }
    }
    let empty = [HEADER, &[255, 255]].concat();
    for &target in TARGETS {
        check_output(target, &empty, &RecordBatch::new_empty(cities()), 2)?;
    }
    Ok(())
}

#[cfg(feature = "vortex")]
#[test]
fn vortex_rejects_uuid_but_accepts_explicit_bytea_from_uuid_send() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    fs::write(&input, SAMPLE)?;
    let error = Format::PostgresCopy
        .to(Format::Vortex)?
        .plan(&input, options(schema(), 1))
        .err()
        .unwrap();
    let message = format!("{error:#}");
    assert!(
        message.contains("column 4") && message.contains("id") && message.contains("extension"),
        "{message}"
    );

    // SELECT n, big, flag, uuid_send(id) AS raw_id has the same COPY wire
    // bytes as pg_copy_fixed.sql. Only the caller can declare that projection.
    let fixed = batches(10)?.pop().unwrap();
    let raw_ids = BinaryArray::from_iter(fixed.column(3).as_fixed_size_binary().iter());
    let expected = RecordBatch::try_from_iter_with_nullable([
        ("n", fixed.column(0).clone(), true),
        ("big", fixed.column(1).clone(), true),
        ("flag", fixed.column(2).clone(), true),
        ("raw_id", Arc::new(raw_ids), true),
    ])?;
    check_output(Format::Vortex, SAMPLE, &expected, 3)
}

#[test]
fn plans_require_external_types_and_a_positive_limit_before_reading() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("bad.copy");
    fs::write(&input, b"invalid signature")?;
    let conversion = Format::PostgresCopy.to(Format::IpcFile)?;
    let unsupported = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("amount", DataType::Float32, true),
    ]));
    for (opts, detail) in [
        (Options::default(), "requires a schema"),
        (options(cities(), 0), "positive"),
        (options(unsupported, 1), "column 2 (amount)"),
    ] {
        let error = conversion.plan(&input, opts).err().unwrap();
        assert!(format!("{error:#}").contains(detail), "{error:#}");
    }
    assert!(
        Format::IpcFile
            .to(Format::IpcFile)?
            .plan(&input, options(cities(), 2))
            .is_err()
    );
    assert_eq!(
        Format::PostgresCopy.to(Format::Parquet).is_ok(),
        cfg!(feature = "pg-copy-parquet")
    );
    assert_eq!(
        Format::PostgresCopy.to(Format::Vortex).is_ok(),
        cfg!(feature = "vortex")
    );
    Ok(())
}

#[test]
fn late_copy_errors_discard_staged_files_for_every_writer() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("output");
    let mut bad_count = VARIABLE.to_vec();
    // First row has a count word, three lengths and 18 payload bytes.
    let second = HEADER.len() + 2 + 3 * 4 + 18;
    bad_count[second..second + 2].copy_from_slice(&2i16.to_be_bytes());
    let trailing = [VARIABLE, &[0]].concat();
    for (bytes, reason) in [
        (bad_count.as_slice(), "row 2: expected 3 fields"),
        (&VARIABLE[..VARIABLE.len() - 2], "trailer"),
        (trailing.as_slice(), "after COPY trailer"),
    ] {
        fs::write(&input, bytes)?;
        for &target in TARGETS {
            let plan = Format::PostgresCopy
                .to(target)?
                .plan(&input, options(cities(), 1))?;
            let error = plan.execute(&output).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        }
    }
    Ok(())
}

#[test]
fn custom_writer_receives_batches_and_can_abort_without_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("lengths");
    fs::write(&input, SAMPLE)?;
    let sink = Format::Adapter(Adapter {
        name: "batch lengths",
        reader: None,
        writer: Some(Writer::Adapter {
            check_schema: |actual| {
                assert_eq!(actual, schema().as_ref());
                Ok(())
            },
            write: |reader, file| {
                for batch in reader {
                    let rows = batch?.num_rows();
                    if rows == 1 {
                        bail!("rejected last batch");
                    }
                    writeln!(file, "{rows}")?;
                }
                Ok(())
            },
        }),
    });
    let conversion = Format::PostgresCopy.to(sink)?;
    let error = conversion
        .plan(&input, options(schema(), 3))?
        .execute(&output)
        .unwrap_err();
    assert!(error.to_string().contains("rejected last batch"));
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    conversion
        .plan(&input, options(schema(), 4))?
        .execute(&output)?;
    assert_eq!(fs::read_to_string(&output)?, "4\n4\n2\n");
    Ok(())
}

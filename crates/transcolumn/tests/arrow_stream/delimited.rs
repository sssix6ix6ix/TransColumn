use std::{fs, io::BufReader, path::Path, process::Command, sync::Arc};

use anyhow::Result;
use arrow_array::{
    Decimal128Array, RecordBatch, RecordBatchIterator, RecordBatchWriter, cast::AsArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use transcolumn::{
    arrow_stream::write_file,
    delimited::{CSV, Dialect, Reader, TSV, Writer},
    routing::Format,
};

const HEADER: &str = "id|text|count|price|ok";
const ROWS: &[&str] = &[
    "0001|\"\"|9007199254740993|-0.01|true",
    "0020|\\N|18446744073709551615|999999999999999999999999999999999999.99|false",
    "0003|\"\\N\"|0|\\N|\\N",
    "0400|\"東京,\t\"\"Омск\"\" 😄\r\nline\nend\"|42|2.00|true",
];

fn schema() -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Utf8, false).with_metadata([("kind", "identifier")]),
            Field::new("text", DataType::Utf8, true),
            Field::new("count", DataType::UInt64, false),
            Field::new("price", DataType::Decimal128(38, 2), true),
            Field::new("ok", DataType::Boolean, true),
        ],
        [("source", "external")],
    ))
}

fn import(input: &[u8], dialect: Dialect<'_>, path: &Path, format: Format) -> Result<()> {
    let reader = Reader::try_new(BufReader::with_capacity(1, input), schema(), dialect, 2)?;
    super::write_text_import(reader, path, format)
}

fn round_trip(dir: &Path, rows: &[&str]) -> Result<()> {
    for (extension, dialect) in [("csv", CSV), ("tsv", TSV)] {
        let replace = |s: &str| s.replace('|', &char::from(dialect.delimiter).to_string());
        let input = replace(&rows.join("\r\n"));
        let mut expected = rows.to_vec();
        if expected.is_empty() {
            expected.push(HEADER);
        }
        let expected = replace(&(expected.join("\n") + "\n"));
        fs::write(dir.join(format!("input.{extension}")), &input)?;
        for (format, suffix) in [(Format::Parquet, "parquet"), (Format::IpcFile, "arrow")] {
            let path = dir.join(format!("{extension}.{suffix}"));
            let output = dir.join(format!("{suffix}.{extension}"));
            import(input.as_bytes(), dialect, &path, format)?;
            let source = format.reader().unwrap()(&path)?;
            assert_eq!(source.schema(), schema());
            write_file(source, &output, |file, schema| {
                Writer::try_new(file, schema, dialect)
            })?;
            assert_eq!(fs::read_to_string(&output)?, expected);
            let original = Reader::try_new(input.as_bytes(), schema(), dialect, 2)?;
            let actual = Reader::try_new(
                BufReader::new(fs::File::open(output)?),
                schema(),
                dialect,
                2,
            )?;
            assert_eq!(
                actual.collect::<Result<Vec<_>, _>>()?,
                original.collect::<Result<Vec<_>, _>>()?
            );
        }
    }
    Ok(())
}

#[test]
fn both_dialects_round_trip_through_parquet_and_ipc() -> Result<()> {
    let rows = [&[HEADER][..], ROWS].concat();
    for input in [rows.as_slice(), &[HEADER], &[]] {
        let dir = tempfile::tempdir()?;
        round_trip(dir.path(), input)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires python3 and PyArrow"]
fn independent_python_readers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    round_trip(dir.path(), &[&[HEADER][..], ROWS].concat())?;
    let status = Command::new("python3")
        .arg("-c")
        .arg(include_str!("delimited.py"))
        .current_dir(dir.path())
        .status()?;
    assert!(status.success());
    Ok(())
}

#[test]
fn errors_use_logical_record_and_first_bad_column() -> Result<()> {
    let prefix = "id,text,count,price,ok\r\na,\"one\ntwo\",1,0.00,true\n";
    for (bad, column) in [
        (r#"\N,x,1,0.00,true"#, 1),
        ("a,\"unterminated", 2),
        ("a,\"quoted\"suffix,0,0.00,true", 2),
        ("a,un\"quoted,0,0.00,true", 2),
        ("a,x,18446744073709551616,0.00,true", 3),
        ("a,x,-1,0.00,true", 3),
        ("a,x,1e2,0.00,true", 3),
        ("a,x,1,0.001,true", 4),
        ("a,x,1,1000000000000000000000000000000000000.00,true", 4),
        ("a,x,1", 4),
        ("a,x,1,0.00,true\r", 5),
        ("a,x,1,0.00,1", 5),
        ("a,x,1,0.00,true,", 6),
    ] {
        let input = format!("{prefix}{bad}");
        let mut source = Reader::try_new(input.as_bytes(), schema(), CSV, 1)?;
        assert_eq!(source.next().unwrap()?.num_rows(), 1);
        let error = source.next().unwrap().unwrap_err().to_string();
        assert!(
            error.contains(&format!("record 3, column {column}")),
            "{bad:?}: {error}"
        );
        assert!(source.next().is_none());
    }
    for (input, location) in [
        (&b"id,count,text,price,ok"[..], "record 1, column 2"),
        (
            &b"id,text,count,price,ok\nx,\xf0\x9f,1,0.00,true"[..],
            "record 2, column 2",
        ),
    ] {
        let mut source = Reader::try_new(input, schema(), CSV, 1)?;
        let error = source.next().unwrap().unwrap_err().to_string();
        assert!(error.contains(location), "{error}");
    }
    Ok(())
}

#[test]
fn invalid_dialects_and_unrepresentable_fields_fail_before_io() {
    let input = &b""[..];
    assert!(Reader::try_new(input, schema(), CSV, 0).is_err());
    for dialect in [
        Dialect {
            delimiter: b'"',
            ..CSV
        },
        Dialect {
            quote: b'\r',
            ..CSV
        },
        Dialect {
            delimiter: b'\n',
            ..CSV
        },
        Dialect {
            delimiter: 0xc2,
            ..CSV
        },
        Dialect { null: "", ..CSV },
        Dialect {
            null: "n,ull",
            ..CSV
        },
        Dialect {
            null: "n\"ull",
            ..CSV
        },
        Dialect {
            null: "n\null",
            ..CSV
        },
    ] {
        assert!(Reader::try_new(input, schema(), dialect, 1).is_err());
        assert!(Writer::try_new(Vec::new(), schema(), dialect).is_err());
    }
    for schema in super::invalid_text_schemas().chain([Arc::new(Schema::empty())]) {
        assert!(Reader::try_new(input, schema.clone(), CSV, 1).is_err());
        assert!(Writer::try_new(Vec::new(), schema, CSV).is_err());
    }
}

#[test]
fn custom_quotes_numeric_marker_and_temporal_slices() -> Result<()> {
    let dialect = Dialect {
        delimiter: b';',
        quote: b'\'',
        header: false,
        null: "0",
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::LargeUtf8, true),
        Field::new("n", DataType::Int64, true),
        Field::new("day", DataType::Date32, true),
        Field::new(
            "ns",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            true,
        ),
    ]));
    let first = "0;0;0;0\n";
    let rest = "'a;''b';-9223372036854775808;-1;1700000000000000001\n'';'0';'0';'0'\n";
    let input = format!("{first}{rest}");
    let batch = Reader::try_new(input.as_bytes(), schema.clone(), dialect, usize::MAX)?
        .next()
        .unwrap()?;
    let mut bytes = Vec::new();
    let mut writer = Writer::try_new(&mut bytes, schema, dialect)?;
    writer.write(&batch.slice(1, 2))?;
    writer.close()?;
    assert_eq!(String::from_utf8(bytes)?, rest);
    Ok(())
}

#[test]
fn single_column_blank_record_and_quoted_header() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "a,\"\n",
        DataType::Utf8,
        true,
    )]));
    let input = "\"a,\"\"\n\"\r\n\r\n\\N\n\"\\N\"\n\"\"";
    let batch = Reader::try_new(input.as_bytes(), schema.clone(), CSV, 4)?
        .next()
        .unwrap()?;
    let strings = batch.column(0).as_string::<i32>();
    assert_eq!(
        strings.iter().collect::<Vec<_>>(),
        [Some(""), None, Some("\\N"), Some("")]
    );
    let mut bytes = Vec::new();
    let mut writer = Writer::try_new(&mut bytes, schema, CSV)?;
    writer.write(&batch)?;
    writer.close()?;
    assert_eq!(
        String::from_utf8(bytes)?,
        "\"a,\"\"\n\"\n\"\"\n\\N\n\"\\N\"\n\"\"\n"
    );
    Ok(())
}

#[test]
fn reader_stops_at_batch_boundary_and_preserves_trailing_empty_field() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Utf8, false),
        Field::new("b", DataType::Utf8, false),
    ]));
    let dialect = Dialect {
        header: false,
        ..CSV
    };
    let mut input = &b" 1 ,\r\n2,"[..];
    {
        let mut reader = Reader::try_new(&mut input, schema.clone(), dialect, 1)?;
        let batch = reader.next().unwrap()?;
        assert_eq!(batch.column(0).as_string::<i32>().value(0), " 1 ");
        assert_eq!(batch.column(1).as_string::<i32>().value(0), "");
    }
    assert_eq!(input, b"2,");
    let mut tail = Reader::try_new(input, schema, dialect, 1)?;
    assert_eq!(
        tail.next().unwrap()?.column(1).as_string::<i32>().value(0),
        ""
    );
    assert!(tail.next().is_none());
    Ok(())
}

#[test]
fn late_errors_remove_staged_files_in_both_directions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("out");
    let input = format!("{}\n{}\nbad,row", HEADER, ROWS.join("\n")).replace('|', ",");
    for format in [Format::IpcFile, Format::Parquet] {
        let error = import(input.as_bytes(), CSV, &path, format).unwrap_err();
        assert!(
            format!("{error:#}").contains("record 6, column 3"),
            "{error:#}"
        );
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    let schema = Arc::new(Schema::new(vec![Field::new(
        "p",
        DataType::Decimal128(3, 2),
        false,
    )]));
    let batches = [999, 1000].into_iter().map(|v| {
        let prices = Decimal128Array::from(vec![v]).with_precision_and_scale(3, 2)?;
        RecordBatch::try_new(schema.clone(), vec![Arc::new(prices)])
    });
    let source = RecordBatchIterator::new(batches, schema.clone());
    let error = write_file(source, &path, |file, schema| {
        Writer::try_new(file, schema, TSV)
    })
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("record 3, column 1"),
        "{error:#}"
    );
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

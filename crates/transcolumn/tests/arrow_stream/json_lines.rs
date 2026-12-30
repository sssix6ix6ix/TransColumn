use std::{fs, io::BufReader, path::Path, process::Command, sync::Arc};

use anyhow::Result;
use arrow_array::{Decimal128Array, RecordBatch, RecordBatchReader, RecordBatchWriter};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use parquet::arrow::ArrowWriter;
use transcolumn::{
    arrow_stream::Target,
    json_lines::{OUTPUT, Reader, Writer},
    routing::Format,
};

const ROWS: &str = r#"{"id":9007199254740993,"n":-9007199254740993,"text":"東京\nОмск 😄","ok":true,"price":"-0.01","at":1700000000000000001}
{"id":18446744073709551615,"n":-9223372036854775808,"text":"","ok":false,"price":"999999999999999999999999999999999999.99","at":-1}
{"id":0,"n":9223372036854775807,"text":null,"ok":null,"price":null,"at":null}
"#;

fn schema() -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("n", DataType::Int64, false),
            Field::new("text", DataType::Utf8, true),
            Field::new("ok", DataType::Boolean, true),
            Field::new("price", DataType::Decimal128(38, 2), true),
            Field::new(
                "at",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                true,
            ),
        ],
        [("source", "external")],
    ))
}

fn import(input: &[u8], path: &Path, format: Format) -> Result<()> {
    let reader = Reader::try_new(BufReader::with_capacity(5, input), schema(), 2)?;
    match format {
        Format::Parquet => Target::Parquet.write_file(reader, path, |file, schema| {
            Ok(ArrowWriter::try_new(file, schema, None)?)
        }),
        Format::IpcFile => Target::IpcFile.write_file(reader, path, |file, schema| {
            Ok(FileWriter::try_new(file, &schema)?)
        }),
        _ => unreachable!(),
    }
}

fn round_trip(dir: &Path, rows: &str) -> Result<()> {
    fs::write(dir.join("input.jsonl"), rows)?;
    for (format, name) in [
        (Format::Parquet, "rows.parquet"),
        (Format::IpcFile, "rows.arrow"),
    ] {
        let path = dir.join(name);
        let output = dir.join(format!("{name}.jsonl"));
        import(rows.as_bytes(), &path, format)?;
        assert_eq!(format.reader().unwrap()(&path)?.schema(), schema());
        let export = format.to(OUTPUT)?;
        export.plan(&path, Default::default())?.execute(&output)?;
        assert_eq!(fs::read_to_string(&output)?, rows);
        assert!(
            export
                .plan(&path, Default::default())?
                .execute(&output)
                .is_err()
        );
        assert_eq!(fs::read_to_string(output)?, rows);
    }
    Ok(())
}

#[test]
fn parquet_and_ipc_preserve_exact_values_and_empty_tables() -> Result<()> {
    for rows in [ROWS, ""] {
        let dir = tempfile::tempdir()?;
        round_trip(dir.path(), rows)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires python3 and PyArrow"]
fn independent_python_readers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    round_trip(dir.path(), ROWS)?;
    let status = Command::new("python3")
        .arg("-c")
        .arg(include_str!("json_lines.py"))
        .current_dir(dir.path())
        .status()?;
    assert!(status.success());
    Ok(())
}

#[test]
fn strict_objects_and_keys_report_the_physical_line_and_field() -> Result<()> {
    for (bad, path) in [
        ("", ""),
        ("[]", ""),
        ("null", ""),
        ("{}{}", ""),
        (r#"{"id":1,}"#, ""),
        (r#"{"id":1,"n":0,"extra":null}"#, r#"$["extra"]"#),
        (r#"{"n":3,"id":null}"#, r#"$["id"]"#),
        (r#"{"n":3}"#, r#"$["id"]"#),
        (r#"{"id":1,"\u0069d":2}"#, r#"$["id"]"#),
        (r#"{"text":null,"text":"x"}"#, r#"$["text"]"#),
        (r#"{"id" 1}"#, r#"$["id"]"#),
        (r#"{"id":"1"}"#, r#"$["id"]"#),
        (r#"{"id":01}"#, r#"$["id"]"#),
        (r#"{"id":+1}"#, r#"$["id"]"#),
        (r#"{"id":-1}"#, r#"$["id"]"#),
        (r#"{"id":1.0}"#, r#"$["id"]"#),
        (r#"{"id":1e0}"#, r#"$["id"]"#),
        (r#"{"id":NaN}"#, r#"$["id"]"#),
        (r#"{"id":18446744073709551616}"#, r#"$["id"]"#),
        (r#"{"n":-9223372036854775809}"#, r#"$["n"]"#),
        (
            r#"{"n":99999999999999999999999999999999999999999}"#,
            r#"$["n"]"#,
        ),
        ("{\"id\":\u{c}1}", r#"$["id"]"#),
        (r#"{"ok":1}"#, r#"$["ok"]"#),
        (r#"{"price":0.01}"#, r#"$["price"]"#),
        (r#"{"price":"1.001"}"#, r#"$["price"]"#),
        (r#"{"price":"1e00"}"#, r#"$["price"]"#),
        (r#"{"price":"1.2.3"}"#, r#"$["price"]"#),
        (
            r#"{"price":"1000000000000000000000000000000000000.00"}"#,
            r#"$["price"]"#,
        ),
        (r#"{"at":"2020-01-01"}"#, r#"$["at"]"#),
        (r#"{"text":[]}"#, r#"$["text"]"#),
        (r#"{"text":"\ud800"}"#, r#"$["text"]"#),
        (r#"{"text":"unfinished"#, r#"$["text"]"#),
        (r#"{"id":"#, r#"$["id"]"#),
        (r#"{"id":42"#, r#"$["id"]"#),
    ] {
        let input = format!("{ROWS}{bad}\n");
        let mut reader = Reader::try_new(input.as_bytes(), schema(), 2)?;
        assert_eq!(reader.next().unwrap()?.num_rows(), 2);
        let error = reader.next().unwrap().unwrap_err().to_string();
        assert!(
            error.contains("line 4:") && error.contains(path),
            "{bad:?}: {error}"
        );
        assert!(reader.next().is_none());
    }
    Ok(())
}

#[test]
fn late_input_errors_do_not_publish_parquet_or_ipc() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("out");
    let input = format!("{ROWS}{{\"id\":1,\"n\":-");
    for format in [Format::IpcFile, Format::Parquet] {
        let error = import(input.as_bytes(), &out, format).unwrap_err();
        assert!(
            format!("{error:#}").contains(r#"line 4: $["n"]"#),
            "{error:#}"
        );
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn omitted_nullable_keys_and_escapes_follow_the_schema() -> Result<()> {
    let input = concat!(
        " {\"n\":-1, \"id\":1, \"text\":\"\\ud83d\\ude04\"} \r\n",
        "{\"id\":2,\"n\":0,\"ok\":null}\n",
        "{\"id\":3,\"n\":5}"
    );
    let mut reader = Reader::try_new(input.as_bytes(), schema(), 2)?;
    let batch = reader.next().unwrap()?;
    assert_eq!(batch.num_rows(), 2);
    let mut bytes = Vec::new();
    let mut writer = Writer::try_new(&mut bytes, reader.schema())?;
    writer.write(&batch)?;
    writer.write(&reader.next().unwrap()?)?;
    writer.close()?;
    assert!(reader.next().is_none());
    let text = String::from_utf8(bytes)?;
    assert_eq!(
        text,
        concat!(
            "{\"id\":1,\"n\":-1,\"text\":\"😄\",\"ok\":null,\"price\":null,\"at\":null}\n",
            "{\"id\":2,\"n\":0,\"text\":null,\"ok\":null,\"price\":null,\"at\":null}\n",
            "{\"id\":3,\"n\":5,\"text\":null,\"ok\":null,\"price\":null,\"at\":null}\n"
        )
    );
    Ok(())
}

#[test]
fn escaped_keys_integer_widths_and_temporal_slices() -> Result<()> {
    use DataType::*;
    let fields = [
        ("a\"\n", LargeUtf8),
        ("i8", Int8),
        ("i16", Int16),
        ("i32", Int32),
        ("u8", UInt8),
        ("u16", UInt16),
        ("u32", UInt32),
        ("day", Date32),
        ("ms", Timestamp(TimeUnit::Millisecond, None)),
        ("d", Decimal128(3, 0)),
    ]
    .map(|(name, ty)| Field::new(name, ty, true));
    let schema = Arc::new(Schema::new(fields.to_vec()));
    let row = r#"{"a\"\n":"\\\u0000","i8":-128,"i16":32767,"i32":-2147483648,"u8":255,"u16":65535,"u32":4294967295,"day":-1,"ms":-2000,"d":"123"}"#;
    let input = format!("{{}}\n{row}");
    let batch = Reader::try_new(input.as_bytes(), schema.clone(), usize::MAX)?
        .next()
        .unwrap()?;
    let mut bytes = Vec::new();
    let mut writer = Writer::try_new(&mut bytes, schema)?;
    writer.write(&batch.slice(1, 1))?;
    writer.close()?;
    assert_eq!(String::from_utf8(bytes)?, format!("{row}\n"));
    Ok(())
}

#[test]
fn unsupported_schemas_fail_before_the_first_row() {
    assert!(Reader::try_new(&b""[..], schema(), 0).is_err());
    let x = Field::new("x", DataType::Int64, true);
    for fields in [
        vec![x.clone(), x.clone()],
        vec![Field::new("x", DataType::List(Arc::new(x.clone())), true)],
        vec![Field::new("x", DataType::Decimal128(3, 4), true)],
        vec![Field::new("x", DataType::Decimal128(3, -1), true)],
        vec![x.with_metadata([("ARROW:extension:name", "opaque")])],
    ] {
        let schema = Arc::new(Schema::new(fields));
        assert!(Reader::try_new(&b""[..], schema.clone(), 10).is_err());
        assert!(Writer::try_new(Vec::new(), schema).is_err());
    }
}

#[test]
fn invalid_decimal_in_last_ipc_batch_removes_staged_json() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("prices.arrow");
    let dst = dir.path().join("prices.jsonl");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "p",
        DataType::Decimal128(3, 2),
        false,
    )]));
    let mut ipc = FileWriter::try_new(fs::File::create(&src)?, &schema)?;
    for value in [999, 1000] {
        let prices = Decimal128Array::from(vec![value]).with_precision_and_scale(3, 2)?;
        ipc.write(&RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(prices)],
        )?)?;
    }
    ipc.finish()?;
    let error = Format::IpcFile
        .to(OUTPUT)?
        .plan(&src, Default::default())?
        .execute(dst)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains(r#"line 2: $["p"]"#),
        "{error:#}"
    );
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

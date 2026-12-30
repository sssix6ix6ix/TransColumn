#![cfg(feature = "ipc")]

use std::{fs, io, path::Path, sync::Arc};

use anyhow::Result;
use arrow_array::{
    BinaryArray, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    RecordBatchReader, RecordBatchWriter, StringArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use transcolumn::{
    avro::{FORMAT, Reader, Writer},
    routing::Format,
};

// Hand-built OCF map with a byte-sized negative-count block and no codec key.
const SYNC: [u8; 16] = *b"abcdefghijklmnop";
const SCHEMA: &str = r#"{"type":"record","name":"demo.Test","fields":[
  {"name":"n","type":"int"},{"name":"id","type":"long"},
  {"name":"f","type":"float"},{"name":"x","type":"double"},
  {"name":"ok","type":"boolean"},{"name":"s","type":["null","string"],"default":null},
  {"name":"raw","type":[{"type":"bytes"},"null"]}]}"#;

fn size(out: &mut Vec<u8>, len: usize) {
    let mut n = len * 2;
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

fn header(schema: &str) -> Vec<u8> {
    let mut entry = b"\x16avro.schema".to_vec();
    size(&mut entry, schema.len());
    entry.extend_from_slice(schema.as_bytes());
    let mut out = b"Obj\x01\x01".to_vec();
    size(&mut out, entry.len());
    out.extend(entry);
    out.push(0);
    out.extend(SYNC);
    out
}

fn field(ty: &str) -> Vec<u8> {
    header(&format!(
        r#"{{"type":"record","name":"R","fields":[{{"name":"code","type":{ty}}}]}}"#
    ))
}

fn block(out: &mut Vec<u8>, rows: usize, bytes: &[u8]) {
    size(out, rows);
    size(out, bytes.len());
    out.extend_from_slice(bytes);
    out.extend(SYNC);
}

fn fixture() -> Vec<u8> {
    let mut out = header(SCHEMA);
    let mut first = vec![1, 4];
    first.extend((-0.5_f32).to_le_bytes());
    first.extend(1.25_f64.to_le_bytes());
    first.extend([1, 0, 0, 4, 0, 255]);
    block(&mut out, 1, &first);
    let mut rest = vec![0, 3];
    rest.extend(1.0_f32.to_le_bytes());
    rest.extend((-3.5_f64).to_le_bytes());
    rest.extend([0, 2, 0, 2]);
    rest.extend(&first);
    block(&mut out, 2, &rest);
    out
}

fn convert(from: Format, to: Format, src: &Path, dst: &Path) -> Result<()> {
    from.to(to)?.plan(src, Default::default())?.execute(dst)?;
    Ok(())
}

#[test]
fn blocks_cross_arrow_batch_boundaries() -> Result<()> {
    let input = fixture();
    let mut reader = Reader::try_new(input.as_slice(), 2)?;
    let expected = RecordBatch::try_new(
        reader.schema(),
        vec![
            Arc::new(Int32Array::from(vec![-1, 0, -1])),
            Arc::new(Int64Array::from(vec![2, -2, 2])),
            Arc::new(Float32Array::from(vec![-0.5, 1., -0.5])),
            Arc::new(Float64Array::from(vec![1.25, -3.5, 1.25])),
            Arc::new(BooleanArray::from(vec![true, false, true])),
            Arc::new(StringArray::from(vec![None, Some(""), None])),
            Arc::new(BinaryArray::from(vec![
                Some(&b"\0\xff"[..]),
                None,
                Some(&b"\0\xff"[..]),
            ])),
        ],
    )?;
    assert_eq!(reader.next().unwrap()?, expected.slice(0, 2));
    assert_eq!(reader.next().unwrap()?, expected.slice(2, 1));
    assert!(reader.next().is_none());
    Ok(())
}

#[test]
fn both_routes_preserve_empty_and_populated_schemas_and_values() -> Result<()> {
    for format in [Format::Parquet, Format::IpcFile] {
        for input in [header(SCHEMA), fixture()] {
            let dir = tempfile::tempdir()?;
            let src = dir.path().join("source");
            let mid = dir.path().join("middle");
            let dst = dir.path().join("destination");
            fs::write(&src, &input)?;
            convert(FORMAT, format, &src, &mid)?;
            convert(format, FORMAT, &mid, &dst)?;
            let output = fs::read(&dst)?;
            let original = Reader::try_new(input.as_slice(), 8)?;
            let result = Reader::try_new(output.as_slice(), 8)?;
            assert_eq!(result.schema(), original.schema());
            assert_eq!(result.schema().metadata()["avro.schema"], SCHEMA);
            assert_eq!(
                result.collect::<Result<Vec<_>, _>>()?,
                original.collect::<Result<Vec<_>, _>>()?
            );
            assert!(convert(FORMAT, format, &src, &mid).is_err());
            assert!(convert(format, FORMAT, &mid, &dst).is_err());
            assert_eq!(fs::read(&src)?, input);
            assert_eq!(fs::read(&dst)?, output);
        }
    }
    Ok(())
}

#[test]
fn writer_handles_empty_batches_and_sliced_integer_extremes() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![
                None,
                Some(i64::MIN),
                None,
                Some(i64::MAX),
            ])),
            Arc::new(Int32Array::from(vec![1, i32::MIN, 0, i32::MAX])),
        ],
    )?;
    let mut data = Vec::new();
    let mut writer = Writer::try_new(&mut data, schema.clone())?;
    writer.write(&batch.slice(0, 0))?;
    writer.write(&batch.slice(1, 2))?;
    writer.write(&batch.slice(3, 1))?;
    writer.close()?;
    let mut result = Reader::try_new(data.as_slice(), 8)?;
    assert_eq!(result.schema(), schema);
    assert_eq!(result.next().unwrap()?, batch.slice(1, 3));
    assert!(result.next().is_none());
    Ok(())
}

#[test]
fn rejects_logical_types_arbitrary_unions_and_unrepresentable_arrow_fields() {
    for (ty, reason) in [
        (r#"{"type":"int","logicalType":"date"}"#, "date"),
        (
            r#"["null",{"type":"long","logicalType":"timestamp-micros"}]"#,
            "timestamp-micros",
        ),
        (
            r#"{"type":"bytes","logicalType":"decimal","precision":12,"scale":2}"#,
            "decimal",
        ),
        (r#"["null","int","string"]"#, "union"),
        (r#"["int","long"]"#, "union"),
        (r#"["null","null"]"#, "null"),
    ] {
        let input = field(ty);
        let err = Reader::try_new(input.as_slice(), 8).err().unwrap();
        let text = format!("{err:#}");
        assert!(text.contains(reason) && text.contains("code"), "{text}");
    }
    for ty in [
        DataType::UInt64,
        DataType::Date32,
        DataType::Decimal128(10, 2),
        DataType::Timestamp(TimeUnit::Microsecond, None),
    ] {
        let schema = Schema::new(vec![Field::new("a", ty, false)]);
        assert!(Writer::try_new(io::sink(), schema.into()).is_err());
    }
    let mut schema = Schema::new(vec![Field::new("n", DataType::Int32, false)]);
    schema.metadata.insert("avro.schema", SCHEMA);
    assert!(Writer::try_new(io::sink(), schema.into()).is_err());
}

#[test]
fn rejects_bad_header_and_unsupported_codec() {
    let mut codec = header(SCHEMA);
    codec.splice(4..4, b"\x02\x14avro.codec\x0edeflate".iter().copied());
    let err = Reader::try_new(codec.as_slice(), 8).err().unwrap();
    assert!(format!("{err:#}").contains("deflate"));
    let mut bad_size = header(SCHEMA);
    bad_size[5] ^= 2;
    let mut extra = header(SCHEMA);
    extra.splice(4..4, b"\x02\x02x\x02y".iter().copied());
    for data in [
        vec![],
        b"Obj\x01\x00".to_vec(),
        bad_size,
        extra,
        header("{}"),
        header(r#"{"type":"record","name":"Empty","fields":[]}"#),
        header(&SCHEMA.replace("raw", "ok")),
        header(&SCHEMA.replace("raw", "bad name")),
        header(&SCHEMA.replace("record\"", "record\",\"logicalType\":\"example\"")),
    ] {
        assert!(Reader::try_new(data.as_slice(), 1).is_err());
    }
    assert!(Reader::try_new(header(SCHEMA).as_slice(), 0).is_err());
}

#[test]
fn checks_counts_and_sizes_before_decoding_a_block() -> Result<()> {
    let mut oversized = vec![2];
    size(&mut oversized, (16 << 20) + 1);
    for prefix in [vec![0, 0], vec![1, 2], vec![2, 1], vec![4, 2], oversized] {
        let mut input = field(r#""boolean""#);
        input.extend(prefix);
        input.push(0);
        input.extend(SYNC);
        let mut reader = Reader::try_new(input.as_slice(), 1)?;
        assert!(reader.next().unwrap().is_err());
    }
    Ok(())
}

#[test]
fn rejects_invalid_block_payloads_and_stops() -> Result<()> {
    for (ty, body) in [
        (r#""int""#, &[0x80, 0x80, 0x80, 0x80, 0x10][..]),
        (r#""long""#, &[0xff; 10]),
        (r#""bytes""#, &[1]),
        (r#""bytes""#, &[4, 0]),
        (r#""string""#, &[2, 255]),
        (r#""float""#, &[1, 2, 3]),
        (r#""boolean""#, &[2]),
        (r#""boolean""#, &[1, 0]),
        (r#"["int","null"]"#, &[4]),
    ] {
        let mut input = field(ty);
        block(&mut input, 1, body);
        let mut reader = Reader::try_new(input.as_slice(), 1)?;
        assert!(reader.next().unwrap().is_err(), "{ty} {body:?}");
        assert!(reader.next().is_none());
    }
    Ok(())
}

#[test]
fn late_bad_sync_or_truncation_never_publishes() -> Result<()> {
    let mut input = field(r#""boolean""#);
    block(&mut input, 8192, &[0; 8192]);
    block(&mut input, 1, &[1]);
    *input.last_mut().unwrap() ^= 1;
    let mut reader = Reader::try_new(input.as_slice(), 8192)?;
    assert_eq!(reader.next().unwrap()?.num_rows(), 8192);
    assert!(
        reader
            .next()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("sync marker")
    );
    for data in [&input[..], &input[..input.len() - 17]] {
        for format in [Format::IpcFile, Format::Parquet] {
            let dir = tempfile::tempdir()?;
            let src = dir.path().join("bad.avro");
            let dst = dir.path().join("output");
            fs::write(&src, data)?;
            assert!(convert(FORMAT, format, &src, &dst).is_err());
            assert_eq!(fs::read(&src)?, data);
            assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        }
    }
    Ok(())
}

#[test]
fn final_null_tag_counts_towards_the_record_limit() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("data", DataType::Binary, false),
        Field::new("flag", DataType::Boolean, true),
    ]));
    // Four bytes encode the length, then an additional tag encodes null.
    let data = vec![0; (16 << 20) - 4];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(BinaryArray::from(vec![data.as_slice()])),
            Arc::new(BooleanArray::from(vec![None])),
        ],
    )?;
    let mut writer = Writer::try_new(io::sink(), schema)?;
    assert!(
        writer
            .write(&batch)
            .unwrap_err()
            .to_string()
            .contains("16 MiB")
    );
    Ok(())
}

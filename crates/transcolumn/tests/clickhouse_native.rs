#![cfg(feature = "clickhouse-native")]

use anyhow::Result;
use arrow_array::{
    Array, BinaryArray, Float32Array, Int8Array, Int32Array, Int64Array, RecordBatch, UInt8Array,
    UInt16Array, UInt32Array,
};
use arrow_buffer::Buffer;
use arrow_schema::DataType;
use transcolumn::clickhouse_native::{read_block, write_block};

const NATIVE: &[u8] = include_bytes!("fixtures/clickhouse/two.native");

fn read_two() -> Result<[RecordBatch; 2]> {
    let mut input = Buffer::from_slice_ref(NATIVE);
    let first = read_block(&mut input)?.unwrap();
    let second = read_block(&mut input)?.unwrap();
    assert!(read_block(&mut input)?.is_none());
    assert!(input.is_empty());
    Ok([first, second])
}

#[test]
fn preserves_binary_strings_nulls_and_block_boundaries() -> Result<()> {
    let [a, b] = read_two()?;
    assert_eq!((a.num_rows(), b.num_rows()), (3, 2));
    assert_eq!(a.schema(), b.schema());
    assert_eq!(a.schema().field(4).data_type(), &DataType::Binary);
    assert!(!a.schema().field(4).is_nullable());
    assert!(a.schema().field(5).is_nullable());
    let raw = a.column(4).as_any().downcast_ref::<BinaryArray>().unwrap();
    assert_eq!(raw.value(2), b"\x00\xff");
    let label = a.column(5).as_any().downcast_ref::<BinaryArray>().unwrap();
    assert_eq!(
        label.iter().collect::<Vec<_>>(),
        [Some(&b""[..]), None, Some(&b"2"[..])]
    );
    let raw = b.column(4).as_any().downcast_ref::<BinaryArray>().unwrap();
    assert_eq!(raw.value(0), &[b'b'; 130]);
    assert_eq!(raw.value(1), "я".as_bytes());
    assert!(b.column(3).is_null(0));
    assert!(b.column(5).is_valid(1));
    Ok(())
}

#[test]
fn matches_both_clickhouse_arrow_stream_batches() -> Result<()> {
    let stream = include_bytes!("fixtures/clickhouse/reference.arrow");
    let expected = arrow_ipc::reader::StreamReader::try_new(stream.as_slice(), None)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(expected, read_two()?);
    Ok(())
}

#[test]
fn reads_other_integer_widths_and_preserves_float_bits() -> Result<()> {
    let mut wire = b"\x05\x02\x01i\x04Int8\x80\x7f\x01w\x06UInt16".to_vec();
    wire.extend(256u16.to_le_bytes());
    wire.extend(u16::MAX.to_le_bytes());
    wire.extend(b"\x01x\x06UInt32");
    wire.extend(1u32.to_le_bytes());
    wire.extend(u32::MAX.to_le_bytes());
    wire.extend(b"\x01y\x05Int64");
    wire.extend(i64::MIN.to_le_bytes());
    wire.extend(i64::MAX.to_le_bytes());
    wire.extend(b"\x01f\x07Float32");
    let bits = [0x8000_0000u32, 0x7fc0_0001];
    for word in bits {
        wire.extend(word.to_le_bytes());
    }
    let mut input = Buffer::from_slice_ref(&wire);
    let batch = read_block(&mut input)?.unwrap();
    assert!(input.is_empty());
    let mut encoded = Vec::new();
    write_block(&mut encoded, &batch)?;
    assert_eq!(encoded, wire);
    assert_eq!(
        batch.column(0).as_ref(),
        &Int8Array::from(vec![i8::MIN, i8::MAX])
    );
    assert_eq!(
        batch.column(1).as_ref(),
        &UInt16Array::from(vec![256, u16::MAX])
    );
    assert_eq!(
        batch.column(2).as_ref(),
        &UInt32Array::from(vec![1, u32::MAX])
    );
    assert_eq!(
        batch.column(3).as_ref(),
        &Int64Array::from(vec![i64::MIN, i64::MAX])
    );
    let floats = batch
        .column(4)
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap();
    assert_eq!([floats.value(0).to_bits(), floats.value(1).to_bits()], bits);
    Ok(())
}

#[test]
fn shares_only_aligned_native_endian_numbers() -> Result<()> {
    let mut wire = b"\x01\x02\x03abc\x05Int32".to_vec();
    let offset = wire.len();
    wire.extend(i32::MIN.to_le_bytes());
    wire.extend(i32::MAX.to_le_bytes());
    for padding in [0, 1] {
        let mut bytes = vec![0; padding];
        bytes.extend(&wire);
        let mut input = Buffer::from_slice_ref(bytes).slice(padding);
        let owner = input.clone();
        let batch = read_block(&mut input)?.unwrap();
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(column.values().as_ref(), &[i32::MIN, i32::MAX]);
        assert_eq!(
            column.values().as_ptr().cast::<u8>() == owner[offset..].as_ptr(),
            cfg!(target_endian = "little") && padding == 0
        );
    }
    Ok(())
}

#[test]
fn inverts_byte_map_across_a_bitmap_boundary_and_consumes_null_slots() -> Result<()> {
    let mut wire = b"\x01\x0a\x01x\x0fNullable(UInt8)".to_vec();
    wire.extend([0, 1, 1, 0, 1, 0, 0, 0, 1, 0]);
    wire.extend(0..10);
    let mut input = Buffer::from_vec(wire);
    let batch = read_block(&mut input)?.unwrap();
    let col = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt8Array>()
        .unwrap();
    assert_eq!(
        col.iter().collect::<Vec<_>>(),
        [
            Some(0),
            None,
            None,
            Some(3),
            None,
            Some(5),
            Some(6),
            Some(7),
            None,
            Some(9)
        ]
    );
    assert!(input.is_empty());
    Ok(())
}

#[test]
fn empty_typed_block_is_distinct_from_eof() -> Result<()> {
    let mut input = Buffer::from_slice_ref(b"\x02\x00\x01x\x10Nullable(String)\x01y\x06UInt64");
    let empty = read_block(&mut input)?.unwrap();
    assert_eq!(empty.num_rows(), 0);
    assert!(empty.schema().field(0).is_nullable());
    assert_eq!(empty.schema().field(1).data_type(), &DataType::UInt64);
    assert!(read_block(&mut input)?.is_none());
    Ok(())
}

fn rejected(wire: &[u8]) {
    let mut input = Buffer::from_slice_ref(wire);
    assert!(read_block(&mut input).is_err(), "accepted {wire:?}");
    assert_eq!(input.as_slice(), wire);
}

#[test]
fn rejects_every_truncated_prefix_within_each_block() -> Result<()> {
    let mut input = Buffer::from_slice_ref(NATIVE);
    read_block(&mut input)?.unwrap();
    let (first, second) = NATIVE.split_at(NATIVE.len() - input.len());
    for block in [first, second] {
        for end in 1..block.len() {
            rejected(&block[..end]);
        }
    }
    Ok(())
}

#[test]
fn rejects_bad_framing_type_and_mask() {
    rejected(b"\x00\x01");
    rejected(b"\x01\x01\x01x\x04Date\x00\x00");
    rejected(b"\x01\x01\x01x\x0fNullable(UInt8)\x02\x00");
    rejected(b"\x01\x01\x01x\x06String\x80\x00");
    rejected(b"\x01\x01\x01\xff\x05UInt8\x01");
    rejected(&[0xff; 10]);
    rejected(b"\x01\xff\xff\xff\xff\xff\xff\xff\xff\x7f\x01x\x06UInt64");
    rejected(b"\x01\xff\xff\xff\xff\xff\xff\xff\xff\x7f\x01x\x06String");
}

#[test]
fn writes_clickhouse_blocks_and_sliced_arrays() -> Result<()> {
    let [a, b] = read_two()?;
    let mut bytes = Vec::new();
    write_block(&mut bytes, &a)?;
    write_block(&mut bytes, &b)?;
    assert_eq!(bytes, NATIVE);

    let rows = [a.slice(1, 2), b.slice(1, 1)];
    let mut bytes = Vec::new();
    for batch in &rows {
        write_block(&mut bytes, batch)?;
    }
    let mut input = Buffer::from_vec(bytes);
    for batch in rows {
        assert_eq!(read_block(&mut input)?, Some(batch));
    }
    assert!(input.is_empty());
    Ok(())
}

#[test]
fn refuses_unsupported_schemas_before_writing() {
    use arrow_schema::{Field, Schema};
    let id = Field::new("id", DataType::UInt64, false);
    for schema in [
        Schema::empty(),
        Schema::new(vec![Field::new("text", DataType::Utf8, true)]),
        Schema::new(vec![id.clone(), id.clone()]),
        Schema::new(vec![id.clone().with_metadata([("unit", "count")])]),
        Schema::new_with_metadata(vec![id], [("source", "test")]),
    ] {
        let mut bytes = Vec::new();
        assert!(write_block(&mut bytes, &RecordBatch::new_empty(schema.into())).is_err());
        assert!(bytes.is_empty());
    }
}

#[cfg(feature = "ipc")]
mod routing {
    use super::*;
    use std::fs;
    use transcolumn::routing::{Format::*, Options, Route};

    fn revision(value: u64) -> Options {
        Options {
            native_revision: Some(value),
            ..Default::default()
        }
    }

    #[test]
    fn native_round_trips_through_both_files_and_never_replaces_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("two.native");
        fs::write(&source, NATIVE)?;
        for format in [Parquet, IpcFile] {
            let middle = dir.path().join(format!("{format}"));
            let output = middle.with_extension("native");
            let plan = ClickHouseNative
                .to(format)?
                .plan(&source, Options::default())?;
            assert_eq!(plan.route(), Route::Arrow);
            plan.execute(&middle)?;
            let batches = format.reader().unwrap()(&middle)?.collect::<Result<Vec<_>, _>>()?;
            assert_eq!(batches, read_two()?);
            let convert = format.to(ClickHouseNative)?;
            convert.plan(&middle, revision(0))?.execute(&output)?;
            assert_eq!(fs::read(&output)?, NATIVE);
            fs::write(&output, b"keep")?;
            assert!(
                convert
                    .plan(&middle, Options::default())?
                    .execute(&output)
                    .is_err()
            );
            assert_eq!(fs::read(output)?, b"keep");
        }
        assert_eq!(fs::read(source)?, NATIVE);
        Ok(())
    }

    #[test]
    fn revision_is_validated_before_opening_inputs() -> Result<()> {
        for conversion in [ClickHouseNative.to(Parquet)?, IpcFile.to(ClickHouseNative)?] {
            let error = conversion.plan("missing", revision(54454)).err().unwrap();
            assert!(error.to_string().contains("revision 54454"), "{error:#}");
        }
        let error = IpcFile
            .to(Parquet)?
            .plan("missing", revision(0))
            .err()
            .unwrap();
        assert!(error.to_string().contains("Native revision"), "{error:#}");
        Ok(())
    }

    #[test]
    fn typed_empty_table_survives_even_without_arrow_batches() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("empty.native");
        fs::write(&source, [])?;
        let conversion = ClickHouseNative.to(Parquet)?;
        let error = conversion.plan(&source, Options::default()).err().unwrap();
        assert!(error.to_string().contains("no schema"), "{error:#}");

        let empty = b"\x02\x00\x01x\x10Nullable(String)\x01y\x06UInt64";
        fs::write(&source, empty)?;
        let middle = dir.path().join("empty.parquet");
        let output = dir.path().join("back.native");
        conversion
            .plan(&source, Options::default())?
            .execute(&middle)?;
        assert!(Parquet.reader().unwrap()(&middle)?.next().is_none());
        Parquet
            .to(ClickHouseNative)?
            .plan(middle, Options::default())?
            .execute(&output)?;
        assert_eq!(fs::read(output)?, empty);
        Ok(())
    }

    #[test]
    fn late_schema_changes_and_truncation_are_terminal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("input");
        let output = dir.path().join("output");
        let first = b"\x01\x01\x01x\x05UInt8\x01";
        for (last, reason) in [
            (b"\x01\x00\x01y\x05UInt8".as_slice(), "schema changed"),
            (b"\x01\x00\x01x\x04Int8", "schema changed"),
            (b"\x01\x00\x01x\x0fNullable(UInt8)", "schema changed"),
            (b"\x01\x02\x01x\x05UInt8\xff", "truncated"),
        ] {
            fs::write(&source, [first.as_slice(), last].concat())?;
            let mut reader = ClickHouseNative.reader().unwrap()(&source)?;
            assert_eq!(reader.next().unwrap()?.num_rows(), 1);
            assert!(reader.next().unwrap().is_err());
            assert!(reader.next().is_none());
            for target in [Parquet, IpcFile, ClickHouseNative] {
                let plan = ClickHouseNative
                    .to(target)?
                    .plan(&source, Options::default())?;
                let error = plan
                    .execute(&output)
                    .expect_err("invalid second Native block");
                let message = format!("{error:#}");
                assert!(message.contains(reason), "{target}: {message}");
                let files = fs::read_dir(dir.path())?
                    .map(|entry| entry.map(|item| item.path()))
                    .collect::<std::io::Result<Vec<_>>>()?;
                assert_eq!(
                    files,
                    std::slice::from_ref(&source),
                    "{target} left a partial output"
                );
            }
        }
        Ok(())
    }
}

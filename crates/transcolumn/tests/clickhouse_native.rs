#![cfg(feature = "clickhouse-native")]

use anyhow::Result;
use arrow_array::{
    Array, BinaryArray, Float32Array, Int8Array, Int32Array, Int64Array, RecordBatch, UInt8Array,
    UInt16Array, UInt32Array,
};
use arrow_buffer::Buffer;
use arrow_schema::DataType;
use transcolumn::clickhouse_native::read_block;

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
    let mut input = Buffer::from_vec(wire);
    let batch = read_block(&mut input)?.unwrap();
    assert!(input.is_empty());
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

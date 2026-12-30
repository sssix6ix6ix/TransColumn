#![cfg(feature = "pg-copy-arrow")]

#[cfg(feature = "ipc")]
#[path = "pg_copy_arrow/export.rs"]
mod export;

#[cfg(feature = "ipc")]
#[path = "pg_copy_arrow/routing.rs"]
mod routing;

use std::sync::Arc;

use anyhow::{Result, bail};
use arrow_array::{
    Array, RecordBatch,
    cast::AsArray,
    types::{Decimal128Type, Int32Type, Int64Type, TimestampMicrosecondType, UInt8Type},
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit, extension::Uuid};
use transcolumn::pg_copy::{
    CHUNK_SIZE, binary_copy_reader, inet_field, macaddr_field, read_binary_copy_batches,
};

// PostgreSQL 16.2 output of fixtures/pg_copy_fixed.sql.
const SAMPLE: &[u8] = include_bytes!("fixtures/pg_copy_fixed.bin");
const HEADER: &[u8] = b"PGCOPY\n\xff\r\n\0\0\0\0\0\0\0\0\0";

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int32, true),
        Field::new("big", DataType::Int64, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("id", DataType::FixedSizeBinary(16), true).with_extension_type(Uuid),
    ]))
}

fn batches(size: usize) -> Result<Vec<RecordBatch>> {
    let mut output = vec![];
    let count = read_binary_copy_batches(SAMPLE, schema(), size, |batch| {
        output.push(batch);
        Ok(())
    })?;
    assert_eq!(count, 10);
    Ok(output)
}

#[test]
fn decodes_postgres_extrema_uuid_and_boolean_bitmaps() -> Result<()> {
    let output = batches(10)?;
    assert_eq!(output.len(), 1);
    let batch = &output[0];
    assert_eq!(batch.schema(), schema());
    let ints = batch.column(0).as_primitive::<Int32Type>();
    let big = batch.column(1).as_primitive::<Int64Type>();
    let flags = batch.column(2).as_boolean();
    let ids = batch.column(3).as_fixed_size_binary();
    assert_eq!(
        ints.iter().take(2).collect::<Vec<_>>(),
        [Some(i32::MIN), Some(i32::MAX)]
    );
    assert_eq!(
        big.iter().take(2).collect::<Vec<_>>(),
        [Some(i64::MAX), Some(i64::MIN)]
    );
    assert_eq!(
        ids.value(0),
        &0x00112233445566778899aabbccddeeff_u128.to_be_bytes()
    );
    assert_eq!(flags.nulls().unwrap().validity(), &[0xfb, 0x01]);
    assert_eq!(flags.values().values(), &[0x51, 0x01]);
    for i in 0..10 {
        assert_eq!(ints.is_null(i), i == 3);
        assert_eq!(big.is_null(i), i == 4);
        assert_eq!(flags.is_null(i), matches!(i, 2 | 9));
        assert_eq!(ids.is_null(i), i == 5);
        if i >= 2 && ints.is_valid(i) {
            assert_eq!(ints.value(i), -(i as i32));
        }
        if i >= 2 && big.is_valid(i) {
            assert_eq!(big.value(i), 4294967296 + i as i64);
        }
        if i > 0 && ids.is_valid(i) {
            assert_eq!(ids.value(i), &(i as u128).to_be_bytes());
        }
    }
    Ok(())
}

#[test]
fn batch_boundaries_preserve_values_and_restart_validity() -> Result<()> {
    let expected = batches(10)?.pop().unwrap();
    for size in [1, 2, 3, 7, 8, 9, 11, usize::MAX] {
        let mut start = 0;
        for batch in batches(size)? {
            let count = size.min(10 - start);
            assert!(count > 0);
            assert_eq!(batch, expected.slice(start, count));
            start += count;
        }
        assert_eq!(start, 10);
    }
    Ok(())
}

fn single_field(data_type: DataType, data: Option<&[u8]>) -> Result<u64> {
    let mut input = HEADER.to_vec();
    input.extend(1i16.to_be_bytes());
    input.extend(data.map_or(-1, |bytes| bytes.len() as i32).to_be_bytes());
    input.extend(data.unwrap_or_default());
    input.extend((-1i16).to_be_bytes());
    let schema = Schema::new(vec![Field::new("col", data_type, false)]);
    read_binary_copy_batches(&input[..], Arc::new(schema), 1, |_| {
        panic!("invalid row emitted")
    })
}

#[test]
fn postgres_text_and_bytea_preserve_empty_values_nulls_and_raw_bytes() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int32, true),
        Field::new("text", DataType::Utf8, true),
        Field::new("bytes", DataType::Binary, true),
    ]));
    let sample = include_bytes!("fixtures/pg_copy.bin");
    let expected_ints = [Some(42), Some(-7), None];
    let expected_text = [Some("Привет"), Some(""), None];
    let expected_bytes: [Option<&[u8]>; 3] = [Some(&[0, 255]), None, Some(&[])];
    for size in [1, 2, 3, 4] {
        let mut start = 0;
        let rows = read_binary_copy_batches(&sample[..], schema.clone(), size, |batch| {
            assert_eq!(batch.schema(), schema);
            assert_eq!(batch.num_rows(), size.min(3 - start));
            let end = start + batch.num_rows();
            let ints = batch.column(0).as_primitive::<Int32Type>();
            let text = batch.column(1).as_string::<i32>();
            let bytes = batch.column(2).as_binary::<i32>();
            assert_eq!(ints.iter().collect::<Vec<_>>(), expected_ints[start..end]);
            assert_eq!(text.iter().collect::<Vec<_>>(), expected_text[start..end]);
            assert_eq!(bytes.iter().collect::<Vec<_>>(), expected_bytes[start..end]);
            assert_eq!(text.value_offsets()[0], 0);
            assert_eq!(bytes.value_offsets()[0], 0);
            start = end;
            Ok(())
        })?;
        assert_eq!((rows, start), (3, 3));
    }
    Ok(())
}

fn append_row(input: &mut Vec<u8>, fields: &[&[u8]]) {
    input.extend((fields.len() as i16).to_be_bytes());
    for field in fields {
        input.extend((field.len() as i32).to_be_bytes());
        input.extend_from_slice(field);
    }
}

#[test]
fn network_values_roundtrip_to_postgres_send_bytes_across_batches() -> Result<()> {
    let input = include_bytes!("fixtures/pg_copy_network.bin");
    let schema = Arc::new(Schema::new(vec![
        inet_field("ip", true),
        macaddr_field("mac", true),
        Field::new("raw_ip", DataType::Binary, true),
        Field::new("raw_mac", DataType::Binary, true),
    ]));
    for size in [1, 2, 4, usize::MAX] {
        let mut start = 0;
        let count = read_binary_copy_batches(&input[..], schema.clone(), size, |batch| {
            assert_eq!(batch.schema(), schema);
            assert_eq!(batch.num_rows(), size.min(9 - start));
            let ip = batch.column(0).as_struct();
            let families = ip.column(0).as_primitive::<UInt8Type>();
            let prefixes = ip.column(1).as_primitive::<UInt8Type>();
            let addresses = ip.column(2).as_binary::<i32>();
            let macs = batch.column(1).as_fixed_size_binary();
            let raw_ip = batch.column(2).as_binary::<i32>();
            let raw_mac = batch.column(3).as_binary::<i32>();
            assert_eq!(addresses.value_offsets()[0], 0);
            assert_eq!(
                macs.iter().collect::<Vec<_>>(),
                raw_mac.iter().collect::<Vec<_>>()
            );
            for (i, expected) in raw_ip.iter().enumerate() {
                assert_eq!(ip.is_null(i), matches!(start + i, 2 | 8));
                let restored = ip.is_valid(i).then(|| {
                    let (tag, width) = match families.value(i) {
                        4 => (2, 4),
                        6 => (3, 16),
                        other => panic!("wrong IP family {other}"),
                    };
                    let mut wire = vec![tag, prefixes.value(i), 0, width];
                    wire.extend_from_slice(addresses.value(i));
                    wire
                });
                assert_eq!(restored.as_deref(), expected);
            }
            start += batch.num_rows();
            Ok(())
        })?;
        assert_eq!((count, start), (9, 9));
    }
    Ok(())
}

#[test]
fn network_columns_reject_malformed_lengths_tags_and_prefixes() {
    let invalid = |field, bytes: &[u8], reason: &str| {
        let mut input = HEADER.to_vec();
        append_row(&mut input, &[bytes]);
        input.extend((-1i16).to_be_bytes());
        let schema = Arc::new(Schema::new(vec![field]));
        let err = read_binary_copy_batches(&input[..], schema, 1, |_| panic!("bad row emitted"))
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("row 1, column 1") && msg.contains(reason),
            "{msg}"
        );
    };
    for (bytes, reason) in [
        (&[][..], "length"),
        (&[2, 32, 0], "length"),
        (&[2, 32, 0, 4, 1, 2, 3], "length"),
        (&[2, 32, 0, 4, 1, 2, 3, 4, 5], "length"),
        (&[2, 32, 0, 16, 1, 2, 3, 4], "length"),
        (&[3, 32, 0, 4, 1, 2, 3, 4], "length"),
        (&[4, 32, 0, 4, 1, 2, 3, 4], "family"),
        (&[2, 24, 1, 4, 1, 2, 3, 0], "CIDR"),
        (&[2, 33, 0, 4, 1, 2, 3, 4], "prefix"),
        (
            &[
                3, 129, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
            "prefix",
        ),
    ] {
        invalid(inet_field("ip", true), bytes, reason);
    }
    for len in [0, 5, 7, 8, CHUNK_SIZE + 1] {
        invalid(macaddr_field("mac", true), &vec![0; len], "length");
    }
}

#[test]
fn network_extensions_require_matching_storage_even_without_rows() {
    let empty = [HEADER, &[255, 255]].concat();
    for field in [
        inet_field("ip", true).with_data_type(DataType::Binary),
        macaddr_field("mac", true).with_data_type(DataType::FixedSizeBinary(16)),
        Field::new("raw", DataType::FixedSizeBinary(6), true),
        Field::new("raw", inet_field("ip", true).data_type().clone(), true),
    ] {
        let schema = Arc::new(Schema::new(vec![field]));
        assert!(read_binary_copy_batches(&empty[..], schema, 1, |_| panic!()).is_err());
    }
}

#[test]
fn numeric_keeps_all_38_digits_with_partial_base_10000_groups() -> Result<()> {
    let sample = include_bytes!("fixtures/pg_copy_numeric.bin");
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int32, false),
        Field::new("amount", DataType::Decimal128(38, 5), true),
        Field::new("exact", DataType::Decimal128(38, 38), true),
    ]));
    let limit = 10i128.pow(38) - 1;
    let amount = [
        Some(0),
        Some(-1_234_000),
        Some(1),
        Some(10i128.pow(13)),
        None,
        Some(limit),
        Some(-limit),
    ];
    let exact = [
        Some(0),
        None,
        Some(-1),
        Some(limit),
        Some(1234 * 10i128.pow(34)),
        Some(-5 * 10i128.pow(37)),
        Some(10i128.pow(29)),
    ];
    for size in [1, 3, 7] {
        let mut start = 0;
        let rows = read_binary_copy_batches(&sample[..], schema.clone(), size, |batch| {
            assert_eq!(batch.schema(), schema);
            let end = start + batch.num_rows();
            for (i, expected) in [&amount, &exact].into_iter().enumerate() {
                let values = batch.column(i + 1).as_primitive::<Decimal128Type>();
                assert_eq!(values.iter().collect::<Vec<_>>(), expected[start..end]);
            }
            start = end;
            Ok(())
        })?;
        assert_eq!((rows, start), (7, 7));
    }
    Ok(())
}

#[test]
fn numeric_rescales_only_when_exact_and_checks_the_declared_precision() -> Result<()> {
    let ty = DataType::Decimal128(4, 2);
    // 12.34000, -99.99, 1, and zero with a large display scale.
    let mut input = HEADER.to_vec();
    for words in [
        &[2u16, 0, 0, 5, 12, 3400][..],
        &[2, 0, 0x4000, 2, 99, 9900],
        &[1, 0, 0, 0, 1],
        &[0, 0, 0, 16383],
    ] {
        let bytes = words
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect::<Vec<_>>();
        append_row(&mut input, &[&bytes]);
    }
    input.extend((-1i16).to_be_bytes());
    let schema = Schema::new(vec![Field::new("n", ty.clone(), false)]);
    let count = read_binary_copy_batches(&input[..], Arc::new(schema), 4, |batch| {
        let values = batch.column(0).as_primitive::<Decimal128Type>();
        assert_eq!(values.values().as_ref(), &[1234, -9999, 100, 0]);
        Ok(())
    })?;
    assert_eq!(count, 4);
    for (words, reason) in [
        (&[0u16, 0, 0xc000, 0][..], "NaN"),
        (&[0, 0, 0xd000, 32], "Infinity"),
        (&[0, 0, 0xf000, 32], "-Infinity"),
        (&[1, 0, 0, 0, 100], "precision"),
        (&[1, 32767, 0, 0, 9999], "precision"),
        (&[2, 0, 0x4000, 3, 99, 9990], "scale"),
        (&[1, 0xffff, 0, 4, 1], "scale"),
        (&[2, 0, 0, 1, 1, 1111], "dscale"),
        (&[1, 0, 0, 0, 10000], "digit"),
        (&[0, 0, 1, 0], "sign"),
        (&[0, 0, 0, 0x4000], "dscale"),
        (&[1, 0, 0, 0], "length"),
        (&[0, 0, 0, 0, 1], "length"),
    ] {
        let bytes = words
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect::<Vec<_>>();
        let error = single_field(ty.clone(), Some(&bytes)).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("row 1, column 1") && message.contains(reason),
            "{message}"
        );
    }
    for len in [0, 7, 9, CHUNK_SIZE + 1] {
        assert!(single_field(ty.clone(), Some(&vec![0; len])).is_err());
    }
    assert!(single_field(ty, None).is_err());
    Ok(())
}

#[test]
fn postgres_timestamps_keep_wall_time_and_distinct_instants_across_dst() -> Result<()> {
    let sample = include_bytes!("fixtures/pg_copy_timestamps.bin");
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "wall",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "instant",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
    ]));
    // One microsecond on either side of the Unix and PostgreSQL epochs.
    let mut wall = vec![
        Some(-1),
        Some(0),
        Some(1),
        Some(946_684_799_999_999),
        Some(946_684_800_000_000),
        Some(946_684_800_000_001),
        None,
    ];
    let mut instant = wall.clone();
    wall.extend([
        Some(1_730_597_400_123_456),
        Some(1_730_597_400_123_456),
        None,
    ]);
    instant.extend([
        Some(1_730_611_800_123_456),
        Some(1_730_615_400_123_456),
        Some(1_735_689_600_000_000),
    ]);
    for size in [1, 4, 10] {
        let mut offset = 0;
        let rows = read_binary_copy_batches(&sample[..], schema.clone(), size, |batch| {
            assert_eq!(batch.schema(), schema);
            let end = offset + batch.num_rows();
            for (column, expected) in batch.columns().iter().zip([&wall, &instant]) {
                let array = column.as_primitive::<TimestampMicrosecondType>();
                assert_eq!(array.iter().collect::<Vec<_>>(), expected[offset..end]);
            }
            offset = end;
            Ok(())
        })?;
        assert_eq!((rows, offset), (10, 10));
    }
    Ok(())
}

#[test]
fn timestamps_check_postgres_limits_infinities_and_unix_overflow() -> Result<()> {
    let min_pg = -211_813_488_000_000_000i64;
    let max_for_arrow = i64::MAX - 946_684_800_000_000;
    let mut input = HEADER.to_vec();
    for value in [min_pg, max_for_arrow] {
        append_row(&mut input, &[&value.to_be_bytes()]);
    }
    input.extend((-1i16).to_be_bytes());
    for zone in [None, Some("UTC".into())] {
        let ty = DataType::Timestamp(TimeUnit::Microsecond, zone);
        let schema = Schema::new(vec![Field::new("ts", ty.clone(), false)]);
        let rows = read_binary_copy_batches(&input[..], Arc::new(schema), 2, |batch| {
            let array = batch.column(0).as_primitive::<TimestampMicrosecondType>();
            assert_eq!(
                array.values().as_ref(),
                &[-210_866_803_200_000_000, i64::MAX]
            );
            Ok(())
        })?;
        assert_eq!(rows, 2);
        for (value, reason) in [
            (i64::MIN, "-infinity"),
            (i64::MAX, "infinity"),
            (min_pg - 1, "PostgreSQL range"),
            (9_223_371_331_200_000_000, "PostgreSQL range"),
            (max_for_arrow + 1, "Unix microseconds"),
        ] {
            let err = single_field(ty.clone(), Some(&value.to_be_bytes())).unwrap_err();
            let message = format!("{err:#}");
            assert!(
                message.contains("row 1, column 1") && message.contains(reason),
                "{message}"
            );
        }
    }
    Ok(())
}

#[test]
fn chunks_share_one_offset_per_value_and_batches_own_their_buffers() -> Result<()> {
    let text = format!("{}язык", "x".repeat(CHUNK_SIZE - 1));
    let bytes = [0, 255].repeat(CHUNK_SIZE);
    let mut input = HEADER.to_vec();
    append_row(&mut input, &[b"a", b""]);
    append_row(&mut input, &[text.as_bytes(), &bytes]);
    append_row(&mut input, &[b"", &[0]]);
    input.extend((-1i16).to_be_bytes());
    let schema = Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("bytes", DataType::Binary, false),
    ]);
    let mut batches = Vec::new();
    read_binary_copy_batches(&input[..], Arc::new(schema), 2, |batch| {
        batches.push(batch);
        Ok(())
    })?;
    assert_eq!(batches.len(), 2);
    let strings = batches[0].column(0).as_string::<i32>();
    let binary = batches[0].column(1).as_binary::<i32>();
    assert_eq!(strings.value_offsets(), &[0, 1, 1 + text.len() as i32]);
    assert_eq!(strings.value(1), text);
    assert_eq!(binary.value_offsets(), &[0, 0, bytes.len() as i32]);
    assert_eq!(binary.value(1), bytes);
    assert_eq!(
        batches[1].column(0).as_string::<i32>().value_offsets(),
        &[0, 0]
    );
    assert_eq!(batches[1].column(1).as_binary::<i32>().value_data(), &[0]);
    Ok(())
}

#[test]
fn invalid_utf8_cannot_cross_rows_or_reach_the_consumer() {
    // Together these bytes form one valid character, but each row is invalid.
    let mut input = HEADER.to_vec();
    for value in [b"ok".as_slice(), b"", &[0xd1], &[0x8f]] {
        append_row(&mut input, &[value]);
    }
    input.extend((-1i16).to_be_bytes());
    let schema = Schema::new(vec![Field::new("txt", DataType::Utf8, true)]);
    let mut rows = 0;
    let err = read_binary_copy_batches(&input[..], Arc::new(schema), 2, |batch| {
        rows += batch.num_rows();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(rows, 2);
    assert!(format!("{err:#}").contains("UTF-8"), "{err:#}");
    assert!(single_field(DataType::Utf8, Some(&[0xff])).is_err());
}

#[test]
fn rejects_offset_overflow_on_first_chunk_without_allocating_declared_length() {
    let mut input = HEADER.to_vec();
    append_row(&mut input, &[b"x"]);
    input.extend(1i16.to_be_bytes());
    input.extend(i32::MAX.to_be_bytes());
    input.extend([0; CHUNK_SIZE]);
    for ty in [DataType::Utf8, DataType::Binary] {
        let schema = Schema::new(vec![Field::new("col", ty, false)]);
        let err =
            read_binary_copy_batches(&input[..], Arc::new(schema), 2, |_| panic!()).unwrap_err();
        assert!(format!("{err:#}").contains("offset"), "{err:#}");
    }
}

#[test]
fn rejects_wrong_lengths_invalid_booleans_and_unexpected_nulls() {
    for (ty, width) in [
        (DataType::Int32, 4),
        (DataType::Int64, 8),
        (DataType::Boolean, 1),
        (DataType::FixedSizeBinary(16), 16),
        (DataType::Timestamp(TimeUnit::Microsecond, None), 8),
        (
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            8,
        ),
    ] {
        for len in [0, width - 1, width + 1, CHUNK_SIZE + width] {
            let err = single_field(ty.clone(), Some(&vec![0; len])).unwrap_err();
            assert!(format!("{err:#}").contains("row 1, column 1"), "{err:#}");
        }
        assert!(single_field(ty, None).is_err());
    }
    for value in [2, 127, 255] {
        assert!(single_field(DataType::Boolean, Some(&[value])).is_err());
    }
    for ty in [DataType::Utf8, DataType::Binary] {
        assert!(single_field(ty, None).is_err());
    }
}

#[test]
fn validates_schema_and_batch_size_even_without_rows() -> Result<()> {
    let empty = [HEADER, &[255, 255]].concat();
    let read = |schema, size| read_binary_copy_batches(&empty[..], schema, size, |_| panic!());
    assert_eq!(read(schema(), 1)?, 0);
    assert!(read(schema(), 0).is_err());
    for ty in [
        DataType::FixedSizeBinary(15),
        DataType::Float64,
        DataType::Decimal128(0, 0),
        DataType::Decimal128(39, 0),
        DataType::Decimal128(4, 5),
        DataType::Decimal128(4, -1),
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
    ] {
        assert!(read(Arc::new(Schema::new(vec![Field::new("col", ty, true)])), 1).is_err());
    }
    Ok(())
}

#[test]
fn keeps_zero_column_rows_and_rejects_legacy_oids() -> Result<()> {
    let schema = Arc::new(Schema::empty());
    let input = [HEADER, &[0, 0, 0, 0, 255, 255]].concat();
    let mut rows = vec![];
    read_binary_copy_batches(&input[..], schema.clone(), 1, |batch| {
        rows.push(batch.num_rows());
        Ok(())
    })?;
    assert_eq!(rows, [1, 1]);

    let mut legacy = HEADER.to_vec();
    legacy[11..15].copy_from_slice(&(1u32 << 16).to_be_bytes());
    legacy.extend([0, 0, 0, 0, 0, 4, 0, 0, 0, 1, 255, 255]);
    let err = read_binary_copy_batches(&legacy[..], schema, 1, |_| panic!()).unwrap_err();
    assert!(err.to_string().contains("OID"));
    Ok(())
}

#[test]
fn drops_unfinished_batch_on_truncation_and_propagates_callback_errors() {
    let mut rows = 0;
    let result = read_binary_copy_batches(&SAMPLE[..SAMPLE.len() - 1], schema(), 6, |batch| {
        rows += batch.num_rows();
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(rows, 6);
    let err = read_binary_copy_batches(SAMPLE, schema(), 3, |_| bail!("stop")).unwrap_err();
    assert_eq!(err.root_cause().to_string(), "stop");
}

#[test]
fn pull_reader_is_lazy_and_stops_after_the_first_error() -> Result<()> {
    use arrow_array::RecordBatchReader;
    use std::{
        cell::Cell,
        io::{self, Read},
    };

    struct Input<'a>(&'a Cell<usize>);
    impl Read for Input<'_> {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            // Supply exactly the first row. A second request must only happen
            // if the consumer asks for another batch.
            let n = HEADER.len() + 2 + 4 * 4 + 4 + 8 + 1 + 16;
            self.0.set(self.0.get() + 1);
            match self.0.get() {
                1 => (&SAMPLE[..n]).read(bytes),
                2 => Err(io::Error::other("read failed")),
                _ => panic!("retried failed read"),
            }
        }
    }

    let calls = Cell::new(0);
    let mut reader = binary_copy_reader(Input(&calls), schema(), 1)?;
    assert_eq!(reader.schema(), schema());
    assert_eq!(calls.get(), 0);
    assert_eq!(reader.next().unwrap()?, batches(10)?[0].slice(0, 1));
    assert_eq!(calls.get(), 1);
    assert!(reader.next().unwrap().is_err());
    assert!(reader.next().is_none());
    assert_eq!(calls.get(), 2);
    Ok(())
}

#[test]
fn pull_reader_limits_payload_and_reports_the_declared_column() -> Result<()> {
    let mut input = HEADER.to_vec();
    append_row(&mut input, &[&vec![0; 8 << 20]]);
    append_row(&mut input, &[b""]);
    input.extend((-1i16).to_be_bytes());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "blob",
        DataType::Binary,
        false,
    )]));
    let mut reader = binary_copy_reader(input.as_slice(), schema, usize::MAX)?;
    assert_eq!(reader.next().unwrap()?.num_rows(), 1);
    assert_eq!(reader.next().unwrap()?.num_rows(), 1);
    assert!(reader.next().is_none());

    let wrong = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("bad", DataType::Int32, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("id", DataType::Binary, true),
    ]));
    let mut reader = binary_copy_reader(SAMPLE, wrong, 1)?;
    let error = reader.next().unwrap().unwrap_err();
    assert!(error.to_string().contains("row 1, column 2"), "{error}");
    assert!(reader.next().is_none());
    Ok(())
}

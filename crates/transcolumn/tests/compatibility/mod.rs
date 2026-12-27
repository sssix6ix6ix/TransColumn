#[cfg(feature = "alp")]
mod alp;

use super::*;
use parquet::{
    basic::{EdgeInterpolationAlgorithm, LogicalType, Repetition, Type as PhysicalType},
    file::metadata::ParquetMetaDataWriter,
    geospatial::{bounding_box::BoundingBox, statistics::GeospatialStatistics},
    schema::types::Type,
};

fn write_delta(path: &Path, created_by: &str) -> Result<()> {
    let schema = parse_message_type("message test { REQUIRED BYTE_ARRAY s; }")?;
    let props = WriterProperties::builder()
        .set_created_by(created_by.to_owned())
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::DELTA_BYTE_ARRAY)
        .set_data_page_row_count_limit(1)
        .set_write_batch_size(1)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.unwrap();
    let values = [ByteArray::from("prefix A"), ByteArray::from("prefix B")];
    column
        .typed::<ByteArrayType>()
        .write_batch(&values, None, None)?;
    column.close()?;
    group.close()?;
    writer.close()?;
    Ok(())
}

#[test]
fn legacy_delta_chunks_keep_their_writer_identity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    let merged = dir.path().join("merged");
    let parts = dir.path().join("parts");
    let legacy = "parquet-mr version 1.7.0 (build abc)";
    let modern = "parquet-mr version 1.8.1 (build def)";
    write_delta(&a, modern)?;
    write_delta(&b, legacy)?;
    assert_eq!(pages(&b)?[1].1, Encoding::DELTA_BYTE_ARRAY);
    for paths in [[&a, &b], [&b, &a]] {
        assert!(merge(&paths, &merged).is_err());
        assert!(!merged.exists());
    }
    assert!(compact(dir.path(), &parts, u64::MAX).is_err());
    assert!(!parts.exists());
    compact(dir.path(), &parts, 1)?;
    for (i, writer) in [modern, legacy].into_iter().enumerate() {
        let reader = open(&parts.join(format!("part-{i:05}.parquet")))?;
        assert_eq!(reader.metadata().file_metadata().created_by(), Some(writer));
    }
    merge(&[&b, &b], &merged)?;
    assert_eq!(
        open(&merged)?.metadata().file_metadata().created_by(),
        Some(legacy)
    );
    for version in ["1.8.0rc2", "1.8.1 (build unfinished", "unknown"] {
        write_delta(&b, &format!("parquet-mr version {version}"))?;
        assert!(merge(&[&a, &b], dir.path().join("unrecognized")).is_err());
    }
    write_delta(&b, "parquet-mr version 1.8.0")?;
    let safe = dir.path().join("safe");
    merge(&[&a, &b], &safe)?;
    assert_eq!(rows(&safe)?, [rows(&a)?, rows(&b)?].concat());
    Ok(())
}

#[test]
fn dictionary_only_empty_chunk_survives_copy_and_recompression() -> Result<()> {
    use polars_parquet_format::{
        CompressionCodec, DictionaryPageHeader, Encoding, PageHeader, PageType,
        thrift::protocol::TCompactOutputProtocol,
    };
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("legacy.parquet");
    write_int_groups(&input, &[&[]], None)?;
    // Older Arrow writers emitted the dictionary even if no data page followed.
    edit_footer(&input, |bytes, meta| {
        let header = PageHeader::new(
            PageType::DICTIONARY_PAGE,
            0,
            0,
            None,
            None,
            None,
            DictionaryPageHeader::new(0, Encoding::PLAIN, None),
            None,
        );
        let start = bytes.len() as i64;
        header.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut *bytes))?;
        let size = bytes.len() as i64 - start;
        let group = &mut meta.row_groups[0];
        group.file_offset = Some(start);
        group.total_byte_size = size;
        group.total_compressed_size = Some(size);
        let col = group.columns[0].meta_data.as_mut().unwrap();
        col.dictionary_page_offset = Some(start);
        col.data_page_offset = 0;
        col.encodings = vec![Encoding::PLAIN];
        col.codec = CompressionCodec::UNCOMPRESSED;
        col.total_compressed_size = size;
        col.total_uncompressed_size = size;
        Ok(())
    })?;
    let [converted, merged, compacted] = transform_fixture(dir.path(), &input)?;
    assert_eq!(chunks(&compacted)?, chunks(&input)?);
    assert_eq!(
        chunks(&merged)?,
        [chunks(&input)?, chunks(&converted)?].concat()
    );
    for output in [converted, merged, compacted] {
        let reader = open(&output)?;
        for group in reader.metadata().row_groups() {
            let col = group.column(0);
            assert_eq!(col.num_values(), 0);
            assert_eq!(
                col.data_page_offset(),
                col.dictionary_page_offset().unwrap() + col.compressed_size()
            );
        }
        assert!(rows(&output)?.is_empty());
    }
    edit_footer(&input, |_, meta| {
        meta.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .num_values = 1;
        Ok(())
    })?;
    assert!(merge(&[input], dir.path().join("invalid")).is_err());
    Ok(())
}

fn write_spatial(path: &Path, crs: &str, stats: &GeospatialStatistics) -> Result<()> {
    let binary = |name, annotation| {
        Type::primitive_type_builder(name, PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(annotation)
            .build()
            .map(Into::into)
    };
    let variant = Type::group_type_builder("v")
        .with_repetition(Repetition::REQUIRED)
        .with_logical_type(Some(LogicalType::variant(Some(1))))
        .with_fields(vec![binary("metadata", None)?, binary("value", None)?])
        .build()?;
    let geography = LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY));
    let schema = Type::group_type_builder("test")
        .with_fields(vec![
            variant.into(),
            binary("planar", Some(LogicalType::geometry(Some(crs.to_owned()))))?,
            binary("earth", Some(geography))?,
        ])
        .build()?;
    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, schema.into(), Default::default())?;
    let mut group = writer.next_row_group()?;
    let mut point = vec![1, 1, 0, 0, 0];
    point.extend(12.5_f64.to_le_bytes());
    point.extend((-4.0_f64).to_le_bytes());
    for value in [vec![1, 0, 0], vec![0], point.clone(), point] {
        let mut column = group.next_column()?.unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(&[ByteArray::from(value)], None, None)?;
        column.close()?;
    }
    group.close()?;
    // Supply bounds directly so the test doesn't need a spatial computation engine.
    let mut meta = writer.close()?.into_builder();
    let mut group = meta.take_row_groups().pop().unwrap().into_builder();
    let mut columns = group.take_columns();
    columns[2] = columns[2]
        .clone()
        .into_builder()
        .set_geo_statistics(Box::new(stats.clone()))
        .build()?;
    let group = group.set_column_metadata(columns).build()?;
    let meta = meta
        .set_row_groups(vec![group])
        .set_page_index(None)
        .build();
    let end = bytes.len() - 8;
    let len = u32::from_le_bytes(bytes[end..end + 4].try_into()?) as usize;
    bytes.truncate(end - len);
    ParquetMetaDataWriter::new(&mut bytes, &meta).finish()?;
    fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn logical_types_and_geospatial_statistics_survive_transforms() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("spatial.parquet");
    let bbox = BoundingBox::new(12.5, 12.5, -4.0, -4.0);
    let stats = GeospatialStatistics::new(Some(bbox), Some(vec![1]));
    write_spatial(&input, "EPSG:4326", &stats)?;
    let source = open(&input)?;
    let schema = source.metadata().file_metadata().schema();
    let expected = pages(&input)?;
    for output in transform_fixture(dir.path(), &input)? {
        let reader = open(&output)?;
        assert_eq!(reader.metadata().file_metadata().schema(), schema);
        for group in reader.metadata().row_groups() {
            assert_eq!(group.column(2).geo_statistics(), Some(&stats));
        }
        assert_eq!(pages(&output)?[..expected.len()], expected);
    }
    let other = dir.path().join("other");
    write_spatial(&other, "EPSG:3857", &stats)?;
    assert!(merge(&[input, other], dir.path().join("mixed")).is_err());
    Ok(())
}

#[test]
fn file_annotation_and_int96_column_order_survive_conversion() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("file");
    let output = dir.path().join("converted");
    let schema = parse_message_type(
        "message test { REQUIRED group attachment (FILE) { OPTIONAL BYTE_ARRAY inline; } REQUIRED INT96 t; }",
    )?;
    let writer =
        SerializedFileWriter::new(File::create(&input)?, schema.into(), Default::default())?;
    let meta = writer.close()?;
    convert(&input, &output, Compression::Zstd)?;
    let reader = open(&output)?;
    let file = reader.metadata().file_metadata();
    assert_eq!(file.schema(), meta.file_metadata().schema());
    assert_eq!(file.column_order(1), ColumnOrder::INT96_TIMESTAMP_ORDER);
    Ok(())
}

#[test]
fn short_legacy_dictionary_ranges_never_publish_truncated_data() -> Result<()> {
    use polars_parquet_format::{PageHeader, thrift::protocol::TCompactInputProtocol};
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("old.parquet");
    fixture(&input, false, true, 0, "id")?;
    edit_footer(&input, |bytes, meta| {
        meta.created_by = Some("parquet-mr version 1.2.8".to_owned());
        for group in &mut meta.row_groups {
            let col = group.columns[0].meta_data.as_mut().unwrap();
            let start = col.dictionary_page_offset.unwrap() as usize;
            let mut data = &bytes[start..];
            PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut data, 1 << 20))?;
            let header_len = (bytes.len() - start - data.len()) as i64;
            col.total_compressed_size -= header_len;
            col.total_uncompressed_size -= header_len;
            group.total_byte_size -= header_len;
            *group.total_compressed_size.as_mut().unwrap() -= header_len;
        }
        Ok(())
    })?;
    let output = dir.path().join("out");
    assert!(convert(&input, &output, Compression::Snappy).is_err());
    assert!(merge(&[&input], &output).is_err());
    assert!(compact(dir.path(), &output, 1).is_err());
    assert!(!output.exists());
    fixture(&input, false, true, 0, "id")?;
    edit_footer(&input, |_, meta| {
        meta.created_by = Some("parquet-mr version 1.2.9".to_owned());
        Ok(())
    })?;
    merge(&[&input], &output)?;
    assert_eq!(rows(&output)?, rows(&input)?);
    Ok(())
}

#[test]
fn mixing_indexed_and_unindexed_groups_keeps_output_readable() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    write_int_groups(&a, &[&[1, 2]], None)?;
    write_int_groups(&b, &[&[3]], None)?;
    edit_footer(&b, |_, meta| {
        let col = &mut meta.row_groups[0].columns[0];
        col.column_index_offset = None;
        col.column_index_length = None;
        col.offset_index_offset = None;
        col.offset_index_length = None;
        Ok(())
    })?;
    let expected = [rows(&a)?, rows(&b)?].concat();
    let merged = dir.path().join("merged");
    merge(&[&a, &b], &merged)?;
    assert_eq!(rows(&merged)?, expected);
    let parts = dir.path().join("parts");
    compact(dir.path(), &parts, u64::MAX)?;
    assert_eq!(rows(&parts.join("part-00000.parquet"))?, expected);
    let split = dir.path().join("split");
    compact(dir.path(), &split, 1)?;
    let indexed = open(&split.join("part-00000.parquet"))?;
    assert!(
        indexed
            .metadata()
            .row_group(0)
            .column(0)
            .offset_index_offset()
            .is_some()
    );
    Ok(())
}

#[test]
fn page_indexes_are_contiguous_after_data_and_bloom_filters() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    fixture(&input, true, true, 22, "id")?;
    for path in transform_fixture(dir.path(), &input)? {
        let reader = open(&path)?;
        let mut ranges = Vec::new();
        let mut data_end = 0;
        for group in reader.metadata().row_groups() {
            let column = group.column(0);
            let (start, len) = column.byte_range();
            let bloom_end = column.bloom_filter_offset().unwrap()
                + i64::from(column.bloom_filter_length().unwrap());
            data_end = data_end.max(start + len).max(bloom_end as u64);
            ranges.push(column.column_index_range().unwrap());
            ranges.push(column.offset_index_range().unwrap());
        }
        ranges.sort_by_key(|r| r.start);
        assert_eq!(ranges[0].start, data_end);
        assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
    }
    Ok(())
}

#[test]
fn virtual_pandas_indexes_are_never_attached_to_a_different_row_range() -> Result<()> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let pandas =
        r#"{"index_columns":[{"kind":"range","start":100,"stop":104,"step":1,"name":"id"}]}"#;
    // PyArrow IPC schema carrying the same virtual RangeIndex in custom metadata.
    let arrow = "/////wgBAAAQAAAAAAAKAA4ABgAFAAgACgAAAAABBAAQAAAAAAAKAAwAAAAEAAgACgAAAIwAAAAEAAAAAQAAAAwAAAAIAAwABAAIAAgAAABkAAAABAAAAFQAAAB7ImluZGV4X2NvbHVtbnMiOiBbeyJraW5kIjogInJhbmdlIiwgInN0YXJ0IjoxMDAsICJzdG9wIjoxMDQsInN0ZXAiOjEsIm5hbWUiOiJpZCJ9XX0AAAAABgAAAHBhbmRhcwAAAQAAABQAAAAQABQACAAGAAcADAAAABAAEAAAAAAAAQIQAAAAHAAAAAQAAAAAAAAAAgAAAGlkAAAIAAwACAAHAAgAAAAAAAABIAAAAAAAAAA=";
    let ipc = STANDARD.decode(arrow)?;
    let legacy = STANDARD.encode(&ipc[4..]);
    let raw = STANDARD.encode(&ipc[8..]);
    for (key, value) in [
        ("pandas", pandas),
        ("ARROW:schema", arrow),
        ("ARROW:schema", &legacy),
        ("ARROW:schema", &raw),
    ] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.parquet");
        let metadata = vec![KeyValue::new(key.to_owned(), Some(value.to_owned()))];
        write_int_groups(&input, &[&[1, 2], &[3, 4]], Some(metadata.clone()))?;
        let output = dir.path().join("output");
        let error = compact(dir.path(), &output, 1).unwrap_err();
        assert!(format!("{error:#}").contains("RangeIndex"));
        assert!(merge(&[&input, &input], &output).is_err());
        assert!(!output.exists());
        convert(&input, &output, Compression::Zstd)?;
        assert_eq!(
            open(&output)?
                .metadata()
                .file_metadata()
                .key_value_metadata(),
            Some(&metadata)
        );
    }
    Ok(())
}

#[test]
fn merging_physical_pandas_indexes_keeps_their_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("output");
    let metadata = vec![KeyValue::new(
        "pandas".to_owned(),
        Some(r#"{"index_columns":["id"]}"#.to_owned()),
    )];
    write_int_groups(&input, &[&[10, 20]], Some(metadata.clone()))?;
    merge(&[&input, &input], &output)?;
    assert_eq!(rows(&output)?, [rows(&input)?, rows(&input)?].concat());
    assert_eq!(
        open(&output)?
            .metadata()
            .file_metadata()
            .key_value_metadata(),
        Some(&metadata)
    );
    Ok(())
}

#[test]
fn merging_preserves_arrow_statistics_compatibility() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    for (old, new) in [
        ("parquet-mr version 1.9.0", "parquet-mr version 1.10.0"),
        ("parquet-cpp version 1.0.0", "parquet-cpp version 1.5.0"),
    ] {
        write_delta(&a, old)?;
        write_delta(&b, new)?;
        let output = dir.path().join("out");
        assert!(merge(&[&a, &b], &output).is_err());
        assert!(merge(&[&b, &a], &output).is_err());
        assert!(compact(dir.path(), &output, u64::MAX).is_err());
        assert!(!output.exists());
    }
    Ok(())
}

#[test]
fn arrow_version_check_distinguishes_signed_and_unsigned_statistics() -> Result<()> {
    use polars_parquet_format::ConvertedType;
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("old");
    let b = dir.path().join("new");
    for (path, version) in [(&a, "1.9.0"), (&b, "1.10.0")] {
        write_int_groups(path, &[&[-1, 2]], None)?;
        edit_footer(path, |_, meta| {
            meta.created_by = Some(format!("parquet-mr version {version}"));
            Ok(())
        })?;
    }
    let signed = dir.path().join("signed");
    merge(&[&a, &b], &signed)?;
    assert_eq!(rows(&signed)?, [rows(&a)?, rows(&b)?].concat());
    for path in [&a, &b] {
        edit_footer(path, |_, meta| {
            meta.schema[1].converted_type = Some(ConvertedType::UINT_32);
            Ok(())
        })?;
    }
    assert!(merge(&[&a, &b], dir.path().join("unsigned")).is_err());
    Ok(())
}

fn set_v2_compression(
    input: &Path,
    writer: &str,
    codec: polars_parquet_format::CompressionCodec,
    compressed: bool,
) -> Result<()> {
    use polars_parquet_format::{
        PageHeader,
        thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
    };
    edit_footer(input, |bytes, meta| {
        meta.created_by = Some(writer.to_owned());
        let col = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
        col.codec = codec;
        let start = col.data_page_offset as usize;
        let mut data = &bytes[start..];
        let mut header =
            PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut data, 1 << 20))?;
        let end = bytes.len() - data.len();
        let v2 = header.data_page_header_v2.as_mut().unwrap();
        assert_eq!(v2.is_compressed, Some(!compressed));
        v2.is_compressed = Some(compressed);
        let mut buf = Vec::new();
        header.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut buf))?;
        bytes[start..end].copy_from_slice(&buf);
        Ok(())
    })
}

#[test]
fn legacy_cpp_v2_compression_is_determined_by_the_writer() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("legacy");
    let modern = dir.path().join("modern");
    fixture(&modern, true, false, 1, "id")?;
    convert(&modern, &input, Compression::Lz4Raw)?;
    let expected = pages(&input)?;
    set_v2_compression(
        &input,
        "parquet-cpp version 1.5.1",
        polars_parquet_format::CompressionCodec::LZ4_RAW,
        false,
    )?;
    let output = dir.path().join("out");
    convert(&input, &output, Compression::Zstd)?;
    assert_eq!(pages(&output)?, expected);
    for pair in [[&input, &modern], [&modern, &input]] {
        assert!(merge(&pair, dir.path().join("mixed")).is_err());
    }
    Ok(())
}

#[test]
fn snappy_v2_page_with_only_nulls_can_have_no_value_bytes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("nulls");
    let mut writer = v2_writer(
        &input,
        "message test { OPTIONAL INT32 id; }",
        WriterProperties::builder()
            .set_encoding(Encoding::PLAIN)
            .set_compression(Codec::UNCOMPRESSED),
    )?;
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.unwrap();
    column
        .typed::<Int32Type>()
        .write_batch(&[], Some(&[0]), None)?;
    column.close()?;
    group.close()?;
    writer.close()?;
    set_v2_compression(
        &input,
        "parquet-mr version 1.13.1",
        polars_parquet_format::CompressionCodec::SNAPPY,
        true,
    )?;
    let expected = pages(&input)?;
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].3.len(), 2);
    let output = dir.path().join("zstd");
    convert(&input, &output, Compression::Zstd)?;
    assert_eq!(pages(&output)?, expected);
    let result = rows(&output)?;
    assert_eq!(result.len(), 1);
    assert!(result[0].is_null(0)?);
    Ok(())
}

#[test]
fn indexed_page_extending_past_the_chunk_is_never_copied() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    write_int_groups(&input, &[&[42]], None)?;
    edit_footer(&input, |_, meta| {
        let col = &mut meta.row_groups[0].columns[0];
        assert!(col.offset_index_offset.is_some());
        col.meta_data.as_mut().unwrap().total_compressed_size -= 1;
        Ok(())
    })?;
    assert_eq!(rows(&input)?[0].get_int(0)?, 42);
    reject_invalid_chunks(&input)
}

fn reject_invalid_chunks(input: &Path) -> Result<()> {
    let dir = input.parent().unwrap();
    let output = dir.join("out");
    assert!(merge(&[input], &output).is_err());
    assert!(!output.exists());
    for codec in [Compression::Snappy, Compression::Zstd] {
        assert!(convert(input, &output, codec).is_err());
        assert!(!output.exists());
    }
    assert!(compact(dir, &output, 1).is_err());
    assert!(!output.exists());
    Ok(())
}

#[test]
fn unindexed_chunks_must_contain_whole_pages() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    for cut_header in [true, false] {
        write_int_groups(&input, &[&[42]], None)?;
        edit_footer(&input, |_, meta| {
            let col = &mut meta.row_groups[0].columns[0];
            col.column_index_offset = None;
            col.column_index_length = None;
            col.offset_index_offset = None;
            col.offset_index_length = None;
            let len = &mut col.meta_data.as_mut().unwrap().total_compressed_size;
            *len = if cut_header { 1 } else { *len - 1 };
            Ok(())
        })?;
        reject_invalid_chunks(&input)?;
    }
    Ok(())
}

#[test]
fn flat_column_value_counts_must_match_the_group() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    for (values, rows) in [(&[42][..], 2), (&[], 1), (&[42, 43][..], 1)] {
        write_int_groups(&input, &[values], None)?;
        edit_footer(&input, |_, meta| {
            meta.num_rows = rows;
            meta.row_groups[0].num_rows = rows;
            Ok(())
        })?;
        reject_invalid_chunks(&input)?;
    }
    Ok(())
}

#[test]
fn v1_index_must_point_to_the_actual_first_row_of_each_page() -> Result<()> {
    use polars_parquet_format::{
        OffsetIndex,
        thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
    };
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    for row in [0, 7, 24] {
        fixture(&input, false, false, 1, "id")?;
        edit_footer(&input, |bytes, meta| {
            let col = &meta.row_groups[0].columns[0];
            let start = col.offset_index_offset.unwrap() as usize;
            let end = start + col.offset_index_length.unwrap() as usize;
            let mut index = OffsetIndex::read_from_in_protocol(&mut TCompactInputProtocol::new(
                &bytes[start..end],
                1 << 20,
            ))?;
            index.page_locations[1].first_row_index = row;
            let mut buf = Vec::new();
            index.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut buf))?;
            bytes[start..end].copy_from_slice(&buf);
            Ok(())
        })?;
        reject_invalid_chunks(&input)?;
    }
    Ok(())
}

#[test]
fn large_files_have_consistent_row_group_ordinals() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("converted");
    let count = i16::MAX as usize + 2;
    write_int_groups(&input, &vec![&[][..]; count], None)?;
    convert(&input, &output, Compression::Zstd)?;
    let reader = SerializedFileReader::new(File::open(output)?)?;
    assert_eq!(reader.num_row_groups(), count);
    for (i, group) in reader.metadata().row_groups().iter().enumerate() {
        assert_eq!(group.ordinal(), Some(i as i32));
    }
    Ok(())
}

#[test]
fn auxiliary_lengths_must_cover_the_whole_index_or_bloom_filter() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    for (filter, change) in [(true, -16), (true, 1), (false, -1), (false, 1)] {
        fixture(&input, true, true, 0, "id")?;
        edit_footer(&input, |_, meta| {
            let col = &mut meta.row_groups[0].columns[0];
            let length = if filter {
                &mut col.meta_data.as_mut().unwrap().bloom_filter_length
            } else {
                &mut col.column_index_length
            };
            *length.as_mut().unwrap() += change;
            Ok(())
        })?;
        reject_invalid_chunks(&input)?;
    }
    Ok(())
}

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

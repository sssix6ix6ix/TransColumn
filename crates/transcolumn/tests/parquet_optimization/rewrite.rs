use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::Result;
use parquet::{
    basic::{Compression, Encoding},
    data_type::Int64Type,
    file::{
        metadata::KeyValue,
        properties::{WriterProperties, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use polars_parquet_format::{
    ColumnChunk, FileMetaData, OffsetIndex, PageType,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};
use transcolumn::parquet_optimization::{
    Chunk, Mode, Options, Rewrite, plan, rewrite_byte_stream_split,
};

fn fixture(path: &Path, version: WriterVersion, first: i64, writer_tag: &str) -> Result<()> {
    let schema = parse_message_type(
        "message test {
        REQUIRED INT64 seq = 1;
        OPTIONAL INT64 event (TIMESTAMP(MICROS,true)) = 27;
        REQUIRED INT64 category = 3;
    }",
    )?;
    let props = WriterProperties::builder()
        .set_created_by(writer_tag.into())
        .set_writer_version(version)
        .set_key_value_metadata(Some(vec![KeyValue::new(
            "owner".into(),
            Some("table".into()),
        )]))
        .set_compression(Compression::SNAPPY)
        .set_encoding(Encoding::PLAIN)
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled("category".into(), true)
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_max_ndv(64)
        .set_write_page_header_statistics(true)
        .set_data_page_row_count_limit(16)
        .set_write_batch_size(16)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for base in [first, first + 56] {
        let mut group = writer.next_row_group()?;
        let mut seq = group.next_column()?.unwrap();
        seq.typed::<Int64Type>()
            .write_batch(&(base..base + 56).collect::<Vec<_>>(), None, None)?;
        seq.close()?;
        let mut event = group.next_column()?.unwrap();
        let levels: Vec<_> = (0..56).map(|i| i16::from(i >= 16 && i % 3 != 0)).collect();
        let times: Vec<_> = (0..56)
            .filter(|&i| levels[i] != 0)
            .map(|i| base * 1000 - i as i64)
            .collect();
        event
            .typed::<Int64Type>()
            .write_batch(&times, Some(&levels), None)?;
        event.close()?;
        let mut category = group.next_column()?.unwrap();
        category
            .typed::<Int64Type>()
            .write_batch(&[0, 1].repeat(28), None, None)?;
        category.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

pub(super) fn footer(data: &[u8]) -> Result<(usize, FileMetaData)> {
    let trailer = data.len() - 8;
    let size = u32::from_le_bytes(data[trailer..trailer + 4].try_into()?) as usize;
    let start = trailer - size;
    let meta = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
        &data[start..trailer],
        1 << 20,
    ))?;
    Ok((start, meta))
}

pub(super) fn save(path: &Path, mut bytes: Vec<u8>, meta: &FileMetaData) -> Result<()> {
    let start = bytes.len();
    meta.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
    bytes.extend(u32::try_from(bytes.len() - start)?.to_le_bytes());
    bytes.extend(b"PAR1");
    fs::write(path, bytes)?;
    Ok(())
}

pub(super) fn area(data: &[u8], start: Option<i64>, len: Option<i32>) -> &[u8] {
    let start = start.unwrap() as usize;
    &data[start..start + len.unwrap() as usize]
}

pub(super) fn chunk<'a>(data: &'a [u8], column: &ColumnChunk) -> &'a [u8] {
    let meta = column.meta_data.as_ref().unwrap();
    let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset) as usize;
    &data[start..start + meta.total_compressed_size as usize]
}

pub(super) fn locations(data: &[u8], column: &ColumnChunk) -> Result<OffsetIndex> {
    Ok(OffsetIndex::read_from_in_protocol(
        &mut TCompactInputProtocol::new(
            area(data, column.offset_index_offset, column.offset_index_length),
            1 << 20,
        ),
    )?)
}

pub(super) fn rows(path: &Path) -> Result<Vec<parquet::record::Row>> {
    Ok(SerializedFileReader::new(File::open(path)?)?
        .get_row_iter(None)?
        .collect::<parquet::errors::Result<_>>()?)
}

pub(super) const fn select(row_group: usize, column: usize) -> Chunk {
    Chunk { row_group, column }
}

#[test]
fn mixed_pages_keep_neighbours_statistics_indexes_and_filters() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, output] = ["first", "second", "out"].map(|name| dir.path().join(name));
    fixture(&a, WriterVersion::PARQUET_1_0, 10, "first version 1.0.0")?;
    fixture(&b, WriterVersion::PARQUET_2_0, 122, "second version 2.0.0")?;
    let inputs = [&a, &b];
    let original = [fs::read(&a)?, fs::read(&b)?];
    let selected = [select(0, 1), select(1, 0), select(2, 1), select(3, 2)];
    let report = rewrite_byte_stream_split(&inputs, &output, &selected)?;
    for key in &selected[..3] {
        assert_eq!(report[key], Rewrite::ByteStreamSplit);
    }
    assert!(
        matches!(report[&selected[3]], Rewrite::Copied(reason) if reason.contains("dictionary"))
    );
    assert_eq!(rows(&output)?, [rows(&a)?, rows(&b)?].concat());
    let dest = fs::read(&output)?;
    let (_, result) = footer(&dest)?;
    assert_eq!(result.created_by.as_deref(), Some("first version 1.0.0"));
    assert_eq!(result.schema[2].field_id, Some(27));
    assert!(result.schema[2].logical_type.is_some());
    assert_eq!(result.row_groups.len(), 4);
    let after = SerializedFileReader::new(File::open(&output)?)?;
    for (input, path) in inputs.into_iter().enumerate() {
        let raw = &original[input];
        assert_eq!(&fs::read(path)?, raw);
        let (_, source) = footer(raw)?;
        assert_eq!(source.schema, result.schema);
        assert_eq!(source.key_value_metadata, result.key_value_metadata);
        let before = SerializedFileReader::new(File::open(path)?)?;
        for (g, group) in source.row_groups.iter().enumerate() {
            let index = input * 2 + g;
            let written = &result.row_groups[index];
            for (i, old) in group.columns.iter().enumerate() {
                let new = &written.columns[i];
                let left = old.meta_data.as_ref().unwrap();
                let right = new.meta_data.as_ref().unwrap();
                assert_eq!(left.codec, right.codec);
                assert_eq!(left.statistics, right.statistics);
                assert_eq!(left.size_statistics, right.size_statistics);
                assert_eq!(
                    area(raw, old.column_index_offset, old.column_index_length),
                    area(&dest, new.column_index_offset, new.column_index_length)
                );
                if report.get(&select(index, i)) != Some(&Rewrite::ByteStreamSplit) {
                    assert_eq!(chunk(raw, old), chunk(&dest, new));
                    continue;
                }
                assert_eq!(
                    area(raw, left.bloom_filter_offset, left.bloom_filter_length),
                    area(&dest, right.bloom_filter_offset, right.bloom_filter_length)
                );
                let pages = locations(&dest, new)?.page_locations;
                assert_eq!(pages.len(), 4);
                let stats = right.encoding_stats.as_ref().unwrap();
                assert_eq!(stats.len(), 1);
                assert_eq!(stats[0].count, 4);
                assert_eq!(
                    stats[0].page_type,
                    if input == 0 {
                        PageType::DATA_PAGE
                    } else {
                        PageType::DATA_PAGE_V2
                    }
                );
                assert_eq!(
                    stats[0].encoding,
                    polars_parquet_format::Encoding::BYTE_STREAM_SPLIT
                );
                let mut src = before.get_row_group(g)?.get_column_page_reader(i)?;
                let mut dst = after.get_row_group(index)?.get_column_page_reader(i)?;
                for (j, location) in pages.iter().enumerate() {
                    assert_eq!(location.first_row_index, (j * 16) as i64);
                    let p = src.get_next_page()?.unwrap();
                    let q = dst.get_next_page()?.unwrap();
                    assert_eq!(p.encoding(), Encoding::PLAIN);
                    assert_eq!(q.encoding(), Encoding::BYTE_STREAM_SPLIT);
                    assert_eq!(p.page_type(), q.page_type());
                    assert_eq!(p.num_values(), q.num_values());
                    assert_eq!(p.statistics(), q.statistics());
                }
                assert!(dst.get_next_page()?.is_none());
            }
        }
    }
    // Re-read every header and verify its byte range against the relocated index.
    plan(
        &output,
        Options {
            mode: Mode::Balanced,
            ..Default::default()
        },
    )?;
    Ok(())
}

#[test]
fn malformed_last_chunk_index_or_incompatible_writer_never_publish() -> Result<()> {
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let dir = tempfile::tempdir()?;
        let [first, last, output] = ["a", "b", "out"].map(|name| dir.path().join(name));
        fixture(&first, version, 0, "modern version 1.0.0")?;
        let bytes = fs::read(&first)?;
        let (start, meta) = footer(&bytes)?;
        let inputs = [&first, &last];
        let reject = |request: &[Chunk], message: &str| -> Result<()> {
            let original = fs::read(&last)?;
            let error = rewrite_byte_stream_split(&inputs, &output, request).unwrap_err();
            assert!(!output.exists());
            assert_eq!(fs::read_dir(dir.path())?.count(), 2);
            assert_eq!(fs::read(&last)?, original);
            assert_eq!(fs::read(&first)?, bytes);
            assert!(format!("{error:#}").contains(message), "{error:#}");
            Ok(())
        };
        let selected = [select(0, 1)];
        for (case, reason) in [(0, "page length"), (1, "created_by"), (2, "offset index")] {
            let mut damaged = meta.clone();
            let column = &mut damaged.row_groups[1].columns[2];
            match case {
                0 => column.meta_data.as_mut().unwrap().total_compressed_size -= 1,
                1 => damaged.created_by = Some("parquet-cpp version 1.0.0".into()),
                _ => column.offset_index_length = None,
            }
            save(&last, bytes[..start].to_vec(), &damaged)?;
            reject(&selected, reason)?;
        }
        fs::write(&last, &bytes)?;
        reject(&[select(0, 1), select(0, 1)], "duplicate")?;
        reject(&[select(4, 0)], "out of range")?;
        reject(&[select(2, 3)], "out of range")?;
        let error = rewrite_byte_stream_split(&inputs, &first, &selected).unwrap_err();
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
        assert!(format!("{error:#}").contains("publishing"));
        assert_eq!(fs::read(&first)?, bytes);
    }
    Ok(())
}

#[test]
fn missing_offsets_are_derived_from_flat_pages_without_inventing_bounds() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, output] = ["a", "b", "out"].map(|name| dir.path().join(name));
    fixture(&a, WriterVersion::PARQUET_1_0, 0, "writer version 1.0.0")?;
    let raw = fs::read(&a)?;
    let (start, mut unindexed) = footer(&raw)?;
    for column in unindexed.row_groups.iter_mut().flat_map(|g| &mut g.columns) {
        column.offset_index_offset = None;
        column.offset_index_length = None;
        column.column_index_offset = None;
        column.column_index_length = None;
    }
    save(&b, raw[..start].to_vec(), &unindexed)?;
    rewrite_byte_stream_split(&[&a, &b], &output, &[select(2, 1)])?;
    plan(&output, Options::default())?;
    let result = fs::read(&output)?;
    let (_, meta) = footer(&result)?;
    for (i, group) in meta.row_groups.iter().enumerate() {
        for column in &group.columns {
            assert_eq!(locations(&result, column)?.page_locations.len(), 4);
            assert_eq!(column.column_index_offset.is_some(), i < 2);
        }
    }
    Ok(())
}

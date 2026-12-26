use anyhow::Result;
use parquet::{
    basic::{Compression as Codec, Encoding, PageType},
    data_type::Int32Type,
    file::{
        properties::{WriterProperties, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        serialized_reader::ReadOptionsBuilder,
        writer::SerializedFileWriter,
    },
    record::Row,
    schema::parser::parse_message_type,
};
use std::{
    fs::{self, File},
    path::Path,
};
use transcolumn::{Compression, compact, convert, merge};

fn fixture(path: &Path, v2: bool, dictionary: bool, base: i32, name: &str) -> Result<()> {
    let schema = parse_message_type(&format!("message test {{ OPTIONAL INT32 {name}; }}"))?;
    let props = WriterProperties::builder()
        .set_writer_version(if v2 {
            WriterVersion::PARQUET_2_0
        } else {
            WriterVersion::PARQUET_1_0
        })
        .set_dictionary_enabled(dictionary)
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_max_ndv(32)
        .set_bloom_filter_for_dictionary_encoded_chunks(true)
        .set_data_page_row_count_limit(8)
        .set_write_batch_size(8)
        .set_compression(Codec::SNAPPY)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for n in [base, base + 10] {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        let values: Vec<_> = (0..24).map(|i| n + i % 5).collect();
        column
            .typed::<Int32Type>()
            .write_batch(&values, Some(&[1, 0, 1, 1].repeat(8)), None)?;
        column.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

fn open(path: &Path) -> Result<SerializedFileReader<File>> {
    let options = ReadOptionsBuilder::new().with_page_index().build();
    Ok(SerializedFileReader::new_with_options(
        File::open(path)?,
        options,
    )?)
}

fn rows(path: &Path) -> Result<Vec<Row>> {
    Ok(open(path)?
        .get_row_iter(None)?
        .collect::<parquet::errors::Result<_>>()?)
}

#[derive(Debug, PartialEq)]
struct EncodedPage(PageType, Encoding, u32, Vec<u8>);

fn pages(path: &Path) -> Result<Vec<EncodedPage>> {
    let reader = open(path)?;
    let mut result = Vec::new();
    for i in 0..reader.num_row_groups() {
        let mut column = reader.get_row_group(i)?.get_column_page_reader(0)?;
        while let Some(page) = column.get_next_page()? {
            result.push(EncodedPage(
                page.page_type(),
                page.encoding(),
                page.num_values(),
                page.buffer().to_vec(),
            ));
        }
    }
    Ok(result)
}

#[test]
fn recompress_preserves_encoded_pages_and_nullable_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (v2, dict) in [(true, true), (false, true), (true, false), (false, false)] {
        let mut input = dir.path().join("input");
        fixture(&input, v2, dict, 10, "id")?;
        let expected = pages(&input)?;
        assert!(expected.len() >= 8);
        let original = rows(&input)?;
        for (target, codec) in [
            (Compression::Zstd, Codec::ZSTD(Default::default())),
            (Compression::Lz4Raw, Codec::LZ4_RAW),
            (Compression::Uncompressed, Codec::UNCOMPRESSED),
            (Compression::Snappy, Codec::SNAPPY),
        ] {
            let output = dir.path().join(format!("{v2}-{dict}-{target:?}"));
            convert(&input, &output, target)?;
            assert_eq!(rows(&output)?, original);
            assert_eq!(pages(&output)?, expected);
            for group in open(&output)?.metadata().row_groups() {
                assert_eq!(group.column(0).compression(), codec);
                assert_eq!(
                    group.column(0).statistics().unwrap().null_count_opt(),
                    Some(8)
                );
            }
            input = output;
        }
    }
    Ok(())
}

fn chunks(path: &Path) -> Result<Vec<Vec<u8>>> {
    let bytes = fs::read(path)?;
    Ok(open(path)?
        .metadata()
        .row_groups()
        .iter()
        .map(|g| {
            let (start, len) = g.column(0).byte_range();
            bytes[start as usize..(start + len) as usize].to_vec()
        })
        .collect())
}

#[test]
fn merge_copies_mixed_chunks_and_compact_splits_only_between_groups() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    let source = dir.path().join("source");
    fixture(&source, true, false, 100, "id")?;
    convert(&source, &b, Compression::Zstd)?;
    fixture(&a, false, true, 0, "id")?;
    let merged = dir.path().join("merged");
    merge(&[&b, &a], &merged)?;
    assert_eq!(rows(&merged)?, [rows(&b)?, rows(&a)?].concat());
    assert_eq!(chunks(&merged)?, [chunks(&b)?, chunks(&a)?].concat());
    let out = dir.path().join("parts");
    compact(dir.path(), &out, 1)?;
    assert_eq!(fs::read_dir(&out)?.count(), 4);
    for (i, chunk) in chunks(&a)?.into_iter().chain(chunks(&b)?).enumerate() {
        let part = out.join(format!("part-{i:05}.parquet"));
        assert_eq!(chunks(&part)?, [chunk]);
        assert_eq!(rows(&part)?.len(), 32);
    }
    Ok(())
}

#[test]
fn errors_leave_sources_and_destination_intact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    let output = dir.path().join("out");
    fixture(&a, false, true, 0, "id")?;
    fixture(&b, false, true, 0, "other")?;
    assert!(merge(&[&a, &b], &output).is_err());
    let original = fs::read(&a)?;
    assert!(convert(&a, &a, Compression::Snappy).is_err());
    assert_eq!(fs::read(&a)?, original);
    fs::write(&b, b"PAR1bad")?;
    assert!(convert(&b, &output, Compression::Zstd).is_err());
    assert!(!output.exists());
    Ok(())
}

#[test]
fn legacy_bloom_filter_without_length_is_relocated() -> Result<()> {
    use polars_parquet_format::{
        FileMetaData,
        thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
    };
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("output");
    fixture(&input, true, false, 42, "id")?;
    let mut bytes = fs::read(&input)?;
    let end = bytes.len() - 8;
    let size = u32::from_le_bytes(bytes[end..end + 4].try_into()?) as usize;
    let mut meta = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
        &bytes[end - size..end],
        1 << 20,
    ))?;
    let col = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
    let offset = col.bloom_filter_offset.unwrap() as usize;
    let len = col.bloom_filter_length.take().unwrap() as usize;
    let expected = bytes[offset..offset + len].to_vec();
    bytes.truncate(end - size);
    let mut footer = Vec::new();
    meta.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut footer))?;
    bytes.extend(&footer);
    bytes.extend((footer.len() as u32).to_le_bytes());
    bytes.extend(b"PAR1");
    fs::write(&input, bytes)?;
    convert(&input, &output, Compression::Uncompressed)?;
    let file = open(&output)?;
    let column = file.metadata().row_group(0).column(0);
    let start = column.bloom_filter_offset().unwrap() as usize;
    assert_eq!(column.bloom_filter_length(), Some(len as i32));
    assert_eq!(fs::read(output)?[start..start + len], expected);
    Ok(())
}

use anyhow::Result;
use parquet::{
    basic::{ColumnOrder, Compression as Codec, Encoding, PageType},
    data_type::{ByteArray, ByteArrayType, DoubleType, FloatType, Int32Type},
    file::{
        metadata::KeyValue,
        properties::{ReaderProperties, WriterProperties, WriterPropertiesBuilder, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        serialized_reader::ReadOptionsBuilder,
        writer::SerializedFileWriter,
    },
    record::{Row, RowAccessor},
    schema::parser::parse_message_type,
};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};
use transcolumn::{Compression, compact, convert, merge};

mod compatibility;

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
    let properties = ReaderProperties::builder()
        .set_read_page_statistics(true)
        .build();
    let options = ReadOptionsBuilder::new()
        .with_page_index()
        .with_reader_properties(properties)
        .build();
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
#[cfg(feature = "orc")]
fn orc_direct_preserves_data_across_runs_and_pages() -> Result<()> {
    // PyArrow 27, orc.write_table(pa.table({"s": ["é"]*511 + ["", None, "中"]
    // + [""]*19486 + ["", None, "東京"]}), path, dictionary_key_size_threshold=0)
    let source = include_bytes!("fixtures/direct.orc");
    let expected = format!("{}中東京", "é".repeat(511));
    let data = source
        .windows(expected.len())
        .find(|s| *s == expected.as_bytes())
        .unwrap();
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.orc");
    let output = dir.path().join("output.parquet");
    fs::write(&input, source)?;
    let stats = transcolumn::orc_to_parquet(&input, &output)?;
    assert_eq!(stats.reused_bytes, data.len() as u64);
    let encoded = pages(&output)?;
    assert_eq!(encoded.len(), 2);
    for (EncodedPage(kind, encoding, count, page), (rows, payload)) in encoded
        .iter()
        .zip([(20_000, &data[..1025]), (3, &data[1025..])])
    {
        assert_eq!(*kind, PageType::DATA_PAGE);
        assert_eq!(*encoding, Encoding::DELTA_LENGTH_BYTE_ARRAY);
        assert_eq!(*count, rows);
        assert!(page.ends_with(payload));
    }
    let values = rows(&output)?;
    assert_eq!(values[511].get_string(0)?, "");
    assert!(values[512].is_null(0)?);
    assert_eq!(values[513].get_string(0)?, "中");
    assert_eq!(values[20000].get_string(0)?, "");
    assert!(values[20001].is_null(0)?);
    assert_eq!(values[20002].get_string(0)?, "東京");
    let original = fs::read(&output)?;
    assert!(transcolumn::orc_to_parquet(&input, &output).is_err());
    assert_eq!(fs::read(&output)?, original);
    assert_eq!(fs::read(&input)?, source);
    Ok(())
}

#[test]
#[cfg(feature = "orc")]
fn orc_dictionary_remaps_indices_in_first_occurrence_order() -> Result<()> {
    use parquet::encodings::rle::RleDecoder;

    // PyArrow 27, orc.write_table(pa.table({"s": ["東京", None, "z", "", "a",
    // "東京", "z", None]}), path, file_version="0.11", dictionary_key_size_threshold=1)
    let source = include_bytes!("fixtures/dictionary.orc");
    // ORC order is ["", "a", "z", "東京"]. Its V1 literal run has six keys.
    assert!(source.windows(7).any(|w| w == [0xfa, 3, 2, 0, 1, 3, 2]));
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("dictionary.orc");
    let output = dir.path().join("dictionary.parquet");
    fs::write(&input, source)?;
    let stats = transcolumn::orc_to_parquet(&input, &output)?;
    assert_eq!(stats.reused_bytes, 0);
    let encoded = pages(&output)?;
    assert_eq!(encoded.len(), 2);
    let mut dictionary = Vec::new();
    for s in ["東京", "z", "", "a"] {
        dictionary.extend((s.len() as u32).to_le_bytes());
        dictionary.extend(s.as_bytes());
    }
    assert_eq!(
        encoded[0],
        EncodedPage(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 4, dictionary)
    );
    let EncodedPage(kind, encoding, n, data) = &encoded[1];
    assert_eq!(
        (*kind, *encoding, *n),
        (PageType::DATA_PAGE, Encoding::RLE_DICTIONARY, 8)
    );
    let start = 4 + u32::from_le_bytes(data[..4].try_into()?) as usize;
    let mut decoder = RleDecoder::new(data[start]);
    decoder.set_data(data[start + 1..].to_vec().into())?;
    let mut keys = [0u32; 6];
    assert_eq!(decoder.get_batch(&mut keys)?, 6);
    assert_eq!(keys, [0, 1, 2, 3, 0, 1]);
    let values = rows(&output)?;
    assert!(values[1].is_null(0)? && values[7].is_null(0)?);
    assert_eq!(values[3].get_string(0)?, "");
    let compressed = dir.path().join("snappy.parquet");
    convert(&output, &compressed, Compression::Snappy)?;
    assert_eq!(pages(&compressed)?, encoded);
    Ok(())
}

#[test]
#[cfg(feature = "orc")]
fn invalid_orc_dictionary_never_publishes_output() -> Result<()> {
    let source = include_bytes!("fixtures/dictionary.orc");
    let keys = source
        .windows(7)
        .position(|w| w == [0xfa, 3, 2, 0, 1, 3, 2])
        .unwrap();
    let descriptor = source
        .windows(6)
        .position(|w| w == [0x12, 4, 8, 1, 16, 4])
        .unwrap();
    for (pos, byte, expected) in [
        (keys + 1, 4, "ORC dictionary index"),
        (keys, 0xf9, "ORC dictionary DATA"),
        (keys - 1, 0xbc, "excess ORC dictionary DATA indices"),
        (keys + 7, 0xff, "invalid ORC DICTIONARY_DATA"),
        (descriptor + 5, 3, "ORC LENGTH"),
        (descriptor + 3, 9, "unsupported ORC STRING encoding 9"),
    ] {
        let mut corrupted = source.to_vec();
        corrupted[pos] = byte;
        let error = reject_orc(&corrupted)?;
        assert!(error.contains(expected), "{error}");
    }
    Ok(())
}

#[cfg(feature = "orc")]
fn reject_orc(invalid: &[u8]) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.orc");
    let output = dir.path().join("output.parquet");
    fs::write(&input, invalid)?;
    if let Ok(mut reader) = transcolumn::open_orc(&input) {
        assert!(reader.by_ref().any(|batch| batch.is_err()));
        assert!(reader.next().is_none());
    }
    let error = transcolumn::orc_to_parquet(&input, &output).unwrap_err();
    assert!(!output.exists());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    assert_eq!(fs::read(&input)?, invalid);
    Ok(format!("{error:#}"))
}

#[test]
#[cfg(feature = "orc")]
fn invalid_orc_does_not_publish_a_partial_output() -> Result<()> {
    let mut source = include_bytes!("fixtures/direct.orc").to_vec();
    let start = source
        .windows(16)
        .position(|w| w == "é".repeat(8).as_bytes())
        .unwrap();
    source[start] = 0xff;
    for invalid in [&source[..], &source[..source.len() - 1], b"ORC\xff", b""] {
        reject_orc(invalid)?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "ipc")]
fn ipc_utf8_page_boundaries_and_payloads_survive_recompression() -> Result<()> {
    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use arrow_ipc::writer::FileWriter;
    use parquet::file::properties::DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT as LIMIT;
    use std::sync::Arc;

    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.arrow");
    let output = dir.path().join("out.parquet");
    let compressed = dir.path().join("compressed.parquet");
    let values = std::iter::repeat_n(Some("é"), LIMIT).chain([None, Some(""), Some("東京")]);
    let strings = Arc::new(StringArray::from_iter(values)) as ArrayRef;
    let batch = RecordBatch::try_from_iter([("text", strings)])?;
    let mut ipc = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
    ipc.write(&batch)?;
    ipc.finish()?;
    transcolumn::ipc_to_parquet(&input, &output)?;
    let encoded = pages(&output)?;
    assert_eq!(encoded.len(), 2);
    for EncodedPage(kind, encoding, _, _) in &encoded {
        assert_eq!(*kind, PageType::DATA_PAGE);
        assert_eq!(*encoding, Encoding::DELTA_LENGTH_BYTE_ARRAY);
    }
    assert_eq!(encoded[0].2 as usize, LIMIT);
    assert!(encoded[0].3.ends_with("é".repeat(LIMIT).as_bytes()));
    assert_eq!(encoded[1].2, 3);
    assert!(encoded[1].3.ends_with("東京".as_bytes()));
    convert(&output, &compressed, Compression::Snappy)?;
    assert_eq!(pages(&compressed)?, encoded);
    Ok(())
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
            (Compression::Gzip, Codec::GZIP(Default::default())),
            (Compression::Brotli, Codec::BROTLI(Default::default())),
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
fn corrupt_gzip_trailer_fails_recompression_but_copy_is_verbatim() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let gzip = dir.path().join("gzip");
    let output = dir.path().join("output");
    fixture(&input, true, true, 10, "id")?;
    convert(&input, &gzip, Compression::Gzip)?;
    let mut bytes = fs::read(&gzip)?;
    let (start, len) = open(&gzip)?.metadata().row_group(1).column(0).byte_range();
    bytes[(start + len - 8) as usize] ^= 1;
    fs::write(&gzip, bytes)?;
    let error = convert(&gzip, &output, Compression::Brotli).unwrap_err();
    assert!(format!("{error:#}").contains("GZIP"), "{error:#}");
    assert!(!output.exists());
    convert(&gzip, &output, Compression::Gzip)?;
    assert_eq!(chunks(&gzip)?, chunks(&output)?);
    Ok(())
}

fn transform_fixture(dir: &Path, input: &Path) -> Result<[PathBuf; 3]> {
    let converted = dir.join("converted");
    let merged = dir.join("merged");
    let parts = dir.join("parts");
    convert(input, &converted, Compression::Zstd)?;
    merge(&[input, &converted], &merged)?;
    compact(dir, &parts, u64::MAX)?;
    Ok([converted, merged, parts.join("part-00000.parquet")])
}

fn v2_writer(
    path: &Path,
    schema: &str,
    props: WriterPropertiesBuilder,
) -> Result<SerializedFileWriter<File>> {
    let props = props
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(false)
        .build();
    let schema = parse_message_type(schema)?;
    Ok(SerializedFileWriter::new(
        File::create(path)?,
        schema.into(),
        props.into(),
    )?)
}

#[test]
fn floating_point_order_and_nan_statistics_survive_transforms() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("float.parquet");
    let mut writer = v2_writer(
        &input,
        "message test { REQUIRED FLOAT f; REQUIRED DOUBLE d; }",
        WriterProperties::builder()
            .set_compression(Codec::SNAPPY)
            .set_write_page_header_statistics(true),
    )?;
    let mut group = writer.next_row_group()?;
    let mut float = group.next_column()?.unwrap();
    float
        .typed::<FloatType>()
        .write_batch(&[-0.0, f32::NAN], None, None)?;
    float.close()?;
    let mut double = group.next_column()?.unwrap();
    double
        .typed::<DoubleType>()
        .write_batch(&[0.0, f64::NAN], None, None)?;
    double.close()?;
    group.close()?;
    writer.close()?;

    let original = open(&input)?;
    let original_meta = original.metadata();
    for i in 0..2 {
        assert_eq!(
            original_meta.file_metadata().column_order(i),
            ColumnOrder::IEEE_754_TOTAL_ORDER
        );
        assert_eq!(
            original_meta
                .row_group(0)
                .column(i)
                .statistics()
                .unwrap()
                .nan_count_opt(),
            Some(1)
        );
    }
    for (path, group_count) in transform_fixture(dir.path(), &input)?
        .into_iter()
        .zip([1, 2, 1])
    {
        let reader = open(&path)?;
        let metadata = reader.metadata();
        assert_eq!(metadata.num_row_groups(), group_count);
        assert_eq!(
            metadata.file_metadata().column_orders(),
            original_meta.file_metadata().column_orders()
        );
        for (row_group, group) in metadata.row_groups().iter().enumerate() {
            let pages = reader.get_row_group(row_group)?;
            let indexes = metadata.page_index_for_row_group(row_group);
            for i in 0..2 {
                assert_eq!(
                    group.column(i).statistics(),
                    original_meta.row_group(0).column(i).statistics()
                );
                let mut column = pages.get_column_page_reader(i)?;
                let page = column.get_next_page()?.unwrap();
                assert_eq!(page.statistics().unwrap().nan_count_opt(), Some(1));
                assert_eq!(indexes.column_index(i).unwrap().nan_counts().unwrap(), &[1]);
            }
        }
        let values = rows(&path)?;
        assert_eq!(values.len(), 2 * group_count);
        for [zeros, nans] in values.as_chunks::<2>().0 {
            assert_eq!(zeros.get_float(0)?.to_bits(), (-0.0f32).to_bits());
            assert_eq!(zeros.get_double(1)?.to_bits(), 0.0f64.to_bits());
            assert!(nans.get_float(0)?.is_nan());
            assert!(nans.get_double(1)?.is_nan());
        }
    }
    Ok(())
}

fn write_int_groups(path: &Path, groups: &[&[i32]], metadata: Option<Vec<KeyValue>>) -> Result<()> {
    let schema = parse_message_type("message test { REQUIRED INT32 id; }")?;
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_key_value_metadata(metadata)
        .set_compression(Codec::SNAPPY)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for values in groups {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        if !values.is_empty() {
            column
                .typed::<Int32Type>()
                .write_batch(values, None, None)?;
        }
        column.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

#[test]
fn empty_row_groups_survive_transforms() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("empty-group.parquet");
    write_int_groups(&input, &[&[], &[42], &[]], None)?;
    assert_eq!(
        open(&input)?
            .metadata()
            .row_group(0)
            .column(0)
            .data_page_offset(),
        0
    );

    for (output, copies) in transform_fixture(dir.path(), &input)?
        .into_iter()
        .zip([1, 2, 1])
    {
        let reader = open(&output)?;
        let groups = reader.metadata().row_groups();
        assert_eq!(
            groups.iter().map(|g| g.num_rows()).collect::<Vec<_>>(),
            [0, 1, 0].repeat(copies)
        );
        for group in groups.iter().filter(|group| group.num_rows() == 0) {
            let column = group.column(0);
            assert_eq!(column.compressed_size(), 0);
            assert_eq!(column.uncompressed_size(), 0);
            assert!(column.data_page_offset() >= 4);
        }
        let values = rows(&output)?;
        assert_eq!(values.len(), copies);
        for row in values {
            assert_eq!(row.get_int(0)?, 42);
        }
    }
    Ok(())
}

#[test]
fn compact_isolates_oversized_groups_next_to_empty_groups() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.parquet");
    write_int_groups(&input, &[&[], &[42], &[]], None)?;
    let parts = dir.path().join("parts");
    compact(dir.path(), &parts, 1)?;
    assert_eq!(fs::read_dir(&parts)?.count(), 3);
    for (i, count) in [0, 1, 0].into_iter().enumerate() {
        let reader = open(&parts.join(format!("part-{i:05}.parquet")))?;
        assert_eq!(reader.num_row_groups(), 1);
        assert_eq!(reader.metadata().row_group(0).num_rows(), count);
    }
    Ok(())
}

#[test]
fn compact_includes_exact_fit_across_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b] = ["a.parquet", "b.parquet"].map(|name| dir.path().join(name));
    write_int_groups(&b, &[&[7]], None)?;
    write_int_groups(&a, &[&[42, 13]], None)?;
    let expected = [chunks(&a)?, chunks(&b)?].concat();
    let target_bytes: u64 = expected.iter().map(|chunk| chunk.len() as u64).sum();

    let exact = dir.path().join("exact");
    compact(dir.path(), &exact, target_bytes)?;
    assert_eq!(fs::read_dir(&exact)?.count(), 1);
    let part = exact.join("part-00000.parquet");
    assert_eq!(chunks(&part)?, expected);
    assert_eq!(rows(&part)?, [rows(&a)?, rows(&b)?].concat());

    let split = dir.path().join("split");
    compact(dir.path(), &split, target_bytes - 1)?;
    assert_eq!(fs::read_dir(&split)?.count(), 2);
    for (i, input) in [a, b].iter().enumerate() {
        let part = split.join(format!("part-{i:05}.parquet"));
        assert_eq!(chunks(&part)?, chunks(input)?);
        assert_eq!(rows(&part)?, rows(input)?);
    }
    Ok(())
}

#[test]
fn merge_and_compact_accept_reordered_key_value_metadata() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("a.parquet");
    let b = dir.path().join("b.parquet");
    let metadata = vec![
        KeyValue::new("a".to_owned(), Some("1".to_owned())),
        KeyValue::new("b".to_owned(), None),
    ];
    let reversed = metadata.iter().rev().cloned().collect();
    write_int_groups(&a, &[&[1]], Some(metadata.clone()))?;
    write_int_groups(&b, &[&[2]], Some(reversed))?;
    let merged = dir.path().join("merged");
    let parts = dir.path().join("parts");
    merge(&[&a, &b], &merged)?;
    compact(dir.path(), &parts, u64::MAX)?;
    for output in [merged, parts.join("part-00000.parquet")] {
        let reader = open(&output)?;
        assert_eq!(
            reader.metadata().file_metadata().key_value_metadata(),
            Some(&metadata)
        );
        assert_eq!(
            rows(&output)?
                .iter()
                .map(|row| row.get_int(0))
                .collect::<parquet::errors::Result<Vec<_>>>()?,
            [1, 2]
        );
    }

    let mut duplicate = metadata.clone();
    duplicate.push(metadata[0].clone());
    write_int_groups(&b, &[&[2]], Some(duplicate))?;
    assert!(merge(&[&a, &b], dir.path().join("incompatible")).is_err());

    let mut repeated = metadata;
    repeated.push(KeyValue::new("a".to_owned(), Some("2".to_owned())));
    write_int_groups(&a, &[&[1]], Some(repeated.clone()))?;
    repeated.reverse();
    write_int_groups(&b, &[&[2]], Some(repeated))?;
    assert!(merge(&[&a, &b], dir.path().join("conflicting")).is_err());
    Ok(())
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

fn edit_footer<T>(
    path: &Path,
    edit: impl FnOnce(&mut Vec<u8>, &mut polars_parquet_format::FileMetaData) -> Result<T>,
) -> Result<T> {
    use polars_parquet_format::{
        FileMetaData,
        thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
    };
    let mut bytes = fs::read(path)?;
    let end = bytes.len() - 8;
    let size = u32::from_le_bytes(bytes[end..end + 4].try_into()?) as usize;
    let mut meta = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
        &bytes[end - size..end],
        1 << 20,
    ))?;
    bytes.truncate(end - size);
    let result = edit(&mut bytes, &mut meta)?;
    let mut footer = Vec::new();
    meta.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut footer))?;
    bytes.extend(&footer);
    bytes.extend((footer.len() as u32).to_le_bytes());
    bytes.extend(b"PAR1");
    fs::write(path, bytes)?;
    Ok(result)
}

#[test]
fn legacy_bloom_filter_without_length_is_relocated() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let output = dir.path().join("output");
    fixture(&input, true, false, 42, "id")?;
    let expected = edit_footer(&input, |bytes, meta| {
        let col = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
        let offset = col.bloom_filter_offset.unwrap() as usize;
        let len = col.bloom_filter_length.take().unwrap() as usize;
        Ok(bytes[offset..offset + len].to_vec())
    })?;
    let len = expected.len();
    convert(&input, &output, Compression::Uncompressed)?;
    let file = open(&output)?;
    let column = file.metadata().row_group(0).column(0);
    let start = column.bloom_filter_offset().unwrap() as usize;
    assert_eq!(column.bloom_filter_length(), Some(len as i32));
    assert_eq!(fs::read(output)?[start..start + len], expected);
    Ok(())
}

#[cfg(all(feature = "lance-delta", target_endian = "little"))]
#[test]
fn lance_delta_wraps_and_continues_across_source_pages() -> Result<()> {
    use transcolumn::lance::write_delta_i32;

    // pylance 15, version 2.2, required Int32 "v", data_cache_bytes=1.
    // Page one ends in MIN -> MAX, page two starts with MIN again.
    let input = include_bytes!("fixtures/delta.lance").to_vec();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("out.parquet");
    write_delta_i32(&input, &path)?;
    let expected = (i32::MIN..=i32::MIN + 127)
        .rev()
        .chain([i32::MAX, i32::MIN, i32::MIN + 1]);
    assert!(
        rows(&path)?
            .iter()
            .map(|r| r.get_int(0).unwrap())
            .eq(expected)
    );
    assert_eq!(
        pages(&path)?,
        [EncodedPage(
            PageType::DATA_PAGE_V2,
            Encoding::DELTA_BINARY_PACKED,
            131,
            vec![
                128, 1, 4, 131, 1, // 128 deltas, four mini-blocks, 131 values
                129, 254, 255, 255, 15, // ZigZag(MIN + 127)
                1, 0, 0, 0, 0, // 128 deltas of -1, all widths zero
                2, 0, 0, 0, 0, // two deltas of +1, all widths zero
            ],
        )]
    );
    let original = fs::read(&path)?;
    assert!(write_delta_i32(&input, &path).is_err());
    assert_eq!(fs::read(path)?, original);
    Ok(())
}

#[cfg(feature = "lance-delta")]
#[test]
fn lance_delta_rejects_mixed_or_truncated_input_without_output() -> Result<()> {
    use transcolumn::lance::write_delta_i32;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("out.parquet");
    let mixed = include_bytes!("fixtures/int32.lance");
    assert!(write_delta_i32(mixed, &path).is_err());
    assert!(write_delta_i32(&mixed[..mixed.len() - 1], &path).is_err());
    let mut shifted = vec![0];
    shifted.extend_from_slice(include_bytes!("fixtures/delta.lance"));
    assert!(write_delta_i32(&shifted[1..], &path).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

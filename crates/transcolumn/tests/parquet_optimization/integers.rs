use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::Result;
use parquet::{
    basic::{Compression as Codec, Encoding as Source},
    data_type::{Int32Type, Int64Type},
    file::{
        properties::{WriterProperties, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use transcolumn::{
    Compression, merge,
    parquet_optimization::{
        Encoding, IntegerBudget, Mode, Options, SkipReason, TrialLimits, optimize_integers,
        optimize_integers_with_budget, plan,
    },
};

use super::{
    options,
    rewrite::{area, chunk, footer, locations, rows, save, select},
};

const N: usize = 4103;

pub(super) fn hash(i: usize) -> i64 {
    // SplitMix64 with a nonzero initial state.
    let mut n = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
    n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
    (n ^ (n >> 31)) as i64
}

fn fixture(path: &Path, version: WriterVersion, encoding: Source) -> Result<()> {
    let schema = parse_message_type(
        "message test {
          REQUIRED INT64 arbitrary = 10;
          OPTIONAL INT32 small = 3;
          OPTIONAL INT64 moment (TIMESTAMP(MICROS,true)) = 5;
        }",
    )?;
    let props = WriterProperties::builder()
        .set_writer_version(version)
        .set_compression(Codec::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_encoding(encoding)
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_max_ndv(32)
        .set_write_page_header_statistics(true)
        .set_data_page_row_count_limit(1024)
        .set_write_batch_size(1024)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for g in 0..3 {
        let mut group = writer.next_row_group()?;
        let mut col = group.next_column()?.unwrap();
        let values: Vec<_> = (0..N)
            .map(|i| match g {
                0 => i64::MAX.wrapping_sub(91).wrapping_add(i as i64),
                1 => [i64::MIN, 4, i64::MAX][i % 3],
                _ => hash(i),
            })
            .collect();
        col.typed::<Int64Type>().write_batch(&values, None, None)?;
        col.close()?;
        let mut col = group.next_column()?.unwrap();
        let levels: Vec<_> = (0..N)
            .map(|i| i16::from(g != 2 && i >= 1024 && i % 13 != 0))
            .collect();
        let values: Vec<_> = (0..N)
            .filter(|&i| levels[i] != 0)
            .map(|i| {
                if g == 0 {
                    (i32::MIN + 1500).wrapping_sub(i as i32)
                } else {
                    [i32::MAX, 12, i32::MIN, -123][i % 4]
                }
            })
            .collect();
        col.typed::<Int32Type>()
            .write_batch(&values, Some(&levels), None)?;
        col.close()?;
        let mut col = group.next_column()?.unwrap();
        let times: Vec<_> = (0..N)
            .map(|i| match g {
                0 => -(i as i64),
                1 => 1234,
                _ => {
                    if i % 131 == 0 {
                        1_000_000_000
                    } else {
                        i as i64
                    }
                }
            })
            .collect();
        col.typed::<Int64Type>()
            .write_batch(&times, Some(&vec![1; N]), None)?;
        col.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

#[test]
fn per_group_choices_preserve_pages_indexes_filters_and_annotations() -> Result<()> {
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let dir = tempfile::tempdir()?;
        let [input, output, again] = ["source", "out", "again"].map(|n| dir.path().join(n));
        fixture(&input, version, Source::PLAIN)?;
        let src = fs::read(&input)?;
        let settings = options(Mode::Smallest);
        let report = optimize_integers(&[&input], &output, settings, None)?;
        let first = &report[&select(0, 0)];
        assert_eq!(first.encoding, Some(Encoding::DELTA_BINARY_PACKED));
        assert_eq!(first.trials.len(), 6);
        assert_eq!(
            first
                .trials
                .iter()
                .filter_map(|t| t.block_size.zip(t.mini_blocks))
                .collect::<Vec<_>>(),
            [(128, 4), (256, 4), (128, 1), (1024, 4)]
        );
        assert_eq!(
            report[&select(1, 0)].encoding,
            Some(Encoding::RLE_DICTIONARY)
        );
        assert_eq!(report[&select(2, 0)].encoding, None);
        assert_eq!(
            report[&select(0, 1)].encoding,
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        assert_eq!(report[&select(2, 1)].skip_reason, Some(SkipReason::AllNull));
        assert!(report[&select(1, 2)].encoding.is_some());
        let dst = fs::read(&output)?;
        assert_eq!(fs::read(&input)?, src);
        assert_eq!(rows(&output)?, rows(&input)?);
        let (_, before) = footer(&src)?;
        let (_, after) = footer(&dst)?;
        assert_eq!(before.schema, after.schema);
        assert_eq!(before.column_orders, after.column_orders);
        assert_eq!(before.created_by, after.created_by);
        for (key, choice) in &report {
            let old = &before.row_groups[key.row_group].columns[key.column];
            let new = &after.row_groups[key.row_group].columns[key.column];
            let left = old.meta_data.as_ref().unwrap();
            let right = new.meta_data.as_ref().unwrap();
            let mut metadata = Vec::new();
            new.write_to_out_protocol(
                &mut polars_parquet_format::thrift::protocol::TCompactOutputProtocol::new(
                    &mut metadata,
                ),
            )?;
            assert_eq!(
                choice.written_bytes,
                chunk(&dst, new).len() as u64
                    + new.offset_index_length.unwrap() as u64
                    + new.column_index_length.unwrap() as u64
                    + right.bloom_filter_length.unwrap() as u64
                    + metadata.len() as u64,
            );
            assert_eq!(choice.sampled_values, 0);
            assert_eq!(
                choice.trial_bytes,
                choice
                    .trials
                    .iter()
                    .filter_map(|t| t.page_bytes)
                    .sum::<u64>()
            );
            assert_eq!(left.statistics, right.statistics);
            assert_eq!(left.size_statistics, right.size_statistics);
            assert_eq!(
                area(&src, old.column_index_offset, old.column_index_length),
                area(&dst, new.column_index_offset, new.column_index_length)
            );
            assert_eq!(
                area(&src, left.bloom_filter_offset, left.bloom_filter_length),
                area(&dst, right.bloom_filter_offset, right.bloom_filter_length)
            );
            assert_eq!(
                locations(&src, old)?
                    .page_locations
                    .iter()
                    .map(|p| p.first_row_index)
                    .collect::<Vec<_>>(),
                locations(&dst, new)?
                    .page_locations
                    .iter()
                    .map(|p| p.first_row_index)
                    .collect::<Vec<_>>()
            );
            let best = choice
                .trials
                .iter()
                .filter_map(|t| t.bytes)
                .fold(choice.baseline_bytes, u64::min);
            assert_eq!(choice.bytes, best);
            assert!(choice.bytes > right.total_compressed_size as u64);
            if let Some(encoding) = choice.encoding {
                assert!(choice.bytes < choice.baseline_bytes);
                assert!(right.encodings.contains(&encoding));
                assert_eq!(
                    right.dictionary_page_offset.is_some(),
                    encoding == Encoding::RLE_DICTIONARY
                );
            } else {
                assert_eq!(chunk(&src, old), chunk(&dst, new));
            }
        }
        // A second pass must accept all three output encodings, including
        // dictionary literals with a partial final group and all-NULL pages.
        plan(&output, settings)?;
        let second = optimize_integers(&[&output], &again, settings, None)?;
        assert!(second.values().all(|v| v.encoding.is_none()));
        assert_eq!(fs::read(&again)?, dst);
    }
    Ok(())
}

pub(super) fn write_groups(
    input: &Path,
    props: WriterProperties,
    groups: impl IntoIterator<Item = Vec<i64>>,
) -> Result<()> {
    let schema = parse_message_type("message test { REQUIRED INT64 x; }")?;
    let mut writer = SerializedFileWriter::new(File::create(input)?, schema.into(), props.into())?;
    for values in groups {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        column
            .typed::<Int64Type>()
            .write_batch(&values, None, None)?;
        column.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

#[test]
fn balanced_samples_each_group_and_checks_its_predictions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, a, b, c] = ["source", "a", "b", "c"].map(|n| dir.path().join(n));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
        .build();
    write_groups(
        &input,
        props,
        [
            vec![i64::MIN],
            (0..16_384)
                .map(|i| if i % 1000 < 50 { hash(i) } else { i as i64 })
                .collect(),
            [i64::MIN, 12, i64::MAX].repeat(4096),
            (0..8192).map(hash).collect(),
            vec![7; 8192],
        ],
    )?;
    let run = |path: &Path, seed| {
        optimize_integers_with_budget(
            &[&input],
            path,
            options(Mode::Balanced),
            None,
            IntegerBudget {
                seed,
                ..Default::default()
            },
        )
    };
    let report = run(&a, 123)?;
    assert_eq!(report, run(&b, 123)?);
    assert_eq!(fs::read(&a)?, fs::read(&b)?);
    let other = run(&c, 987)?;
    assert_ne!(
        report[&select(1, 0)].estimates,
        other[&select(1, 0)].estimates
    );
    assert_eq!(rows(&input)?, rows(&a)?);
    // The sample misses fixed overhead. The actual comparison must still
    // reject every candidate for the single-value group.
    let tiny = &report[&select(0, 0)];
    assert_eq!(tiny.sampled_values, 1);
    assert!(!tiny.trials.is_empty());
    assert_eq!(tiny.encoding, None);
    assert_eq!(tiny.bytes, tiny.baseline_bytes);
    assert_eq!(
        report[&select(1, 0)].encoding,
        Some(Encoding::DELTA_BINARY_PACKED)
    );
    assert_eq!(
        report[&select(2, 0)].encoding,
        Some(Encoding::RLE_DICTIONARY)
    );
    let noise = &report[&select(3, 0)];
    assert_eq!(noise.skip_reason, Some(SkipReason::NoPredictedGain));
    assert!(noise.trials.is_empty());
    let constant = &report[&select(4, 0)];
    assert_eq!(constant.estimates.len(), 2);
    assert_eq!(constant.trials.len(), 1);
    assert!(constant.estimates[1].estimated_payload_bytes < constant.baseline_bytes);
    assert!(constant.estimates[1].estimated_payload_bytes > constant.trials[0].page_bytes.unwrap());
    for (key, choice) in report {
        assert!(choice.decoded && choice.trials.len() <= 2);
        assert_eq!(
            choice.sampled_values,
            if key.row_group == 0 { 1 } else { 4096 }
        );
        assert_eq!(
            choice.trial_bytes,
            choice
                .trials
                .iter()
                .filter_map(|t| t.page_bytes)
                .sum::<u64>()
                + choice.estimates.iter().map(|e| e.sample_bytes).sum::<u64>()
        );
    }
    Ok(())
}

#[test]
fn byte_budget_is_inclusive_and_discards_partial_winners() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, fast, full] = ["source", "fast", "full"].map(|n| dir.path().join(n));
    fixture(&input, WriterVersion::PARQUET_1_0, Source::PLAIN)?;
    let target = Some(Compression::Snappy);
    let settings = Options {
        compression: target,
        ..options(Mode::Smallest)
    };
    let selected = [select(0, 0)];
    let key = selected[0];
    optimize_integers(
        &[&input],
        &fast,
        Options {
            compression: target,
            ..Options::default()
        },
        None,
    )?;
    let report = optimize_integers(&[&input], &full, settings, Some(&selected))?;
    let choice = &report[&key];
    assert!(choice.trials[0].bytes.unwrap() < choice.baseline_bytes);
    for (i, limit) in [
        0,
        choice.trials[0].page_bytes.unwrap(),
        choice.trial_bytes - 1,
        choice.trial_bytes,
    ]
    .into_iter()
    .enumerate()
    {
        let output = dir.path().join(i.to_string());
        let budget = IntegerBudget {
            max_trial_bytes: Some(limit),
            ..Default::default()
        };
        let actual =
            optimize_integers_with_budget(&[&input], &output, settings, Some(&selected), budget)?;
        let actual = &actual[&key];
        assert!(actual.trial_bytes <= limit);
        if limit == choice.trial_bytes {
            assert_eq!(actual, choice);
            assert_eq!(fs::read(&output)?, fs::read(&full)?);
        } else {
            assert_eq!(actual.skip_reason, Some(SkipReason::TrialByteLimit));
            assert_eq!(actual.decoded, limit > 0);
            assert_eq!(actual.encoding, None);
            assert_eq!(actual.bytes, actual.baseline_bytes);
            assert_eq!(fs::read(&output)?, fs::read(&fast)?);
        }
    }
    Ok(())
}

#[test]
fn exhausted_budget_does_not_suppress_validation_or_enable_fast_trials() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output] = ["source", "out"].map(|n| dir.path().join(n));
    super::fixture(
        &input,
        Codec::GZIP(Default::default()),
        WriterVersion::PARQUET_1_0,
        &[&[1, 1]],
    )?;
    let reader = SerializedFileReader::new(File::open(&input)?)?;
    let (start, len) = reader.metadata().row_group(0).column(4).byte_range();
    let mut bytes = fs::read(&input)?;
    bytes[(start + len - 8) as usize] ^= 1;
    fs::write(&input, &bytes)?;
    for mode in [Mode::Fast, Mode::Balanced, Mode::Smallest] {
        let budget = IntegerBudget {
            max_trial_bytes: Some(0),
            ..Default::default()
        };
        let error = optimize_integers_with_budget(&[&input], &output, options(mode), None, budget)
            .unwrap_err();
        let reason = if mode == Mode::Fast {
            "fast mode"
        } else {
            "GZIP"
        };
        assert!(format!("{error:#}").contains(reason), "{error:#}");
        assert_eq!(fs::read(&input)?, bytes);
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[test]
fn balanced_charges_the_full_dictionary_and_limits_tiny_pages() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output] = ["source", "out"].map(|n| dir.path().join(n));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(1)
        .set_write_batch_size(1)
        .set_statistics_enabled(parquet::file::properties::EnabledStatistics::Chunk)
        .build();
    let groups = [8192, 8193].map(|n| (0..n).map(|i| if i < 2048 { i } else { 0 }).collect());
    write_groups(&input, props, groups)?;
    let src = fs::read(&input)?;
    let (start, mut meta) = footer(&src)?;
    let first = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
    first.statistics.as_mut().unwrap().distinct_count = Some(2048);
    save(&input, src[..start].to_vec(), &meta)?;
    let report = optimize_integers(&[&input], &output, options(Mode::Balanced), None)?;
    // Only a quarter of the sample is distinct. The footer records 2048
    // entries, so the dictionary alone needs 16 KiB before adding IDs.
    let first = &report[&select(0, 0)];
    let dict = first
        .estimates
        .iter()
        .find(|e| e.encoding == Encoding::RLE_DICTIONARY)
        .unwrap();
    assert!(dict.sample_bytes < 16 << 10 && dict.estimated_payload_bytes > 16 << 10);
    let last = &report[&select(1, 0)];
    assert_eq!(last.skip_reason, Some(SkipReason::PageLimit));
    assert!(last.decoded && last.trials.is_empty() && last.trial_bytes == 0);
    assert_eq!(rows(&input)?, rows(&output)?);
    Ok(())
}

#[test]
fn dictionary_overflow_does_not_prevent_a_plain_win() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output] = ["source", "out"].map(|n| dir.path().join(n));
    let schema = parse_message_type("message test { REQUIRED INT64 x; }")?;
    let props = WriterProperties::builder()
        .set_dictionary_page_size_limit(2 << 20)
        .set_dictionary_enabled(true)
        .set_compression(Codec::SNAPPY)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(&input)?, schema.into(), props.into())?;
    let mut group = writer.next_row_group()?;
    let mut col = group.next_column()?.unwrap();
    let values: Vec<_> = (0..131_073).map(hash).collect();
    col.typed::<Int64Type>().write_batch(&values, None, None)?;
    col.close()?;
    group.close()?;
    writer.close()?;
    let report = optimize_integers(&[input], &output, options(Mode::Smallest), None)?;
    let choice = &report[&select(0, 0)];
    assert_eq!(choice.encoding, Some(Encoding::PLAIN));
    assert!(
        choice
            .trials
            .iter()
            .any(|t| t.encoding == Encoding::RLE_DICTIONARY && t.bytes.is_none())
    );
    let reader = SerializedFileReader::new(File::open(output)?)?;
    let group = reader.get_row_group(0)?;
    assert!(
        group
            .metadata()
            .column(0)
            .dictionary_page_offset()
            .is_none()
    );
    let parquet::column::reader::ColumnReader::Int64ColumnReader(mut column) =
        group.get_column_reader(0)?
    else {
        panic!()
    };
    let mut actual = Vec::new();
    column.read_records(values.len(), None, None, &mut actual)?;
    assert_eq!(actual, values);
    Ok(())
}

#[test]
fn selective_recompression_and_fast_mode_keep_their_contracts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, output, fast, merged] =
        ["a", "b", "out", "fast", "merge"].map(|n| dir.path().join(n));
    fixture(&a, WriterVersion::PARQUET_2_0, Source::DELTA_BINARY_PACKED)?;
    fixture(&b, WriterVersion::PARQUET_1_0, Source::BYTE_STREAM_SPLIT)?;
    let inputs = [&a, &b];
    merge(&inputs, &merged)?;
    optimize_integers(&inputs, &fast, Options::default(), None)?;
    assert_eq!(fs::read(fast)?, fs::read(&merged)?);
    let selected = [select(0, 0), select(1, 0), select(3, 1)];
    let options = Options {
        compression: Some(Compression::Zstd),
        limits: Some(TrialLimits {
            max_trials: 1,
            max_values: N as u64,
            max_uncompressed_bytes: 1 << 20,
        }),
        ..options(Mode::Balanced)
    };
    let report = optimize_integers(&inputs, &output, options, Some(&selected))?;
    assert_eq!(report.len(), 3);
    assert!(report.values().all(|c| c.trials.len() == 1));
    assert_eq!(
        report[&select(3, 1)].encoding,
        Some(Encoding::DELTA_BINARY_PACKED)
    );
    assert_eq!(rows(&merged)?, rows(&output)?);
    let reader = SerializedFileReader::new(File::open(output)?)?;
    for group in reader.metadata().row_groups() {
        assert!(
            group
                .columns()
                .iter()
                .all(|c| matches!(c.compression(), Codec::ZSTD(_)))
        );
    }
    Ok(())
}

#[test]
fn invalid_selections_or_corruption_leave_no_partial_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output] = ["source", "out"].map(|n| dir.path().join(n));
    fixture(&input, WriterVersion::PARQUET_2_0, Source::PLAIN)?;
    let src = fs::read(&input)?;
    let settings = options(Mode::Smallest);
    for keys in [
        vec![select(0, 0); 2],
        vec![select(3, 0)],
        vec![select(2, 3)],
    ] {
        assert!(optimize_integers(&[&input], &output, settings, Some(&keys)).is_err());
    }
    assert!(optimize_integers(&[&input], &input, settings, None).is_err());
    assert_eq!(fs::read(&input)?, src);
    let (start, mut meta) = footer(&src)?;
    let last = meta.row_groups[2].columns[2].meta_data.as_mut().unwrap();
    last.statistics.as_mut().unwrap().null_count = Some(1);
    save(&input, src[..start].to_vec(), &meta)?;
    let error = optimize_integers(&[&input], &output, settings, None).unwrap_err();
    assert!(format!("{error:#}").contains("null count"), "{error:#}");
    let remaining = fs::read_dir(dir.path())?
        .map(|e| e.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    assert_eq!(remaining, [input]);
    Ok(())
}

#[test]
fn unreadable_value_streams_cannot_win_by_falling_back_to_copy() -> Result<()> {
    use polars_parquet_format::{PageHeader, thrift::protocol::TCompactInputProtocol};

    let dir = tempfile::tempdir()?;
    let [input, encoded, output] = ["source", "encoded", "out"].map(|n| dir.path().join(n));
    fixture(&input, WriterVersion::PARQUET_2_0, Source::PLAIN)?;
    let settings = options(Mode::Smallest);
    optimize_integers(&[&input], &encoded, settings, None)?;
    let bytes = fs::read(&encoded)?;
    let (_, meta) = footer(&bytes)?;
    for (group, replacement, reason) in [(0, 0, "delta block"), (1, 33, "dictionary width")] {
        let col = meta.row_groups[group].columns[0]
            .meta_data
            .as_ref()
            .unwrap();
        let mut page = &bytes[col.data_page_offset as usize..];
        let header =
            PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut page, 1 << 20))?;
        assert!(header.crc.is_none());
        let mut corrupt = bytes.clone();
        corrupt[bytes.len() - page.len()] = replacement;
        fs::write(&encoded, &corrupt)?;
        let error = optimize_integers(&[&encoded], &output, settings, None).unwrap_err();
        assert!(format!("{error:#}").contains(reason), "{error:#}");
        assert!(!output.exists());
        assert_eq!(fs::read(&encoded)?, corrupt);
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    }
    Ok(())
}

#[test]
fn legacy_writer_tag_forbids_new_dictionaries_even_in_later_inputs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, output] = ["a", "b", "out"].map(|n| dir.path().join(n));
    fixture(&b, WriterVersion::PARQUET_1_0, Source::PLAIN)?;
    let src = fs::read(&b)?;
    let (start, mut footer) = footer(&src)?;
    footer.created_by = Some("parquet-mr version 1.2.8".into());
    let empty = footer.row_groups[2].columns[1].meta_data.as_mut().unwrap();
    empty.statistics = None;
    save(&a, src[..start].to_vec(), &footer)?;
    let settings = options(Mode::Smallest);
    let choices = optimize_integers(&[&a, &b], &output, settings, None)?;
    assert_eq!(
        choices[&select(2, 1)].skip_reason,
        Some(SkipReason::AllNull)
    );
    for choice in choices.values() {
        assert!(
            choice
                .trials
                .iter()
                .all(|t| t.encoding != Encoding::RLE_DICTIONARY || t.bytes.is_none())
        );
    }
    plan(&output, settings)?;
    assert_eq!(rows(&output)?, [rows(&a)?, rows(&b)?].concat());
    Ok(())
}

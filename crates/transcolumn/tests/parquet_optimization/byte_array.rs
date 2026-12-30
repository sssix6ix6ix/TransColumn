use std::{
    fs::{self, File},
    path::Path,
};

use super::{
    integers::hash,
    options,
    rewrite::{area, chunk, footer, locations, rows, save, select},
};
use anyhow::Result;
use parquet::{
    basic::Encoding as Source,
    data_type::{ByteArray, ByteArrayType},
    file::{
        properties::{WriterProperties, WriterVersion},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use transcolumn::parquet_optimization::{
    Decision, Encoding, IntegerBudget, Mode, Operation, Options, Outcome, SkipReason, TrialLimits,
    optimize, optimize_integers, plan,
};

fn fixture(path: &Path, version: WriterVersion, encoding: Source) -> Result<()> {
    let schema = parse_message_type(
        "message test {
            OPTIONAL BYTE_ARRAY word (STRING) = 22;
            OPTIONAL BYTE_ARRAY blob = 33;
            REQUIRED BYTE_ARRAY repeated = 4;
        }",
    )?;
    let props = WriterProperties::builder()
        .set_writer_version(version)
        .set_encoding(encoding)
        .set_dictionary_enabled(false)
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_max_ndv(16)
        .set_write_page_header_statistics(true)
        .set_data_page_row_count_limit(256)
        .set_write_batch_size(256)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    let mut group = writer.next_row_group()?;
    let levels: Vec<_> = (0..5003)
        .map(|i| i16::from(i >= 256 && i % 53 != 0))
        .collect();
    for j in 0..3 {
        let mut col = group.next_column()?.unwrap();
        let values: Vec<_> = (0..levels.len())
            .filter(|&i| j == 2 || levels[i] != 0)
            .map(|i| {
                ByteArray::from(match j {
                    0 if i % 257 == 0 => Vec::new(),
                    0 => format!("商品 🏔/Москва/東京/{i:06}").into_bytes(),
                    1 => hash(i).to_le_bytes()[..i % 9].to_vec(),
                    _ => vec![0, 0xff, 0, (i % 7) as u8],
                })
            })
            .collect();
        col.typed::<ByteArrayType>()
            .write_batch(&values, (j != 2).then_some(&levels), None)?;
        col.close()?;
    }
    group.close()?;
    writer.close()?;
    Ok(())
}

#[test]
fn byte_choices_preserve_pages_indexes_filters_and_raw_metadata() -> Result<()> {
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let dir = tempfile::tempdir()?;
        let [input, output, again, numbers] =
            ["in", "out", "again", "numbers"].map(|p| dir.path().join(p));
        fixture(&input, version, Source::PLAIN)?;
        let settings = options(Mode::Smallest);
        let src = fs::read(&input)?;
        let planned = plan(&input, settings)?;
        let trials = &[
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::RLE_DICTIONARY,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::PLAIN,
        ];
        assert!(
            planned.groups[0]
                .columns
                .iter()
                .all(|c| c.decision == Decision::Compare(trials))
        );
        let report = optimize(
            &[&input],
            &output,
            Operation::Merge,
            settings,
            None,
            Default::default(),
        )?;
        assert_eq!(report.outcome, Outcome::Smaller);
        assert_eq!(fs::read(&input)?, src);
        assert_eq!(rows(&input)?, rows(&output)?);
        let dst = fs::read(&output)?;
        let (_, before) = footer(&src)?;
        let (_, after) = footer(&dst)?;
        assert_eq!(before.schema, after.schema);
        assert_eq!(before.created_by, after.created_by);
        assert_eq!(before.column_orders, after.column_orders);
        for (i, expected) in [
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::RLE_DICTIONARY,
        ]
        .into_iter()
        .enumerate()
        {
            let choice = &report.choices[&select(0, i)];
            assert_eq!(choice.encoding, Some(expected), "{choice:?}");
            assert_eq!(
                choice.trials.iter().map(|t| t.encoding).collect::<Vec<_>>(),
                trials
            );
            assert_eq!(
                choice.trials.iter().filter_map(|t| t.bytes).min(),
                Some(choice.bytes)
            );
            let old = &before.row_groups[0].columns[i];
            let new = &after.row_groups[0].columns[i];
            let a = old.meta_data.as_ref().unwrap();
            let b = new.meta_data.as_ref().unwrap();
            assert_eq!(a.statistics, b.statistics);
            assert_eq!(a.size_statistics, b.size_statistics);
            assert!(b.encodings.contains(&expected));
            assert_eq!(
                area(&src, old.column_index_offset, old.column_index_length),
                area(&dst, new.column_index_offset, new.column_index_length)
            );
            assert_eq!(
                area(&src, a.bloom_filter_offset, a.bloom_filter_length),
                area(&dst, b.bloom_filter_offset, b.bloom_filter_length)
            );
            let first = locations(&src, old)?;
            let last = locations(&dst, new)?;
            assert_eq!(
                first.unencoded_byte_array_data_bytes,
                last.unencoded_byte_array_data_bytes
            );
            assert_eq!(first.page_locations.len(), last.page_locations.len());
            assert!(first.page_locations.len() > 2);
            for (left, right) in first.page_locations.iter().zip(&last.page_locations) {
                assert_eq!(left.first_row_index, right.first_row_index);
            }
        }
        let second = optimize(
            &[&output],
            &again,
            Operation::Merge,
            settings,
            None,
            Default::default(),
        )?;
        assert_eq!(second.outcome, Outcome::NoSavings);
        assert_eq!(fs::read(again)?, dst);
        let untouched = optimize_integers(&[&input], &numbers, settings, None)?;
        assert!(
            untouched
                .values()
                .all(|v| v.skip_reason == Some(SkipReason::UnsupportedType))
        );
    }
    Ok(())
}

#[test]
fn balanced_samples_offsets_and_enforces_trial_budget() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output, limited] = ["in", "out", "limited"].map(|p| dir.path().join(p));
    fixture(
        &input,
        WriterVersion::PARQUET_2_0,
        Source::DELTA_LENGTH_BYTE_ARRAY,
    )?;
    let settings = options(Mode::Balanced);
    let report = optimize(
        &[&input],
        &output,
        Operation::Merge,
        settings,
        None,
        Default::default(),
    )?;
    assert_eq!(rows(&input)?, rows(&output)?);
    for choice in report.choices.values() {
        assert_eq!(choice.sampled_values, 4096);
        assert!(choice.trials.len() <= 2);
    }
    let budget = IntegerBudget {
        max_trial_bytes: Some(1),
        ..Default::default()
    };
    let constrained = optimize(
        &[&input],
        &limited,
        Operation::Merge,
        settings,
        None,
        budget,
    )?;
    assert_eq!(constrained.outcome, Outcome::Budget);
    assert!(
        constrained
            .choices
            .values()
            .all(|c| c.skip_reason == Some(SkipReason::TrialByteLimit))
    );
    Ok(())
}

fn single_column(path: &Path, props: WriterProperties, values: &[ByteArray]) -> Result<()> {
    let schema = parse_message_type("message test { REQUIRED BYTE_ARRAY value; }")?;
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    let mut group = writer.next_row_group()?;
    let mut col = group.next_column()?.unwrap();
    col.typed::<ByteArrayType>()
        .write_batch(values, None, None)?;
    col.close()?;
    group.close()?;
    writer.close()?;
    Ok(())
}

#[test]
fn dictionary_limit_counts_lengths_and_expanded_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let settings = options(Mode::Smallest);
    for extra in 0..=1 {
        let input = dir.path().join(format!("input{extra}"));
        let output = dir.path().join(format!("output{extra}"));
        let values = vec![
            ByteArray::from(vec![0xff; (1 << 19) - 4]),
            ByteArray::from(vec![0xfe; (1 << 19) - 4 + extra]),
        ];
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build();
        single_column(&input, props, &values)?;
        let report = optimize(
            &[&input],
            &output,
            Operation::Merge,
            settings,
            None,
            Default::default(),
        )?;
        let choice = &report.choices[&select(0, 0)];
        let dict = choice
            .trials
            .iter()
            .find(|t| t.encoding == Encoding::RLE_DICTIONARY)
            .unwrap();
        assert_eq!(dict.bytes.is_some(), extra == 0);
        assert_eq!(choice.trials.len(), 4);
        assert_eq!(rows(&output)?, rows(&input)?);
    }

    for dictionary in [true, false] {
        let input = dir.path().join(format!("encoded{dictionary}"));
        let output = dir.path().join(format!("limited{dictionary}"));
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dictionary)
            .set_encoding(Source::DELTA_BYTE_ARRAY)
            .build();
        single_column(
            &input,
            props,
            &vec![ByteArray::from(vec![0x80; 4096]); 1024],
        )?;
        let limits = TrialLimits {
            max_trials: 4,
            max_values: 1024,
            max_uncompressed_bytes: 64 << 10,
        };
        let opts = Options {
            limits: Some(limits),
            ..settings
        };
        let report = optimize(
            &[&input],
            &output,
            Operation::Merge,
            opts,
            None,
            Default::default(),
        )?;
        assert_eq!(report.outcome, Outcome::Budget);
        let choice = &report.choices[&select(0, 0)];
        assert!(choice.decoded && choice.trials.is_empty());
        assert_eq!(choice.skip_reason, Some(SkipReason::ByteLimit));
        let src = fs::read(input)?;
        let dst = fs::read(output)?;
        assert_eq!(
            chunk(&src, &footer(&src)?.1.row_groups[0].columns[0]),
            chunk(&dst, &footer(&dst)?.1.row_groups[0].columns[0])
        );
    }
    Ok(())
}

#[test]
fn legacy_writers_exclude_prefix_trials_and_keep_legacy_prefix_pages() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [plain, delta, first, output] =
        ["plain", "delta", "first", "out"].map(|p| dir.path().join(p));
    let settings = options(Mode::Smallest);
    for (path, source) in [(&plain, Source::PLAIN), (&delta, Source::DELTA_BYTE_ARRAY)] {
        fixture(path, WriterVersion::PARQUET_1_0, source)?;
        let src = fs::read(path)?;
        let (start, mut meta) = footer(&src)?;
        meta.created_by = Some("parquet-mr version 1.7.0".into());
        save(path, src[..start].to_vec(), &meta)?;
    }
    let report = optimize(
        &[&plain],
        &first,
        Operation::Merge,
        settings,
        None,
        Default::default(),
    )?;
    assert!(report.choices.values().all(|c| {
        c.trials
            .iter()
            .all(|t| t.encoding != Encoding::DELTA_BYTE_ARRAY)
    }));
    assert_eq!(rows(&plain)?, rows(&first)?);
    let report = optimize(
        &[&delta],
        &output,
        Operation::Merge,
        settings,
        None,
        Default::default(),
    )?;
    assert!(
        report
            .choices
            .values()
            .all(|c| !c.decoded && c.skip_reason == Some(SkipReason::IncompatibleWriter))
    );
    assert_eq!(report.outcome, Outcome::NoSavings);
    Ok(())
}

#[test]
fn invalid_lengths_and_prefixes_abort_publication() -> Result<()> {
    use polars_parquet_format::{PageHeader, thrift::protocol::TCompactInputProtocol};
    let dir = tempfile::tempdir()?;
    let [input, output] = ["in", "out"].map(|p| dir.path().join(p));
    for encoding in [
        Source::PLAIN,
        Source::DELTA_LENGTH_BYTE_ARRAY,
        Source::DELTA_BYTE_ARRAY,
    ] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_encoding(encoding)
            .build();
        let values = [
            ByteArray::from(vec![0, 0xff]),
            ByteArray::from(vec![0, 0x80]),
        ];
        single_column(&input, props, &values)?;
        let mut bytes = fs::read(&input)?;
        let (_, meta) = footer(&bytes)?;
        let col = meta.row_groups[0].columns[0].meta_data.as_ref().unwrap();
        let mut body = &bytes[col.data_page_offset as usize..];
        let header =
            PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut body, 1 << 20))?;
        assert!(header.crc.is_none());
        let start = bytes.len() - body.len();
        if encoding == Source::PLAIN {
            bytes[start..start + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        } else {
            assert_eq!(&body[..4], &[128, 1, 4, 2]);
            // First prefix = 1 (must be 0), or first suffix length = -1.
            bytes[start + 4] = if encoding == Source::DELTA_BYTE_ARRAY {
                2
            } else {
                1
            };
        }
        fs::write(&input, &bytes)?;
        assert!(
            optimize(
                &[&input],
                &output,
                Operation::Merge,
                options(Mode::Smallest),
                None,
                Default::default()
            )
            .is_err()
        );
        assert!(!output.exists());
        assert_eq!(fs::read(&input)?, bytes);
    }
    Ok(())
}
#[test]
fn arrow_empty_suffix_size_hint_is_recognized_exactly() -> Result<()> {
    use polars_parquet_format::thrift::protocol::TCompactOutputProtocol;
    let dir = tempfile::tempdir()?;
    let [input, output, bad] = ["in", "out", "bad"].map(|p| dir.path().join(p));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_created_by("parquet-cpp-arrow version 27.0.0".into())
        .set_encoding(Source::DELTA_BYTE_ARRAY)
        .build();
    let values = [
        ByteArray::from(vec![255, 0, 1]),
        ByteArray::from(vec![255, 0]),
    ];
    single_column(&input, props, &values)?;
    let src = fs::read(&input)?;
    let (start, mut meta) = footer(&src)?;
    for reported in [3, 4] {
        let col = &mut meta.row_groups[0].columns[0];
        let mut index = locations(&src, col)?;
        assert_eq!(index.unencoded_byte_array_data_bytes, Some(vec![5]));
        index.unencoded_byte_array_data_bytes = Some(vec![reported]);
        let mut data = src[..start].to_vec();
        let pos = col.offset_index_offset.unwrap() as usize;
        let written =
            index.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut &mut data[pos..]))?;
        assert_eq!(written, col.offset_index_length.unwrap() as usize);
        col.meta_data
            .as_mut()
            .unwrap()
            .size_statistics
            .as_mut()
            .unwrap()
            .unencoded_byte_array_data_bytes = Some(reported);
        save(&input, data, &meta)?;
        let result = optimize(
            &[&input],
            if reported == 3 { &output } else { &bad },
            Operation::Merge,
            options(Mode::Smallest),
            None,
            Default::default(),
        );
        if reported == 3 {
            let report = result?;
            let choice = &report.choices[&select(0, 0)];
            assert_eq!(choice.skip_reason, Some(SkipReason::IncompatibleWriter));
            assert!(choice.decoded);
            assert_eq!(rows(&output)?, rows(&input)?);
        } else {
            assert!(format!("{:#}", result.unwrap_err()).contains("BYTE_ARRAY size"));
            assert!(!bad.exists());
        }
    }
    Ok(())
}

#[test]
fn destination_writer_limits_prefix_trials_for_later_groups() -> Result<()> {
    use parquet::file::properties::EnabledStatistics;
    let dir = tempfile::tempdir()?;
    let [old, modern, output] = ["old", "modern", "out"].map(|p| dir.path().join(p));
    let values: Vec<_> = (0..1024)
        .map(|i| ByteArray::from(format!("common prefix/{i}").into_bytes()))
        .collect();
    for (path, tag) in [
        (&old, "parquet-mr version 1.7.0"),
        (&modern, "parquet-rs version 60.3.0"),
    ] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::None)
            .set_created_by(tag.into())
            .build();
        single_column(path, props, &values)?;
    }
    let settings = options(Mode::Smallest);
    assert!(
        matches!(plan(&modern, settings)?.groups[0].columns[0].decision,
        Decision::Compare(encodings) if encodings.contains(&Encoding::DELTA_BYTE_ARRAY))
    );
    let report = optimize(
        &[&old, &modern],
        &output,
        Operation::Merge,
        settings,
        None,
        Default::default(),
    )?;
    let second = &report.choices[&select(1, 0)];
    assert_eq!(second.trials.len(), 3);
    assert!(
        !second
            .trials
            .iter()
            .any(|t| t.encoding == Encoding::DELTA_BYTE_ARRAY)
    );
    assert_eq!(rows(&output)?, [rows(&old)?, rows(&modern)?].concat());
    Ok(())
}

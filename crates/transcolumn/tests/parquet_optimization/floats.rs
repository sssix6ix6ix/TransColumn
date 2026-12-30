use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::Result;
use parquet::{
    basic::Encoding as Source,
    data_type::{DoubleType, FloatType},
    file::{
        properties::{WriterProperties, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    record::RowAccessor,
    schema::parser::parse_message_type,
};
use transcolumn::{
    Compression,
    parquet_optimization::{
        Decision, Encoding, Mode, Operation, Options, Outcome, Report, SkipReason, optimize,
        optimize_integers, plan,
    },
};

use super::{integers::hash, options, rewrite::rows};

type Bits = Option<(u32, u64)>;

fn regular() -> Vec<Bits> {
    // Include an all-NULL page, different NaN payloads and signed zeroes.
    let mut data: Vec<_> = (0..12_301)
        .map(|i| {
            let n = i % 10_007 - 5003;
            (i >= 2048 && i % 17 != 0)
                .then_some(((n as f32 / 100.).to_bits(), (n as f64 / 100.).to_bits()))
        })
        .collect();
    data[2048..2056].copy_from_slice(&[
        Some((0, 0)),
        Some(((-0.0_f32).to_bits(), (-0.0_f64).to_bits())),
        Some((f32::INFINITY.to_bits(), f64::INFINITY.to_bits())),
        Some((f32::NEG_INFINITY.to_bits(), f64::NEG_INFINITY.to_bits())),
        Some((1, 1)),
        Some((0x8000_0001, 0x8000_0000_0000_0001)),
        Some((0x7fc0_0042, 0x7ff8_0000_0000_0042)),
        Some((0xff80_0055, 0xfff0_0000_0000_0055)),
    ]);
    data
}

fn noise(i: usize) -> Bits {
    Some((hash(i) as u32, hash(i) as u64))
}

fn fixture(
    path: &Path,
    data: &[Bits],
    version: WriterVersion,
    encoding: Source,
    dictionary: bool,
) -> Result<()> {
    let schema =
        parse_message_type("message test { OPTIONAL FLOAT x = 10; OPTIONAL DOUBLE y = 20; }")?;
    let props = WriterProperties::builder()
        .set_writer_version(version)
        .set_encoding(encoding)
        .set_dictionary_enabled(dictionary)
        .set_data_page_row_count_limit(2048)
        .set_write_batch_size(2048)
        .set_write_page_header_statistics(true)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    let levels: Vec<_> = data.iter().map(|v| i16::from(v.is_some())).collect();
    let mut group = writer.next_row_group()?;
    let mut col = group.next_column()?.unwrap();
    let x: Vec<_> = data.iter().flatten().map(|v| f32::from_bits(v.0)).collect();
    col.typed::<FloatType>()
        .write_batch(&x, Some(&levels), None)?;
    col.close()?;
    let mut col = group.next_column()?.unwrap();
    let y: Vec<_> = data.iter().flatten().map(|v| f64::from_bits(v.1)).collect();
    col.typed::<DoubleType>()
        .write_batch(&y, Some(&levels), None)?;
    col.close()?;
    group.close()?;
    writer.close()?;
    Ok(())
}

fn check_bits(path: &Path, expected: &[Bits]) -> Result<()> {
    let actual = rows(path)?;
    assert_eq!(actual.len(), expected.len());
    for (i, (row, bits)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(row.is_null(0)?, bits.is_none(), "FLOAT mask at {i}");
        assert_eq!(row.is_null(1)?, bits.is_none(), "DOUBLE mask at {i}");
        if let Some((x, y)) = bits {
            assert_eq!(row.get_float(0)?.to_bits(), *x, "FLOAT at {i}");
            assert_eq!(row.get_double(1)?.to_bits(), *y, "DOUBLE at {i}");
        }
    }
    Ok(())
}

#[test]
fn float_trials_keep_ieee_bits_masks_and_page_boundaries() -> Result<()> {
    let data = regular();
    let candidates = &[Encoding::BYTE_STREAM_SPLIT, Encoding::PLAIN];
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("in");
        fixture(&input, &data, version, Source::PLAIN, false)?;
        let src = fs::read(&input)?;
        let before = SerializedFileReader::new(File::open(&input)?)?;
        for (codec, mode) in [
            (Compression::Snappy, Mode::Smallest),
            (Compression::Zstd, Mode::Smallest),
            (Compression::Snappy, Mode::Balanced),
        ] {
            let output = dir.path().join(format!("{codec:?}-{mode:?}"));
            let opts = Options {
                compression: Some(codec),
                ..options(mode)
            };
            let initial = plan(&input, opts)?;
            let report = optimize(
                &[&input],
                &output,
                Operation::Convert,
                opts,
                None,
                Default::default(),
            )?;
            assert_eq!(report.outcome, Outcome::Smaller, "{report:?}");
            assert_eq!(report.written_bytes, fs::metadata(&output)?.len());
            assert!(report.written_bytes < report.baseline_bytes);
            check_bits(&output, &data)?;
            let after = SerializedFileReader::new(File::open(&output)?)?;
            let written = plan(&output, opts)?;
            assert_eq!(initial.fields, written.fields);
            assert_eq!(report.choices.len(), 2);
            for (key, choice) in report.choices {
                let column = key.column;
                let original = &initial.groups[0].columns[column];
                let result = &written.groups[0].columns[column];
                assert_eq!(original.decision, Decision::Compare(candidates));
                assert_eq!(original.statistics, result.statistics);
                assert_eq!(original.target_codec, result.source_codec);
                assert_eq!(original.alp_exclusion, choice.alp_exclusion);
                assert!(choice.alp_exclusion.unwrap().contains("reader profile"));
                assert_eq!(
                    choice.encoding,
                    Some(Encoding::BYTE_STREAM_SPLIT),
                    "{choice:?}"
                );
                assert_eq!(
                    choice.trials.iter().filter_map(|t| t.bytes).min(),
                    Some(choice.bytes)
                );
                if mode == Mode::Smallest {
                    assert_eq!(
                        choice.trials.iter().map(|t| t.encoding).collect::<Vec<_>>(),
                        candidates
                    );
                    assert!(choice.trials.iter().all(|t| t.page_bytes.is_some()));
                } else {
                    assert_eq!(choice.sampled_values, 4096);
                    assert_eq!(choice.estimates.len(), 2);
                }
                let mut left = before.get_row_group(0)?.get_column_page_reader(column)?;
                let mut right = after.get_row_group(0)?.get_column_page_reader(column)?;
                while let Some(page) = left.get_next_page()? {
                    let new = right.get_next_page()?.unwrap();
                    assert_eq!(new.encoding(), Source::BYTE_STREAM_SPLIT);
                    assert_eq!(page.page_type(), new.page_type());
                    assert_eq!(page.num_values(), new.num_values());
                }
                assert!(right.get_next_page()?.is_none());
            }
        }
        assert_eq!(src, fs::read(input)?);
    }
    Ok(())
}

fn smallest(input: &Path, output: &Path, compression: Compression) -> Result<Report> {
    let opts = Options {
        compression: Some(compression),
        ..options(Mode::Smallest)
    };
    optimize(
        &[input],
        output,
        Operation::Convert,
        opts,
        None,
        Default::default(),
    )
}

#[test]
fn plain_can_beat_split_and_dictionary_inputs() -> Result<()> {
    // Adjacent repeated random words are easier for Snappy to match in PLAIN.
    let data: Vec<_> = (0..8195).map(|i| noise(i - i / 3)).collect();
    for (encoding, dictionary) in [(Source::BYTE_STREAM_SPLIT, false), (Source::PLAIN, true)] {
        let dir = tempfile::tempdir()?;
        let [input, output] = ["in", "out"].map(|n| dir.path().join(n));
        fixture(
            &input,
            &data,
            WriterVersion::PARQUET_2_0,
            encoding,
            dictionary,
        )?;
        let report = smallest(&input, &output, Compression::Snappy)?;
        assert_eq!(report.outcome, Outcome::Smaller, "{report:?}");
        for choice in report.choices.values() {
            assert_eq!(choice.encoding, Some(Encoding::PLAIN), "{choice:?}");
        }
        check_bits(&output, &data)?;
    }
    Ok(())
}

#[test]
fn incompressible_floats_fall_back_to_fast_and_integer_only_never_decodes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("in");
    let data: Vec<_> = (0..8195).map(noise).collect();
    fixture(
        &input,
        &data,
        WriterVersion::PARQUET_1_0,
        Source::PLAIN,
        false,
    )?;
    let numbers = dir.path().join("numbers");
    let choices = optimize_integers(&[&input], &numbers, options(Mode::Smallest), None)?;
    assert!(
        choices
            .values()
            .all(|c| !c.decoded && c.skip_reason == Some(SkipReason::UnsupportedType))
    );
    for compression in [Compression::Snappy, Compression::Zstd] {
        let fast = dir.path().join(format!("{compression:?}-fast"));
        let output = dir.path().join(format!("{compression:?}-trial"));
        super::convert(&input, &fast, compression)?;
        let report = smallest(&input, &output, compression)?;
        assert_eq!(report.outcome, Outcome::NoSavings, "{report:?}");
        assert_eq!(report.written_bytes, report.baseline_bytes);
        assert_eq!(fs::read(&output)?, fs::read(fast)?);
        for choice in report.choices.values() {
            assert_eq!(choice.encoding, None);
            assert_eq!(choice.trials.len(), 2);
            assert!(choice.alp_exclusion.is_some());
        }
        check_bits(&output, &data)?;
    }
    Ok(())
}

#[test]
fn existing_alp_pages_stay_on_the_baseline() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, output] = ["in", "out"].map(|n| dir.path().join(n));
    let data: Vec<_> = (0..2049)
        .map(|n| Some(((n as f32 / 4.).to_bits(), (n as f64 / 4.).to_bits())))
        .collect();
    fixture(
        &input,
        &data,
        WriterVersion::PARQUET_2_0,
        Source::ALP,
        false,
    )?;
    let opts = options(Mode::Smallest);
    let planned = plan(&input, opts)?;
    for column in &planned.groups[0].columns {
        assert_eq!(
            column.decision,
            Decision::BaselineOnly(SkipReason::UnsupportedEncoding)
        );
        assert!(column.alp_exclusion.is_some());
    }
    let report = optimize(
        &[&input],
        &output,
        Operation::Merge,
        opts,
        None,
        Default::default(),
    )?;
    assert_eq!(report.outcome, Outcome::NoSavings);
    assert!(
        report
            .choices
            .values()
            .all(|c| !c.decoded && c.trials.is_empty() && c.alp_exclusion.is_some())
    );
    check_bits(&output, &data)
}

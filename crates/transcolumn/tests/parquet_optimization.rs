use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::Result;
use parquet::{
    basic::Compression as Codec,
    data_type::{DoubleType, Int32Type, Int64Type},
    file::{
        properties::{EnabledStatistics, WriterProperties, WriterVersion},
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use transcolumn::{
    Compression, convert, merge,
    parquet_optimization::{
        Baseline, CompressionCodec, Decision, Encoding, LogicalType, Mode, Options, SkipReason,
        TimeUnit, TrialLimits, plan,
    },
};

fn fixture(path: &Path, codec: Codec, version: WriterVersion, groups: &[&[i16]]) -> Result<()> {
    let schema = parse_message_type(
        "message test {
            OPTIONAL INT32 id;
            REQUIRED INT64 event (TIMESTAMP(NANOS,false));
            REQUIRED INT32 amount (DECIMAL(9,2));
            REQUIRED group nested { REQUIRED INT32 id; }
            REQUIRED DOUBLE value;
        }",
    )?;
    let props = WriterProperties::builder()
        .set_writer_version(version)
        .set_dictionary_enabled(version == WriterVersion::PARQUET_2_0)
        .set_compression(codec)
        .set_column_statistics_enabled("event".into(), EnabledStatistics::None)
        .set_data_page_row_count_limit(2)
        .set_write_batch_size(2)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for &levels in groups {
        let mut group = writer.next_row_group()?;
        let n = levels.len();
        let values = vec![0; levels.iter().filter(|&&level| level == 1).count()];
        let mut col = group.next_column()?.unwrap();
        if n > 0 {
            col.typed::<Int32Type>()
                .write_batch(&values, Some(levels), None)?;
        }
        col.close()?;
        let mut col = group.next_column()?.unwrap();
        if n > 0 {
            col.typed::<Int64Type>()
                .write_batch(&vec![i64::MAX; n], None, None)?;
        }
        col.close()?;
        for _ in 0..2 {
            let mut col = group.next_column()?.unwrap();
            if n > 0 {
                col.typed::<Int32Type>()
                    .write_batch(&vec![123; n], None, None)?;
            }
            col.close()?;
        }
        let mut col = group.next_column()?.unwrap();
        if n > 0 {
            col.typed::<DoubleType>()
                .write_batch(&vec![-0.0; n], None, None)?;
        }
        col.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

fn options(mode: Mode) -> Options {
    Options {
        mode,
        ..Default::default()
    }
}

#[test]
fn fast_matches_the_existing_copy_and_recompression_paths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, input, output] = ["a", "b", "in", "out"].map(|name| dir.path().join(name));
    fixture(&a, Codec::SNAPPY, WriterVersion::PARQUET_1_0, &[&[1, 0, 1]])?;
    fixture(
        &b,
        Codec::UNCOMPRESSED,
        WriterVersion::PARQUET_2_0,
        &[&[1, 1, 1]],
    )?;
    merge(&[a, b], &input)?;
    let original = fs::read(&input)?;
    let default = plan(&input, Options::default())?;
    assert_eq!(default, plan(&input, options(Mode::Fast))?);
    assert!(default.limits.is_none());
    for column in default.groups.iter().flat_map(|group| &group.columns) {
        assert_eq!(column.baseline, Baseline::Copy);
        assert_eq!(column.source_codec, column.target_codec);
        assert_eq!(column.decision, Decision::BaselineOnly(SkipReason::Fast));
    }
    let fast = plan(
        &input,
        Options {
            compression: Some(Compression::Snappy),
            ..options(Mode::Fast)
        },
    )?;
    assert_eq!(fast.groups.len(), 2);
    convert(&input, &output, Compression::Snappy)?;
    let source = SerializedFileReader::new(File::open(&input)?)?;
    let dest = SerializedFileReader::new(File::open(&output)?)?;
    let written = fs::read(&output)?;
    for (i, group) in fast.groups.iter().enumerate() {
        let before = source.get_row_group(i)?;
        let after = dest.get_row_group(i)?;
        for (j, column) in group.columns.iter().enumerate() {
            assert_eq!(column.target_codec, CompressionCodec::SNAPPY);
            assert_eq!(after.metadata().column(j).compression(), Codec::SNAPPY);
            if i == 0 {
                assert_eq!(column.baseline, Baseline::Copy);
                let (start, len) = before.metadata().column(j).byte_range();
                let (end, written_len) = after.metadata().column(j).byte_range();
                assert_eq!(
                    &original[start as usize..(start + len) as usize],
                    &written[end as usize..(end + written_len) as usize]
                );
            } else {
                assert_eq!(column.baseline, Baseline::Recompress);
                let mut left = before.get_column_page_reader(j)?;
                let mut right = after.get_column_page_reader(j)?;
                while let Some(page) = left.get_next_page()? {
                    let other = right.get_next_page()?.unwrap();
                    assert_eq!(page.page_type(), other.page_type());
                    assert_eq!(page.encoding(), other.encoding());
                    assert_eq!(page.num_values(), other.num_values());
                    assert_eq!(page.buffer(), other.buffer());
                }
                assert!(right.get_next_page()?.is_none());
            }
        }
    }
    assert_eq!(original, fs::read(input)?);
    Ok(())
}

#[test]
fn decisions_use_each_chunks_type_and_optional_statistics() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source");
    fixture(
        &input,
        Codec::SNAPPY,
        WriterVersion::PARQUET_2_0,
        &[&[1, 1], &[0, 0], &[0, 1, 1]],
    )?;
    let original = fs::read(&input)?;
    for mode in [Mode::Balanced, Mode::Smallest] {
        let result = plan(
            &input,
            Options {
                compression: Some(Compression::Zstd),
                ..options(mode)
            },
        )?;
        let n = if mode == Mode::Balanced { 2 } else { 4 };
        assert_eq!(result.limits.unwrap().max_trials, n);
        let encodings = &[
            Encoding::DELTA_BINARY_PACKED,
            Encoding::RLE_DICTIONARY,
            Encoding::PLAIN,
        ][..n.min(3)];
        assert!(
            matches!(&result.fields[1].logical_type, Some(LogicalType::Timestamp(t)) if !t.is_adjusted_to_u_t_c && matches!(t.unit, TimeUnit::NANOS(_)))
        );
        let first = &result.groups[0].columns;
        let stats = first[0].statistics.as_ref().unwrap();
        assert_eq!(stats.null_count, Some(0));
        assert_eq!(stats.min_value.as_deref(), Some(&[0u8; 4][..]));
        assert_eq!(first[1].statistics, None);
        assert_eq!(first[0].decision, Decision::Compare(encodings));
        assert_eq!(first[1].decision, Decision::Compare(encodings));
        assert_eq!(
            first[2].decision,
            Decision::BaselineOnly(SkipReason::UnsupportedType)
        );
        assert_eq!(first[3].path, ["nested", "id"]);
        assert_eq!(
            first[3].decision,
            Decision::BaselineOnly(SkipReason::NestedOrRepeated)
        );
        assert_eq!(
            first[4].decision,
            Decision::Compare(&[Encoding::BYTE_STREAM_SPLIT, Encoding::PLAIN])
        );
        assert!(first[..4].iter().all(|c| c.alp_exclusion.is_none()));
        assert!(first[4].alp_exclusion.is_some());
        assert_eq!(
            result.groups[1].columns[0].decision,
            Decision::BaselineOnly(SkipReason::AllNull)
        );
        assert_eq!(
            result.groups[2].columns[0].decision,
            Decision::Compare(encodings)
        );
        for column in result.groups.iter().flat_map(|group| &group.columns) {
            assert_eq!(column.baseline, Baseline::Recompress);
            assert_eq!(column.target_codec, CompressionCodec::ZSTD);
        }
    }
    assert_eq!(original, fs::read(&input)?);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn empty_inputs_and_exact_trial_limits_are_explicit() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    fixture(&input, Codec::SNAPPY, WriterVersion::PARQUET_1_0, &[])?;
    let empty = plan(&input, options(Mode::Smallest))?;
    assert_eq!(empty.fields.len(), 5);
    assert!(empty.groups.is_empty());
    fixture(
        &input,
        Codec::SNAPPY,
        WriterVersion::PARQUET_1_0,
        &[&[], &[1, 1], &[1, 0, 1]],
    )?;
    let limits = TrialLimits {
        max_trials: 1,
        max_values: 2,
        max_uncompressed_bytes: u64::MAX,
    };
    let mut request = Options {
        limits: Some(limits),
        ..options(Mode::Smallest)
    };
    let result = plan(&input, request)?;
    assert_eq!(result.groups[0].rows, 0);
    assert!(
        result.groups[0]
            .columns
            .iter()
            .all(|c| c.decision == Decision::BaselineOnly(SkipReason::EmptyChunk))
    );
    let chunk = &result.groups[1].columns[0];
    assert_eq!(
        chunk.decision,
        Decision::Compare(&[Encoding::DELTA_BINARY_PACKED])
    );
    assert_eq!(
        result.groups[2].columns[0].decision,
        Decision::BaselineOnly(SkipReason::ValueLimit)
    );
    for (difference, expected) in [
        (0, chunk.decision),
        (1, Decision::BaselineOnly(SkipReason::ByteLimit)),
    ] {
        request.limits = Some(TrialLimits {
            max_uncompressed_bytes: chunk.uncompressed_bytes as u64 - difference,
            ..limits
        });
        assert_eq!(
            plan(&input, request)?.groups[1].columns[0].decision,
            expected
        );
    }
    for (mode, invalid) in [
        (Mode::Fast, limits),
        (
            Mode::Balanced,
            TrialLimits {
                max_trials: 0,
                ..limits
            },
        ),
        (
            Mode::Smallest,
            TrialLimits {
                max_values: 0,
                ..limits
            },
        ),
        (
            Mode::Smallest,
            TrialLimits {
                max_uncompressed_bytes: 0,
                ..limits
            },
        ),
    ] {
        let error = plan(
            &input,
            Options {
                limits: Some(invalid),
                ..options(mode)
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("trial"), "{error:#}");
    }
    Ok(())
}

#[test]
fn corruption_never_selects_fallback_even_in_an_unsupported_column() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input");
    let gzip = Codec::GZIP(Default::default());
    fixture(
        &input,
        gzip,
        WriterVersion::PARQUET_1_0,
        &[&[1, 1], &[1, 0, 1]],
    )?;
    let mut bytes = fs::read(&input)?;
    let reader = SerializedFileReader::new(File::open(&input)?)?;
    for j in [0, 2, 4] {
        let (start, len) = reader.metadata().row_group(1).column(j).byte_range();
        let crc = (start + len - 8) as usize;
        bytes[crc] ^= 1;
        fs::write(&input, &bytes)?;
        // An exact fast copy deliberately does not inflate GZIP.
        assert_eq!(
            plan(&input, Options::default())?.groups[1].columns[j].baseline,
            Baseline::Copy
        );
        for request in [
            Options {
                compression: Some(Compression::Snappy),
                ..options(Mode::Fast)
            },
            options(Mode::Balanced),
            Options {
                limits: Some(TrialLimits {
                    max_trials: 1,
                    max_values: 1,
                    max_uncompressed_bytes: 1,
                }),
                ..options(Mode::Smallest)
            },
        ] {
            let error = format!("{:#}", plan(&input, request).unwrap_err());
            assert!(
                error.contains(&format!("row group 1, column {j}")),
                "{error}"
            );
            assert!(error.contains("GZIP"), "{error}");
        }
        assert_eq!(fs::read(&input)?, bytes);
        bytes[crc] ^= 1;
    }
    for invalid in [&[][..], &bytes[..bytes.len() - 1], b"VTXF"] {
        fs::write(&input, invalid)?;
        for mode in [Mode::Fast, Mode::Balanced, Mode::Smallest] {
            assert!(plan(&input, options(mode)).is_err());
        }
    }
    assert!(plan(dir.path().join("missing"), options(Mode::Balanced)).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn partial_statistics_and_corrupt_footer_metadata_are_distinct() -> Result<()> {
    use polars_parquet_format::{
        FileMetaData,
        thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
    };

    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source");
    // The generated Thrift reader used to edit this footer predates the
    // IEEE754 column order used by the mixed fixture's DOUBLE field.
    let schema = parse_message_type("message test { REQUIRED INT32 id; }")?;
    let mut writer =
        SerializedFileWriter::new(File::create(&input)?, schema.into(), Default::default())?;
    for n in [1, 2] {
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        column.typed::<Int32Type>().write_batch(&[n], None, None)?;
        column.close()?;
        group.close()?;
    }
    writer.close()?;
    let original = fs::read(&input)?;
    let trailer = original.len() - 8;
    let size = u32::from_le_bytes(original[trailer..trailer + 4].try_into()?) as usize;
    let start = trailer - size;
    let mut footer = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
        &original[start..trailer],
        1 << 20,
    ))?;
    let save = |metadata: &FileMetaData| -> Result<()> {
        let mut bytes = original[..start].to_vec();
        metadata.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
        bytes.extend(u32::try_from(bytes.len() - start)?.to_le_bytes());
        bytes.extend(b"PAR1");
        fs::write(&input, bytes)?;
        Ok(())
    };
    let id = &mut footer.row_groups[0].columns[0];
    id.meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .null_count = None;
    save(&footer)?;
    let result = plan(&input, options(Mode::Balanced))?;
    let stats = result.groups[0].columns[0].statistics.as_ref().unwrap();
    assert_eq!(stats.null_count, None);
    assert!(stats.max_value.is_some());
    assert_eq!(
        result.groups[1].columns[0]
            .statistics
            .as_ref()
            .unwrap()
            .null_count,
        Some(0)
    );

    let mut invalid = footer.clone();
    invalid.row_groups[1].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .null_count = Some(-1);
    save(&invalid)?;
    let error = plan(&input, options(Mode::Smallest)).unwrap_err();
    assert!(format!("{error:#}").contains("statistics count"));

    footer.row_groups[1].columns[0] = footer.row_groups[0].columns[0].clone();
    save(&footer)?;
    for mode in [Mode::Fast, Mode::Balanced, Mode::Smallest] {
        let error = plan(&input, options(mode)).unwrap_err();
        assert!(format!("{error:#}").contains("overlapping column chunks"));
    }
    Ok(())
}

#[path = "parquet_optimization/rewrite.rs"]
mod rewrite;

#[path = "parquet_optimization/integers.rs"]
mod integers;

#[path = "parquet_optimization/operation.rs"]
mod operation;

#[path = "parquet_optimization/byte_array.rs"]
mod byte_array;

#[path = "parquet_optimization/floats.rs"]
mod floats;

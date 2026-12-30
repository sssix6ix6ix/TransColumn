use std::{fs, path::Path};

use anyhow::Result;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use transcolumn::{
    Compression, compact, convert, merge,
    parquet_optimization::{
        IntegerBudget, Mode, Operation, Options, Outcome, SkipReason, optimize, plan,
    },
};

use super::{
    integers::{hash, write_groups},
    options,
    rewrite::{footer, rows, save, select},
};

fn plain() -> WriterProperties {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build()
}

#[test]
fn tiny_convert_ties_and_exhausted_trials_keep_the_requested_codec() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (i, values) in [vec![i64::MIN], (0..4096).collect()]
        .into_iter()
        .enumerate()
    {
        let [input, fast, output] =
            ["in", "fast", "out"].map(|s| dir.path().join(format!("{s}{i}")));
        write_groups(&input, plain(), [values])?;
        convert(&input, &fast, Compression::Snappy)?;
        let settings = Options {
            compression: Some(Compression::Snappy),
            ..options(Mode::Smallest)
        };
        let report = optimize(
            &[&input],
            &output,
            Operation::Convert,
            settings,
            None,
            IntegerBudget {
                max_trial_bytes: (i == 1).then_some(0),
                ..Default::default()
            },
        )?;
        assert_eq!(report.outcome, [Outcome::NoSavings, Outcome::Budget][i]);
        assert_eq!(report.baseline_bytes, fast.metadata()?.len());
        assert_eq!(report.candidate_bytes, Some(report.baseline_bytes));
        assert_eq!(report.written_bytes, report.baseline_bytes);
        assert_eq!(report.written_parts, 1);
        assert_eq!(fs::read(&fast)?, fs::read(&output)?);
        assert_eq!(rows(&output)?, rows(&input)?);
        assert_eq!(report.choices[&select(0, 0)].encoding, None);
    }
    Ok(())
}

#[test]
fn smaller_pages_lose_to_fast_when_derived_indexes_increase_total_size() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [a, b, fast, output] = ["a", "b", "fast", "out"].map(|s| dir.path().join(s));
    let indexed = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(1)
        .set_write_batch_size(1)
        .build();
    let unindexed = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .build();
    write_groups(&a, indexed, [(0..128).collect()])?;
    write_groups(&b, unindexed, [(128..144).collect()])?;
    // Fast drops incomplete indexes. The candidate derives the missing
    // offsets, keeping the first group's 128-entry page indexes too.
    let inputs = [&a, &b];
    merge(&inputs, &fast)?;
    let key = select(1, 0);
    let report = optimize(
        &inputs,
        &output,
        Operation::Merge,
        options(Mode::Smallest),
        Some(&[key]),
        Default::default(),
    )?;
    let choice = &report.choices[&key];
    let original = footer(&fs::read(&b)?)?.1.row_groups[0]
        .total_compressed_size
        .unwrap() as u64;
    assert!(
        choice
            .trials
            .iter()
            .any(|trial| trial.page_bytes.is_some_and(|n| n < original)
                && trial.bytes.is_some_and(|n| n < choice.baseline_bytes))
    );
    assert!(report.candidate_bytes.unwrap() > report.baseline_bytes);
    assert_eq!(report.outcome, Outcome::NoSavings);
    assert_eq!(report.written_bytes, fast.metadata()?.len());
    assert_eq!(fs::read(&output)?, fs::read(&fast)?);
    assert_eq!(choice.encoding, None);
    assert_eq!(choice.block_size, None);
    assert_eq!(choice.bytes, choice.baseline_bytes);
    assert_eq!(rows(&output)?, [rows(&a)?, rows(&b)?].concat());
    Ok(())
}

fn total(dir: &Path) -> Result<u64> {
    fs::read_dir(dir)?.try_fold(0u64, |total, entry| Ok(total + entry?.metadata()?.len()))
}

#[test]
fn compact_counts_all_parts_and_repacks_whole_groups_after_trials() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, fast, output] = ["input", "fast", "out"].map(|s| dir.path().join(s));
    fs::create_dir(&input)?;
    let a = input.join("a.PARQUET");
    let b = input.join("b.parquet");
    fs::write(input.join("ignore"), b"not parquet")?;
    let props = || {
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(32)
            .build()
    };
    write_groups(
        &b,
        props(),
        [(0..1000).map(hash).collect(), (2000..3000).collect()],
    )?;
    write_groups(
        &a,
        props(),
        [(0..1000).collect(), vec![], (1000..2000).collect()],
    )?;
    let target_bytes = 1024;
    compact(&input, &fast, target_bytes)?;
    let report = optimize(
        &[&input],
        &output,
        Operation::Compact { target_bytes },
        options(Mode::Smallest),
        None,
        Default::default(),
    )?;
    assert_eq!(report.outcome, Outcome::Smaller);
    assert_eq!(report.baseline_bytes, total(&fast)?);
    assert_eq!(report.baseline_parts, fs::read_dir(&fast)?.count());
    assert!(report.baseline_parts > report.written_parts);
    assert_eq!(report.candidate_parts, Some(3));
    assert_eq!(report.written_parts, 3);
    assert_eq!(report.written_bytes, total(&output)?);
    assert_eq!(report.candidate_bytes, Some(report.written_bytes));
    assert!(report.written_bytes < report.baseline_bytes);
    assert_eq!(report.choices.len(), 5);
    assert_eq!(
        report.choices[&select(1, 0)].skip_reason,
        Some(SkipReason::EmptyChunk)
    );
    assert!(report.choices[&select(4, 0)].encoding.is_some());
    assert!(report.choices.values().all(|c| c.written_bytes > 0));
    let mut actual = Vec::new();
    for (i, expected) in [vec![1000, 0, 1000], vec![1000], vec![1000]]
        .into_iter()
        .enumerate()
    {
        let path = output.join(format!("part-{i:05}.parquet"));
        let part = plan(&path, options(Mode::Balanced))?;
        assert_eq!(
            part.groups.iter().map(|g| g.rows).collect::<Vec<_>>(),
            expected
        );
        let bytes = part
            .groups
            .iter()
            .map(|g| g.columns[0].compressed_bytes)
            .sum::<i64>();
        assert_eq!(bytes > target_bytes as i64, i == 1);
        actual.extend(rows(&path)?);
    }
    assert_eq!(actual, [rows(&a)?, rows(&b)?].concat());
    Ok(())
}

#[test]
fn compact_collision_and_broken_last_part_discard_both_staged_sets() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, occupied, output] = ["input", "occupied", "out"].map(|s| dir.path().join(s));
    fs::create_dir(&input)?;
    fs::create_dir(&occupied)?;
    let marker = occupied.join("part-00000.parquet");
    fs::write(&marker, b"existing file")?;
    let path = input.join("data.parquet");
    write_groups(&path, plain(), (0..4).map(|_| (0..1000).collect()))?;
    let run = |output: &Path| {
        optimize(
            &[&input],
            output,
            Operation::Compact { target_bytes: 1 },
            options(Mode::Balanced),
            None,
            Default::default(),
        )
    };
    let source = fs::read(&path)?;
    assert!(run(&occupied).is_err());
    assert_eq!(fs::read(&marker)?, b"existing file");
    assert_eq!(fs::read_dir(&occupied)?.count(), 1);
    assert_eq!(fs::read(&path)?, source);
    let (offset, mut meta) = footer(&source)?;
    meta.row_groups[3].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .total_uncompressed_size += 1;
    save(&path, source[..offset].to_vec(), &meta)?;
    let broken = fs::read(&path)?;
    let error = run(&output).unwrap_err();
    assert!(format!("{error:#}").contains("row group 3"), "{error:#}");
    assert!(!output.exists());
    assert_eq!(fs::read(&path)?, broken);
    assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    Ok(())
}

#[test]
fn compact_fast_and_zero_budget_match_all_baseline_parts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let [input, reference, fast, limited] =
        ["input", "reference", "fast", "limited"].map(|s| dir.path().join(s));
    fs::create_dir(&input)?;
    write_groups(
        &input.join("data.parquet"),
        plain(),
        [vec![], (0..1000).collect(), vec![]],
    )?;
    compact(&input, &reference, 1)?;
    for (output, mode, limit, expected) in [
        (fast, Mode::Fast, None, Outcome::Fast),
        (limited, Mode::Balanced, Some(0), Outcome::Budget),
    ] {
        let report = optimize(
            &[&input],
            &output,
            Operation::Compact { target_bytes: 1 },
            options(mode),
            None,
            IntegerBudget {
                max_trial_bytes: limit,
                ..Default::default()
            },
        )?;
        assert_eq!(report.outcome, expected);
        assert_eq!(report.baseline_parts, 3);
        assert_eq!(report.written_parts, 3);
        assert_eq!(report.candidate_parts, limit.map(|_| 3));
        assert_eq!(report.baseline_bytes, total(&reference)?);
        assert_eq!(report.candidate_bytes, limit.map(|_| report.baseline_bytes));
        assert_eq!(report.written_bytes, report.baseline_bytes);
        for i in 0..3 {
            let name = format!("part-{i:05}.parquet");
            assert_eq!(
                fs::read(reference.join(&name))?,
                fs::read(output.join(&name))?
            );
            assert!(report.choices[&select(i, 0)].written_bytes > 0);
        }
    }
    Ok(())
}

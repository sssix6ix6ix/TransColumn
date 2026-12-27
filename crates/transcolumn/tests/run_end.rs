use anyhow::Result;
use parquet::{
    data_type::{ByteArray, ByteArrayType, Int32Type},
    file::{
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use std::fs;
use transcolumn::run_end::{ColumnPlan, Policy, plan_group};

fn fixture() -> Result<tempfile::NamedTempFile> {
    let file = tempfile::NamedTempFile::new()?;
    let schema = parse_message_type(
        "message test { REQUIRED BYTE_ARRAY label (UTF8); REQUIRED INT32 id; }",
    )?;
    let mut writer = SerializedFileWriter::new(file.reopen()?, schema.into(), Default::default())?;
    for middle in [["b"; 8], ["b", "c", "a", "b", "a", "b", "a", "b"]] {
        let labels: Vec<_> = ["a"; 16]
            .into_iter()
            .chain(middle)
            .chain(["c"; 16])
            .map(ByteArray::from)
            .collect();
        let mut group = writer.next_row_group()?;
        let mut label = group.next_column()?.unwrap();
        label
            .typed::<ByteArrayType>()
            .write_batch(&labels, None, None)?;
        label.close()?;
        let mut id = group.next_column()?.unwrap();
        id.typed::<Int32Type>().write_batch(&[42; 40], None, None)?;
        id.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(file)
}

fn assert_pure_runs(plan: &ColumnPlan) {
    let ColumnPlan::RunEnd {
        values,
        ends,
        codes,
    } = plan
    else {
        panic!("expected pure runs");
    };
    assert_eq!(values, &["a", "b", "c"]);
    assert_eq!(ends, &[16, 24, 40]);
    assert_eq!(codes, &[0, 1, 2]);
}

#[test]
fn plans_runs_and_projects_only_fallback_columns_per_group() -> Result<()> {
    let file = fixture()?;
    let reader = SerializedFileReader::new(file.reopen()?)?;
    let first = plan_group(&*reader.get_row_group(0)?, Policy::RunEndOrArrow)?;
    assert!(first.arrow_columns().eq([1]));
    assert_eq!(first.columns[1].reason(), "non-UTF8");
    assert_eq!(first.columns[0].reason(), "pure RLE");
    assert_pure_runs(&first.columns[0]);

    let second = reader.get_row_group(1)?;
    let mixed = plan_group(&*second, Policy::RunEndOrArrow)?;
    assert!(mixed.arrow_columns().eq([0, 1]));
    assert_eq!(mixed.columns[0].reason(), "bit-packed indices");
    let preserved = plan_group(&*second, Policy::PreserveDictionary)?;
    assert!(preserved.arrow_columns().eq([1]));
    let ColumnPlan::Dictionary { values, codes } = &preserved.columns[0] else {
        panic!("expected dictionary");
    };
    assert_eq!(values, &["a", "b", "c"]);
    let expected = [0; 16]
        .into_iter()
        .chain([1, 2, 0, 1, 0, 1, 0, 1])
        .chain([2; 16]);
    assert!(codes.iter().copied().eq(expected));

    let forced = plan_group(&*second, Policy::ForceArrow)?;
    assert!(forced.arrow_columns().eq([0, 1]));
    assert!(forced.columns.iter().all(|plan| plan.reason() == "forced"));
    Ok(())
}

#[test]
fn plans_dictionary_pages_with_gzip_and_brotli() -> Result<()> {
    use transcolumn::{Compression, convert};

    let file = fixture()?;
    let dir = tempfile::tempdir()?;
    for codec in [Compression::Gzip, Compression::Brotli] {
        let path = dir.path().join(format!("{codec:?}.parquet"));
        convert(file.path(), &path, codec)?;
        let reader = SerializedFileReader::new(fs::File::open(path)?)?;
        let plan = plan_group(&*reader.get_row_group(0)?, Policy::RunEndOrArrow)?;
        assert_pure_runs(&plan.columns[0]);
    }
    Ok(())
}

#[test]
fn mixed_page_does_not_hide_corrupt_dictionary_indices() -> Result<()> {
    let file = fixture()?;
    let reader = SerializedFileReader::new(file.reopen()?)?;
    let (offset, length) = reader.metadata().row_group(1).column(0).byte_range();
    let end = usize::try_from(offset + length)?;
    let mut bytes = fs::read(file.path())?;
    // Two-bit indices: 16 copies of a, eight literals, then 16 copies of c.
    assert_eq!(&bytes[end - 8..end], &[2, 32, 0, 3, 0x49, 0x44, 32, 2]);
    for (distance, expected) in [
        (1, "invalid dictionary code"),
        (4, "invalid packed dictionary code"),
    ] {
        let original = bytes[end - distance];
        bytes[end - distance] = 3;
        fs::write(file.path(), &bytes)?;
        let reader = SerializedFileReader::new(file.reopen()?)?;
        let error = plan_group(&*reader.get_row_group(1)?, Policy::RunEndOrArrow).unwrap_err();
        assert_eq!(error.root_cause().to_string(), expected);
        bytes[end - distance] = original;
    }
    Ok(())
}

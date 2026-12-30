use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use super::Compression;
use super::format::RowGroup;
use super::input::Input;
use super::optimization::{
    Chunk, IntegerChoice, IntegerSelection, Request, Selection, check_ranges,
};
use super::pages::Change;
use super::part::Part;

pub(super) enum GroupWrite<'a> {
    Integers(Vec<Request>, &'a mut BTreeMap<Chunk, IntegerChoice>),
    Standard(Option<Compression>),
    Selective(Vec<Change>),
}

pub(super) enum Operation<'a> {
    Rewrite(&'a mut Selection),
    Integers(&'a mut IntegerSelection),
    Convert(Compression),
    Merge,
    Compact { target_bytes: u64 },
}

impl Operation<'_> {
    fn prepare(
        &mut self,
        input: &Input,
        group: &RowGroup,
        row_group: usize,
    ) -> Result<GroupWrite<'_>> {
        match self {
            Self::Integers(selection) => selection.prepare(input, group, row_group),
            Self::Rewrite(selection) => Ok(GroupWrite::Selective(
                selection.prepare(input, group, row_group)?,
            )),
            Self::Convert(codec) => Ok(GroupWrite::Standard(Some(*codec))),
            Self::Merge | Self::Compact { .. } => Ok(GroupWrite::Standard(None)),
        }
    }
}

pub(super) fn transform(
    paths: &[impl AsRef<Path>],
    output: &Path,
    mut operation: Operation<'_>,
) -> Result<()> {
    ensure!(!paths.is_empty(), "no Parquet inputs");
    let target_bytes = match operation {
        Operation::Compact { target_bytes } => Some(target_bytes),
        _ => None,
    };
    let parent = if target_bytes.is_some() {
        output
    } else {
        output.parent().context("missing output filename")?
    };
    let mut staged = Vec::new();
    let mut current = None;
    let mut row_group = 0;
    for path in paths {
        let path = path.as_ref();
        let (mut input, groups) =
            Input::open(path).with_context(|| format!("reading {}", path.display()))?;
        let part = match current {
            Some(ref mut part) => part,
            None => current.insert(Part::new(parent, &input)?),
        };
        part.check_compatible(&input, path)?;
        if matches!(operation, Operation::Rewrite(_) | Operation::Integers(_)) {
            check_ranges(&groups).with_context(|| format!("checking {}", path.display()))?;
        }
        for group in groups {
            if part.should_split(&group, target_bytes)? {
                let previous = std::mem::replace(part, Part::new(parent, &input)?);
                staged.push(previous.finish(None)?);
            }
            let write = operation
                .prepare(&input, &group, row_group)
                .with_context(|| format!("checking {} row group {row_group}", path.display()))?;
            part.append(&mut input, group, write)
                .with_context(|| format!("processing {} row group {row_group}", path.display()))?;
            row_group += 1;
        }
    }
    let report = match operation {
        Operation::Rewrite(selection) => {
            selection.check_complete()?;
            None
        }
        Operation::Integers(selection) => {
            selection.check_complete()?;
            Some(selection)
        }
        _ => None,
    };
    staged.push(current.context("missing input")?.finish(report)?);
    publish(staged, output, target_bytes.is_some())
}

fn publish(staged: Vec<tempfile::TempPath>, output: &Path, multipart: bool) -> Result<()> {
    let count = staged.len();
    for (i, file) in staged.into_iter().enumerate() {
        let path: PathBuf = if multipart {
            output.join(part_name(i, count))
        } else {
            output.into()
        };
        file.persist_noclobber(&path)
            // Release the temporary path even if the caller keeps the error.
            .map_err(|e| e.error)
            .with_context(|| format!("publishing {}", path.display()))?;
    }
    Ok(())
}

fn part_name(i: usize, count: usize) -> String {
    // compact reads its own output in lexicographic order.
    let width = ((count - 1).checked_ilog10().unwrap_or(0) as usize + 1).max(5);
    format!("part-{i:0width$}.parquet")
}

#[cfg(test)]
mod tests {
    use super::part_name;

    #[test]
    fn compact_part_names_sort_in_row_order_across_digit_boundaries() {
        assert_eq!(part_name(0, 100_000), "part-00000.parquet");
        for count in [100_001, 1_000_001] {
            let names = [0, 10_000, 10_001, 99_999, count - 1].map(|i| part_name(i, count));
            assert!(names.is_sorted(), "{names:?}");
        }
    }
}

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use super::Compression;
use super::input::Input;
use super::part::Part;

pub(super) enum Operation {
    Convert(Compression),
    Merge,
    Compact { target_bytes: u64 },
}

pub(super) fn transform(
    paths: &[impl AsRef<Path>],
    output: &Path,
    operation: Operation,
) -> Result<()> {
    ensure!(!paths.is_empty(), "no Parquet inputs");
    let (compression, target_bytes) = match operation {
        Operation::Convert(codec) => (Some(codec), None),
        Operation::Merge => (None, None),
        Operation::Compact { target_bytes } => (None, Some(target_bytes)),
    };
    let parent = if target_bytes.is_some() {
        output
    } else {
        output.parent().context("missing output filename")?
    };
    let mut staged = Vec::new();
    let mut current = None;
    for path in paths {
        let path = path.as_ref();
        let (mut input, groups) =
            Input::open(path).with_context(|| format!("reading {}", path.display()))?;
        let part = match current {
            Some(ref mut part) => part,
            None => current.insert(Part::new(parent, &input)?),
        };
        part.check_compatible(&input, path)?;
        for group in groups {
            if part.should_split(&group, target_bytes)? {
                let previous = std::mem::replace(part, Part::new(parent, &input)?);
                staged.push(previous.finish()?);
            }
            part.append(&mut input, group, compression)
                .with_context(|| format!("processing {}", path.display()))?;
        }
    }
    staged.push(current.context("missing input")?.finish()?);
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

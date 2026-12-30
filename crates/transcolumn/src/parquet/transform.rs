use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::Compression;
use super::format::RowGroup;
use super::input::Input;
use super::optimization::{Chunk, IntegerChoice, Request, Selection, TrialSelection, check_ranges};
use super::pages::Change;
use super::part::Part;

pub(super) enum GroupWrite<'a> {
    Trials(Vec<Request>, &'a mut BTreeMap<Chunk, IntegerChoice>),
    Standard(Option<Compression>),
    Packed { keep_indexes: bool },
    Selective(Vec<Change>),
}

pub(super) enum Operation<'a> {
    Rewrite(&'a mut Selection),
    Optimize(&'a mut TrialSelection),
    Convert(Compression),
    Merge,
}

impl Operation<'_> {
    fn finish_part(&mut self, part: Part) -> Result<tempfile::TempPath> {
        match self {
            Self::Optimize(selection) => part.finish(Some(selection)),
            _ => part.finish(None),
        }
    }
}

pub(super) fn transform(
    paths: &[impl AsRef<Path>],
    output: &Path,
    operation: Operation<'_>,
) -> Result<()> {
    let (files, _) = stage(paths, Some(output), operation, None, None)?;
    files.publish(output, false)
}

#[derive(Default)]
pub(super) struct Staged {
    files: Vec<tempfile::TempPath>,
    pub bytes: u64,
}

impl Staged {
    fn push(&mut self, file: tempfile::TempPath) -> Result<()> {
        self.bytes = total_size(self.bytes, file.metadata()?.len())?;
        self.files.push(file);
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.files.len()
    }

    pub fn publish(mut self, output: &Path, multipart: bool) -> Result<()> {
        if !multipart {
            ensure!(self.count() == 1, "expected one output file");
            return persist(self.files.pop().unwrap(), output);
        }
        let parent = output.parent().context("missing output directory name")?;
        let stage = tempfile::tempdir_in(parent)?;
        let parts = stage.path().join("parts");
        std::fs::create_dir(&parts)?;
        let count = self.count();
        for (i, file) in self.files.into_iter().enumerate() {
            persist(file, &parts.join(part_name(i, count)))?;
        }
        renamore::rename_exclusive(&parts, output)
            .with_context(|| format!("publishing {}", output.display()))?;
        Ok(())
    }
}

fn total_size(total: u64, bytes: u64) -> Result<u64> {
    total.checked_add(bytes).context("output size overflow")
}

fn persist(file: tempfile::TempPath, path: &Path) -> Result<()> {
    file.persist_noclobber(path)
        // Release the temporary path even if the caller keeps the error.
        .map_err(|e| e.error)
        .with_context(|| format!("publishing {}", path.display()))
}

struct Output<'a> {
    operation: Operation<'a>,
    current: Option<Part>,
    staged: Staged,
}

impl<'a> Output<'a> {
    fn new(operation: Operation<'a>) -> Self {
        Self {
            operation,
            current: None,
            staged: Staged::default(),
        }
    }

    fn start(&mut self, parent: &Path, input: &Input, path: &Path) -> Result<()> {
        let part = match self.current {
            Some(ref mut part) => part,
            None => self.current.insert(Part::new(parent, input)?),
        };
        part.check_compatible(input, path)
    }

    fn append(
        &mut self,
        parent: &Path,
        input: &mut Input,
        group: RowGroup,
        row_group: usize,
        target: Option<u64>,
    ) -> Result<()> {
        let part = self.current.as_mut().context("missing input")?;
        // For compact, the trial winner's size is only known after encoding.
        if let (Some(limit), Operation::Optimize(selection)) = (target, &mut self.operation)
            && selection.runs_trials()
        {
            if let Some(previous) = part.pack(parent, input, group, row_group, selection, limit)? {
                self.staged.push(previous.finish(Some(selection))?)?;
            }
            return Ok(());
        }
        if part.should_split(&group, target)? {
            let previous = std::mem::replace(part, Part::new(parent, input)?);
            self.staged.push(self.operation.finish_part(previous)?)?;
        }
        let write = match &mut self.operation {
            Operation::Optimize(selection) => {
                selection.prepare(input, &group, row_group, part.output_writer(input))?
            }
            Operation::Rewrite(selection) => {
                GroupWrite::Selective(selection.prepare(input, &group, row_group)?)
            }
            Operation::Convert(codec) => GroupWrite::Standard(Some(*codec)),
            Operation::Merge => GroupWrite::Standard(None),
        };
        part.append(input, group, write)
    }

    fn finish(mut self) -> Result<Staged> {
        match &self.operation {
            Operation::Rewrite(selection) => selection.check_complete()?,
            Operation::Optimize(selection) => selection.check_complete()?,
            _ => (),
        }
        let last = self.current.context("missing input")?;
        self.staged.push(self.operation.finish_part(last)?)?;
        Ok(self.staged)
    }
}

// Both writers use one open input and the same validated footer. Their part
// boundaries and index spools are independent. Neither publishes while reading.
pub(super) fn stage(
    paths: &[impl AsRef<Path>],
    output: Option<&Path>,
    operation: Operation<'_>,
    target: Option<u64>,
    candidate: Option<&mut TrialSelection>,
) -> Result<(Staged, Option<Staged>)> {
    ensure!(!paths.is_empty(), "no Parquet inputs");
    let temp;
    let parent = match output {
        Some(path) => path.parent().context("missing output name")?,
        None => {
            temp = std::env::temp_dir();
            temp.as_path()
        }
    };
    let mut baseline = Output::new(operation);
    let mut candidate = candidate.map(|selection| Output::new(Operation::Optimize(selection)));
    let mut row_group = 0usize;
    for path in paths {
        let path = path.as_ref();
        let (mut input, groups) =
            Input::open(path).with_context(|| format!("reading {}", path.display()))?;
        baseline.start(parent, &input, path)?;
        if let Some(candidate) = &mut candidate {
            candidate.start(parent, &input, path)?;
        }
        if matches!(
            baseline.operation,
            Operation::Rewrite(_) | Operation::Optimize(_)
        ) {
            check_ranges(&groups).with_context(|| format!("checking {}", path.display()))?;
        }
        for group in groups {
            let context = || format!("processing {} row group {row_group}", path.display());
            if let Some(candidate) = &mut candidate {
                candidate
                    .append(parent, &mut input, group.clone(), row_group, target)
                    .with_context(context)?;
            }
            baseline
                .append(parent, &mut input, group, row_group, target)
                .with_context(context)?;
            row_group = row_group.checked_add(1).context("group count overflow")?;
        }
    }
    Ok((
        baseline.finish()?,
        candidate.map(Output::finish).transpose()?,
    ))
}

fn part_name(i: usize, count: usize) -> String {
    // compact reads its own output in lexicographic order.
    let width = ((count - 1).checked_ilog10().unwrap_or(0) as usize + 1).max(5);
    format!("part-{i:0width$}.parquet")
}

#[cfg(test)]
mod tests {
    use super::{part_name, total_size};

    #[test]
    fn output_total_is_checked_across_parts() {
        assert_eq!(total_size(u64::MAX - 1, 1).unwrap(), u64::MAX);
        assert!(total_size(u64::MAX, 1).is_err());
    }

    #[test]
    fn compact_part_names_sort_in_row_order_across_digit_boundaries() {
        assert_eq!(part_name(0, 100_000), "part-00000.parquet");
        for count in [100_001, 1_000_001] {
            let names = [0, 10_000, 10_001, 99_999, count - 1].map(|i| part_name(i, count));
            assert!(names.is_sorted(), "{names:?}");
        }
    }
}

mod format;
mod input;
mod layout;
mod metadata;
pub mod optimization;
mod pages;
mod part;
mod transform;
mod writer;

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use transform::{Operation, transform};

pub use input::read_parquet_footer_for_arrow;
pub use pages::Compression;

/// Change page compression, copying already compatible chunks verbatim.
pub fn convert(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    compression: Compression,
) -> Result<()> {
    transform(&[input], output.as_ref(), Operation::Convert(compression))
}

/// Copy whole row groups in input order, retaining each column's codec.
pub fn merge(inputs: &[impl AsRef<Path>], output: impl AsRef<Path>) -> Result<()> {
    transform(inputs, output.as_ref(), Operation::Merge)
}

/// Pack sorted .parquet files into a new directory. The target counts compressed
/// chunk bytes, excluding indexes and footers. A large group stays intact.
pub fn compact(input: impl AsRef<Path>, output: impl AsRef<Path>, target: u64) -> Result<()> {
    ensure!(target > 0, "target file size must be positive");
    let mut files = Vec::new();
    for entry in fs::read_dir(input)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("parquet"))
        {
            files.push(entry.path());
        }
    }
    files.sort();
    compact_files(&files, output.as_ref(), target)
}

fn compact_files(files: &[impl AsRef<Path>], output: &Path, target: u64) -> Result<()> {
    let parent = output.parent().context("missing output directory name")?;
    let stage = tempfile::tempdir_in(parent)?;
    let parts = stage.path().join("parts");
    fs::create_dir(&parts)?;
    transform(
        files,
        &parts,
        Operation::Compact {
            target_bytes: target,
        },
    )?;
    renamore::rename_exclusive(&parts, output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::{
        data_type::Int32Type, file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };
    use std::fs::File;

    #[test]
    fn compact_collision_leaves_no_partial_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.parquet");
        let output = dir.path().join("output");
        let schema = parse_message_type("message test { REQUIRED INT32 id; }")?;
        let mut writer =
            SerializedFileWriter::new(File::create(&input)?, schema.into(), Default::default())?;
        for value in [1, 2] {
            let mut group = writer.next_row_group()?;
            let mut column = group.next_column()?.unwrap();
            column
                .typed::<Int32Type>()
                .write_batch(&[value], None, None)?;
            column.close()?;
            group.close()?;
        }
        writer.close()?;

        fs::create_dir(&output)?;
        let collision = output.join("part-00001.parquet");
        fs::write(&collision, b"other writer")?;
        assert!(compact_files(&[&input], &output, 1).is_err());
        assert_eq!(fs::read(collision)?, b"other writer");
        assert_eq!(fs::read_dir(&output)?.count(), 1);
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);

        fs::remove_file(output.join("part-00001.parquet"))?;
        assert!(compact_files(&[&input], &output, 1).is_err());
        assert_eq!(fs::read_dir(&output)?.count(), 0);
        Ok(())
    }
}

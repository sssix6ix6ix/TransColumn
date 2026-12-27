use anyhow::{Context, Result, ensure};
use parquet::basic::{ConvertedType, Type};
use parquet::column::reader::ColumnReader;
use parquet::file::reader::FileReader;
use parquet::schema::types::SchemaDescriptor;

const BATCH: usize = 4096;

fn required(
    schema: &SchemaDescriptor,
    id: i32,
    name: &str,
    physical: Type,
    converted: ConvertedType,
) -> Result<usize> {
    let mut matches = schema.columns().iter().enumerate().filter(|(_, column)| {
        let info = column.get_basic_info();
        info.has_id() && info.id() == id
    });
    let (index, column) = matches
        .next()
        .with_context(|| format!("missing {name} field ID {id}"))?;
    ensure!(matches.next().is_none(), "duplicate {name} field ID");
    ensure!(
        column.path().parts().len() == 1
            && column.name() == name
            && column.max_def_level() == 0
            && column.max_rep_level() == 0
            && column.physical_type() == physical
            && column.converted_type() == converted
            // E.g. TIMESTAMP(NANOS) has no legacy converted type but is not a row ordinal.
            && (converted != ConvertedType::NONE || column.logical_type_ref().is_none()),
        "expected required Iceberg {name} column"
    );
    Ok(index)
}

// Read the two required leaves together. Never request pages for the optional row struct.
pub(super) fn read(
    reader: &dyn FileReader,
    mut add: impl FnMut(&str, i64) -> Result<()>,
) -> Result<()> {
    let metadata = reader.metadata().file_metadata();
    let schema = metadata.schema_descr();
    let path = required(
        schema,
        2147483546,
        "file_path",
        Type::BYTE_ARRAY,
        ConvertedType::UTF8,
    )?;
    let pos = required(schema, 2147483545, "pos", Type::INT64, ConvertedType::NONE)?;
    let mut paths = Vec::with_capacity(BATCH);
    let mut positions = Vec::with_capacity(BATCH);
    let mut total = 0i64;
    for i in 0..reader.num_row_groups() {
        let group = reader.get_row_group(i)?;
        let expected = group.metadata().num_rows();
        ensure!(
            expected >= 0 && path.max(pos) < group.num_columns(),
            "invalid delete row group"
        );
        let ColumnReader::ByteArrayColumnReader(mut names) = group.get_column_reader(path)? else {
            anyhow::bail!("invalid file_path reader")
        };
        let ColumnReader::Int64ColumnReader(mut ordinals) = group.get_column_reader(pos)? else {
            anyhow::bail!("invalid pos reader")
        };
        let mut remaining = expected;
        loop {
            paths.clear();
            positions.clear();
            let n = names.read_records(BATCH, None, None, &mut paths)?;
            let m = ordinals.read_records(BATCH, None, None, &mut positions)?;
            ensure!(
                n == m
                    && n == (paths.len(), paths.len(), paths.len())
                    && paths.len() == positions.len(),
                "inconsistent position delete columns"
            );
            if paths.is_empty() {
                break;
            }
            remaining -= paths.len() as i64;
            ensure!(remaining >= 0, "too many position deletes");
            for (uri, &position) in paths.iter().zip(&positions) {
                add(uri.as_utf8()?, position)?;
            }
        }
        ensure!(remaining == 0, "truncated position delete row group");
        total = total
            .checked_add(expected)
            .context("position delete count overflow")?;
    }
    ensure!(
        total == metadata.num_rows(),
        "position delete count mismatch"
    );
    Ok(())
}

//! Borrow Flat payloads and let parquet-rs form new delta blocks.
use super::{Block, Representation, file, inspect};
use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{Encoding, Repetition, Type as PhysicalType},
    data_type::Int32Type,
    file::{
        properties::{WriterProperties, WriterVersion},
        writer::SerializedFileWriter,
    },
    schema::types::Type,
};
use std::{fs::File, path::Path};

const BATCH: usize = 1024;
const PRESENT: [i16; BATCH] = [1; BATCH];

/// Write uncompressed DELTA_BINARY_PACKED pages from a standalone Lance file.
/// Requires aligned little-endian Flat Int32 blocks without nulls, a named field
/// and no custom metadata. One row group, at most 2^24 rows. Unsupported input
/// returns an error so callers can use a full Lance reader instead. An existing
/// destination is never replaced.
pub fn write_delta_i32(bytes: &[u8], output: impl AsRef<Path>) -> Result<()> {
    let file = file::parse(bytes)?;
    let field = &file.schema.fields[0];
    ensure!(
        cfg!(target_endian = "little") && file.rows <= 1 << 24,
        "direct Lance conversion requires little-endian and at most 2^24 rows"
    );
    ensure!(
        !field.name.is_empty() && file.schema.metadata.is_empty() && !field.annotated(),
        "direct Lance conversion requires a named field without custom metadata"
    );
    let nullable = field.nullable;
    let repetition = if nullable {
        Repetition::OPTIONAL
    } else {
        Repetition::REQUIRED
    };
    let column = Type::primitive_type_builder(&field.name, PhysicalType::INT32)
        .with_repetition(repetition)
        .build()?;
    let schema = Type::group_type_builder("schema")
        .with_fields(vec![column.into()])
        .build()?;
    let blocks = inspect(file)?;
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::DELTA_BINARY_PACKED)
        .set_data_page_row_count_limit(8192)
        .set_write_batch_size(BATCH)
        .build();
    crate::ipc::staged(output.as_ref(), |out| {
        let mut writer = SerializedFileWriter::new(out, schema.into(), props.into())?;
        if !blocks.is_empty() {
            write_group(&mut writer, bytes, blocks, nullable)?;
        }
        writer.close()?;
        Ok(())
    })
}

fn write_group(
    writer: &mut SerializedFileWriter<&mut File>,
    bytes: &[u8],
    blocks: Vec<Block>,
    nullable: bool,
) -> Result<()> {
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.context("missing Int32 column")?;
    // Keep one encoder across Lance boundaries. Only a new Parquet page
    // starts a new sequence with an absolute value.
    let encoder = column.typed::<Int32Type>();
    for block in blocks {
        let Representation::Flat { values } = block.representation else {
            bail!("Lance page {} requires a full Lance read", block.page);
        };
        let values = bytemuck::try_cast_slice::<u8, i32>(&bytes[values])
            .map_err(|_| anyhow::anyhow!("unaligned Lance Int32 buffer"))?;
        for batch in values.chunks(BATCH) {
            let levels = nullable.then_some(&PRESENT[..batch.len()]);
            let written = encoder.write_batch(batch, levels, None)?;
            ensure!(written == batch.len(), "incomplete Int32 batch");
        }
    }
    column.close()?;
    group.close()?;
    Ok(())
}

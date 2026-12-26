use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_schema::{DataType, Schema};
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression as Codec, ZstdLevel},
    file::properties::WriterProperties,
};
use tempfile::NamedTempFile;
use vortex::{
    VortexSessionDefault,
    arrow::ArrowSessionExt,
    file::OpenOptionsSessionExt,
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    session::VortexSession,
};

use crate::Compression;

pub(super) fn convert(input: &Path, output: &Path, compression: Compression) -> Result<()> {
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().open_path(input))?;
    let schema = flat_schema(
        session
            .arrow()
            .to_arrow_schema(file.dtype())
            .context("incompatible Vortex schema")?,
    )?;
    let batches = file
        .scan()?
        .into_record_batch_reader(schema.clone(), &runtime)?;
    let codec = match compression {
        Compression::Uncompressed => Codec::UNCOMPRESSED,
        Compression::Snappy => Codec::SNAPPY,
        Compression::Lz4Raw => Codec::LZ4_RAW,
        Compression::Zstd => Codec::ZSTD(ZstdLevel::try_new(3)?),
    };
    let properties = WriterProperties::builder().set_compression(codec).build();
    let mut staged = NamedTempFile::new_in(output.parent().context("missing output filename")?)?;
    let mut writer = ArrowWriter::try_new(&mut staged, schema, Some(properties))
        .context("incompatible Parquet schema")?;
    for (index, batch) in batches.enumerate() {
        let batch = batch.with_context(|| format!("decoding Arrow batch {index}"))?;
        writer.write(&batch)?;
    }
    let metadata = writer.close()?;
    ensure!(
        u64::try_from(metadata.file_metadata().num_rows())? == file.row_count(),
        "Vortex row count mismatch"
    );
    staged
        .persist_noclobber(output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(())
}

fn flat_schema(schema: Schema) -> Result<Arc<Schema>> {
    ensure!(
        !schema.fields().is_empty(),
        "expected at least one Vortex column"
    );
    let mut fields = Vec::new();
    for field in schema.fields() {
        let dtype = field.data_type();
        ensure!(
            !dtype.is_nested(),
            "expected flat Vortex schema, column {} has type {dtype}",
            field.name()
        );
        // Vortex uses views internally. Request ordinary offsets for Parquet readers.
        fields.push(match dtype {
            DataType::Utf8View => field.as_ref().clone().with_data_type(DataType::Utf8),
            DataType::BinaryView => field.as_ref().clone().with_data_type(DataType::Binary),
            _ => field.as_ref().clone(),
        });
    }
    Ok(Arc::new(Schema::new(fields)))
}

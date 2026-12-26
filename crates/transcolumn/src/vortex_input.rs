use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_schema::{DataType, Schema, TimeUnit};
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
    // The footer lists names without loading user-defined segment payloads.
    if let Some((name, _)) = file.footer().metadata_segments().next() {
        anyhow::bail!("cannot preserve Vortex metadata segment {name:?}");
    }
    ensure!(
        !file.dtype().is_nullable(),
        "nullable top-level Vortex rows are not supported"
    );
    let (read_schema, schema) = flat_schema(
        session
            .arrow()
            .to_arrow_schema(file.dtype())
            .context("incompatible Vortex schema")?,
    )?;
    let batches = file
        .scan()?
        .into_record_batch_reader(read_schema, &runtime)?;
    let codec = match compression {
        Compression::Uncompressed => Codec::UNCOMPRESSED,
        Compression::Snappy => Codec::SNAPPY,
        Compression::Lz4Raw => Codec::LZ4_RAW,
        Compression::Zstd => Codec::ZSTD(ZstdLevel::try_new(3)?),
    };
    let properties = WriterProperties::builder()
        .set_compression(codec)
        .set_max_row_group_bytes(Some(64 << 20))
        .build();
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

fn flat_schema(schema: Schema) -> Result<(Arc<Schema>, Arc<Schema>)> {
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
        // Parquet has no corresponding units, and its dictionary pages do
        // not preserve the complete ordered domain of an enum.
        ensure!(
            !matches!(
                dtype,
                DataType::Timestamp(TimeUnit::Second, _)
                    | DataType::Time32(TimeUnit::Second)
                    | DataType::Date64
                    | DataType::Duration(_)
                    | DataType::FixedSizeBinary(0)
                    | DataType::Interval(_)
                    | DataType::Dictionary(_, _)
            ),
            "cannot preserve Vortex column {} of type {dtype} in Parquet",
            field.name()
        );
        // Keep views on the scan side. Only the writer's logical schema
        // needs standard string and binary types for cross-reader support.
        fields.push(match dtype {
            DataType::Utf8View => field.as_ref().clone().with_data_type(DataType::Utf8),
            DataType::BinaryView => field.as_ref().clone().with_data_type(DataType::Binary),
            _ => field.as_ref().clone(),
        });
    }
    Ok((Arc::new(schema), Arc::new(Schema::new(fields))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field;
    use vortex::{
        array::{IntoArray, arrays::StructArray},
        buffer::{Buffer, ByteBuffer, ByteBufferMut},
        file::WriteOptionsSessionExt,
    };

    #[test]
    fn scan_keeps_views_without_expanding_repeated_values() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("name", DataType::Utf8View, false),
            Field::new("data", DataType::BinaryView, true),
        ]);
        let (scan, output) = flat_schema(schema.clone())?;
        assert_eq!(*scan, schema);
        assert_eq!(output.field(0).data_type(), &DataType::Utf8);
        assert_eq!(output.field(1).data_type(), &DataType::Binary);
        Ok(())
    }

    #[test]
    fn user_metadata_is_not_silently_discarded() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("prices.vortex");
        let output = dir.path().join("prices.parquet");
        let runtime = SingleThreadRuntime::default();
        let session = VortexSession::default().with_handle(runtime.handle());
        let array = StructArray::from_fields(&[("price", Buffer::from(vec![42i32]).into_array())])?;
        let mut bytes = ByteBufferMut::empty();
        let options = session
            .write_options()
            .with_metadata_segment("units", ByteBuffer::copy_from(b"USD"));
        runtime.block_on(options.write(&mut bytes, array.into_array().to_array_stream()))?;
        std::fs::write(&input, &bytes)?;
        let err = crate::convert(&input, &output, Compression::Snappy).unwrap_err();
        assert!(format!("{err:#}").contains("units"));
        assert!(!output.exists());
        Ok(())
    }
}

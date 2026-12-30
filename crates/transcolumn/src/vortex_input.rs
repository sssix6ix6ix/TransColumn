use std::{collections::HashSet, num::NonZeroUsize, ops::Range, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use arrow_array::{
    RecordBatch, RecordBatchReader,
    cast::AsArray,
    types::{Decimal128Type, Decimal256Type},
};
use arrow_schema::{DataType, Schema, TimeUnit};
use parquet::{
    arrow::ArrowWriter,
    basic::{BrotliLevel, Compression as Codec, ZstdLevel},
    file::properties::{DEFAULT_MAX_ROW_GROUP_ROW_COUNT, EnabledStatistics, WriterProperties},
};
use tempfile::NamedTempFile;
use vortex::{
    VortexSessionDefault,
    array::ArrayRef,
    arrow::ArrowSessionExt,
    dtype::DType,
    file::{OpenOptionsSessionExt, VortexFile},
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::scan::{
        scan_builder::ScanBuilder,
        split_by::{DEFAULT_MAX_SPLIT_ROWS, SplitBy},
    },
    session::VortexSession,
};

use crate::Compression;

const WRITE_BYTES: u64 = 8 << 20;
const GROUP_BYTES: usize = 64 << 20;
// OffsetIndex uses a signed i32 for the entire compressed page. Leave
// room for codec expansion, the page header and any preceding values.
const MAX_VALUE_BYTES: u64 = 1 << 30;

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
    let (read_schema, schema) = flat_schema(arrow_schema(&session, file.dtype())?)?;
    // Fixed-size dictionary entries can retain whole input buffers even
    // when the encoded dictionary is small. Bound the raw rows as well.
    let group_rows = rows_for_bytes(&read_schema, GROUP_BYTES as u64)
        .min(DEFAULT_MAX_ROW_GROUP_ROW_COUNT as u64);
    let max_rows = split_rows(&read_schema);
    let ranges = scan_ranges(file.row_count(), max_rows)?;
    let mut properties = WriterProperties::builder()
        .set_compression(parquet_codec(compression)?)
        .set_max_row_group_row_count(Some(group_rows as usize))
        .set_max_row_group_bytes(Some(GROUP_BYTES));
    // A long maximum (e.g. all 0xff) may be impossible to truncate.
    // Avoid retaining full values in page indexes and footer statistics.
    for field in schema.fields() {
        if matches!(
            field.data_type(),
            DataType::Utf8 | DataType::Binary | DataType::FixedSizeBinary(_)
        ) {
            properties = properties.set_column_statistics_enabled(
                vec![field.name().clone()].into(),
                EnabledStatistics::None,
            );
        }
    }
    let mut staged = NamedTempFile::new_in(output.parent().context("missing output filename")?)?;
    let mut writer = ArrowWriter::try_new(&mut staged, schema, Some(properties.build()))
        .context("incompatible Parquet schema")?;
    for range in ranges {
        let start = range.start;
        let batches = read_batches(&file, read_schema.clone(), &runtime, range, max_rows)?;
        for (index, batch) in batches.enumerate() {
            let batch = batch.with_context(|| {
                format!("decoding Arrow batch {index} in range starting at {start}")
            })?;
            write_batch(&mut writer, &batch)?;
        }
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

fn parquet_codec(compression: Compression) -> Result<Codec> {
    Ok(match compression {
        Compression::Uncompressed => Codec::UNCOMPRESSED,
        Compression::Snappy => Codec::SNAPPY,
        Compression::Gzip => Codec::GZIP(Default::default()),
        Compression::Brotli => Codec::BROTLI(BrotliLevel::try_new(Compression::BROTLI_QUALITY)?),
        Compression::Lz4Raw => Codec::LZ4_RAW,
        Compression::Zstd => Codec::ZSTD(ZstdLevel::try_new(Compression::ZSTD_LEVEL)?),
    })
}

fn rows_for_bytes(schema: &Schema, budget: u64) -> u64 {
    let width = schema
        .fields()
        .iter()
        .map(|field| match field.data_type() {
            DataType::FixedSizeBinary(n) => *n as u64,
            DataType::Utf8View | DataType::BinaryView => 16,
            dtype => dtype.primitive_width().unwrap_or(1) as u64,
        })
        .sum::<u64>();
    (budget / width.max(1)).max(1)
}

pub(super) fn split_rows(schema: &Schema) -> u64 {
    rows_for_bytes(schema, WRITE_BYTES).min(DEFAULT_MAX_SPLIT_ROWS)
}

// Vortex eagerly plans splits for the entire requested range, even with
// one split in flight. Limit both the number of splits and the rows scanned.
pub(super) fn scan_ranges(rows: u64, max_rows: u64) -> Result<impl Iterator<Item = Range<u64>>> {
    i64::try_from(rows).context("Vortex row count exceeds i64")?;
    let window = (max_rows * 64).min(1 << 20);
    Ok((0..rows)
        .step_by(window as usize)
        .map(move |start| start..(start + window).min(rows)))
}

pub(super) fn scan(
    file: &VortexFile,
    range: Range<u64>,
    max_rows: u64,
) -> Result<ScanBuilder<ArrayRef>> {
    Ok(file
        .scan()?
        .with_row_range(range)
        .with_split_by(SplitBy::LayoutSubSplitting { max_rows })
        .with_some_max_splits_in_flight(NonZeroUsize::new(1)))
}

fn read_batches(
    file: &VortexFile,
    schema: Arc<Schema>,
    runtime: &SingleThreadRuntime,
    range: Range<u64>,
    max_rows: u64,
) -> Result<impl RecordBatchReader + 'static> {
    Ok(scan(file, range, max_rows)?.into_record_batch_reader(schema, runtime)?)
}

// ArrowWriter estimates a group's remaining capacity from earlier rows.
// Limit each write independently, even when a short first row is followed
// by thousands of references to the same long value.
fn write_batch(
    writer: &mut ArrowWriter<impl std::io::Write + Send>,
    batch: &RecordBatch,
) -> Result<()> {
    let mut fixed = 0u64;
    let mut views = Vec::new();
    for column in batch.columns() {
        fixed += match column.data_type() {
            DataType::Utf8View => {
                views.push(column.as_string_view().clone().to_binary_view());
                4
            }
            DataType::BinaryView => {
                views.push(column.as_binary_view().clone());
                4
            }
            DataType::FixedSizeBinary(size) => u64::try_from(*size)?,
            DataType::Decimal128(precision, _) => {
                column
                    .as_primitive::<Decimal128Type>()
                    .validate_decimal_precision(*precision)
                    .context("invalid decimal precision")?;
                16
            }
            DataType::Decimal256(precision, _) => {
                column
                    .as_primitive::<Decimal256Type>()
                    .validate_decimal_precision(*precision)
                    .context("invalid decimal precision")?;
                32
            }
            dtype => dtype.primitive_width().unwrap_or(1).max(4) as u64,
        };
    }
    let mut lengths: Vec<_> = views.iter().map(|array| array.lengths()).collect();
    let mut start = 0;
    let mut bytes = 0;
    for row in 0..batch.num_rows() {
        let mut size = fixed;
        for column in &mut lengths {
            let length = u64::from(column.next().context("missing view length")?);
            ensure!(
                length <= MAX_VALUE_BYTES,
                "value too large for Parquet page"
            );
            size += length;
        }
        // A single oversized row cannot be split across writes.
        if row > start && bytes + size > WRITE_BYTES {
            writer.write(&batch.slice(start, row - start))?;
            start = row;
            bytes = 0;
        }
        bytes += size;
    }
    if start == 0 {
        writer.write(batch)?;
    } else {
        writer.write(&batch.slice(start, batch.num_rows() - start))?;
    }
    Ok(())
}

fn arrow_schema(session: &VortexSession, dtype: &DType) -> Result<Schema> {
    let DType::Struct(fields, _) = dtype else {
        anyhow::bail!("expected a top-level Vortex struct, got {dtype}");
    };
    let mut schema = Vec::with_capacity(fields.names().len());
    for (name, dtype) in fields.names().iter().zip(fields.fields()) {
        schema.push(
            session
                .arrow()
                .to_arrow_field(name.as_ref(), &dtype)
                .with_context(|| {
                    format!("cannot preserve Vortex column {name} of type {dtype} in Parquet")
                })?,
        );
    }
    Ok(Schema::new(schema))
}

fn flat_schema(schema: Schema) -> Result<(Arc<Schema>, Arc<Schema>)> {
    ensure!(
        !schema.fields().is_empty(),
        "expected at least one Vortex column"
    );
    let mut names = HashSet::new();
    let mut fields = Vec::new();
    for field in schema.fields() {
        ensure!(
            names.insert(field.name()),
            "duplicate Vortex column {}",
            field.name()
        );
        let dtype = field.data_type();
        if let DataType::FixedSizeBinary(n) = dtype {
            ensure!(
                u64::try_from(*n)? <= MAX_VALUE_BYTES,
                "value too large for Parquet page"
            );
        }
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
    fn vortex_conversion_uses_documented_compression_levels() -> Result<()> {
        assert_eq!(
            parquet_codec(Compression::Brotli)?,
            Codec::BROTLI(BrotliLevel::try_new(5)?)
        );
        assert_eq!(
            parquet_codec(Compression::Zstd)?,
            Codec::ZSTD(ZstdLevel::try_new(3)?)
        );
        Ok(())
    }

    #[test]
    fn large_scans_plan_only_a_window_of_splits() -> Result<()> {
        let mut ranges = scan_ranges(1 << 40, 2048)?;
        let first = ranges.next().unwrap();
        assert_eq!(first.start, 0);
        assert!(first.end <= 2048 * 64);
        assert_eq!(ranges.next().unwrap().start, first.end);
        assert!(scan_ranges(i64::MAX as u64 + 1, 2048).is_err());
        Ok(())
    }

    #[test]
    fn oversized_binary_must_leave_room_for_the_page_header() {
        let schema = Schema::new(vec![Field::new(
            "bytes",
            DataType::FixedSizeBinary(i32::MAX),
            false,
        )]);
        assert!(flat_schema(schema).is_err());
    }

    fn wide_file(input: &Path, rows: usize) -> Result<()> {
        use arrow_array::FixedSizeBinaryArray;
        use vortex::editions::{EditionSessionExt, PREVIEW};
        let runtime = SingleThreadRuntime::default();
        let session = VortexSession::default().with_handle(runtime.handle());
        session.enable_edition(PREVIEW)?;
        let field = Field::new("wide", DataType::FixedSizeBinary(4096), false);
        let data =
            FixedSizeBinaryArray::try_from_iter((0..rows).map(|i| [(i / 2048) as u8; 4096]))?;
        let column = session.arrow().from_arrow_array(Arc::new(data), &field)?;
        let array = StructArray::from_fields(&[("wide", column)])?.into_array();
        let mut bytes = ByteBufferMut::empty();
        runtime.block_on(
            session
                .write_options()
                .with_strategy(Arc::new(
                    vortex::layout::layouts::flat::writer::FlatLayoutStrategy::default(),
                ))
                .write(&mut bytes, array.to_array_stream()),
        )?;
        std::fs::write(input, &bytes)?;
        Ok(())
    }

    #[test]
    fn wide_columns_are_split_before_arrow_materialization() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("wide.vortex");
        wide_file(&input, 4096)?;
        let runtime = SingleThreadRuntime::default();
        let session = VortexSession::default().with_handle(runtime.handle());
        let file = runtime.block_on(session.open_options().open_path(&input))?;
        let schema = arrow_schema(&session, file.dtype())?;
        let mut rows = 0;
        let limit = rows_for_bytes(&schema, WRITE_BYTES);
        for batch in read_batches(
            &file,
            Arc::new(schema),
            &runtime,
            0..file.row_count(),
            limit,
        )? {
            let count = batch?.num_rows();
            assert!(count <= 2048, "read {count} wide rows at once");
            rows += count;
        }
        assert_eq!(rows, 4096);
        Ok(())
    }

    #[test]
    fn repeated_fixed_binary_is_bounded_even_when_dictionary_is_small() -> Result<()> {
        use parquet::file::reader::{FileReader, SerializedFileReader};
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("wide.vortex");
        let output = dir.path().join("wide.parquet");
        wide_file(&input, 18432)?;
        crate::convert(&input, &output, Compression::Snappy)?;
        let file = SerializedFileReader::new(std::fs::File::open(output)?)?;
        assert_eq!(file.metadata().file_metadata().num_rows(), 18432);
        for group in file.metadata().row_groups() {
            assert!(
                group.num_rows() * 4096 <= 64 << 20,
                "group holds {} rows",
                group.num_rows()
            );
        }
        Ok(())
    }

    #[test]
    fn union_error_identifies_the_column() -> Result<()> {
        use vortex::dtype::{Nullability::NonNullable, StructFields, UnionVariants};
        let union = DType::Union(
            UnionVariants::new(["flag"].into(), vec![DType::Bool(NonNullable)])?,
            NonNullable,
        );
        let dtype = DType::Struct(StructFields::from_iter([("payload", union)]), NonNullable);
        let err = arrow_schema(&VortexSession::default(), &dtype).unwrap_err();
        assert!(err.to_string().contains("payload"), "{err:#}");
        Ok(())
    }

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

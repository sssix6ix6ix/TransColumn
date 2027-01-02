#![cfg(feature = "ipc")]

use std::{fs::File, path::Path, process::Command, sync::Arc};

use anyhow::Result;
use arrow_array::StringArray;
use bytes::Bytes;
use parquet::{
    basic::Encoding,
    column::writer::ColumnCloseResult,
    file::{metadata::ColumnChunkMetaData, writer::SerializedFileWriter},
    schema::parser::parse_message_type,
};
use polars_parquet_format::{
    DataPageHeader, Encoding as Wire, PageHeader, PageType,
    thrift::protocol::TCompactOutputProtocol,
};
use transcolumn::{open_parquet, parquet_to_ipc};

// Standard writers pick a single non-dictionary encoding for the whole chunk.
// Assemble three pages independently to exercise both encoding transitions.
fn mixed(path: &Path, last_byte: u8) -> Result<()> {
    let schema = parse_message_type("message root { REQUIRED BINARY s (UTF8); }")?;
    let mut writer =
        SerializedFileWriter::new(File::create(path)?, Arc::new(schema), Default::default())?;
    let mut bytes = Vec::new();
    for (encoding, data) in [
        (Wire::DELTA_LENGTH_BYTE_ARRAY, vec![128, 1, 4, 1, 2, b'a']),
        (Wire::PLAIN, vec![1, 0, 0, 0, b'b']),
        (
            Wire::DELTA_LENGTH_BYTE_ARRAY,
            vec![128, 1, 4, 1, 2, last_byte],
        ),
    ] {
        let header = DataPageHeader::new(1, encoding, Wire::RLE, Wire::RLE, None);
        let size = i32::try_from(data.len())?;
        PageHeader::new(
            PageType::DATA_PAGE,
            size,
            size,
            None,
            header,
            None,
            None,
            None,
        )
        .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
        bytes.extend(data);
    }
    let size = i64::try_from(bytes.len())?;
    let metadata = ColumnChunkMetaData::builder(writer.schema_descr().column(0))
        .set_num_values(3)
        .set_total_compressed_size(size)
        .set_total_uncompressed_size(size)
        .set_data_page_offset(0)
        .set_encodings(vec![Encoding::DELTA_LENGTH_BYTE_ARRAY, Encoding::PLAIN])
        .build()?;
    let mut group = writer.next_row_group()?;
    group.append_column(
        &Bytes::from(bytes),
        ColumnCloseResult {
            metadata,
            bytes_written: size as u64,
            rows_written: 3,
            offset_index: None,
            column_index: None,
            bloom_filter: None,
        },
    )?;
    group.close()?;
    writer.close()?;
    Ok(())
}

#[test]
fn switches_reader_per_page_and_stops_on_corrupt_utf8() -> Result<()> {
    for last in [b'c', 255] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mixed.parquet");
        mixed(&path, last)?;
        let mut batches = open_parquet(&path)?;
        for expected in ["a", "b"] {
            let batch = batches.next().unwrap()?;
            assert_eq!(batch.num_rows(), 1);
            let strings = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert_eq!(strings.value(0), expected);
        }
        let out = dir.path().join("out.ipc");
        if last == 255 {
            assert!(batches.next().unwrap().is_err());
            assert!(parquet_to_ipc(&path, &out).is_err());
            assert!(!out.exists());
            assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        } else {
            let batch = batches.next().unwrap()?;
            assert_eq!(batch.column(0).as_ref(), &StringArray::from(vec!["c"]));
            parquet_to_ipc(&path, &out)?;
        }
        assert!(batches.next().is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires PyArrow"]
fn pyarrow_mixed_pages() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mixed.parquet");
    let out = dir.path().join("out.ipc");
    mixed(&path, b'c')?;
    parquet_to_ipc(&path, &out)?;
    let check = r#"
import pyarrow as pa
import pyarrow.parquet as pq
import sys

source = pq.read_table(sys.argv[1])
assert source["s"].to_pylist() == ["a", "b", "c"]
with pa.ipc.open_file(sys.argv[2]) as reader:
    assert source.equals(reader.read_all(), check_metadata=True)
"#;
    assert!(
        Command::new("python3")
            .arg("-c")
            .arg(check)
            .arg(path)
            .arg(out)
            .status()?
            .success()
    );
    Ok(())
}

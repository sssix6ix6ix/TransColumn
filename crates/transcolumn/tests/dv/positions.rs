use super::*;
use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
use parquet::file::reader::SerializedFileReader;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use std::fs::File;
use transcolumn::dv::{
    DataFile, DeleteContent, FileScope, V2DataFile, V2DeleteFile, position_deletes_to_puffin,
};

// These data files deliberately do not exist. Only the position delete file is opened.
const A: &str = "file:///transcolumn-dv-test/a.parquet";
const B: &str = "file:///transcolumn-dv-test/b.parquet";
const SCOPE: FileScope<'static> = FileScope {
    data_sequence_number: 8,
    spec_id: 3,
    partition: Some(b"west"),
};

fn data(uri: &str, sequence: i64) -> V2DataFile<'_> {
    V2DataFile {
        file: DataFile {
            uri,
            version: "v1",
            rows: 6,
        },
        scope: FileScope {
            data_sequence_number: sequence,
            ..SCOPE
        },
    }
}

fn delete(content: DeleteContent<'_>) -> V2DeleteFile<'_> {
    V2DeleteFile {
        scope: SCOPE,
        referenced_data_file: None,
        content,
    }
}

fn parquet_deletes(schema: &str) -> Result<SerializedFileReader<File>> {
    let mut file = tempfile::tempfile()?;
    let mut writer = SerializedFileWriter::new(
        &mut file,
        parse_message_type(schema)?.into(),
        Default::default(),
    )?;
    for rows in [[(A, 1), (A, 1), (A, 4)], [(B, 0), (B, 2), (B, 5)]] {
        let mut group = writer.next_row_group()?;
        let mut col = group.next_column()?.unwrap();
        col.typed::<ByteArrayType>().write_batch(
            &rows.map(|(uri, _)| ByteArray::from(uri)),
            None,
            None,
        )?;
        col.close()?;
        let mut col = group.next_column()?.unwrap();
        col.typed::<Int64Type>()
            .write_batch(&rows.map(|(_, pos)| pos), None, None)?;
        col.close()?;
        group.close()?;
    }
    writer.close()?;
    Ok(SerializedFileReader::new(file)?)
}

const SCHEMA: &str = "message deletes {
    REQUIRED BINARY file_path (UTF8) = 2147483546;
    REQUIRED INT64 pos = 2147483545;
}";

#[test]
fn merges_two_files_and_repeated_positions_without_opening_data() -> Result<()> {
    let reader = parquet_deletes(SCHEMA)?;
    let files = [data(B, 8), data(A, 7)];
    let mut deletes = [
        delete(DeleteContent::ParquetPositions(&reader)),
        delete(DeleteContent::Positions(&[(A, 4), (A, 5)])),
    ];
    deletes[1].referenced_data_file = Some(A);
    let bytes = position_deletes_to_puffin(&files, &deletes)?.unwrap();
    let (prefix, blobs) = puffin(&bytes)?;
    assert_eq!(blobs.len(), 2);
    let mut offset = 4;
    for (blob, (uri, expected)) in blobs.iter().zip([(A, [1, 4, 5]), (B, [0, 2, 5])]) {
        assert_eq!(blob["properties"]["referenced-data-file"], uri);
        assert_eq!(blob["properties"]["cardinality"], "3");
        assert_eq!(blob["snapshot-id"], -1);
        assert_eq!(blob["sequence-number"], -1);
        assert_eq!(blob["offset"], offset);
        let frame = puffin_frame(prefix, blob)?;
        offset += frame.len();
        assert!(positions(payload(frame)?, 3, 6)?.iter().eq(expected));
    }
    assert_eq!(prefix.len(), offset);

    if let Some(cp) = std::env::var_os("TRANSCOLUMN_DV_READER_CP") {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("positions.puffin");
        std::fs::write(&path, bytes)?;
        let status = std::process::Command::new("java")
            .arg("-cp")
            .arg(cp)
            .arg("org.apache.iceberg.deletes.CheckPositions")
            .arg(path)
            .status()?;
        assert!(status.success());
    }
    Ok(())
}

#[test]
fn reads_across_batches_with_a_deleted_row_struct() -> Result<()> {
    let schema = SCHEMA.replace(
        '}',
        "REQUIRED GROUP row = 2147483544 { REQUIRED INT64 id = 1; } }",
    );
    let mut file = tempfile::tempfile()?;
    let mut writer = SerializedFileWriter::new(
        &mut file,
        parse_message_type(&schema)?.into(),
        Default::default(),
    )?;
    let mut group = writer.next_row_group()?;
    let mut path = group.next_column()?.unwrap();
    path.typed::<ByteArrayType>()
        .write_batch(&vec![ByteArray::from(A); 5000], None, None)?;
    path.close()?;
    for values in [(0..5000).collect::<Vec<_>>(), vec![42; 5000]] {
        let mut col = group.next_column()?.unwrap();
        col.typed::<Int64Type>().write_batch(&values, None, None)?;
        col.close()?;
    }
    group.close()?;
    writer.close()?;
    let reader = SerializedFileReader::new(file)?;
    let mut target = data(A, 8);
    target.file.rows = 5001;
    let source = delete(DeleteContent::ParquetPositions(&reader));
    let bytes = position_deletes_to_puffin(&[target], &[source])?.unwrap();
    let (prefix, blobs) = puffin(&bytes)?;
    let frame = puffin_frame(prefix, &blobs[0])?;
    assert!(positions(payload(frame)?, 5000, 5001)?.iter().eq(0..5000));
    Ok(())
}

#[test]
fn respects_sequence_partition_and_live_file_set() -> Result<()> {
    let files = [data(A, 8), data(B, 9)];
    let positions = delete(DeleteContent::Positions(&[
        (A, 3),
        (B, 24),
        ("file:///removed", 1),
    ]));
    for scope in [
        FileScope {
            data_sequence_number: 7,
            ..SCOPE
        },
        FileScope {
            spec_id: 4,
            ..SCOPE
        },
        FileScope {
            partition: Some(b"east"),
            ..SCOPE
        },
        FileScope {
            partition: None,
            spec_id: 0,
            ..SCOPE
        },
    ] {
        let other = V2DeleteFile { scope, ..positions };
        assert!(position_deletes_to_puffin(&files, &[other])?.is_none());
    }
    let bytes = position_deletes_to_puffin(&files, &[positions])?.unwrap();
    let (prefix, blobs) = puffin(&bytes)?;
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0]["properties"]["referenced-data-file"], A);
    let frame = puffin_frame(prefix, &blobs[0])?;
    assert!(super::positions(payload(frame)?, 1, 6)?.iter().eq([3]));
    Ok(())
}

#[test]
fn empty_and_inapplicable_deletes_produce_no_file() -> Result<()> {
    let files = [data(A, 8)];
    assert!(position_deletes_to_puffin(&files, &[])?.is_none());
    let empty = delete(DeleteContent::Positions(&[]));
    assert!(position_deletes_to_puffin(&files, &[empty])?.is_none());
    let mut equality = delete(DeleteContent::Equality);
    assert!(position_deletes_to_puffin(&files, &[equality])?.is_none());
    equality.scope.data_sequence_number = 9;
    equality.scope.partition = Some(b"east");
    assert!(position_deletes_to_puffin(&files, &[equality])?.is_none());
    Ok(())
}

#[test]
fn unresolved_equality_deletes_fail_for_matching_and_global_scopes() {
    let valid = delete(DeleteContent::Positions(&[(A, 1)]));
    let mut equality = delete(DeleteContent::Equality);
    for scope in [
        SCOPE,
        FileScope {
            spec_id: 0,
            partition: None,
            ..SCOPE
        },
    ] {
        equality.scope = scope;
        let err = position_deletes_to_puffin(&[data(A, 7)], &[valid, equality]).unwrap_err();
        assert!(err.to_string().contains("Equality Deletes"), "{err}");
    }
}

#[test]
fn rejects_bad_positions_ambiguous_files_and_wrong_delete_schema() -> Result<()> {
    let files = [data(A, 7), data(B, 7)];
    for pos in [-1, 6, i64::MAX] {
        let rows = [(A, 0), (B, pos)];
        let bad = delete(DeleteContent::Positions(&rows));
        assert!(position_deletes_to_puffin(&files, &[bad]).is_err());
    }
    let mut wrong = delete(DeleteContent::Positions(&[(B, 2)]));
    wrong.referenced_data_file = Some(A);
    assert!(position_deletes_to_puffin(&files, &[wrong]).is_err());
    assert!(position_deletes_to_puffin(&[data(A, 8), data(A, 7)], &[]).is_err());
    for schema in [
        SCHEMA.replace("2147483545", "7"),
        SCHEMA.replace("INT64 pos", "INT64 pos (TIMESTAMP(NANOS,false))"),
    ] {
        let reader = parquet_deletes(&schema)?;
        let bad = delete(DeleteContent::ParquetPositions(&reader));
        assert!(
            position_deletes_to_puffin(&files, &[bad]).is_err(),
            "{schema}"
        );
    }
    let malformed = delete(DeleteContent::Positions(&[("", 4)]));
    assert!(position_deletes_to_puffin(&files, &[malformed]).is_err());
    Ok(())
}

#[test]
fn preserves_high_bits_and_checks_the_reader_limit() -> Result<()> {
    let mut large = data(A, 0);
    large.file.rows = (1 << 48) + 1;
    let expected = [0, 1 << 32, (1 << 48) - 1];
    let rows = expected.map(|pos| (A, pos as i64));
    let deletes = delete(DeleteContent::Positions(&rows));
    let bytes = position_deletes_to_puffin(&[large], &[deletes])?.unwrap();
    let (prefix, blobs) = puffin(&bytes)?;
    let frame = puffin_frame(prefix, &blobs[0])?;
    assert!(
        positions(payload(frame)?, 3, large.file.rows)?
            .iter()
            .eq(expected)
    );
    let bad = delete(DeleteContent::Positions(&[(A, 1 << 48)]));
    assert!(position_deletes_to_puffin(&[large], &[bad]).is_err());
    Ok(())
}

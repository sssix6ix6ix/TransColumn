use std::{fs, sync::Arc};

use anyhow::Result;
use arrow_array::{
    FixedSizeListArray, RecordBatch, RecordBatchIterator, RecordBatchReader, types::Int32Type,
};
use arrow_schema::DataType;
use transcolumn::{
    npy::{from_ipc, from_parquet, open, write},
    open_ipc,
    routing::files::FileFormat,
    write_ipc,
};

use super::{NPY, npy_payload};

fn file(major: u8, header: &str, payload: &[u8]) -> Vec<u8> {
    let mut bytes = b"\x93NUMPY".to_vec();
    bytes.extend([major, 0]);
    let prefix = if major == 1 { 10 } else { 12 };
    let offset = (prefix + header.len() + 1).next_multiple_of(64);
    let len = u32::try_from(offset - prefix).unwrap().to_le_bytes();
    bytes.extend_from_slice(&len[..prefix - 8]);
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(offset - 1, b' ');
    bytes.push(b'\n');
    bytes.extend_from_slice(payload);
    bytes
}

#[test]
fn all_versions_preserve_numpy_fixture_bits_through_both_tables() -> Result<()> {
    for major in [1, 2, 3] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("matrix");
        let ipc = dir.path().join("table.arrow");
        let parquet = dir.path().join("table.parquet");
        let bytes = file(
            major,
            r#"{"shape":(2,3,), "fortran_order":False, "descr":"<f4"}"#,
            npy_payload(NPY)?,
        );
        fs::write(&input, &bytes)?;
        assert_eq!(FileFormat::input(&input, None)?, FileFormat::Npy);
        assert!(FileFormat::input(&input, Some(FileFormat::Ipc)).is_err());
        let reader = open(&input, "features", 1)?;
        assert_eq!(reader.schema().field(0).name(), "features");
        write_ipc(reader, &ipc)?;
        assert_eq!(open_ipc(&ipc)?.count(), 2);
        open(&input, "features", 1)?.write_parquet(&parquet)?;
        let first = dir.path().join("first.npy");
        let second = dir.path().join("second.npy");
        from_ipc(&ipc, &first, "features")?;
        from_parquet(&parquet, &second, "features", 1)?;
        for output in [first, second] {
            assert_eq!(fs::read(&output)?, NPY);
            assert!(from_ipc(&ipc, &output, "features").is_err());
            assert_eq!(fs::read(output)?, NPY);
        }
        assert_eq!(fs::read(input)?, bytes);
    }
    Ok(())
}

#[test]
fn numeric_descriptors_keep_arrow_types_and_raw_bytes() -> Result<()> {
    for code in [
        "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "<f2", "<f4", "<f8",
    ] {
        let width = code[2..].parse::<usize>()?;
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("in.npy");
        let output = dir.path().join("out.npy");
        let header = format!("{{'descr': '{code}', 'fortran_order': False, 'shape': (3, 2), }}");
        let bytes = file(1, &header, &[0xa5, 0x7f, 0, 0xff, 0x80, 1].repeat(width));
        fs::write(&input, &bytes)?;
        let reader = open(&input, "v", 2)?;
        let schema = reader.schema();
        let DataType::FixedSizeList(item, 2) = schema.field(0).data_type() else {
            panic!("unexpected field for {code}: {schema:?}")
        };
        let dtype = item.data_type();
        assert_eq!(dtype.primitive_width(), Some(width));
        assert_eq!(dtype.is_signed_integer(), code.contains('i'));
        assert_eq!(dtype.is_unsigned_integer(), code.contains('u'));
        assert_eq!(dtype.is_floating(), code.contains('f'));
        write(reader, &output, "v", None)?;
        assert_eq!(fs::read(output)?, bytes);
    }
    Ok(())
}

#[test]
fn invalid_headers_and_payload_lengths_fail_before_the_first_batch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source.npy");
    let reject = |bytes: &[u8]| -> Result<()> {
        fs::write(&input, bytes)?;
        assert!(open(&input, "values", 1).is_err(), "accepted {bytes:?}");
        Ok(())
    };
    for end in 0..NPY.len() {
        reject(&NPY[..end])?;
    }
    reject(&[NPY, b"!"].concat())?;
    for (index, byte) in [(0, 0), (6, 4), (7, 1), (8, 117), (127, b' ')] {
        let mut bytes = NPY.to_vec();
        bytes[index] = byte;
        reject(&bytes)?;
    }
    let valid = "{'descr':'<f4','fortran_order':False,'shape':(2,3)}";
    for (part, replacement) in [
        ("<f4", ">f4"),
        ("<f4", "|O"),
        ("<f4", "<c8"),
        ("'<f4'", "[('x','<f4')]"),
        ("False", "True"),
        ("False", "Falsehood"),
        ("'descr'", "'unknown'"),
        ("'descr'", "'décrire'"),
        ("(2,3)", "(6,)"),
        ("(2,3)", "(1,2,3)"),
        ("(2,3)", "(02,3)"),
        ("(2,3)", "(-2,3)"),
        ("(2,3)", "(2*1,3)"),
        ("(2,3)", "(4611686018427387906,3)"),
        ("(2,3)", "(1,2147483648)"),
        ("}", ",'shape':(2,3)}"),
        ("}", "} garbage"),
        ("'shape':(2,3)", "'descr':'<f4'"),
    ] {
        reject(&file(
            3,
            &valid.replace(part, replacement),
            npy_payload(NPY)?,
        ))?;
    }
    reject(&file(2, &format!("{valid:10000}"), npy_payload(NPY)?))?;
    Ok(())
}

#[test]
fn null_row_or_element_in_final_batch_leaves_no_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("bad.npy");
    for last in [None, Some([None])] {
        let values =
            FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>([Some([Some(5)]), last], 1);
        let batch = RecordBatch::try_from_iter([("v", Arc::new(values) as _)])?;
        let source = RecordBatchIterator::new(
            [Ok(batch.slice(0, 1)), Ok(batch.slice(1, 1))].into_iter(),
            batch.schema(),
        );
        let error = write(source, &out, "v", Some(2)).unwrap_err();
        assert!(format!("{error:#}").contains("NULL matrix"), "{error:#}");
        assert_eq!(dir.path().read_dir()?.count(), 0);
    }
    Ok(())
}

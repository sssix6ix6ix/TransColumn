use super::*;
use std::{fs::File, sync::Arc};

use arrow_array::{
    Array, Int32Array, RecordBatch, RecordBatchReader, cast::AsArray, types::Float32Type,
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::Encoding,
    file::reader::{FileReader as _, SerializedFileReader},
    record::RowAccessor,
};
use serde_json::{Value, json};

pub const ROWS: &[Option<i32>] = &[
    Some(i32::MIN),
    None,
    Some(27),
    Some(i32::MAX),
    None,
    Some(-7),
    Some(0),
];

pub fn copy(rows: &[Option<i32>]) -> Vec<u8> {
    let mut bytes = b"PGCOPY\n\xff\r\n\0".to_vec();
    bytes.extend([0; 8]); // no flags or extension
    for row in rows {
        bytes.extend(1_i16.to_be_bytes());
        if let Some(n) = row {
            bytes.extend(4_i32.to_be_bytes());
            bytes.extend(n.to_be_bytes());
        } else {
            bytes.extend((-1_i32).to_be_bytes());
        }
    }
    bytes.extend((-1_i16).to_be_bytes());
    bytes
}

pub fn setup(root: &Path) -> Result {
    let values = Arc::new(Int32Array::from(ROWS.to_vec()));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)])),
        vec![values],
    )?;
    let ipc = root.join("ipc");
    let pq = root.join("parquet");
    let mut arrow = FileWriter::try_new(File::create(&ipc)?, &batch.schema())?;
    let mut parquet = ArrowWriter::try_new(File::create(&pq)?, batch.schema(), None)?;
    for slice in [batch.slice(0, 3), batch.slice(3, ROWS.len() - 3)] {
        arrow.write(&slice)?;
        parquet.write(&slice)?;
        parquet.flush()?;
    }
    arrow.finish()?;
    parquet.close()?;
    fs::write(root.join("pg-copy"), copy(ROWS))?;
    fs::write(root.join("jsonl"), b"{\"id\":null}\n")?;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../transcolumn/tests/fixtures");
    fs::copy(fixtures.join("direct.orc"), root.join("orc"))?;

    transcolumn::write_orc(
        FileReader::try_new(File::open(&ipc)?, None)?,
        root.join("integers.orc"),
        Default::default(),
    )?;

    // Use plain Vortex, since the Vortex -> Parquet path rejects user segments.
    Pair(Parquet, Vortex).api(&pq, &root.join("vortex"))?;
    for to in [Avro, Lance, ClickHouseNative] {
        Pair(Ipc, to).api(&ipc, &root.join(name(to)))?;
    }

    let matrix = root.join("matrix");
    fs::create_dir(&matrix)?;
    fs::copy(fixtures.join("tensors/matrix.arrow"), matrix.join("ipc"))?;
    fs::copy(fixtures.join("tensors/matrix.npy"), root.join("npy"))?;
    let safe = root.join("safetensors");
    fs::copy(fixtures.join("tensors/matrix.safetensors"), &safe)?;
    Pair(SafeTensors, Parquet).api(&safe, &matrix.join("parquet"))?;
    Pair(Ipc, Hdf5).api(&matrix.join("ipc"), &root.join("hdf5"))?;
    Pair(Ipc, Zarr).api(&matrix.join("ipc"), &root.join("zarr"))?;
    Ok(())
}

fn read(format: FileFormat, path: &Path) -> Result<Box<dyn RecordBatchReader>> {
    match format {
        Hdf5 => Ok(Box::new(transcolumn::hdf5::open(
            path,
            "/group/data",
            "embedding",
            1,
        )?)),
        Ipc => Ok(Box::new(FileReader::try_new(File::open(path)?, None)?)),
        Parquet => Ok(Box::new(
            ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?,
        )),
        Vortex => Ok(Box::new(transcolumn::open_vortex(path)?)),
        Avro => Ok(Box::new(transcolumn::avro::Reader::try_new(
            std::io::BufReader::new(File::open(path)?),
            3,
        )?)),
        Lance => Ok(transcolumn::lance::FILE.reader().unwrap()(path)?),
        _ => unreachable!(),
    }
}

pub fn check_table(format: FileFormat, path: &Path, rows: &[Option<i32>]) -> Result {
    match format {
        JsonLines => {
            let expected: String = rows
                .iter()
                .map(|id| format!("{}\n", json!({"id": id})))
                .collect();
            assert_eq!(fs::read_to_string(path)?, expected);
        }
        ClickHouseNative => check_native(&fs::read(path)?, rows),
        _ => {
            let reader = read(format, path)?;
            let expected = Schema::new(vec![Field::new("id", DataType::Int32, true)]);
            assert_eq!(reader.schema().as_ref(), &expected);
            let mut actual = Vec::new();
            for batch in reader {
                actual.extend(
                    batch?
                        .column(0)
                        .as_primitive::<arrow_array::types::Int32Type>()
                        .iter(),
                );
            }
            assert_eq!(actual, rows);
        }
    }
    Ok(())
}

// Revision zero, one nullable Int32 field, all lengths here fit a single varint byte.
fn check_native(mut input: &[u8], rows: &[Option<i32>]) {
    assert!(!input.is_empty());
    let mut actual = Vec::new();
    while !input.is_empty() {
        assert_eq!(input[0], 1);
        let n = usize::from(input[1]);
        input = input[2..]
            .strip_prefix(b"\x02id\x0fNullable(Int32)")
            .unwrap();
        let (mask, rest) = input.split_at(n);
        let (values, rest) = rest.split_at(n * 4);
        for (&flag, bytes) in mask.iter().zip(values.as_chunks::<4>().0) {
            assert!(flag <= 1);
            actual.push((flag == 0).then(|| i32::from_le_bytes(*bytes)));
        }
        input = rest;
    }
    assert_eq!(actual, rows);
}

fn chunks(path: &Path) -> Result<Vec<Vec<u8>>> {
    let bytes = fs::read(path)?;
    let reader = SerializedFileReader::new(File::open(path)?)?;
    assert_eq!(reader.num_row_groups(), 2);
    Ok(reader
        .metadata()
        .row_groups()
        .iter()
        .map(|group| {
            let (offset, length) = group.column(0).byte_range();
            bytes[offset as usize..(offset + length) as usize].to_vec()
        })
        .collect())
}

pub fn check(pair: Pair, input: &Path, output: &Path) -> Result {
    if pair.matrix() {
        return check_matrix(pair.1, output);
    }
    if pair.0 == Orc && pair.1 == Parquet {
        let reader = SerializedFileReader::new(File::open(output)?)?;
        assert_eq!(reader.metadata().file_metadata().num_rows(), 20_003);
        let group = reader.get_row_group(0)?;
        let mut pages = group.get_column_page_reader(0)?;
        // The fixture contains a 20,000-row page and a 3-row tail. The
        // direct route promises the same contiguous UTF-8 payload per page.
        for expected in [format!("{}中", "é".repeat(511)), "東京".to_owned()] {
            let page = pages.get_next_page()?.unwrap();
            assert_eq!(page.encoding(), Encoding::DELTA_LENGTH_BYTE_ARRAY);
            assert!(page.buffer().ends_with(expected.as_bytes()));
        }
        assert!(pages.get_next_page()?.is_none());
        for (index, row) in reader.get_row_iter(None)?.enumerate() {
            let row = row?;
            match index {
                0..=510 => assert_eq!(row.get_string(0)?, "é"),
                512 | 20_001 => assert!(row.is_null(0)?),
                513 => assert_eq!(row.get_string(0)?, "中"),
                20_002 => assert_eq!(row.get_string(0)?, "東京"),
                _ => assert_eq!(row.get_string(0)?, ""),
            }
        }
        return Ok(());
    }
    if pair.0 == Parquet && pair.1 == Parquet {
        assert_eq!(chunks(input)?, chunks(output)?);
    }
    check_table(pair.1, output, ROWS)
}

fn check_matrix(format: FileFormat, path: &Path) -> Result {
    // The independently generated 2x3 embedding contains -0, NaN with a
    // non-canonical payload and the smallest subnormal. Compare physical bits.
    let bits: [u32; 6] = [
        0x80000000, 0x3fc00000, 0x7fc12345, 0xc0100000, 0x42290000, 1,
    ];
    let bytes: Vec<_> = bits.into_iter().flat_map(u32::to_le_bytes).collect();
    match format {
        Npy => {
            // For this compact header the v1 writer matches numpy.save exactly.
            let expected = include_bytes!("../../../transcolumn/tests/fixtures/tensors/matrix.npy");
            assert_eq!(fs::read(path)?, expected);
        }
        SafeTensors => {
            let file = fs::read(path)?;
            let len = u64::from_le_bytes(file[..8].try_into()?) as usize;
            let (json, data) = file[8..].split_at(len);
            assert_eq!(
                serde_json::from_slice::<Value>(json)?,
                json!({
                    "embedding": {"dtype":"F32", "shape":[2,3], "data_offsets":[0,24]}
                })
            );
            assert_eq!(data, bytes);
        }
        Zarr => {
            let meta: Value = serde_json::from_reader(File::open(path.join("zarr.json"))?)?;
            assert_eq!(meta["shape"], json!([2, 3]));
            assert_eq!(meta["data_type"], "float32");
            assert_eq!(
                meta["chunk_grid"]["configuration"]["chunk_shape"],
                json!([1, 3])
            );
            assert_eq!(fs::read(path.join("c/0/0"))?, bytes[..12]);
            assert_eq!(fs::read(path.join("c/1/0"))?, bytes[12..]);
        }
        _ => {
            let reader = read(format, path)?;
            let schema = reader.schema();
            assert_eq!(schema.fields().len(), 1);
            let field = schema.field(0);
            assert_eq!(field.name(), "embedding");
            assert_eq!(field.metadata()["transcolumn.matrix.rows"], "2");
            assert_eq!(field.metadata()["transcolumn.matrix.order"], "C");
            assert_eq!(field.metadata()["transcolumn.matrix.byte_order"], "little");
            let mut actual = Vec::new();
            for batch in reader {
                let batch = batch?;
                let lists = batch.column(0).as_fixed_size_list();
                assert_eq!(lists.value_length(), 3);
                assert_eq!(lists.null_count(), 0);
                let floats = lists.values().as_primitive::<Float32Type>();
                assert_eq!(floats.null_count(), 0);
                actual.extend(floats.values().iter().map(|v| v.to_bits()));
            }
            assert_eq!(actual, bits);
        }
    }
    Ok(())
}

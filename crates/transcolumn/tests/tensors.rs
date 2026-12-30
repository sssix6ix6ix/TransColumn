#![cfg(feature = "ipc")]

#[cfg(feature = "hdf5")]
#[path = "tensors/hdf5.rs"]
mod hdf5;
#[path = "tensors/matrix.rs"]
mod matrix;
#[path = "tensors/npy.rs"]
mod npy;
#[path = "tensors/safetensors.rs"]
mod safetensors;

use std::io::Cursor;

use anyhow::{Context, Result, ensure};
use arrow_array::{
    Array,
    cast::AsArray,
    types::{Float32Type, Int64Type},
};
use arrow_ipc::{Precision, reader::FileReader, root_as_message};
use serde_json::json;

const NPY: &[u8] = include_bytes!("fixtures/tensors/matrix.npy");
const SAFE: &[u8] = include_bytes!("fixtures/tensors/matrix.safetensors");
const TENSOR: &[u8] = include_bytes!("fixtures/tensors/matrix.tensor");
const LIST: &[u8] = include_bytes!("fixtures/tensors/matrix.arrow");
const BITS: [[u32; 3]; 2] = [
    [0x80000000, 0x3fc00000, 0x7fc12345],
    [0xc0100000, 0x42290000, 0x00000001],
];
const SIZE: usize = size_of_val(&BITS);

// These checks describe the exact fixtures, not general-purpose file readers.
fn npy_payload(bytes: &[u8]) -> Result<&[u8]> {
    let rest = bytes.strip_prefix(b"\x93NUMPY\x01\x00").context("NPY v1")?;
    let (length, rest) = rest.split_first_chunk::<2>().context("NPY header length")?;
    let (header, data) = rest
        .split_at_checked(u16::from_le_bytes(*length).into())
        .context("NPY header")?;
    ensure!(
        header.ends_with(b"\n")
            && std::str::from_utf8(header)?.trim_end()
                == "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"
    );
    ensure!(data.len() == SIZE);
    Ok(data)
}

fn safe_payload(bytes: &[u8]) -> Result<&[u8]> {
    let (length, rest) = bytes
        .split_first_chunk::<8>()
        .context("SafeTensors length")?;
    let (header, data) = rest
        .split_at_checked(usize::try_from(u64::from_le_bytes(*length))?)
        .context("SafeTensors header")?;
    let fields: serde_json::Value = serde_json::from_slice(header)?;
    // Offsets are relative to the data section, not the file or its JSON.
    ensure!(fields["aux"] == json!({"dtype":"F32","shape":[1],"data_offsets":[0,4]}));
    ensure!(fields["embedding"] == json!({"dtype":"F32","shape":[2,3],"data_offsets":[4,4+SIZE]}));
    ensure!(data.len() == 4 + SIZE && data[..4] == 12.0f32.to_le_bytes());
    Ok(&data[4..])
}

fn tensor_payload(bytes: &[u8]) -> Result<&[u8]> {
    let rest = bytes.strip_prefix(&[0xff; 4]).context("IPC continuation")?;
    let (length, rest) = rest.split_first_chunk::<4>().context("IPC length")?;
    let (header, data) = rest
        .split_at_checked(usize::try_from(i32::from_le_bytes(*length))?)
        .context("IPC header")?;
    let message = root_as_message(header).map_err(|e| anyhow::anyhow!("IPC metadata: {e}"))?;
    let tensor = message.header_as_tensor().context("expected Tensor")?;
    let dtype = tensor.type_as_floating_point().context("expected float")?;
    ensure!(dtype.precision() == Precision::SINGLE);
    ensure!(tensor.shape().iter().map(|d| d.size()).eq([2, 3]));
    ensure!(tensor.strides().context("byte strides")?.iter().eq([12, 4]));
    ensure!(tensor.data().offset() == 0 && usize::try_from(tensor.data().length())? == SIZE);
    ensure!(usize::try_from(message.bodyLength())? == SIZE && data.len() == SIZE);
    Ok(data)
}

#[test]
fn identical_embedding_bits_in_three_containers_and_two_list_rows() -> Result<()> {
    let expected = BITS
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(npy_payload(NPY)?, expected);
    assert_eq!(safe_payload(SAFE)?, expected);
    assert_eq!(tensor_payload(TENSOR)?, expected);

    let mut reader = FileReader::try_new(Cursor::new(LIST), None)?;
    assert_eq!(reader.num_batches(), 1);
    let batch = reader.next().unwrap()?;
    let column = batch["embedding"].as_fixed_size_list();
    assert_eq!((column.len(), column.value_length()), (2, 3));
    assert_eq!(column.null_count(), 0);
    assert_eq!(column.values().null_count(), 0);
    for (i, row) in BITS.iter().enumerate() {
        let values = column.value(i);
        let floats = values.as_primitive::<Float32Type>();
        assert!(
            floats
                .values()
                .iter()
                .map(|f| f.to_bits())
                .eq(row.iter().copied())
        );
    }
    Ok(())
}

#[test]
fn incomplete_headers_and_wrong_payload_sizes_are_rejected() {
    for (data, read) in [
        (NPY, npy_payload as fn(&[u8]) -> Result<&[u8]>),
        (SAFE, safe_payload),
        (TENSOR, tensor_payload),
    ] {
        for end in 0..data.len() {
            assert!(read(&data[..end]).is_err(), "accepted {end} bytes");
        }
        let mut padded = data.to_vec();
        padded.push(0);
        assert!(read(&padded).is_err());
    }
}

#[test]
fn sparse_vectors_keep_dimension_coordinates_and_explicit_zeros() -> Result<()> {
    let input = Cursor::new(include_bytes!("fixtures/sparse.arrow"));
    let mut reader = FileReader::try_new(input, None)?;
    assert_eq!(reader.num_batches(), 1);
    let batch = reader.next().unwrap()?;
    assert_eq!((batch.num_columns(), batch.num_rows()), (3, 5));
    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
        assert!(!field.is_nullable());
        assert_eq!(column.null_count(), 0);
    }

    let sizes = batch["size"].as_primitive::<Int64Type>();
    let indices = batch["indices"].as_list::<i32>();
    let values = batch["values"].as_list::<i32>();
    let last = 1_i64 << 40;
    assert_eq!(sizes.values().as_ref(), &[0, 9, 9, 9, last + 1]);
    for list in [indices, values] {
        // Rows 0 and 1 store nothing. Row 2 stores one explicit zero.
        assert_eq!(list.value_offsets(), &[0, 0, 0, 1, 5, 7]);
        assert_eq!(list.values().null_count(), 0);
    }
    let coords = indices.values().as_primitive::<Int64Type>();
    assert_eq!(coords.values().as_ref(), &[2, 0, 2, 5, 8, 1, last]);
    let entries = values.values().as_primitive::<Float32Type>();
    let expected = [0.0_f32, 1.5, 0.0, -0.0, -2.25, -3.5, 0.25];
    let bits = entries.values().iter().map(|v| v.to_bits());
    assert_eq!(bits.collect::<Vec<_>>(), expected.map(f32::to_bits));
    Ok(())
}

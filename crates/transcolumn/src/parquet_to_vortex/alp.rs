//! Classic ALP transfer at the integer and exception boundary.

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use parquet::{
    basic::{ConvertedType, Encoding, Type},
    column::page::Page,
    schema::types::ColumnDescriptor,
    util::bit_util::BitReader,
};
use vortex::{
    array::{
        ExecutionCtx, IntoArray, arrays::PrimitiveArray, patches::Patches, validity::Validity,
    },
    buffer::{Buffer, BufferMut},
    encodings::alp::{ALP, ALPArray, Exponents},
};

/// Transfer a decompressed ALP page from the matching flat REQUIRED DOUBLE column.
///
/// Each Parquet vector becomes a separate Vortex array with its own scale and
/// local exception indices. The experiment accepts at most 2^20 rows and 4096
/// vectors per page. Unsupported layouts and malformed vectors return an error.
pub fn double_page(
    column: &ColumnDescriptor,
    page: &Page,
    ctx: &mut ExecutionCtx,
) -> Result<Vec<ALPArray>> {
    ensure!(
        column.physical_type() == Type::DOUBLE
            && column.logical_type_ref().is_none()
            && column.converted_type() == ConvertedType::NONE
            && column.path().parts().len() == 1
            && column.max_def_level() == 0
            && column.max_rep_level() == 0,
        "ALP transfer requires a flat REQUIRED DOUBLE"
    );
    match page {
        Page::DataPage {
            encoding: Encoding::ALP,
            ..
        } => {}
        Page::DataPageV2 {
            encoding: Encoding::ALP,
            num_nulls: 0,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            num_values,
            num_rows,
            ..
        } if num_values == num_rows => {}
        _ => bail!("expected a dense ALP data page"),
    }
    let data = page.buffer();
    ensure!(
        data.len() >= 7 && data[..2] == [0, 0],
        "expected classic ALP with bit-packed FOR"
    );
    ensure!((3..=15).contains(&data[2]), "invalid ALP vector size");
    let size = 1usize << data[2];
    let rows = u32::from_le_bytes(data[3..7].try_into()?) as usize;
    ensure!(
        rows == page.num_values() as usize && rows <= 1 << 20,
        "invalid or excessive ALP row count"
    );
    let count = rows.div_ceil(size);
    let body = data.slice(7..);
    ensure!(
        count <= 4096 && body.len() >= count * 4,
        "invalid ALP offset table"
    );

    // Offsets are relative to the start of the table, not the page header.
    let mut offsets = body[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes) as usize)
        .chain([body.len()]);
    let mut start = offsets.next().unwrap();
    ensure!(start == count * 4, "unexpected bytes before ALP vectors");
    let mut arrays = Vec::with_capacity(count);
    for (i, end) in offsets.enumerate() {
        ensure!(
            start < end && end <= body.len(),
            "invalid ALP vector {i} offsets"
        );
        let len = size.min(rows - i * size);
        arrays.push(
            vector(body.slice(start..end), len, ctx).with_context(|| format!("ALP vector {i}"))?,
        );
        start = end;
    }
    Ok(arrays)
}

fn vector(data: Bytes, len: usize, ctx: &mut ExecutionCtx) -> Result<ALPArray> {
    const HEADER: usize = 13;
    ensure!(data.len() >= HEADER, "truncated ALP vector");
    let (e, f) = (data[0], data[1]);
    let count = u16::from_le_bytes(data[2..4].try_into()?) as usize;
    let base = u64::from_le_bytes(data[4..12].try_into()?);
    let width = data[12] as usize;
    ensure!(
        f <= e && e <= 18 && width <= 64 && count <= len,
        "invalid ALP vector header"
    );
    let end = HEADER + (width * len).div_ceil(8);
    ensure!(
        data.len() == end + count * 10,
        "incorrect ALP vector length"
    );
    let patches = exceptions(&data[end..], count, len, ctx)?;
    let mut deltas = BufferMut::<u64>::zeroed(len);
    if width != 0 {
        let mut reader = BitReader::new(data.slice(HEADER..end));
        ensure!(
            reader.get_batch(deltas.as_mut_slice(), width) == len,
            "incomplete ALP deltas"
        );
    }
    // FOR spans the whole signed range. Reconstruct in unsigned arithmetic,
    // then reinterpret the bits, including placeholder slots for exceptions.
    for d in deltas.as_mut_slice() {
        *d = base.wrapping_add(*d);
    }
    let signed = Buffer::<i64>::from_byte_buffer(deltas.freeze().into_byte_buffer());
    let ints = PrimitiveArray::new(signed, Validity::NonNullable);
    Ok(ALP::try_new(
        ints.into_array(),
        Exponents { e, f },
        patches,
    )?)
}

fn exceptions(
    data: &[u8],
    count: usize,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> Result<Option<Patches>> {
    if count == 0 {
        return Ok(None);
    }
    let (indices, values) = data.split_at(count * 2);
    let mut pairs: Vec<_> = indices
        .as_chunks::<2>()
        .0
        .iter()
        .zip(values.as_chunks::<8>().0)
        .map(|(&index, &value)| (u16::from_le_bytes(index), f64::from_le_bytes(value)))
        .collect();
    // Vortex requires strictly increasing indices. Move each raw value with its index.
    pairs.sort_unstable_by_key(|p| p.0);
    ensure!(
        usize::from(pairs.last().unwrap().0) < len && pairs.windows(2).all(|p| p[0].0 != p[1].0),
        "invalid or duplicate ALP exception position"
    );
    let indices = PrimitiveArray::from_iter(pairs.iter().map(|p| p.0));
    let values = PrimitiveArray::from_iter(pairs.iter().map(|p| p.1));
    Ok(Some(Patches::new(
        len,
        0,
        indices.into_array(),
        values.into_array(),
        None,
        ctx,
    )?))
}

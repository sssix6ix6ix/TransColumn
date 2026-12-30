use std::fs::File;
use std::io::{self, Seek, Write};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{BloomFilterHeader, thrift::protocol::TCompactInputProtocol};

use crate::parquet::format::{ColumnMetaData, RecordingReader};
use crate::parquet::input::Input;

pub(super) fn process(
    input: &mut Input,
    out: Option<&mut File>,
    meta: &mut ColumnMetaData,
) -> Result<()> {
    let Some(offset) = meta.bloom_filter_offset else {
        ensure!(
            meta.bloom_filter_length.is_none(),
            "missing Bloom filter offset"
        );
        return Ok(());
    };
    let available = i64::try_from(input.data_end())?
        .checked_sub(offset)
        .context("invalid Bloom filter offset")?;
    let mut range = input.range(offset, available)?;
    let mut bytes = Vec::new();
    let reader = RecordingReader {
        input: &mut range,
        bytes: &mut bytes,
    };
    let header =
        BloomFilterHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(reader, 1 << 20))?;
    let bitset_len = u64::try_from(header.num_bytes)?;
    ensure!(
        bitset_len > 0 && bitset_len % 32 == 0 && bitset_len <= range.limit(),
        "invalid split-block Bloom filter size"
    );
    // Older writers store the bitset length only in the filter header.
    let len = i32::try_from(bytes.len() as u64 + bitset_len)?;
    ensure!(
        meta.bloom_filter_length.is_none_or(|n| n == len),
        "inconsistent Bloom filter length"
    );
    meta.bloom_filter_length = Some(len);
    let Some(out) = out else { return Ok(()) };
    meta.bloom_filter_offset = Some(out.stream_position()?.try_into()?);
    out.write_all(&bytes)?;
    ensure!(
        io::copy(&mut std::io::Read::take(range, bitset_len), out)? == bitset_len,
        "truncated Bloom filter"
    );
    Ok(())
}

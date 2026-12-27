//! Validate portable Roaring64 in place. Walk container headers and check their
//! encodings without expanding runs, materializing row IDs or rewriting bitmaps.
use anyhow::{Context, Result, bail, ensure};

pub(super) const MAGIC: u32 = 1_681_511_377;

fn take<'a>(input: &mut &'a [u8], size: usize) -> Result<&'a [u8]> {
    input.split_off(..size).context("truncated Roaring data")
}

fn word(input: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into()?))
}

pub(super) fn validate(mut input: &[u8], cardinality: u64, rows: u64) -> Result<()> {
    ensure!(word(&mut input)? == MAGIC, "expected portable DV magic");
    let maps = u64::from_le_bytes(take(&mut input, 8)?.try_into()?);
    let mut previous = None;
    let mut total = 0;
    for _ in 0..maps {
        let high = word(&mut input)?;
        // Iceberg materializes an array including holes up to the largest key.
        ensure!(high <= u16::MAX as u32, "unsupported sparse high key");
        ensure!(
            previous.is_none_or(|key| key < high),
            "unordered Roaring64 keys"
        );
        previous = Some(high);
        total += bitmap(&mut input, u64::from(high) << 32, rows)?;
    }
    ensure!(input.is_empty(), "trailing Roaring data");
    ensure!(total == cardinality, "Delta cardinality mismatch");
    Ok(())
}

fn bitmap(input: &mut &[u8], base: u64, rows: u64) -> Result<u64> {
    let start = input.len();
    let cookie = word(input)?;
    let (size, runs) = match cookie {
        12346 => (word(input)? as usize, None),
        n if n as u16 == 12347 => {
            let size = (n >> 16) as usize + 1;
            let flags = take(input, size.div_ceil(8))?;
            ensure!(flags.iter().any(|&b| b != 0), "missing run containers");
            ensure!(
                size.is_multiple_of(8) || flags[size / 8] >> (size % 8) == 0,
                "bad run flags"
            );
            (size, Some(flags))
        }
        _ => bail!("invalid Roaring32 cookie"),
    };
    ensure!(size <= 65536, "excessive Roaring container count");
    let headers = take(input, 4 * size)?;
    let mut offsets = if runs.is_none() || size >= 4 {
        take(input, 4 * size)?
    } else {
        &[]
    };
    let mut previous = None;
    let mut total = 0;
    for (i, &[a, b, c, d]) in headers.as_chunks::<4>().0.iter().enumerate() {
        if !offsets.is_empty() {
            ensure!(
                word(&mut offsets)? as usize == start - input.len(),
                "invalid container offset"
            );
        }
        let key = u16::from_le_bytes([a, b]);
        ensure!(previous.is_none_or(|k| k < key), "unordered container keys");
        previous = Some(key);
        let count = u16::from_le_bytes([c, d]) as usize + 1;
        let run = runs.is_some_and(|flags| flags[i / 8] & (1 << (i % 8)) != 0);
        let last = container(input, count, run)?;
        let position = base | (u64::from(key) << 16) | u64::from(last);
        ensure!(position < rows, "deletion outside data file");
        total += count as u64;
    }
    Ok(total)
}

// Return the highest low 16 bits only after verifying the declared cardinality.
fn container(input: &mut &[u8], count: usize, run: bool) -> Result<u16> {
    if run {
        return run_end(input, count);
    }
    if count <= 4096 {
        let data = take(input, count * 2)?;
        let mut last = 0;
        for (i, &bytes) in data.as_chunks::<2>().0.iter().enumerate() {
            let value = u16::from_le_bytes(bytes);
            ensure!(i == 0 || value > last, "unordered Roaring array");
            last = value;
        }
        return Ok(last);
    }
    let data = take(input, 8192)?;
    let mut actual = 0;
    let mut last = 0;
    for (i, &bytes) in data.as_chunks::<8>().0.iter().enumerate() {
        let bits = u64::from_le_bytes(bytes);
        actual += bits.count_ones() as usize;
        if bits != 0 {
            last = i * 64 + 63 - bits.leading_zeros() as usize;
        }
    }
    ensure!(actual == count, "bitmap cardinality mismatch");
    Ok(last as u16)
}

fn run_end(input: &mut &[u8], count: usize) -> Result<u16> {
    let runs = u16::from_le_bytes(take(input, 2)?.try_into()?) as usize;
    let mut last = None;
    let mut remaining = count;
    for &[a, b, c, d] in take(input, runs * 4)?.as_chunks::<4>().0 {
        let start = u16::from_le_bytes([a, b]);
        let delta = u16::from_le_bytes([c, d]);
        ensure!(
            last.is_none_or(|end: u16| start > end.saturating_add(1)),
            "invalid run order"
        );
        last = Some(start.checked_add(delta).context("run overflow")?);
        remaining = remaining
            .checked_sub(delta as usize + 1)
            .context("excessive run length")?;
    }
    ensure!(remaining == 0, "run cardinality mismatch");
    last.context("empty run container")
}

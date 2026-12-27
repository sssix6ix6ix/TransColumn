//! ORC streams have independent compression blocks with 3-byte headers.
use super::proto::PostScript;
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

#[derive(Clone, Copy)]
enum Codec {
    None,
    Snappy,
    Lz4,
    Zstd,
}

pub(super) struct Streams {
    codec: Codec,
    block_size: usize,
}

pub(super) fn read(file: &mut File, range: Range<u64>, limit: usize) -> Result<Vec<u8>> {
    let len = range
        .end
        .checked_sub(range.start)
        .context("invalid ORC range")?;
    ensure!(len <= limit as u64, "ORC stream exceeds {limit} bytes");
    file.seek(SeekFrom::Start(range.start))?;
    let mut data = Vec::with_capacity(len as usize);
    file.take(len).read_to_end(&mut data)?;
    ensure!(data.len() as u64 == len, "truncated ORC stream");
    Ok(data)
}

impl Streams {
    pub(super) fn new(ps: &PostScript) -> Result<Self> {
        let codec = match ps.compression {
            0 => Codec::None,
            2 => Codec::Snappy,
            4 => Codec::Lz4,
            5 => Codec::Zstd,
            other => bail!("unsupported ORC compression {other}"),
        };
        let block_size = usize::try_from(ps.block_size.unwrap_or(256 * 1024))?;
        ensure!(
            matches!(codec, Codec::None) || (1..=1 << 23).contains(&block_size),
            "invalid ORC block size"
        );
        Ok(Self { codec, block_size })
    }

    pub(super) fn uncompressed(&self) -> bool {
        matches!(self.codec, Codec::None)
    }

    pub(super) fn load(&self, file: &mut File, range: Range<u64>, limit: usize) -> Result<Vec<u8>> {
        let raw = read(file, range, limit)?;
        if self.uncompressed() {
            return Ok(raw);
        }
        let mut input = raw.as_slice();
        let mut out = Vec::new();
        while !input.is_empty() {
            let (&[a, b, c], rest) = input
                .split_first_chunk::<3>()
                .context("truncated ORC block header")?;
            input = rest;
            let header = u32::from_le_bytes([a, b, c, 0]) as usize;
            let len = header >> 1;
            ensure!(
                len > 0 && len <= self.block_size,
                "invalid ORC block length"
            );
            let block = input.split_off(..len).context("truncated ORC block")?;
            if header & 1 != 0 {
                ensure!(len <= limit - out.len(), "ORC stream too large");
                out.extend_from_slice(block);
            } else {
                let start = out.len();
                out.resize(start + self.block_size.min(limit - start), 0);
                let buf = &mut out[start..];
                let n = match self.codec {
                    Codec::Snappy => snap::raw::Decoder::new().decompress(block, buf)?,
                    Codec::Lz4 => lz4_flex::block::decompress_into(block, buf)?,
                    Codec::Zstd => zstd::bulk::decompress_to_buffer(block, buf)?,
                    Codec::None => unreachable!(),
                };
                out.truncate(start + n);
            }
        }
        Ok(out)
    }
}

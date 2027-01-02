//! ORC streams have independent compression blocks with 3-byte headers.
use super::proto::PostScript;
use anyhow::{Context, Result, bail, ensure};
use flate2::{Decompress, FlushDecompress, Status};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

#[derive(Clone, Copy)]
enum Codec {
    None,
    Deflate,
    Snappy,
    Lz4,
    Zstd,
}

// ORC calls compression kind 1 ZLIB but stores a raw Deflate stream per
// block. Neither a zlib header/Adler-32 nor a GZIP member belongs here.
fn inflate_block(block: &[u8], buf: &mut [u8]) -> Result<usize> {
    let mut decoder = Decompress::new(false);
    let status = decoder
        .decompress(block, buf, FlushDecompress::Finish)
        .context("invalid ORC raw Deflate block")?;
    ensure!(
        status == Status::StreamEnd,
        "truncated ORC Deflate block or decompressed size exceeds {} bytes",
        buf.len()
    );
    ensure!(
        decoder.total_in() == block.len() as u64,
        "trailing bytes in ORC Deflate block"
    );
    Ok(decoder.total_out() as usize)
}

pub(super) struct Streams {
    codec: Codec,
    block_size: usize,
    pub(super) bytes_read: u64,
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
            1 => Codec::Deflate,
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
        Ok(Self {
            codec,
            block_size,
            bytes_read: 0,
        })
    }

    pub(super) fn uncompressed(&self) -> bool {
        matches!(self.codec, Codec::None)
    }

    pub(super) fn load(
        &mut self,
        file: &mut File,
        range: Range<u64>,
        limit: usize,
    ) -> Result<Vec<u8>> {
        let raw = read(file, range, limit)?;
        self.bytes_read += raw.len() as u64;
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
                    Codec::Deflate => inflate_block(block, buf)?,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deflate_requires_one_complete_raw_block_within_the_limit() -> Result<()> {
        // Python zlib.compress(b"A" * 64) and gzip.compress(..., mtime=0).
        let zlib = b"x\x9cst\xa4\x0c\x00\x00\x10~\x10A";
        let gzip = b"\x1f\x8b\x08\0\0\0\0\0\x02\x03st\xa4\x0c\0\0<bLA@\0\0\0";
        let raw = &zlib[2..8];
        let mut buf = [0; 64];
        assert_eq!(inflate_block(raw, &mut buf)?, 64);
        assert_eq!(buf, [b'A'; 64]);
        assert!(inflate_block(raw, &mut buf[..63]).is_err());
        for invalid in [&zlib[..], &gzip[..], &raw[..5], &zlib[2..9]] {
            assert!(inflate_block(invalid, &mut buf).is_err());
        }
        Ok(())
    }
}

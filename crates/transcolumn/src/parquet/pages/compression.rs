use std::{
    borrow::Cow,
    io::{Read, Write},
};

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::CompressionCodec as Codec;

/// Parquet compression for dictionary and data pages.
#[derive(Clone, Copy, Debug)]
pub enum Compression {
    Uncompressed,
    Snappy,
    Gzip,
    Brotli,
    Lz4Raw,
    Zstd,
}

impl Compression {
    pub(crate) const BROTLI_QUALITY: u32 = 5;
    pub(crate) const ZSTD_LEVEL: i32 = 3;

    pub(in crate::parquet) fn id(self) -> Codec {
        match self {
            Self::Uncompressed => Codec::UNCOMPRESSED,
            Self::Snappy => Codec::SNAPPY,
            Self::Gzip => Codec::GZIP,
            Self::Brotli => Codec::BROTLI,
            Self::Lz4Raw => Codec::LZ4_RAW,
            Self::Zstd => Codec::ZSTD,
        }
    }

    pub(in crate::parquet) fn from_id(codec: Codec) -> Option<Self> {
        match codec {
            Codec::UNCOMPRESSED => Some(Self::Uncompressed),
            Codec::SNAPPY => Some(Self::Snappy),
            Codec::GZIP => Some(Self::Gzip),
            Codec::BROTLI => Some(Self::Brotli),
            Codec::LZ4_RAW => Some(Self::Lz4Raw),
            Codec::ZSTD => Some(Self::Zstd),
            _ => None,
        }
    }

    pub(super) fn encode(self, values: Cow<'_, [u8]>) -> Result<Vec<u8>> {
        let bytes = values.as_ref();
        Ok(match self {
            Self::Uncompressed => values.into_owned(),
            Self::Snappy => snap::raw::Encoder::new().compress_vec(bytes)?,
            Self::Gzip => {
                let mut encoder = flate2::write::GzEncoder::new(Vec::new(), Default::default());
                encoder.write_all(bytes)?;
                encoder.finish()?
            }
            Self::Brotli => {
                let mut encoder =
                    brotli::CompressorWriter::new(Vec::new(), 4096, Self::BROTLI_QUALITY, 22);
                encoder.write_all(bytes)?;
                encoder.finish()?
            }
            Self::Lz4Raw => lz4_flex::block::compress(bytes),
            Self::Zstd => zstd::bulk::compress(bytes, Self::ZSTD_LEVEL)?,
        })
    }
}

// Probe one byte past the declared size to detect overflow and force the
// decoder to consume the trailer even when the last value filled the page.
fn read_stream(reader: impl Read, size: usize) -> Result<Vec<u8>> {
    let mut decoded = Vec::new();
    reader.take(size as u64 + 1).read_to_end(&mut decoded)?;
    ensure!(
        decoded.len() <= size,
        "uncompressed page exceeds {size} bytes"
    );
    Ok(decoded)
}

pub(super) fn decode(codec: Codec, bytes: &[u8], size: usize) -> Result<Cow<'_, [u8]>> {
    // parquet-mr can omit the compressed stream entirely for an all-null page.
    if bytes.is_empty() && size == 0 {
        return Ok(Cow::Borrowed(bytes));
    }
    let decoded = match codec {
        Codec::UNCOMPRESSED => {
            ensure!(bytes.len() == size, "incorrect uncompressed page size");
            return Ok(Cow::Borrowed(bytes));
        }
        Codec::SNAPPY => {
            ensure!(
                snap::raw::decompress_len(bytes)? == size,
                "invalid Snappy length"
            );
            snap::raw::Decoder::new().decompress_vec(bytes)?
        }
        // Parquet permits concatenated GZIP members. Validate CRC32 and
        // ISIZE for each member, independently of the optional page CRC.
        Codec::GZIP => read_stream(flate2::bufread::MultiGzDecoder::new(bytes), size)
            .context("invalid Parquet GZIP stream")?,
        Codec::BROTLI => {
            let mut reader = brotli::Decompressor::new(bytes, 4096);
            let decoded =
                read_stream(&mut reader, size).context("invalid Parquet Brotli stream")?;
            // The first EOF marks the end of the stream. A second read
            // reports trailing bytes already buffered by the decoder.
            ensure!(
                reader.get_ref().is_empty()
                    && reader
                        .read(&mut [0])
                        .context("trailing bytes in Parquet Brotli page")?
                        == 0,
                "excess data in Parquet Brotli page"
            );
            decoded
        }
        Codec::LZ4_RAW => lz4_flex::block::decompress(bytes, size)?,
        Codec::ZSTD => zstd::bulk::decompress(bytes, size)?,
        _ => bail!("unsupported source compression {codec:?}"),
    };
    ensure!(decoded.len() == size, "incorrect uncompressed page size");
    Ok(Cow::Owned(decoded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressed_pages_require_a_complete_stream_and_exact_size() -> Result<()> {
        for codec in [Compression::Gzip, Compression::Brotli] {
            for input in [&[][..], &[42; 65536]] {
                let size = input.len();
                let mut bytes = codec.encode(Cow::Borrowed(input))?;
                assert_eq!(decode(codec.id(), &bytes, size)?.as_ref(), input);
                assert!(decode(codec.id(), &bytes, size + 1).is_err());
                if size > 0 {
                    assert!(decode(codec.id(), &bytes, size - 1).is_err());
                    assert!(decode(codec.id(), &bytes[..bytes.len() - 1], size).is_err());
                }
                bytes.push(0);
                assert!(decode(codec.id(), &bytes, size).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn gzip_checks_each_member_and_rejects_other_deflate_framings() -> Result<()> {
        let member = Compression::Gzip.encode(Cow::Borrowed(b"hello"))?;
        let bytes = member.repeat(2);
        assert_eq!(decode(Codec::GZIP, &bytes, 10)?.as_ref(), b"hellohello");
        for end in [member.len(), bytes.len()] {
            for field in [8, 4] {
                let mut bad = bytes.clone();
                bad[end - field] ^= 1; // CRC32 or ISIZE
                assert!(decode(Codec::GZIP, &bad, 10).is_err());
            }
        }
        // Python zlib.compress(b"A" * 64), with and without RFC 1950.
        let zlib = b"x\x9cst\xa4\x0c\x00\x00\x10~\x10A";
        for stream in [&zlib[..], &zlib[2..8]] {
            assert!(decode(Codec::GZIP, stream, 64).is_err());
        }
        Ok(())
    }

    #[test]
    fn uncompressed_output_reuses_the_decode_buffer() -> Result<()> {
        let values = vec![42; 1 << 20];
        let address = values.as_ptr();
        let output = Compression::Uncompressed.encode(Cow::Owned(values))?;
        assert_eq!(output.as_ptr(), address);
        Ok(())
    }
}

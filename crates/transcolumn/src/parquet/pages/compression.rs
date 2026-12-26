use std::borrow::Cow;

use anyhow::{Result, bail, ensure};
use polars_parquet_format::CompressionCodec as Codec;

/// Parquet compression for dictionary and data pages.
#[derive(Clone, Copy, Debug)]
pub enum Compression {
    Uncompressed,
    Snappy,
    Lz4Raw,
    Zstd,
}

impl Compression {
    pub(in crate::parquet) fn id(self) -> Codec {
        match self {
            Self::Uncompressed => Codec::UNCOMPRESSED,
            Self::Snappy => Codec::SNAPPY,
            Self::Lz4Raw => Codec::LZ4_RAW,
            Self::Zstd => Codec::ZSTD,
        }
    }

    pub(super) fn encode(self, values: Cow<'_, [u8]>) -> Result<Vec<u8>> {
        let bytes = values.as_ref();
        Ok(match self {
            Self::Uncompressed => values.into_owned(),
            Self::Snappy => snap::raw::Encoder::new().compress_vec(bytes)?,
            Self::Lz4Raw => lz4_flex::block::compress(bytes),
            Self::Zstd => zstd::bulk::compress(bytes, 3)?,
        })
    }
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
    fn uncompressed_output_reuses_the_decode_buffer() -> Result<()> {
        let values = vec![42; 1 << 20];
        let address = values.as_ptr();
        let output = Compression::Uncompressed.encode(Cow::Owned(values))?;
        assert_eq!(output.as_ptr(), address);
        Ok(())
    }
}

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{
    ColumnMetaData, CompressionCodec as Codec, OffsetIndex, PageHeader, PageType,
    thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol},
};
use std::fs::File;
use std::io::{Read, Seek, Take, Write};

/// Parquet compression for dictionary and data pages.
#[derive(Clone, Copy, Debug)]
pub enum Compression {
    Uncompressed,
    Snappy,
    Lz4Raw,
    Zstd,
}

impl Compression {
    pub(super) fn id(self) -> Codec {
        match self {
            Self::Uncompressed => Codec::UNCOMPRESSED,
            Self::Snappy => Codec::SNAPPY,
            Self::Lz4Raw => Codec::LZ4_RAW,
            Self::Zstd => Codec::ZSTD,
        }
    }

    fn encode(self, bytes: &[u8]) -> Result<Vec<u8>> {
        Ok(match self {
            Self::Uncompressed => bytes.to_vec(),
            Self::Snappy => snap::raw::Encoder::new().compress_vec(bytes)?,
            Self::Lz4Raw => lz4_flex::block::compress(bytes),
            Self::Zstd => zstd::bulk::compress(bytes, 3)?,
        })
    }
}

fn decode(codec: Codec, bytes: &[u8], size: usize) -> Result<Vec<u8>> {
    let decoded = match codec {
        Codec::UNCOMPRESSED => bytes.to_vec(),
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
    Ok(decoded)
}

fn payload(
    header: &mut PageHeader,
    bytes: &[u8],
    mut source: Codec,
    target: Compression,
) -> Result<Vec<u8>> {
    if let Some(crc) = header.crc {
        ensure!(crc32fast::hash(bytes) == crc as u32, "page CRC mismatch");
    }
    let size = usize::try_from(header.uncompressed_page_size)?;
    let mut prefix = 0;
    if header.type_ == PageType::DATA_PAGE_V2 {
        let v2 = header
            .data_page_header_v2
            .as_mut()
            .context("missing V2 header")?;
        prefix = usize::try_from(v2.repetition_levels_byte_length)?
            + usize::try_from(v2.definition_levels_byte_length)?;
        ensure!(
            prefix <= bytes.len() && prefix <= size,
            "invalid V2 level lengths"
        );
        if !v2.is_compressed.unwrap_or(true) {
            source = Codec::UNCOMPRESSED;
        }
        v2.is_compressed = Some(target.id() != Codec::UNCOMPRESSED);
    }
    let values = decode(source, &bytes[prefix..], size - prefix)?;
    let mut result = bytes[..prefix].to_vec();
    result.extend(target.encode(&values)?);
    header.compressed_page_size = result.len().try_into()?;
    header.crc = header.crc.map(|_| crc32fast::hash(&result) as i32);
    Ok(result)
}

fn read_page(data: &mut Take<impl Read>) -> Result<(PageHeader, Vec<u8>)> {
    let header =
        PageHeader::read_from_in_protocol(&mut TCompactInputProtocol::new(&mut *data, 16 << 20))?;
    let len = u64::try_from(header.compressed_page_size)?;
    ensure!(len <= data.limit(), "truncated page");
    let mut bytes = Vec::new();
    (&mut *data).take(len).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == len, "short page");
    Ok((header, bytes))
}

fn data_values(header: &PageHeader) -> Result<i32> {
    match header.type_ {
        PageType::DATA_PAGE => Ok(header
            .data_page_header
            .as_ref()
            .context("missing V1 header")?
            .num_values),
        PageType::DATA_PAGE_V2 => Ok(header
            .data_page_header_v2
            .as_ref()
            .context("missing V2 header")?
            .num_values),
        _ => bail!("unsupported page type {:?}", header.type_),
    }
}

pub(super) fn rewrite(
    data: &mut Take<impl Read>,
    out: &mut File,
    meta: &mut ColumnMetaData,
    mut index: Option<&mut OffsetIndex>,
    target: Compression,
) -> Result<()> {
    let start = i64::try_from(out.stream_position()?)?;
    let mut position = start;
    let mut pages = 0;
    let mut values = 0i64;
    let mut dictionary = false;
    let mut raw_size = 0i64;
    while data.limit() > 0 {
        let (mut header, bytes) = read_page(data)?;
        let body = payload(&mut header, &bytes, meta.codec, target)?;
        let mut buf = Vec::new();
        header.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut buf))?;
        let size = i64::try_from(buf.len() + body.len())?;
        if header.type_ == PageType::DICTIONARY_PAGE {
            ensure!(
                position == start && header.dictionary_page_header.is_some(),
                "invalid dictionary page"
            );
            dictionary = true;
        } else {
            let count = data_values(&header)?;
            ensure!(count >= 0, "negative page value count");
            values = values
                .checked_add(count.into())
                .context("value count overflow")?;
            if pages == 0 {
                meta.data_page_offset = position;
            }
            if let Some(idx) = &mut index {
                let location = idx
                    .page_locations
                    .get_mut(pages)
                    .context("short offset index")?;
                location.offset = position;
                location.compressed_page_size = size.try_into()?;
            }
            pages += 1;
        }
        out.write_all(&buf)?;
        out.write_all(&body)?;
        position += size;
        raw_size += buf.len() as i64 + i64::from(header.uncompressed_page_size);
    }
    ensure!(
        dictionary == meta.dictionary_page_offset.is_some() && values == meta.num_values,
        "inconsistent column pages"
    );
    ensure!(
        index.is_none_or(|idx| idx.page_locations.len() == pages),
        "incorrect page index length"
    );
    if pages == 0 {
        meta.data_page_offset = position;
    }
    meta.codec = target.id();
    meta.total_compressed_size = position - start;
    meta.total_uncompressed_size = raw_size;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars_parquet_format::{DataPageHeaderV2, Encoding};

    #[test]
    fn v2_uncompressed_values_in_compressed_chunk_and_crc() -> Result<()> {
        let bytes = [2, 0, 2, 1, 42, 0, 0, 0];
        let v2 = DataPageHeaderV2::new(1, 0, 1, Encoding::PLAIN, 2, 2, false, None);
        let mut header = PageHeader::new(
            PageType::DATA_PAGE_V2,
            8,
            8,
            Some(crc32fast::hash(&bytes) as i32),
            None,
            None,
            None,
            v2,
        );
        let encoded = payload(&mut header, &bytes, Codec::ZSTD, Compression::Snappy)?;
        assert_eq!(&encoded[..4], &bytes[..4]);
        assert_eq!(header.crc, Some(crc32fast::hash(&encoded) as i32));
        assert_eq!(
            header.data_page_header_v2.as_ref().unwrap().is_compressed,
            Some(true)
        );
        let mut damaged = encoded.clone();
        damaged[0] ^= 1;
        assert!(
            payload(
                &mut header,
                &damaged,
                Codec::SNAPPY,
                Compression::Uncompressed
            )
            .is_err()
        );
        assert_eq!(
            payload(
                &mut header,
                &encoded,
                Codec::SNAPPY,
                Compression::Uncompressed
            )?,
            bytes
        );
        assert_eq!(
            header.data_page_header_v2.unwrap().is_compressed,
            Some(false)
        );
        Ok(())
    }
}

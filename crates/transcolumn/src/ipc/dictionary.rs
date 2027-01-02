//! Store original dictionary positions, including unused entries.
//! The general Arrow writer can re-intern values or switch to PLAIN data pages.
use std::fs::File;

use anyhow::{Context, Result};
use arrow_array::{Array, PrimitiveArray, cast::AsArray, types::ArrowDictionaryKeyType};
use arrow_buffer::ArrowNativeType;
use arrow_schema::DataType;
use bytes::Bytes;
use parquet::{
    basic::{Encoding, PageType},
    column::writer::ColumnCloseResult,
    encodings::{levels::LevelEncoder, rle::RleEncoder},
    file::{
        metadata::{ColumnChunkMetaData, OffsetIndexBuilder, PageEncodingStats},
        properties::DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT,
        statistics::Statistics,
        writer::SerializedRowGroupWriter,
    },
    schema::types::ColumnDescPtr,
};
use polars_parquet_format::{
    DataPageHeader, DictionaryPageHeader, Encoding as WireEncoding, PageHeader,
    PageType as WirePageType, thrift::protocol::TCompactOutputProtocol,
};

fn dictionary_page(values: &dyn Array) -> Result<Vec<u8>> {
    let (offsets, data) = match values.data_type() {
        DataType::Utf8 => {
            let strings = values.as_string::<i32>();
            (strings.value_offsets(), strings.value_data())
        }
        DataType::Binary => {
            let bytes = values.as_binary::<i32>();
            (bytes.value_offsets(), bytes.value_data())
        }
        _ => unreachable!("checked by Target::Parquet"),
    };
    let count = i32::try_from(values.len())?;
    let size = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(offsets[values.len()] - offsets[0]))
        .context("dictionary page exceeds Parquet's signed 32-bit size")?;
    let page = PageHeader::new(
        WirePageType::DICTIONARY_PAGE,
        size,
        size,
        None,
        None,
        None,
        DictionaryPageHeader::new(count, WireEncoding::PLAIN, None),
        None,
    );
    let mut bytes = Vec::new();
    page.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut bytes))?;
    bytes.try_reserve(size as usize)?;
    for pair in offsets.windows(2) {
        bytes.extend_from_slice(&(pair[1] - pair[0]).to_le_bytes());
        bytes.extend_from_slice(&data[pair[0] as usize..pair[1] as usize]);
    }
    Ok(bytes)
}

fn data_page<K: ArrowDictionaryKeyType>(
    keys: &PrimitiveArray<K>,
    count: usize,
    optional: bool,
    bytes: &mut Vec<u8>,
) -> Result<()> {
    let width = (usize::BITS - count.saturating_sub(1).leading_zeros()).max(1) as u8;
    let mut levels = optional.then(|| LevelEncoder::v1_streaming(1));
    let mut codes = RleEncoder::new(width, RleEncoder::max_buffer_size(width, keys.len()));
    for key in keys {
        if let Some(levels) = &mut levels {
            levels.put_with_observer(&[i16::from(key.is_some())], |_, _| {});
        }
        if let Some(key) = key {
            let code = key
                .to_usize()
                .filter(|&i| i < count)
                .context("invalid dictionary key")?;
            codes.put(code as u64);
        }
    }
    let levels = levels.map(LevelEncoder::consume).unwrap_or_default();
    let codes = codes.consume();
    let size = i32::try_from(levels.len() + 1 + codes.len())?;
    let header = DataPageHeader::new(
        keys.len().try_into()?,
        WireEncoding::RLE_DICTIONARY,
        WireEncoding::RLE,
        WireEncoding::RLE,
        None,
    );
    let page = PageHeader::new(
        WirePageType::DATA_PAGE,
        size,
        size,
        None,
        header,
        None,
        None,
        None,
    );
    page.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut *bytes))?;
    bytes.extend_from_slice(&levels);
    bytes.push(width);
    bytes.extend_from_slice(&codes);
    Ok(())
}

pub(super) fn append(
    array: &dyn Array,
    desc: ColumnDescPtr,
    group: &mut SerializedRowGroupWriter<'_, File>,
) -> Result<()> {
    let values = array.as_any_dictionary().values();
    let mut bytes = dictionary_page(values.as_ref())?;
    let data_offset = i64::try_from(bytes.len())?;
    let mut index = OffsetIndexBuilder::new();
    for start in (0..array.len()).step_by(DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT) {
        let rows = (array.len() - start).min(DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT);
        let offset = bytes.len();
        arrow_array::downcast_dictionary_array! {
            array => {
                data_page(&array.keys().slice(start, rows), values.len(), desc.max_def_level() == 1, &mut bytes)?;
            }
            _ => unreachable!("checked by Target::Parquet"),
        }
        index.append_row_count(rows as i64);
        index.append_offset_and_size(i64::try_from(offset)?, (bytes.len() - offset).try_into()?);
    }
    let index = index.build();
    let total = i64::try_from(bytes.len())?;
    let mut encodings = vec![Encoding::PLAIN, Encoding::RLE_DICTIONARY];
    if desc.max_def_level() == 1 {
        encodings.push(Encoding::RLE);
    }
    let metadata = ColumnChunkMetaData::builder(desc)
        .set_num_values(array.len() as i64)
        .set_total_compressed_size(total)
        .set_total_uncompressed_size(total)
        .set_dictionary_page_offset(Some(0))
        .set_data_page_offset(data_offset)
        .set_encodings(encodings)
        .set_page_encoding_stats(vec![
            PageEncodingStats {
                page_type: PageType::DICTIONARY_PAGE,
                encoding: Encoding::PLAIN,
                count: 1,
            },
            PageEncodingStats {
                page_type: PageType::DATA_PAGE,
                encoding: Encoding::RLE_DICTIONARY,
                count: index.page_locations().len().try_into()?,
            },
        ])
        .set_statistics(Statistics::byte_array(
            None,
            None,
            None,
            Some(array.null_count() as u64),
            false,
        ))
        .build()?;
    group.append_column(
        &Bytes::from(bytes),
        ColumnCloseResult {
            metadata,
            bytes_written: total as u64,
            rows_written: array.len() as u64,
            offset_index: Some(index),
            column_index: None,
            bloom_filter: None,
        },
    )?;
    Ok(())
}

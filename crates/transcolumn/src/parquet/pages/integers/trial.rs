use std::borrow::Cow;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{
    DictionaryPageHeader, Encoding, OffsetIndex, PageEncodingStats, PageType,
    thrift::protocol::TCompactOutputProtocol,
};

use super::{IntegerPages, Page, delta, dictionary::Dictionary};
use crate::parquet::{
    Compression,
    format::{ColumnChunk, ColumnMetaData, PageHeader, ThriftValue},
    optimization::{Decision, IntegerChoice, IntegerTrial, SkipReason},
    pages::encode_payload,
};

fn cost(column: &mut ColumnChunk, index: Option<&OffsetIndex>) -> Result<u64> {
    // A derived index may be dropped when all the inputs are unindexed.
    let mut bytes = 0;
    if let Some(index) = index
        && column.offset_index_offset.is_some()
    {
        let len = index.write_to_out_protocol(&mut TCompactOutputProtocol::new(std::io::sink()))?;
        column.offset_index_length = Some(len.try_into()?);
        bytes += len as u64;
    }
    let mut footer = Vec::new();
    column.write(&mut TCompactOutputProtocol::new(&mut footer))?;
    let meta = column.meta_data.as_ref().unwrap();
    bytes += u64::try_from(meta.total_compressed_size)? + footer.len() as u64;
    bytes += u64::try_from(column.column_index_length.unwrap_or_default())?;
    bytes += u64::try_from(meta.bloom_filter_length.unwrap_or_default())?;
    Ok(bytes)
}

// The baseline was streamed directly into the staged file. Keep just the
// best challenger and the current trial, then replace the staged tail once.
pub(in crate::parquet) fn choose(
    out: &mut File,
    column: &mut ColumnChunk,
    index: &mut Option<OffsetIndex>,
    decision: Decision,
    pages: Option<IntegerPages>,
) -> Result<IntegerChoice> {
    let baseline_bytes = cost(column, index.as_ref())?;
    let mut choice = IntegerChoice {
        encoding: None,
        block_size: None,
        mini_blocks: None,
        baseline_bytes,
        bytes: baseline_bytes,
        skip_reason: None,
        trials: Vec::new(),
    };
    let encodings = match decision {
        Decision::BaselineOnly(reason) => {
            choice.skip_reason = Some(reason);
            return Ok(choice);
        }
        Decision::Compare(encodings) => encodings,
    };
    let mut pages = pages.context("missing integer pages")?;
    pages.dictionary = None;
    let meta = column.meta_data.as_ref().unwrap();
    let nulls = meta.num_values - i64::try_from(pages.values.len())?;
    ensure!(
        meta.statistics
            .as_ref()
            .and_then(|s| s.null_count)
            .is_none_or(|n| n == nulls),
        "incorrect column statistics null count"
    );
    if pages.values.is_empty() {
        choice.skip_reason = Some(SkipReason::AllNull);
        return Ok(choice);
    }
    let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
    let mut best = None;
    for &encoding in encodings {
        for &(block, minis) in parameters(encoding, pages.smallest) {
            let mut trial = IntegerTrial {
                encoding,
                block_size: (block != 0).then_some(block),
                mini_blocks: (minis != 0).then_some(minis),
                bytes: None,
            };
            if let Some(mut candidate) = pages.encode(column, index, start, trial)? {
                let bytes = cost(&mut candidate.column, candidate.index.as_ref())?;
                trial.bytes = Some(bytes);
                if bytes < choice.bytes {
                    best = Some(candidate);
                    choice.bytes = bytes;
                    choice.encoding = Some(encoding);
                    choice.block_size = trial.block_size;
                    choice.mini_blocks = trial.mini_blocks;
                }
            }
            choice.trials.push(trial);
        }
    }
    if let Some(winner) = best {
        out.seek(SeekFrom::Start(start.try_into()?))?;
        out.write_all(&winner.bytes)?;
        let end = out.stream_position()?;
        out.set_len(end)?;
        *column = winner.column;
        *index = winner.index;
    }
    Ok(choice)
}

fn parameters(encoding: Encoding, smallest: bool) -> &'static [(usize, usize)] {
    const DELTA: &[(usize, usize)] = &[(128, 4), (256, 4), (128, 1), (1024, 4)];
    if encoding != Encoding::DELTA_BINARY_PACKED {
        &[(0, 0)]
    } else if smallest {
        DELTA
    } else {
        &DELTA[..1]
    }
}

struct Candidate {
    column: ColumnChunk,
    index: Option<OffsetIndex>,
    bytes: Vec<u8>,
}

impl IntegerPages {
    fn encode_values(
        &self,
        page: &Page,
        trial: IntegerTrial,
        dictionary: Option<&Dictionary>,
        body: &mut Vec<u8>,
    ) {
        let values = &self.values[page.start..page.start + page.count];
        if let Some(dict) = dictionary {
            dict.encode(page.start, page.count, body);
        } else if let (Some(block), Some(minis)) = (trial.block_size, trial.mini_blocks) {
            delta::encode(values, self.width, block, minis, body);
        } else {
            body.reserve(values.len() * self.width);
            for value in values {
                body.extend_from_slice(&value.to_le_bytes()[..self.width]);
            }
        }
    }

    fn encode(
        &self,
        source: &ColumnChunk,
        index: &Option<OffsetIndex>,
        start: i64,
        trial: IntegerTrial,
    ) -> Result<Option<Candidate>> {
        let mut column = source.clone();
        let mut index = index.clone();
        let meta = column.meta_data.as_mut().unwrap();
        let codec = Compression::from_id(meta.codec).context("unsupported target codec")?;
        let mut bytes = Vec::new();
        meta.total_uncompressed_size = 0;
        meta.dictionary_page_offset = None;
        meta.encodings
            .retain(|e| matches!(*e, Encoding::RLE | Encoding::BIT_PACKED));
        meta.encoding_stats = Some(Vec::new());
        let dictionary = if trial.encoding == Encoding::RLE_DICTIONARY {
            if !self.allow_dictionary {
                return Ok(None);
            }
            let Some(dict) = Dictionary::build(&self.values, self.width) else {
                return Ok(None);
            };
            let mut header =
                dictionary_header((dict.entries.len() / self.width) as i32, self.checksum);
            meta.dictionary_page_offset = Some(start);
            append(
                meta,
                &mut bytes,
                codec,
                &mut header,
                &[],
                Cow::Borrowed(&dict.entries),
            )?;
            Some(dict)
        } else {
            None
        };
        meta.data_page_offset = offset(start, bytes.len())?;
        for (i, page) in self.pages.iter().enumerate() {
            let before = bytes.len();
            let mut header = page.header.clone();
            let (levels, mut body) = set_encoding(&mut header, page, trial.encoding);
            self.encode_values(page, trial, dictionary.as_ref(), &mut body);
            append(
                meta,
                &mut bytes,
                codec,
                &mut header,
                levels,
                Cow::Owned(body),
            )?;
            if let Some(index) = &mut index {
                let location = &mut index.page_locations[i];
                location.offset = offset(start, before)?;
                location.compressed_page_size = (bytes.len() - before).try_into()?;
            }
        }
        meta.total_compressed_size = bytes.len().try_into()?;
        Ok(Some(Candidate {
            column,
            index,
            bytes,
        }))
    }
}

fn offset(start: i64, len: usize) -> Result<i64> {
    start
        .checked_add(len.try_into()?)
        .context("page offset overflow")
}

fn dictionary_header(count: i32, checksum: bool) -> PageHeader {
    PageHeader {
        type_: PageType::DICTIONARY_PAGE,
        uncompressed_page_size: 0,
        compressed_page_size: 0,
        crc: checksum.then_some(0),
        data_page_header: None,
        index_page_header: None,
        dictionary_page_header: Some(DictionaryPageHeader::new(count, Encoding::PLAIN, false)),
        data_page_header_v2: None,
    }
}

fn set_encoding<'a>(
    header: &mut PageHeader,
    page: &'a Page,
    encoding: Encoding,
) -> (&'a [u8], Vec<u8>) {
    if let Some(v1) = &mut header.data_page_header {
        v1.encoding = encoding;
        (&[], page.levels.clone())
    } else {
        header.data_page_header_v2.as_mut().unwrap().encoding = encoding;
        (&page.levels, Vec::new())
    }
}

fn append(
    meta: &mut ColumnMetaData,
    bytes: &mut Vec<u8>,
    codec: Compression,
    header: &mut PageHeader,
    levels: &[u8],
    values: Cow<'_, [u8]>,
) -> Result<()> {
    header.uncompressed_page_size = (levels.len() + values.len()).try_into()?;
    let body = encode_payload(header, levels, values, codec, None)?;
    let before = bytes.len();
    header.write(&mut TCompactOutputProtocol::new(&mut *bytes))?;
    let size = i64::try_from(bytes.len() - before)? + i64::from(header.uncompressed_page_size);
    meta.total_uncompressed_size = meta
        .total_uncompressed_size
        .checked_add(size)
        .context("column size overflow")?;
    body.write_to(bytes)?;
    let encoding = match (&header.data_page_header, &header.data_page_header_v2) {
        (Some(p), _) => p.encoding,
        (_, Some(p)) => p.encoding,
        _ => Encoding::PLAIN,
    };
    if !meta.encodings.contains(&encoding) {
        meta.encodings.push(encoding);
    }
    let stats = meta.encoding_stats.as_mut().unwrap();
    if let Some(stat) = stats.iter_mut().find(|s| s.page_type == header.type_) {
        stat.count = stat.count.checked_add(1).context("page count overflow")?;
    } else {
        stats.push(PageEncodingStats::new(header.type_, encoding, 1));
    }
    Ok(())
}

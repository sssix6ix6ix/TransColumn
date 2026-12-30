use std::borrow::Cow;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};

use anyhow::{Context, Result, ensure};
use polars_parquet_format::{
    DictionaryPageHeader, Encoding, OffsetIndex, PageEncodingStats, PageType,
    thrift::protocol::TCompactOutputProtocol,
};

use super::{Page, TrialPages, Values, dictionary::Dictionary};
use crate::parquet::{
    Compression,
    format::{ColumnChunk, ColumnMetaData, PageHeader, ThriftValue},
    optimization::{Decision, IntegerChoice, IntegerTrial, SkipReason, alp_exclusion},
    pages::encode_payload,
};

fn cost(column: &mut ColumnChunk, index: Option<&OffsetIndex>) -> Result<u64> {
    // Charge derived indexes too. The spool supplies their real offsets
    // later and the final report reflects any whole-file index removal.
    if let Some(index) = index {
        column.offset_index_offset.get_or_insert(0);
        let len = index.write_to_out_protocol(&mut TCompactOutputProtocol::new(std::io::sink()))?;
        column.offset_index_length = Some(len.try_into()?);
    }
    chunk_bytes(column)
}

pub(in crate::parquet) fn chunk_bytes(column: &ColumnChunk) -> Result<u64> {
    let mut footer = Vec::new();
    column.write(&mut TCompactOutputProtocol::new(&mut footer))?;
    let meta = column.meta_data.as_ref().unwrap();
    let mut bytes = u64::try_from(meta.total_compressed_size)? + footer.len() as u64;
    bytes += u64::try_from(column.offset_index_length.unwrap_or_default())?;
    bytes += u64::try_from(column.column_index_length.unwrap_or_default())?;
    bytes += u64::try_from(meta.bloom_filter_length.unwrap_or_default())?;
    Ok(bytes)
}

pub(super) struct Budget {
    limit: u64,
    candidate_limit: u64,
    used: u64,
    exhausted: bool,
}

impl Budget {
    fn new(pages: &TrialPages) -> Self {
        let (total, candidate_limit) = if pages.smallest {
            (1536 << 20, 256 << 20)
        } else {
            (32 << 20, 32 << 20)
        };
        Self {
            limit: pages.budget.max_trial_bytes.unwrap_or(total),
            candidate_limit,
            used: 0,
            exhausted: false,
        }
    }

    pub(super) fn accept(&mut self, current: u64, bytes: u64) -> bool {
        if bytes > self.limit - self.used || bytes > self.candidate_limit - current {
            self.exhausted = true;
            return false;
        }
        self.used += bytes;
        true
    }
}

// The baseline was streamed directly into the staged file. Keep just the
// best challenger and the current trial, then replace the staged tail once.
pub(in crate::parquet) fn choose(
    out: &mut File,
    column: &mut ColumnChunk,
    index: &mut Option<OffsetIndex>,
    decision: Decision,
    recompressed: bool,
    pages: Option<TrialPages>,
) -> Result<IntegerChoice> {
    let baseline_bytes = cost(column, index.as_ref())?;
    let meta = column.meta_data.as_ref().unwrap();
    let mut choice = IntegerChoice {
        recompressed,
        encoding: None,
        block_size: None,
        mini_blocks: None,
        baseline_bytes,
        bytes: baseline_bytes,
        written_bytes: 0,
        decoded: pages.is_some(),
        sampled_values: 0,
        estimates: Vec::new(),
        trial_bytes: 0,
        skip_reason: None,
        alp_exclusion: alp_exclusion(meta.type_),
        trials: Vec::new(),
    };
    let encodings = match decision {
        Decision::BaselineOnly(reason) => {
            choice.skip_reason = Some(reason);
            return Ok(choice);
        }
        Decision::Compare(encodings) => encodings,
    };
    let mut pages = pages.context("missing trial pages")?;
    let skip = match &mut pages.values {
        Values::Fixed { dictionary, .. } => {
            *dictionary = None;
            None
        }
        Values::Bytes(values) => values.finish(meta, index.as_ref())?,
    };
    let nulls = meta.num_values - i64::try_from(pages.values.len())?;
    ensure!(
        meta.statistics
            .as_ref()
            .and_then(|s| s.null_count)
            .is_none_or(|n| n == nulls),
        "incorrect column statistics null count"
    );
    if skip.is_some() {
        choice.skip_reason = skip;
        return Ok(choice);
    }
    if pages.values.len() == 0 {
        choice.skip_reason = Some(SkipReason::AllNull);
        return Ok(choice);
    }
    if pages.page_limit {
        choice.skip_reason = Some(SkipReason::PageLimit);
        return Ok(choice);
    }
    let mut budget = Budget::new(&pages);
    let shortlist;
    let encodings = if pages.smallest {
        encodings
    } else {
        shortlist = pages.shortlist(meta, encodings, &mut choice, &mut budget)?;
        if shortlist.is_empty() {
            choice.skip_reason = Some(SkipReason::NoPredictedGain);
        }
        &shortlist
    };
    let best = pages.compare(column, index, encodings, &mut choice, &mut budget)?;
    choice.trial_bytes = budget.used;
    if budget.exhausted {
        choice.skip_reason = Some(SkipReason::TrialByteLimit);
    } else if let Some((winner, trial)) = best {
        choice.bytes = trial.bytes.unwrap();
        choice.encoding = Some(trial.encoding);
        choice.block_size = trial.block_size;
        choice.mini_blocks = trial.mini_blocks;
        let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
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

impl TrialPages {
    fn compare(
        &self,
        column: &ColumnChunk,
        index: &Option<OffsetIndex>,
        encodings: &[Encoding],
        choice: &mut IntegerChoice,
        budget: &mut Budget,
    ) -> Result<Option<(Candidate, IntegerTrial)>> {
        let meta = column.meta_data.as_ref().unwrap();
        let start = meta.dictionary_page_offset.unwrap_or(meta.data_page_offset);
        let mut best = None;
        let mut min = choice.baseline_bytes;
        let mut page_bytes = u64::try_from(meta.total_compressed_size)?;
        for (i, &encoding) in encodings.iter().enumerate() {
            // Balanced's shortlist is a prefix of the ordered projections.
            // Stop once even the next payload would not beat the measured
            // leader. Smallest has no projections and always runs all trials.
            if choice
                .estimates
                .get(i)
                .is_some_and(|e| e.estimated_payload_bytes >= page_bytes)
            {
                break;
            }
            for &(block, minis) in parameters(encoding, self.smallest) {
                let mut trial = IntegerTrial {
                    encoding,
                    block_size: (block != 0).then_some(block),
                    mini_blocks: (minis != 0).then_some(minis),
                    page_bytes: None,
                    bytes: None,
                };
                if let Some(mut candidate) = self.encode(column, index, start, trial, budget)? {
                    let bytes = cost(&mut candidate.column, candidate.index.as_ref())?;
                    trial.page_bytes = Some(candidate.bytes.len() as u64);
                    trial.bytes = Some(bytes);
                    if bytes < min {
                        page_bytes = candidate.bytes.len() as u64;
                        best = Some((candidate, trial));
                        min = bytes;
                    }
                }
                choice.trials.push(trial);
                if budget.exhausted {
                    return Ok(None);
                }
            }
        }
        Ok(best)
    }

    fn encode_values(
        &self,
        page: &Page,
        trial: IntegerTrial,
        dictionary: Option<&Dictionary>,
        body: &mut Vec<u8>,
    ) {
        if let Some(dict) = dictionary {
            dict.encode(page.start, page.count, body);
        } else {
            self.values
                .slice(page.start..page.start + page.count)
                .encode(
                    trial.encoding,
                    trial.block_size.unwrap_or(128),
                    trial.mini_blocks.unwrap_or(4),
                    body,
                );
        }
    }

    fn encode(
        &self,
        source: &ColumnChunk,
        index: &Option<OffsetIndex>,
        start: i64,
        trial: IntegerTrial,
        budget: &mut Budget,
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
            let Some(dict) = self.values.slice(0..self.values.len()).dictionary() else {
                return Ok(None);
            };
            let mut header = dictionary_header(dict.distinct as i32, self.checksum);
            meta.dictionary_page_offset = Some(start);
            if !append(
                meta,
                &mut bytes,
                codec,
                &mut header,
                &[],
                Cow::Borrowed(&dict.entries),
                budget,
            )? {
                return Ok(None);
            }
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
            if !append(
                meta,
                &mut bytes,
                codec,
                &mut header,
                levels,
                Cow::Owned(body),
                budget,
            )? {
                return Ok(None);
            }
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
    budget: &mut Budget,
) -> Result<bool> {
    header.uncompressed_page_size = (levels.len() + values.len()).try_into()?;
    let body = encode_payload(header, levels, values, codec, None)?;
    let before = bytes.len();
    header.write(&mut TCompactOutputProtocol::new(&mut *bytes))?;
    let header_size = bytes.len() - before;
    let len = header_size as u64 + u64::try_from(header.compressed_page_size)?;
    if !budget.accept(before as u64, len) {
        return Ok(false);
    }
    let size = i64::try_from(header_size)? + i64::from(header.uncompressed_page_size);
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
    Ok(true)
}

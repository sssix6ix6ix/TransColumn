use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{Encoding, PageEncodingStats, PageType};

use super::{ColumnMetaData, PageHeader};

#[derive(Clone, Copy, Default)]
pub(in crate::parquet) struct Split {
    optional: bool,
    nulls: i64,
    v1: i32,
    v2: i32,
}

impl Split {
    pub(super) fn new(optional: bool) -> Self {
        Self {
            optional,
            ..Self::default()
        }
    }

    pub(super) fn finish(self, meta: &mut ColumnMetaData) -> Result<()> {
        ensure!(
            meta.statistics
                .as_ref()
                .and_then(|s| s.null_count)
                .is_none_or(|n| n == self.nulls),
            "incorrect column statistics null count"
        );
        for encoding in &mut meta.encodings {
            if *encoding == Encoding::PLAIN {
                *encoding = Encoding::BYTE_STREAM_SPLIT;
            }
        }
        // Some producers report V2 pages as V1 in the footer.
        let mut stats = Vec::new();
        for (kind, n) in [
            (PageType::DATA_PAGE, self.v1),
            (PageType::DATA_PAGE_V2, self.v2),
        ] {
            if n != 0 {
                stats.push(PageEncodingStats::new(kind, Encoding::BYTE_STREAM_SPLIT, n));
            }
        }
        meta.encoding_stats = Some(stats);
        Ok(())
    }

    // V1 puts its length-prefixed levels inside the compressed stream. V2
    // separates them. A flat optional INT64 has a single one-bit level per row.
    pub(super) fn transpose(
        &mut self,
        header: &mut PageHeader,
        levels: &[u8],
        values: &[u8],
    ) -> Result<Vec<u8>> {
        let (prefix, count, nulls, encoding) = data_page(header, levels, values, self.optional)?;
        ensure!(*encoding == Encoding::PLAIN, "expected PLAIN data page");
        *encoding = Encoding::BYTE_STREAM_SPLIT;
        let (prefix, plain) = values.split_at(prefix);
        let (integers, trailing) = plain.as_chunks::<8>();
        ensure!(
            trailing.is_empty() && integers.len() == count - nulls,
            "incorrect PLAIN INT64 page length"
        );
        // Transpose the matrix of little-endian bytes without interpreting the
        // logical type. Both encodings use exactly eight bytes per present value.
        self.nulls = self
            .nulls
            .checked_add(nulls as i64)
            .context("null count overflow")?;
        let pages = if header.type_ == PageType::DATA_PAGE {
            &mut self.v1
        } else {
            &mut self.v2
        };
        *pages = pages.checked_add(1).context("page count overflow")?;
        let mut result = Vec::with_capacity(values.len());
        result.extend_from_slice(prefix);
        for lane in 0..8 {
            result.extend(integers.iter().map(|value| value[lane]));
        }
        Ok(result)
    }
}

pub(super) fn data_page<'a>(
    header: &'a mut PageHeader,
    levels: &[u8],
    values: &[u8],
    optional: bool,
) -> Result<(usize, usize, usize, &'a mut Encoding)> {
    ensure!(
        header.dictionary_page_header.is_none() && header.index_page_header.is_none(),
        "unexpected page headers"
    );
    let (prefix, count, nulls, statistics, encoding) = match (
        header.type_,
        &mut header.data_page_header,
        &mut header.data_page_header_v2,
    ) {
        (PageType::DATA_PAGE, Some(page), None) => {
            let count = usize::try_from(page.num_values)?;
            let (prefix, nulls) = if optional {
                v1_levels(page.definition_level_encoding, values, count)?
            } else {
                (0, 0)
            };
            (prefix, count, nulls, &page.statistics, &mut page.encoding)
        }
        (PageType::DATA_PAGE_V2, None, Some(page)) => {
            ensure!(
                page.num_rows == page.num_values && page.repetition_levels_byte_length == 0,
                "unexpected V2 rows or repetition levels"
            );
            let count = usize::try_from(page.num_values)?;
            let nulls = if optional {
                count_nulls(levels, count)?
            } else {
                ensure!(levels.is_empty(), "unexpected V2 definition levels");
                0
            };
            ensure!(nulls == page.num_nulls as usize, "incorrect V2 null count");
            (0, count, nulls, &page.statistics, &mut page.encoding)
        }
        _ => bail!("expected a single data page header"),
    };
    ensure!(
        statistics
            .as_ref()
            .and_then(|s| s.null_count)
            .is_none_or(|n| n == nulls as i64),
        "incorrect page statistics null count"
    );
    Ok((prefix, count, nulls, encoding))
}

fn v1_levels(encoding: Encoding, values: &[u8], count: usize) -> Result<(usize, usize)> {
    if encoding == Encoding::BIT_PACKED {
        // The deprecated V1 packing is MSB-first and has no length prefix.
        let len = count.div_ceil(8);
        let levels = values.get(..len).context("truncated BIT_PACKED levels")?;
        let mut nulls = 0;
        for (i, &byte) in levels.iter().enumerate() {
            let used = (count - i * 8).min(8);
            nulls += ((!byte >> (8 - used)).count_ones()) as usize;
        }
        return Ok((len, nulls));
    }
    ensure!(encoding == Encoding::RLE, "expected RLE levels");
    let (len, rest) = values
        .split_first_chunk::<4>()
        .context("missing level length")?;
    let len = u32::from_le_bytes(*len) as usize;
    let levels = rest.get(..len).context("truncated levels")?;
    Ok((len + 4, count_nulls(levels, count)?))
}

// Count only the actual bits, excluding padding in the final literal byte.
// No per-row buffer is needed, even for large runs of nulls.
fn count_nulls(bytes: &[u8], remaining: usize) -> Result<usize> {
    let mut nulls = 0;
    visit_levels(bytes, remaining, |levels, n| {
        nulls += match levels {
            Levels::Run(true) => 0,
            Levels::Run(false) => n,
            Levels::Literal(byte) => ((!byte << (8 - n)).count_ones()) as usize,
        };
    })?;
    Ok(nulls)
}

pub(super) enum Levels {
    Run(bool),
    Literal(u8),
}

pub(super) fn visit_levels(
    mut bytes: &[u8],
    mut remaining: usize,
    mut append: impl FnMut(Levels, usize),
) -> Result<()> {
    while remaining > 0 {
        let run = run_header(&mut bytes)?;
        let len = (run >> 1) as usize;
        ensure!(len > 0, "empty definition level run");
        if run & 1 == 0 {
            let value = bytes.split_off_first().context("truncated level run")?;
            ensure!(
                len <= remaining && *value <= 1,
                "invalid definition level run"
            );
            append(Levels::Run(*value != 0), len);
            remaining -= len;
        } else {
            ensure!(len <= remaining.div_ceil(8), "excess definition levels");
            let literal = bytes.split_off(..len).context("truncated level literals")?;
            for &byte in literal {
                let bits = remaining.min(8);
                append(Levels::Literal(byte), bits);
                remaining -= bits;
            }
        }
    }
    ensure!(bytes.is_empty(), "trailing definition levels");
    Ok(())
}

fn run_header(bytes: &mut &[u8]) -> Result<u32> {
    let mut run = 0;
    for shift in (0..32).step_by(7) {
        let byte = *bytes
            .split_off_first()
            .context("missing definition levels")?;
        ensure!(shift < 28 || byte < 16, "definition level length overflow");
        run |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(run);
        }
    }
    bail!("invalid definition level length")
}

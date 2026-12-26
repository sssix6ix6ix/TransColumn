//! Plan flat Parquet row groups independently, retaining validated dictionary data.
use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{ConvertedType, Encoding},
    column::page::Page,
    file::reader::RowGroupReader,
};
use std::io::Read;

/// How to handle columns that cannot be represented by pure runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    /// Validate literal indices but leave decoding the column to Arrow.
    #[default]
    RunEndOrArrow,
    /// Retain dense indices for consumers that can write a dictionary directly.
    PreserveDictionary,
    /// Bypass page inspection and project every column through Arrow.
    ForceArrow,
}

/// Strategy and validated data for one column in one row group.
#[derive(Debug)]
pub enum ColumnPlan {
    /// Exclusive row ends and one dictionary index per run.
    RunEnd {
        values: Vec<String>,
        ends: Vec<u64>,
        codes: Vec<u32>,
    },
    /// One dictionary index per row, only with [`Policy::PreserveDictionary`].
    Dictionary {
        values: Vec<String>,
        codes: Vec<u32>,
    },
    /// Read this column through Arrow for the given reason.
    Arrow(&'static str),
}

impl ColumnPlan {
    /// Explain the selected strategy without inspecting the pages again.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::RunEnd { .. } => "pure RLE",
            Self::Dictionary { .. } => "bit-packed indices",
            Self::Arrow(reason) => reason,
        }
    }
}

/// Column plans in schema order for one flat row group.
#[derive(Debug)]
pub struct RowGroupPlan {
    pub columns: Vec<ColumnPlan>,
}

impl RowGroupPlan {
    /// Root column indices for the Arrow projection, in schema order.
    pub fn arrow_columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.columns
            .iter()
            .enumerate()
            .filter_map(|(i, plan)| matches!(plan, ColumnPlan::Arrow(_)).then_some(i))
    }
}

/// Inspect a nonempty flat row group. Invalid dictionary indices in inspected
/// pages are errors even after another block has required Arrow fallback.
pub fn plan_group(group: &dyn RowGroupReader, policy: Policy) -> Result<RowGroupPlan> {
    let meta = group.metadata();
    ensure!(
        meta.num_rows() > 0 && meta.num_columns() > 0,
        "empty row group"
    );
    ensure!(
        meta.schema_descr()
            .columns()
            .iter()
            .all(|col| { col.path().parts().len() == 1 && col.max_rep_level() == 0 }),
        "expected flat schema"
    );
    let columns = (0..meta.num_columns())
        .map(|i| plan_column(group, i, policy).with_context(|| format!("column {i}")))
        .collect::<Result<_>>()?;
    Ok(RowGroupPlan { columns })
}

#[derive(Default)]
struct Runs {
    arrow_on_literals: bool,
    fallback: Option<&'static str>,
    dictionary: Vec<String>,
    dense: Option<Vec<u32>>,
    ends: Vec<u64>,
    codes: Vec<u32>,
    position: u64,
}

fn header(bytes: &mut &[u8]) -> Result<u32> {
    let mut value = 0;
    for shift in (0..32).step_by(7) {
        let byte = *bytes.split_off_first().context("missing byte")?;
        ensure!(shift < 28 || byte < 16, "overflowing RLE header");
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    bail!("unterminated RLE header")
}

impl Runs {
    fn dictionary(&mut self, mut bytes: &[u8], count: u32) -> Result<()> {
        ensure!(
            self.dictionary.is_empty() && count > 0,
            "expected one dictionary"
        );
        for _ in 0..count {
            let len =
                u32::from_le_bytes(bytes.split_off(..4).context("missing length")?.try_into()?)
                    as usize;
            let value = bytes.split_off(..len).context("short dictionary")?;
            self.dictionary.push(std::str::from_utf8(value)?.to_owned());
        }
        ensure!(bytes.is_empty(), "trailing dictionary bytes");
        Ok(())
    }

    // Before the first literal block, retain only the run boundaries. Once
    // literals appear, all pages in this chunk share one vector of indices.
    fn dense_codes(&mut self, position: u64) -> Result<&mut Vec<u32>> {
        if self.dense.is_none() {
            let mut codes = Vec::new();
            codes.try_reserve(usize::try_from(position)?)?;
            for (end, code) in self.ends.drain(..).zip(self.codes.drain(..)) {
                codes.resize(usize::try_from(end)?, code);
            }
            self.dense = Some(codes);
        }
        Ok(self.dense.as_mut().unwrap())
    }

    fn literals(&mut self, position: u64, width: u8, data: &[u8], used: usize) -> Result<()> {
        let dictionary_len = self.dictionary.len();
        if self.arrow_on_literals {
            self.fallback.get_or_insert("bit-packed indices");
        }
        let mut output = if self.fallback.is_none() {
            let codes = self.dense_codes(position)?;
            codes.try_reserve(used)?;
            Some(codes)
        } else {
            None
        };
        // Parquet literals are LSB-first. Validate even when Arrow will
        // decode this column and we don't need to retain the indices.
        let mut bits = 0u64;
        let mut available = 0;
        let mut input = data.iter();
        for _ in 0..used {
            while available < width {
                bits |= u64::from(*input.next().context("short packed code")?) << available;
                available += 8;
            }
            let id = (bits & ((1u64 << width) - 1)) as u32;
            ensure!(
                (id as usize) < dictionary_len,
                "invalid packed dictionary code"
            );
            if let Some(codes) = &mut output {
                codes.push(id);
            }
            bits >>= width;
            available -= width;
        }
        Ok(())
    }

    fn page(&mut self, mut bytes: &[u8], count: u32) -> Result<()> {
        let width = *bytes.split_off_first().context("missing byte")?;
        ensure!(width <= 32, "invalid bit width");
        let mut position = self.position;
        let end = position
            .checked_add(u64::from(count))
            .context("too many rows")?;
        while !bytes.is_empty() {
            let tag = header(&mut bytes)?;
            if tag & 1 != 0 {
                let groups = tag >> 1;
                let n = u64::from(groups) * 8;
                let remaining = end - position;
                ensure!(groups > 0 && n <= remaining + 7, "invalid packed length");
                let data = bytes
                    .split_off(
                        ..(groups as usize)
                            .checked_mul(width.into())
                            .context("packed size overflow")?,
                    )
                    .context("short bit-packed block")?;
                // Only the last group may have up to seven padding indices.
                let used = n.min(remaining);
                self.literals(position, width, data, used as usize)?;
                position += used;
                continue;
            }
            let length = u64::from(tag >> 1);
            ensure!(length > 0 && length <= end - position, "invalid run length");
            let mut word = [0; 4];
            bytes.read_exact(&mut word[..usize::from(width.div_ceil(8))])?;
            let code = u32::from_le_bytes(word);
            ensure!(
                (code as usize) < self.dictionary.len() && u64::from(code) < (1u64 << width),
                "invalid dictionary code"
            );
            position += length;
            if self.fallback.is_some() {
                continue;
            }
            if let Some(codes) = &mut self.dense {
                codes.try_reserve(length as usize)?;
                codes.resize(usize::try_from(position)?, code);
            } else {
                self.ends.push(position);
                self.codes.push(code);
            }
        }
        ensure!(position == end, "short page");
        self.position = end;
        Ok(())
    }
}

fn plan_column(group: &dyn RowGroupReader, i: usize, policy: Policy) -> Result<ColumnPlan> {
    if policy == Policy::ForceArrow {
        return Ok(ColumnPlan::Arrow("forced"));
    }
    let meta = group.metadata();
    let chunk = meta.column(i);
    let col = chunk.column_descr();
    if col.max_def_level() != 0 {
        return Ok(ColumnPlan::Arrow("nullable"));
    }
    if col.converted_type() != ConvertedType::UTF8 {
        return Ok(ColumnPlan::Arrow("non-UTF8"));
    }
    if !chunk
        .encodings()
        .any(|e| matches!(e, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY))
    {
        return Ok(ColumnPlan::Arrow("no dictionary"));
    }
    let mut runs = Runs {
        arrow_on_literals: policy == Policy::RunEndOrArrow,
        ..Default::default()
    };
    let mut pages = group.get_column_page_reader(i)?;
    let mut count = 0i64;
    while let Some(page) = pages.get_next_page()? {
        if let Page::DictionaryPage {
            buf,
            num_values,
            encoding,
            ..
        } = page
        {
            ensure!(
                matches!(encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY) && count == 0,
                "unexpected dictionary"
            );
            runs.dictionary(&buf, num_values)?;
            continue;
        }
        count = count
            .checked_add(i64::from(page.num_values()))
            .context("page count overflow")?;
        ensure!(count <= meta.num_rows(), "page row count mismatch");
        match page.encoding() {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                runs.page(page.buffer(), page.num_values())?;
            }
            Encoding::PLAIN => runs.fallback = Some("PLAIN"),
            _ => runs.fallback = Some("other encoding"),
        }
    }
    ensure!(count == meta.num_rows(), "page row count mismatch");
    if let Some(reason) = runs.fallback {
        return Ok(ColumnPlan::Arrow(reason));
    }
    let values = runs.dictionary;
    Ok(match runs.dense {
        Some(codes) => ColumnPlan::Dictionary { values, codes },
        None => ColumnPlan::RunEnd {
            values,
            ends: runs.ends,
            codes: runs.codes,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_ends_span_more_than_u32_rows() {
        let mut runs = Runs {
            dictionary: vec!["single".into()],
            ..Default::default()
        };
        // Two maximal pages followed by two rows. A single code needs zero bits.
        for _ in 0..2 {
            runs.page(&[0, 0xfe, 0xff, 0xff, 0xff, 0x0f], i32::MAX as u32)
                .unwrap();
        }
        runs.page(&[0, 4], 2).unwrap();
        assert!(runs.dense.is_none());
        assert_eq!(runs.ends.len(), 3);
        assert_eq!(runs.codes, [0; 3]);
        assert_eq!(runs.ends[2], 1u64 << 32);
    }

    #[test]
    fn literals_between_run_pages_keep_original_codes() -> Result<()> {
        let mut runs = Runs {
            dictionary: vec!["a".into(), "b".into(), "c".into()],
            ..Default::default()
        };
        runs.page(&[1, 6, 1], 3)?;
        runs.page(&[2, 3, 0x12, 0xff], 4)?;
        runs.page(&[2, 4, 2], 2)?;
        assert_eq!(runs.dense.unwrap(), [1, 1, 1, 2, 0, 1, 0, 2, 2]);
        Ok(())
    }

    #[test]
    fn rejects_corrupt_codes_in_literal_and_run_blocks() {
        let mut runs = Runs {
            dictionary: vec!["one".into(), "two".into()],
            ..Default::default()
        };
        assert!(runs.page(&[2, 16, 2], 8).is_err());
        assert!(runs.page(&[2, 3, 2, 0], 8).is_err());
        assert!(runs.page(&[2, 3, 0, 0, 16, 3], 16).is_err());
    }

    #[test]
    fn checks_length_and_ignores_only_final_packed_padding() {
        let decoder = || Runs {
            dictionary: vec!["one".into()],
            ..Default::default()
        };
        assert!(decoder().page(&[1, 16, 0], 7).is_err());
        assert!(decoder().page(&[1, 16, 0], 9).is_err());
        assert!(decoder().page(&[1, 3, 0, 3, 0], 8).is_err());
        assert!(decoder().page(&[2, 3, 0], 1).is_err());
        let mut runs = decoder();
        runs.page(&[1, 3, 0xfe], 1).unwrap();
        assert_eq!(runs.dense.unwrap(), [0]);
    }
}

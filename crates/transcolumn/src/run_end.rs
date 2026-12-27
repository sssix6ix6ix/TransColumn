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
    let columns = plan_columns(group, policy, |column| {
        Ok(match column {
            EncodedColumn::Arrow(reason) => ColumnPlan::Arrow(reason),
            EncodedColumn::RunEnd {
                values,
                ends,
                codes,
            } => ColumnPlan::RunEnd {
                values,
                ends,
                codes,
            },
            EncodedColumn::Packed { values, codes } => ColumnPlan::Dictionary {
                values,
                codes: codes.expand()?,
            },
        })
    })?;
    Ok(RowGroupPlan { columns })
}

// Keep mixed pages compact until the consumer has checked its output limits.
// Finish each column before reading the next one.
pub(crate) enum EncodedColumn {
    RunEnd {
        values: Vec<String>,
        ends: Vec<u64>,
        codes: Vec<u32>,
    },
    Packed {
        values: Vec<String>,
        codes: Runs,
    },
    Arrow(&'static str),
}

pub(crate) fn plan_columns<T>(
    group: &dyn RowGroupReader,
    policy: Policy,
    finish: impl Fn(EncodedColumn) -> Result<T>,
) -> Result<Vec<T>> {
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
    (0..meta.num_columns())
        .map(|i| {
            plan_column(group, i, policy)
                .and_then(&finish)
                .with_context(|| format!("column {i}"))
        })
        .collect()
}

#[derive(Default)]
pub(crate) struct Runs {
    arrow_on_literals: bool,
    dictionary: Vec<String>,
    fallback: Option<&'static str>,
    // Store only explicit literals until the entire chunk has been validated.
    dense: Option<Vec<u32>>,
    // Literal counts for runs after the first packed block, aligned to the tail of ends.
    before: Vec<usize>,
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

fn check_buffer_size<T>(len: u64) -> Result<()> {
    let limit = isize::MAX as u64;
    ensure!(
        len <= limit / size_of::<T>() as u64,
        "dictionary buffer too large"
    );
    Ok(())
}

impl Runs {
    fn finish(mut self) -> EncodedColumn {
        if let Some(reason) = self.fallback {
            return EncodedColumn::Arrow(reason);
        }
        if self.dense.is_some() {
            return EncodedColumn::Packed {
                values: std::mem::take(&mut self.dictionary),
                codes: self,
            };
        }
        EncodedColumn::RunEnd {
            values: self.dictionary,
            ends: self.ends,
            codes: self.codes,
        }
    }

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

    fn use_arrow(&mut self, reason: &'static str) {
        self.fallback = Some(reason);
        self.dense = None;
        self.before = Vec::new();
        self.ends = Vec::new();
        self.codes = Vec::new();
    }

    fn run(&mut self, end: u64, code: u32) -> Result<()> {
        if self.fallback.is_some() {
            return Ok(());
        }
        check_buffer_size::<u64>(self.ends.len() as u64 + 1)?;
        if let Some(literals) = &self.dense {
            self.before.push(literals.len());
        }
        self.ends.push(end);
        self.codes.push(code);
        Ok(())
    }

    #[cfg(feature = "vortex")]
    pub(crate) fn rows(&self) -> u64 {
        self.position
    }

    #[cfg(feature = "vortex")]
    pub(crate) fn packed_width(&self) -> Result<u8> {
        let max = self
            .dense
            .iter()
            .flatten()
            .chain(&self.codes)
            .copied()
            .max()
            .context("empty packed column")?;
        Ok((u32::BITS - max.leading_zeros()).max(1) as u8)
    }

    pub(crate) fn expand(self) -> Result<Vec<u32>> {
        let mut codes = self.dense.context("missing literals")?;
        if self.ends.is_empty() {
            return Ok(codes);
        }
        // Move each span of literals once, working from the tail so the
        // destination never overwrites literals still waiting to move.
        let mut offset = codes.len();
        let rows = usize::try_from(self.position)?;
        codes.try_reserve_exact(rows - offset)?;
        codes.resize(rows, 0);
        let mut offsets = self.before.as_slice();
        for i in (0..self.ends.len()).rev() {
            let end = usize::try_from(self.ends[i])?;
            let before = offsets.split_off_last().copied().unwrap_or(0);
            codes.copy_within(before..offset, end);
            let previous_end = self.ends[..i].last().copied().unwrap_or(0);
            let previous_count = offsets.last().copied().unwrap_or(0);
            let start = usize::try_from(previous_end)? + (before - previous_count);
            codes[start..end].fill(self.codes[i]);
            offset = before;
        }
        Ok(codes)
    }

    fn literals(&mut self, end: u64, width: u8, data: &[u8], used: usize) -> Result<()> {
        let dictionary_len = self.dictionary.len();
        ensure!(dictionary_len > 0, "invalid packed dictionary code");
        if self.arrow_on_literals && self.fallback.is_none() {
            self.use_arrow("bit-packed indices");
        }
        if self.fallback.is_none() {
            check_buffer_size::<u32>(end)?;
            let codes = self.dense.get_or_insert_default();
            if width > 0 {
                codes.try_reserve(used)?;
            }
        }
        if width == 0 {
            // Padding at a page boundary does not interrupt a sequence of
            // implicit zeros. Only merge if no literal intervened.
            if let Some(literals) = &self.dense
                && self.before.last() == Some(&literals.len())
                && self.codes.last() == Some(&0)
            {
                *self.ends.last_mut().context("missing zero run")? = end;
                return Ok(());
            }
            return self.run(end, 0);
        }
        // Parquet literals are LSB-first. Validate them even after Arrow fallback.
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
            if let Some(codes) = &mut self.dense {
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
                ensure!(
                    groups > 0 && n <= i32::MAX as u64 && n <= remaining + 7,
                    "invalid packed length"
                );
                let data = bytes
                    .split_off(
                        ..(groups as usize)
                            .checked_mul(width.into())
                            .context("packed size overflow")?,
                    )
                    .context("short bit-packed block")?;
                // Only the last group may have up to seven padding indices.
                let used = n.min(remaining);
                self.literals(position + used, width, data, used as usize)?;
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
            if let Some(literals) = &mut self.dense {
                check_buffer_size::<u32>(position)?;
                // Keep short runs inline when that costs no more than the
                // deferred end, code and literal offset.
                if length <= 4 {
                    literals.try_reserve(length as usize)?;
                    literals.resize(literals.len() + length as usize, code);
                    continue;
                }
            }
            self.run(position, code)?;
        }
        ensure!(position == end, "short page");
        self.position = end;
        Ok(())
    }
}

fn plan_column(group: &dyn RowGroupReader, i: usize, policy: Policy) -> Result<EncodedColumn> {
    if policy == Policy::ForceArrow {
        return Ok(EncodedColumn::Arrow("forced"));
    }
    let meta = group.metadata();
    let chunk = meta.column(i);
    let col = chunk.column_descr();
    if col.max_def_level() != 0 {
        return Ok(EncodedColumn::Arrow("nullable"));
    }
    if col.converted_type() != ConvertedType::UTF8 {
        return Ok(EncodedColumn::Arrow("non-UTF8"));
    }
    if !chunk
        .encodings()
        .any(|e| matches!(e, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY))
    {
        return Ok(EncodedColumn::Arrow("no dictionary"));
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
            Encoding::PLAIN => runs.use_arrow("PLAIN"),
            _ => runs.use_arrow("other encoding"),
        }
    }
    ensure!(count == meta.num_rows(), "page row count mismatch");
    Ok(runs.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vortex")]
    fn finish(runs: Runs, pack: bool, limit: u64) -> Result<()> {
        crate::parquet_to_vortex::OutputColumn::new(runs.finish(), pack, limit).map(drop)
    }

    #[test]
    fn packed_fallback_releases_runs_and_validates_later_pages() -> Result<()> {
        for packed in [&[1, 3, 0x55][..], &[0, 3][..]] {
            let mut runs = Runs {
                dictionary: vec!["a".into(), "b".into()],
                arrow_on_literals: true,
                ..Default::default()
            };
            runs.page(&[1, 16, 1], 8)?;
            assert_eq!(runs.ends, [8]);
            runs.page(packed, 8)?;
            assert_eq!(runs.fallback, Some("bit-packed indices"));
            runs.page(&[1, 16, 0], 8)?;
            assert!(runs.dense.is_none());
            assert_eq!(runs.ends.capacity(), 0);
            assert_eq!(runs.codes.capacity(), 0);
            assert_eq!(runs.before.capacity(), 0);
            let error = runs.page(&[2, 3, 2, 0], 8).unwrap_err();
            assert_eq!(error.to_string(), "invalid packed dictionary code");
        }
        Ok(())
    }

    fn two_values() -> Runs {
        Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        }
    }

    #[test]
    fn adjacent_zero_width_pages_share_a_deferred_run() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 3, 1], 1)?;
        for _ in 0..4096 {
            pages.page(&[0, 3], 1)?;
        }
        assert_eq!(pages.ends.len(), 1);
        assert_eq!(pages.before, [1]);
        pages.page(&[1, 3, 1], 1)?;
        pages.page(&[0, 3], 1)?;
        let mut expected = vec![0; 4099];
        expected[0] = 1;
        expected[4097] = 1;
        assert_eq!(pages.expand()?, expected);
        Ok(())
    }

    #[cfg(feature = "vortex")]
    #[test]
    fn packed_segment_needs_space_for_buffer_descriptors() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["x".repeat(96)],
            ..Default::default()
        };
        pages.page(&[0, 0x81, 2], 1024)?;
        // The views, string and packed codes fit in 240 bytes. Their three
        // descriptors alone need another 24, before any array metadata.
        let error = finish(pages, true, 255)
            .err()
            .context("accepted oversized segment")?;
        assert_eq!(error.to_string(), "dictionary segment too large");
        Ok(())
    }

    #[test]
    fn literal_offsets_skip_the_rle_prefix() -> Result<()> {
        let mut pages = two_values();
        for i in 0..1024u32 {
            pages.page(&[1, 2, (i % 2) as u8], 1)?;
        }
        pages.page(&[1, 3, 0x55, 16, 1], 16)?;
        assert_eq!(pages.before.len(), 1);
        assert_eq!(pages.before, [8]);
        let mut expected: Vec<_> = (0..1024).map(|i| i % 2).collect();
        expected.extend([1, 0, 1, 0, 1, 0, 1, 0]);
        expected.extend([1; 8]);
        assert_eq!(pages.expand()?, expected);
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_packed_group_only_needs_a_small_segment() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 0xf0, 0xff, 0xff, 0xff, 7, 0, 3, 0x55], 1 << 30)?;
        assert_eq!(pages.dense.unwrap().len(), 8);
        Ok(())
    }

    #[cfg(feature = "vortex")]
    #[test]
    fn oversized_group_does_not_expand_repeated_strings_in_arrow() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 0xec, 7, 0, 3, 0x55], 510)?;
        assert!(finish(pages, false, 2047).is_err());
        Ok(())
    }

    #[cfg(feature = "vortex")]
    #[test]
    fn oversized_u32_and_arrow_are_rejected_before_expansion() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 0xee, 7, 0, 3, 0x55], 511)?;
        assert!(finish(pages, false, 2047).is_err());
        Ok(())
    }

    #[test]
    fn short_runs_after_literals_use_dense_storage() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 3, 0x55, 2, 0, 2, 1, 2, 0, 2, 1], 12)?;
        assert!(pages.ends.is_empty());
        assert_eq!(pages.expand()?, [1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1]);
        Ok(())
    }

    #[test]
    fn oversized_run_is_rejected_before_reading_codes() {
        let mut pages = Runs {
            dictionary: vec!["a".into()],
            ..Default::default()
        };
        let result = pages.page(&[1, 0x81, 0x80, 0x80, 0x80, 2], i32::MAX as u32);
        assert_eq!(result.unwrap_err().to_string(), "invalid packed length");
        let zero_width = pages.page(&[0, 0x81, 0x80, 0x80, 0x80, 2], i32::MAX as u32);
        assert_eq!(zero_width.unwrap_err().to_string(), "invalid packed length");
        let too_large = isize::MAX as u64 / 4 + 1;
        assert!(check_buffer_size::<u32>(too_large).is_err());
        assert!(pages.dense.is_none());
    }

    #[test]
    fn short_zero_width_page_does_not_expand() {
        let mut pages = Runs::default();
        pages.dictionary(b"\x01\0\0\0a", 1).unwrap();
        assert_eq!(
            pages.page(&[0, 3], 9).unwrap_err().to_string(),
            "short page"
        );
        assert_eq!(pages.dense.map_or(0, |v| v.capacity()), 0);
    }

    #[test]
    fn deferred_zeros_keep_their_position() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[0, 3], 2)?;
        pages.page(&[1, 3, 1], 1)?;
        pages.page(&[0, 3], 3)?;
        pages.page(&[1, 3, 1], 1)?;
        assert_eq!(pages.expand()?, [0, 0, 1, 0, 0, 0, 1]);
        Ok(())
    }

    #[test]
    fn plain_fallback_releases_codes_but_still_validates() -> Result<()> {
        let mut pages = two_values();
        pages.page(&[1, 16, 1], 8)?;
        pages.page(&[1, 3, 0x55], 8)?;
        pages.use_arrow("PLAIN");
        pages.page(&[1, 3, 0xaa], 8)?;
        assert!(pages.dense.is_none());
        assert_eq!(pages.codes.capacity(), 0);
        assert_eq!(pages.ends.capacity(), 0);
        assert!(pages.page(&[2, 3, 2, 0], 8).is_err());
        Ok(())
    }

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
        assert_eq!(runs.expand()?, [1, 1, 1, 2, 0, 1, 0, 2, 2]);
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

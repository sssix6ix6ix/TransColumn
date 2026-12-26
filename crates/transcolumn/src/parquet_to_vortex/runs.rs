use super::dictionary::Dictionary;
use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{ConvertedType, Encoding},
    column::page::Page,
    file::reader::RowGroupReader,
};
use std::io::Read;

pub enum Plan {
    Direct(Dictionary),
    Arrow(&'static str),
}

#[derive(Default)]
struct Runs {
    dictionary: Vec<String>,
    saw_rle: bool,
    fallback: Option<&'static str>,
    // Store only explicit literals until the entire chunk has been validated.
    dense: Option<Vec<u32>>,
    // Number of literals before each run. Pure RLE needs no extra storage.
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
            self.before.resize(self.ends.len(), 0);
            self.before.push(literals.len());
        }
        self.ends.push(end);
        self.codes.push(code);
        Ok(())
    }

    fn expand(&mut self) -> Result<Vec<u32>> {
        let mut codes = self.dense.take().context("missing literals")?;
        if self.ends.is_empty() {
            return Ok(codes);
        }
        // Move each span of literals once, working from the tail so the
        // destination never overwrites literals still waiting to move.
        let mut offset = codes.len();
        let rows = usize::try_from(self.position)?;
        codes.try_reserve_exact(rows - offset)?;
        codes.resize(rows, 0);
        for i in (0..self.ends.len()).rev() {
            let end = usize::try_from(self.ends[i])?;
            let before = self.before.get(i).copied().unwrap_or(0);
            codes.copy_within(before..offset, end);
            let previous_end = self.ends[..i].last().copied().unwrap_or(0);
            let previous_count = self
                .before
                .get(..i)
                .and_then(|v| v.last())
                .copied()
                .unwrap_or(0);
            let start = usize::try_from(previous_end)? + (before - previous_count);
            codes[start..end].fill(self.codes[i]);
            offset = before;
        }
        Ok(codes)
    }

    fn literals(&mut self, end: u64, width: u8, data: &[u8], used: usize) -> Result<()> {
        let dictionary_len = self.dictionary.len();
        ensure!(dictionary_len > 0, "invalid packed dictionary code");
        if self.fallback.is_none() {
            check_buffer_size::<u32>(end)?;
            let codes = self.dense.get_or_insert_default();
            if width > 0 {
                codes.try_reserve(used)?;
            }
        }
        if width == 0 {
            return self.run(end, 0);
        }
        // Parquet literals are LSB-first. Repack the validated numbers
        // with Vortex's encoder, which transposes 1024-element blocks.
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
            self.saw_rle = true;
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

pub fn plan(group: &dyn RowGroupReader, i: usize, pack: bool) -> Result<Plan> {
    let meta = group.metadata();
    let chunk = meta.column(i);
    let col = chunk.column_descr();
    if col.max_def_level() != 0 {
        return Ok(Plan::Arrow("nullable"));
    }
    if col.converted_type() != ConvertedType::UTF8 {
        return Ok(Plan::Arrow("non-UTF8"));
    }
    if !chunk
        .encodings()
        .any(|e| matches!(e, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY))
    {
        return Ok(Plan::Arrow("no dictionary"));
    }
    let mut runs = Runs::default();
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
    finish(runs, pack, u64::from(u32::MAX))
}

fn finish(mut runs: Runs, pack: bool, limit: u64) -> Result<Plan> {
    if let Some(reason) = runs.fallback {
        return Ok(Plan::Arrow(reason));
    }
    // Bound the serialized representation independently of the temporary
    // u32 vector. A packed index can be much smaller than four bytes.
    let views: u64 = runs
        .dictionary
        .iter()
        .map(|s| 16 + if s.len() > 12 { s.len() as u64 } else { 0 })
        .sum();
    let indices = match &runs.dense {
        None => runs.ends.len() as u64 * 12,
        Some(_) if !pack => runs.position * 4,
        Some(literals) if runs.position * 4 >= limit.saturating_sub(views) => {
            let max = literals
                .iter()
                .chain(&runs.codes)
                .copied()
                .max()
                .unwrap_or(0);
            let width = (u32::BITS - max.leading_zeros()).max(1);
            runs.position.div_ceil(1024) * 128 * u64::from(width)
        }
        Some(_) => 0, // The unpacked codes already fit. Check the array after encoding.
    };
    // Expanding a repeated string through Arrow can require orders of
    // magnitude more memory before the group can be compressed again.
    ensure!(
        views <= limit && indices <= limit - views,
        "dictionary segment too large"
    );
    let dict = if runs.dense.is_some() {
        let codes = runs.expand()?;
        Dictionary::literals(runs.dictionary, codes, pack, runs.saw_rle)?
    } else {
        Dictionary::runs(runs.dictionary, runs.ends, runs.codes)
    };
    Ok(Plan::Direct(dict))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_packed_group_only_needs_a_small_segment() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        pages.page(&[1, 0xf0, 0xff, 0xff, 0xff, 7, 0, 3, 0x55], 1 << 30)?;
        assert_eq!(pages.dense.unwrap().len(), 8);
        Ok(())
    }

    #[test]
    fn oversized_group_does_not_expand_repeated_strings_in_arrow() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        pages.page(&[1, 0xec, 7, 0, 3, 0x55], 510)?;
        assert!(finish(pages, false, 2047).is_err());
        Ok(())
    }

    #[test]
    fn oversized_u32_and_arrow_are_rejected_before_expansion() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        pages.page(&[1, 0xee, 7, 0, 3, 0x55], 511)?;
        assert!(finish(pages, false, 2047).is_err());
        Ok(())
    }

    #[test]
    fn short_runs_after_literals_use_dense_storage() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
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
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        pages.page(&[0, 3], 2)?;
        pages.page(&[1, 3, 1], 1)?;
        pages.page(&[0, 3], 3)?;
        pages.page(&[1, 3, 1], 1)?;
        assert_eq!(pages.expand()?, [0, 0, 1, 0, 0, 0, 1]);
        Ok(())
    }

    #[test]
    fn plain_fallback_releases_codes_but_still_validates() -> Result<()> {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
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
    fn interleaves_runs_and_packed_codes_across_pages() {
        let mut pages = Runs {
            dictionary: vec!["a".into(), "b".into(), "c".into()],
            ..Default::default()
        };
        pages.page(&[1, 4, 1], 2).unwrap();
        pages.page(&[1, 3, 0b0101_0101, 6, 0, 3, 0xfe], 13).unwrap();
        pages.page(&[2, 4, 2, 3, 0b11_01_00_10, 0xff], 5).unwrap();
        assert!(pages.saw_rle);
        assert_eq!(
            &pages.expand().unwrap(),
            &[1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 2, 2, 2, 0, 1]
        );
    }

    #[test]
    fn rejects_malformed_dictionary_pages() {
        for (page, rows, reason) in [
            (&[2, 4, 1, 3, 0][..], 3, "short bit-packed block"),
            (&[2, 4, 1, 3, 2, 0], 3, "invalid packed dictionary code"),
            (&[2, 3, 0, 0, 16, 3], 16, "invalid dictionary code"),
            (&[1, 3, 0, 4, 1], 9, "invalid run length"),
            (&[1, 4, 0, 3, 0], 11, "short page"),
            (&[1, 4, 0, 3, 0, 2, 1], 5, "invalid run length"),
            (&[2, 3, 0], 1, "short bit-packed block"),
            (&[2, 3, 2, 0], 8, "invalid packed dictionary code"),
            (&[2, 3, 0, 0], 9, "short page"),
            (&[2, 5, 0, 0, 0, 0], 8, "invalid packed length"),
        ] {
            let mut pages = Runs {
                dictionary: vec!["one".into(), "two".into()],
                ..Default::default()
            };
            assert_eq!(pages.page(page, rows).unwrap_err().to_string(), reason);
        }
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

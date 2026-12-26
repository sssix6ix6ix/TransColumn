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
        let codes = self.dense_codes(position)?;
        codes.try_reserve(used)?;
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
            codes.push(id);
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
    let mut fallback = None;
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
            Encoding::PLAIN => fallback = Some("PLAIN"),
            _ => fallback = Some("other encoding"),
        }
    }
    ensure!(count == meta.num_rows(), "page row count mismatch");
    Ok(match fallback {
        Some(reason) => Plan::Arrow(reason),
        None => Plan::Direct(match runs.dense {
            Some(codes) => Dictionary::literals(runs.dictionary, codes, pack)?,
            None => Dictionary::runs(runs.dictionary, runs.ends, runs.codes),
        }),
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

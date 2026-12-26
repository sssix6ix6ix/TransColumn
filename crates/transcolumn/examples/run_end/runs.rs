use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{ConvertedType, Encoding},
    column::page::Page,
    file::reader::RowGroupReader,
};
use std::io::Read;
use vortex::{
    array::{
        ArrayRef, ExecutionCtx, IntoArray,
        arrays::{DictArray, RunEnd, VarBinViewArray},
    },
    buffer::Buffer,
};

pub enum Plan {
    Direct(DictionaryColumn),
    Arrow(&'static str),
}
#[derive(Default)]
struct DictionaryPages {
    packed: Vec<u32>,
    dictionary: Vec<String>,
    runs: Vec<Run>,
    position: u64,
}

struct Run {
    start: u64,
    end: u64,
    code: u32,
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

impl DictionaryPages {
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
                    .split_off(..groups as usize * width as usize)
                    .context("short bit-packed block")?;
                // Only the last group may have up to seven padding indices.
                let used = n.min(remaining);
                for i in 0..used as usize {
                    let bit = i * width as usize;
                    let mut word = [0; 8];
                    let len = (bit % 8 + width as usize).div_ceil(8);
                    word[..len].copy_from_slice(&data[bit / 8..bit / 8 + len]);
                    let id = (u64::from_le_bytes(word) >> (bit % 8)) & ((1u64 << width) - 1);
                    ensure!(
                        id < self.dictionary.len() as u64,
                        "invalid packed dictionary code"
                    );
                    self.packed.push(id as u32);
                }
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
            self.runs.push(Run {
                start: position,
                end: position + length,
                code,
            });
            position += length;
        }
        ensure!(position == end, "short page");
        self.position = end;
        Ok(())
    }

    fn finish(self) -> Result<Plan> {
        let (codes, layout) = if self.packed.is_empty() {
            let (codes, ends): (Vec<_>, Vec<_>) =
                self.runs.into_iter().map(|run| (run.code, run.end)).unzip();
            (codes, Layout::Runs(Buffer::from(ends)))
        } else if self.runs.is_empty() {
            (self.packed, Layout::Packed)
        } else {
            // Packed codes fill the gaps between absolute run offsets across pages.
            let mut codes = Vec::new();
            codes.try_reserve_exact(usize::try_from(self.position)?)?;
            let mut packed = self.packed.into_iter();
            for run in self.runs {
                codes.extend(
                    packed
                        .by_ref()
                        .take(usize::try_from(run.start)? - codes.len()),
                );
                codes.resize(usize::try_from(run.end)?, run.code);
            }
            codes.extend(packed);
            (codes, Layout::Mixed)
        };
        Ok(Plan::Direct(DictionaryColumn {
            dictionary: self.dictionary,
            codes: Buffer::from(codes),
            layout,
        }))
    }
}

pub enum Layout {
    Runs(Buffer<u64>),
    Packed,
    Mixed,
}

pub struct DictionaryColumn {
    pub dictionary: Vec<String>,
    pub codes: Buffer<u32>,
    pub layout: Layout,
}

impl DictionaryColumn {
    pub fn array(&self, ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        let values = VarBinViewArray::from_iter_str(&self.dictionary).into_array();
        let dict = DictArray::try_new(self.codes.clone().into_array(), values)?;
        let Layout::Runs(ends) = &self.layout else {
            return Ok(dict.into_array());
        };
        Ok(RunEnd::try_new(ends.clone().into_array(), dict.into_array(), ctx)?.into_array())
    }
}

pub fn plan(group: &dyn RowGroupReader, i: usize) -> Result<Plan> {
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
    let mut indices = DictionaryPages::default();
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
            indices.dictionary(&buf, num_values)?;
            continue;
        }
        count += i64::from(page.num_values());
        ensure!(count <= meta.num_rows(), "page row count mismatch");
        if let Page::DataPageV2 {
            num_rows,
            num_values,
            num_nulls,
            def_levels_byte_len,
            rep_levels_byte_len,
            ..
        } = &page
        {
            ensure!(
                num_rows == num_values
                    && *num_nulls == 0
                    && *def_levels_byte_len == 0
                    && *rep_levels_byte_len == 0,
                "invalid required V2 page"
            );
        }
        match page.encoding() {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                indices.page(page.buffer(), page.num_values())?;
            }
            Encoding::PLAIN => fallback = Some("PLAIN"),
            _ => fallback = Some("other encoding"),
        }
    }
    ensure!(count == meta.num_rows(), "page row count mismatch");
    Ok(match fallback {
        Some(reason) => Plan::Arrow(reason),
        None => indices.finish()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_ends_span_more_than_u32_rows() {
        let mut pages = DictionaryPages {
            dictionary: vec!["single".into()],
            ..Default::default()
        };
        for _ in 0..2 {
            pages
                .page(&[0, 0xfe, 0xff, 0xff, 0xff, 0x0f], i32::MAX as u32)
                .unwrap();
        }
        pages.page(&[0, 4], 2).unwrap();
        let Plan::Direct(column) = pages.finish().unwrap() else {
            panic!("unexpected fallback")
        };
        assert_eq!(&*column.codes, &[0; 3]);
        let Layout::Runs(ends) = column.layout else {
            panic!("expected RunEnd")
        };
        assert_eq!(ends.len(), 3);
        assert_eq!(ends[2], 1u64 << 32);
    }

    #[test]
    fn keeps_dictionary_order_and_codes_across_packed_pages() {
        let mut pages = DictionaryPages::default();
        pages
            .dictionary(b"\x01\0\0\0z\x01\0\0\0a\x01\0\0\0x", 3)
            .unwrap();
        pages
            .page(&[1, 3, 0b1010_0101, 3, 0b0000_0010], 10)
            .unwrap();
        pages.page(&[2, 3, 0b11_01_00_10, 0xff], 3).unwrap();
        let Plan::Direct(column) = pages.finish().unwrap() else {
            panic!("unexpected fallback")
        };
        assert!(matches!(column.layout, Layout::Packed));
        assert_eq!(column.dictionary, ["z", "a", "x"]);
        assert_eq!(&*column.codes, &[1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1]);
    }

    #[test]
    fn interleaves_runs_and_packed_codes_across_pages() {
        let mut pages = DictionaryPages {
            dictionary: vec!["a".into(), "b".into(), "c".into()],
            ..Default::default()
        };
        pages.page(&[1, 4, 1], 2).unwrap();
        pages.page(&[1, 3, 0b0101_0101, 6, 0, 3, 0xfe], 13).unwrap();
        pages.page(&[2, 4, 2, 3, 0b11_01_00_10, 0xff], 5).unwrap();
        let Plan::Direct(column) = pages.finish().unwrap() else {
            panic!("mixed indices must stay direct")
        };
        assert!(matches!(column.layout, Layout::Mixed));
        assert_eq!(
            &*column.codes,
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
            let mut pages = DictionaryPages {
                dictionary: vec!["one".into(), "two".into()],
                ..Default::default()
            };
            assert_eq!(pages.page(page, rows).unwrap_err().to_string(), reason);
        }
    }

    #[test]
    fn rejects_corrupt_codes_even_after_fallback_decision() {
        let mut indices = DictionaryPages {
            dictionary: vec!["one".into(), "two".into()],
            ..Default::default()
        };
        assert!(indices.page(&[2, 16, 2], 8).is_err());
        assert!(indices.page(&[2, 3, 2, 0], 8).is_err());
        assert!(indices.page(&[2, 3, 0, 0, 16, 3], 16).is_err());
    }

    #[test]
    fn checks_length_and_ignores_only_final_packed_padding() {
        let mut indices = DictionaryPages {
            dictionary: vec!["one".into()],
            ..Default::default()
        };
        assert!(indices.page(&[1, 16, 0], 7).is_err());
        assert!(indices.page(&[1, 16, 0], 9).is_err());
        indices.page(&[1, 3, 0xfe], 1).unwrap();
        assert_eq!(indices.packed, [0]);
        assert!(indices.page(&[1, 3, 0, 3, 0], 8).is_err());
    }
}

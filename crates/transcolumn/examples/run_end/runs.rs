use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{ConvertedType, Encoding},
    column::page::Page,
    file::reader::RowGroupReader,
};
use std::io::Read;
use vortex::{
    array::{
        ArrayContext, ArrayRef, ExecutionCtx, IntoArray, VortexSessionExecute,
        arrays::{DictArray, RunEnd, VarBinViewArray},
        serde::SerializeOptions,
    },
    buffer::Buffer,
    session::VortexSession,
};

pub enum Plan {
    Direct(DictionaryColumn),
    Arrow(&'static str),
}
#[derive(Default)]
struct DictionaryPages {
    fallback: Option<&'static str>,
    packed: Vec<u32>,
    // (number of explicit codes preceding the gap, number of implicit zeros)
    zeros: Vec<(usize, usize)>,
    dictionary: Vec<String>,
    ends: Vec<u64>,
    run_codes: Vec<u32>,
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

fn packed_offset(i: usize, width: usize) -> (usize, usize) {
    // Each group of eight codes takes exactly width bytes.
    let bit = (i % 8) * width;
    (i / 8 * width + bit / 8, bit % 8)
}

fn check_buffer_size<T>(len: usize, extra: usize) -> Result<()> {
    let limit = (u32::MAX as usize).min(isize::MAX as usize) / size_of::<T>();
    ensure!(
        len <= limit && extra <= limit - len,
        "dictionary buffer too large"
    );
    Ok(())
}

impl DictionaryPages {
    fn use_arrow(&mut self, reason: &'static str) {
        self.fallback = Some(reason);
        self.packed = Vec::new();
        self.zeros = Vec::new();
        self.ends = Vec::new();
        self.run_codes = Vec::new();
    }

    fn packed_block(&mut self, data: &[u8], width: u8, start: u64, used: usize) -> Result<()> {
        if !self.ends.is_empty() {
            self.use_arrow("mixed RLE/bit-packed");
        }
        let collect = self.fallback.is_none();
        if collect {
            check_buffer_size::<u32>(usize::try_from(start)?, used)?;
        }
        if width == 0 {
            ensure!(
                !self.dictionary.is_empty(),
                "invalid packed dictionary code"
            );
            if collect {
                // A zero-width block carries no payload. Defer expansion until
                // all page lengths, codes and the final storage plan are known.
                self.zeros.push((self.packed.len(), used));
            }
            return Ok(());
        }
        if collect {
            self.packed.try_reserve(used)?;
        }
        for i in 0..used {
            let (byte, shift) = packed_offset(i, width as usize);
            let mut word = [0; 8];
            let len = (shift + width as usize).div_ceil(8);
            word[..len].copy_from_slice(&data[byte..byte + len]);
            let id = (u64::from_le_bytes(word) >> shift) & ((1u64 << width) - 1);
            ensure!(
                id < self.dictionary.len() as u64,
                "invalid packed dictionary code"
            );
            if collect {
                self.packed.push(id as u32);
            }
        }
        Ok(())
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
                let size = usize::try_from(u64::from(groups) * u64::from(width))?;
                let data = bytes.split_off(..size).context("short bit-packed block")?;
                // Only the last group may have up to seven padding indices.
                let used = n.min(remaining);
                self.packed_block(data, width, position, used as usize)?;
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
            if !self.packed.is_empty() || !self.zeros.is_empty() {
                self.use_arrow("mixed RLE/bit-packed");
            }
            if self.fallback.is_none() {
                check_buffer_size::<u64>(self.ends.len(), 1)?;
                self.ends.push(position);
                self.run_codes.push(code);
            }
        }
        ensure!(position == end, "short page");
        self.position = end;
        Ok(())
    }

    fn packed_codes(&mut self) -> Vec<u32> {
        if self.zeros.is_empty() {
            return std::mem::take(&mut self.packed);
        }
        let mut codes = Vec::with_capacity(self.position as usize);
        let mut offset = 0;
        for &(before, count) in &self.zeros {
            codes.extend_from_slice(&self.packed[offset..before]);
            codes.resize(codes.len() + count, 0);
            offset = before;
        }
        codes.extend_from_slice(&self.packed[offset..]);
        codes
    }

    fn finish_at_limit(mut self, session: &VortexSession, limit: u64) -> Result<Plan> {
        if let Some(reason) = self.fallback {
            return Ok(Plan::Arrow(reason));
        }
        // Each view occupies 16 bytes. Longer strings use an external buffer.
        let views: u64 = self
            .dictionary
            .iter()
            .map(|s| 16 + if s.len() > 12 { s.len() as u64 } else { 0 })
            .sum();
        let indices = if self.ends.is_empty() {
            self.position * 4
        } else {
            self.ends.len() as u64 * 12
        };
        if views + indices > limit {
            return Ok(Plan::Arrow("dictionary segment too large"));
        }
        let (codes, ends) = if !self.ends.is_empty() {
            (self.run_codes, Some(self.ends))
        } else {
            (self.packed_codes(), None)
        };
        let column = DictionaryColumn {
            dictionary: self.dictionary,
            codes: Buffer::from(codes),
            ends: ends.map(Buffer::from),
        };
        // For borderline sizes include the actual Vortex header and padding.
        // Serialization references the same buffers as the array.
        if views + indices > limit.saturating_sub(16 << 20) {
            let array = column.array(&mut session.create_execution_ctx())?;
            let buffers = array.serialize_with_fallback(
                &ArrayContext::empty(),
                session,
                &SerializeOptions {
                    offset: 0,
                    include_padding: true,
                },
            )?;
            if buffers.iter().map(|b| b.len() as u64).sum::<u64>() > limit {
                return Ok(Plan::Arrow("dictionary segment too large"));
            }
        }
        Ok(Plan::Direct(column))
    }
}

pub struct DictionaryColumn {
    pub dictionary: Vec<String>,
    pub codes: Buffer<u32>,
    // Only pure RLE stores one code per run instead of one per row.
    pub ends: Option<Buffer<u64>>,
}

impl DictionaryColumn {
    pub fn array(&self, ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        let values = VarBinViewArray::from_iter_str(&self.dictionary).into_array();
        let dict = DictArray::try_new(self.codes.clone().into_array(), values)?;
        let Some(ends) = &self.ends else {
            return Ok(dict.into_array());
        };
        Ok(RunEnd::try_new(ends.clone().into_array(), dict.into_array(), ctx)?.into_array())
    }
}

pub fn plan(group: &dyn RowGroupReader, i: usize, session: &VortexSession) -> Result<Plan> {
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
        match page.encoding() {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                indices.page(page.buffer(), page.num_values())?;
            }
            Encoding::PLAIN => indices.use_arrow("PLAIN"),
            _ => indices.use_arrow("other encoding"),
        }
    }
    ensure!(count == meta.num_rows(), "page row count mismatch");
    indices.finish_at_limit(session, u64::from(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::VortexSessionDefault;

    impl DictionaryPages {
        fn finish(self) -> Plan {
            self.finish_at_limit(&VortexSession::default(), u64::from(u32::MAX))
                .unwrap()
        }
    }

    #[test]
    fn compact_runs_fit_even_without_the_estimated_headroom() {
        let mut pages = DictionaryPages::default();
        pages.dictionary(b"\x01\0\0\0a", 1).unwrap();
        pages.page(&[0, 0x80, 0x80, 1], 8192).unwrap();
        // 8 KiB fits a single run, but cannot hold 8192 expanded strings.
        assert!(matches!(
            pages
                .finish_at_limit(&VortexSession::default(), 8192)
                .unwrap(),
            Plan::Direct(_)
        ));
    }

    #[test]
    fn short_zero_width_page_does_not_expand() {
        let mut pages = DictionaryPages::default();
        pages.dictionary(b"\x01\0\0\0a", 1).unwrap();
        assert_eq!(
            pages.page(&[0, 3], 9).unwrap_err().to_string(),
            "short page"
        );
        assert_eq!(pages.packed.capacity(), 0);
    }

    #[test]
    fn deferred_zeros_keep_their_position() {
        let mut pages = DictionaryPages::default();
        pages.dictionary(b"\x01\0\0\0a\x01\0\0\0b", 2).unwrap();
        pages.page(&[0, 3], 2).unwrap();
        pages.page(&[1, 3, 1], 1).unwrap();
        pages.page(&[0, 3], 3).unwrap();
        pages.page(&[1, 3, 1], 1).unwrap();
        let Plan::Direct(column) = pages.finish() else {
            panic!("expected direct")
        };
        assert_eq!(&*column.codes, &[0, 0, 1, 0, 0, 0, 1]);
    }

    #[test]
    fn segment_includes_views_values_and_codes() {
        let mut pages = DictionaryPages::default();
        pages.dictionary(b"\x01\0\0\0a\x01\0\0\0b", 2).unwrap();
        pages.page(&[1, 3, 0x55], 8).unwrap();
        // The views and the codes each occupy 32 bytes.
        assert!(matches!(
            pages
                .finish_at_limit(&VortexSession::default(), 63)
                .unwrap(),
            Plan::Arrow(_)
        ));
    }

    #[test]
    fn packed_offsets_fit_when_the_bit_count_does_not() {
        assert_eq!(packed_offset(1 << 27, 32), (1 << 29, 0));
        assert_eq!(
            packed_offset(usize::MAX / 32 + 1, 32),
            (usize::MAX / 8 + 1, 0)
        );
        assert_eq!(packed_offset(11, 5), (6, 7));
    }

    #[test]
    fn oversized_run_is_rejected_before_reading_codes() {
        let mut pages = DictionaryPages {
            dictionary: vec!["a".into()],
            ..Default::default()
        };
        let result = pages.page(&[1, 0x81, 0x80, 0x80, 0x80, 2], i32::MAX as u32);
        assert_eq!(result.unwrap_err().to_string(), "invalid packed length");
        let zero_width = pages.page(&[0, 0x81, 0x80, 0x80, 0x80, 2], i32::MAX as u32);
        assert_eq!(zero_width.unwrap_err().to_string(), "invalid packed length");
        let too_large = pages.page(&[0, 0x81, 0x80, 0x80, 0x80, 1], 1 << 30);
        assert_eq!(
            too_large.unwrap_err().to_string(),
            "dictionary buffer too large"
        );
        assert_eq!(pages.packed.capacity(), 0);
    }

    #[test]
    fn mixed_pages_release_codes_but_still_validate() {
        let mut pages = DictionaryPages {
            dictionary: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        pages.page(&[1, 16, 1], 8).unwrap();
        pages.page(&[1, 3, 0x55], 8).unwrap();
        pages.page(&[1, 3, 0xaa], 8).unwrap();
        assert_eq!(pages.packed.capacity(), 0);
        assert_eq!(pages.run_codes.capacity(), 0);
        assert_eq!(pages.ends.capacity(), 0);
        assert!(pages.page(&[2, 3, 2, 0], 8).is_err());
        assert!(matches!(
            pages.finish(),
            Plan::Arrow("mixed RLE/bit-packed")
        ));
    }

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
        let Plan::Direct(column) = pages.finish() else {
            panic!("unexpected fallback")
        };
        assert_eq!(&*column.codes, &[0; 3]);
        let ends = column.ends.unwrap();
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
        let Plan::Direct(column) = pages.finish() else {
            panic!("unexpected fallback")
        };
        assert!(column.ends.is_none());
        assert_eq!(column.dictionary, ["z", "a", "x"]);
        assert_eq!(&*column.codes, &[1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1]);
    }

    #[test]
    fn rejects_malformed_packed_pages() {
        for (page, rows, reason) in [
            (&[2, 3, 0][..], 1, "short bit-packed block"),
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
        let fresh = || DictionaryPages {
            dictionary: vec!["one".into()],
            ..Default::default()
        };
        assert!(fresh().page(&[1, 16, 0], 7).is_err());
        assert!(fresh().page(&[1, 16, 0], 9).is_err());
        let mut indices = fresh();
        indices.page(&[1, 3, 0xfe], 1).unwrap();
        assert_eq!(indices.packed, [0]);
        assert!(indices.page(&[1, 3, 0, 3, 0], 8).is_err());
    }
}

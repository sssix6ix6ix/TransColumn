mod bits;
mod byte_array;
mod delta;
#[cfg(feature = "ipc")]
pub(super) use delta::visit_stream;
mod dictionary;
mod sample;
mod trial;

use std::{borrow::Cow, ops::Range};

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{Encoding, PageType, Type};

use crate::parquet::{
    format::{ColumnChunk, PageHeader},
    optimization::{Decision, IntegerBudget, Request},
};
pub(in crate::parquet) use trial::{choose, chunk_bytes};

struct Page {
    header: PageHeader,
    levels: Vec<u8>,
    start: usize,
    count: usize,
}

pub(in crate::parquet) struct TrialPages {
    optional: bool,
    smallest: bool,
    budget: IntegerBudget,
    page_limit: bool,
    allow_dictionary: bool,
    remaining: usize,
    checksum: bool,
    pages: Vec<Page>,
    values: Values,
}

impl TrialPages {
    pub(in crate::parquet) fn for_request(
        request: &Request,
        column: &ColumnChunk,
    ) -> Result<Option<Self>> {
        if !matches!(request.decision, Some(Decision::Compare(_))) {
            return Ok(None);
        }
        let meta = column
            .meta_data
            .as_ref()
            .context("missing column metadata")?;
        Ok(Some(Self {
            optional: request.optional,
            smallest: request.smallest,
            budget: request.budget,
            page_limit: false,
            allow_dictionary: request.allow_dictionary,
            remaining: meta.num_values.try_into()?,
            checksum: false,
            pages: Vec::new(),
            values: match meta.type_ {
                Type::BYTE_ARRAY => Values::Bytes(byte_array::ByteArrays::new(
                    request.byte_limit,
                    request.source_writer,
                )),
                _ => Values::Fixed {
                    width: if matches!(meta.type_, Type::INT32 | Type::FLOAT) {
                        4
                    } else {
                        8
                    },
                    integer: matches!(meta.type_, Type::INT32 | Type::INT64),
                    data: Vec::new(),
                    dictionary: None,
                },
            },
        }))
    }

    pub(super) fn collect(
        &mut self,
        header: &mut PageHeader,
        levels: &[u8],
        payload: &[u8],
    ) -> Result<()> {
        self.checksum |= header.crc.is_some();
        if header.type_ == PageType::DICTIONARY_PAGE {
            let dict = header
                .dictionary_page_header
                .as_ref()
                .context("missing dictionary header")?;
            ensure!(
                header.data_page_header.is_none()
                    && header.data_page_header_v2.is_none()
                    && header.index_page_header.is_none()
                    && matches!(dict.encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY),
                "invalid dictionary"
            );
            let count = dict.num_values.try_into()?;
            match &mut self.values {
                Values::Fixed {
                    width, dictionary, ..
                } => {
                    let mut values = Vec::new();
                    plain(payload, count, *width, &mut values)?;
                    *dictionary = Some(values);
                }
                Values::Bytes(values) => values.dictionary(payload, count)?,
            }
            return Ok(());
        }
        let (prefix, rows, nulls, encoding) =
            super::split::data_page(header, levels, payload, self.optional)?;
        self.remaining = self
            .remaining
            .checked_sub(rows)
            .context("too many page values")?;
        let (v1, data) = payload.split_at(prefix);
        let count = rows - nulls;
        let start = self.values.len();
        match &mut self.values {
            Values::Bytes(values) => values.decode(data, count, *encoding)?,
            Values::Fixed {
                width,
                data: values,
                integer,
                dictionary,
            } => match *encoding {
                Encoding::PLAIN => plain(data, count, *width, values)?,
                Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                    let dict = dictionary
                        .as_deref()
                        .context("missing fixed-width dictionary")?;
                    dictionary::decode(data, count, dict, values)?;
                }
                Encoding::DELTA_BINARY_PACKED if *integer => {
                    delta::decode(data, count, *width, values)?
                }
                Encoding::BYTE_STREAM_SPLIT => unsplit(data, count, *width, values)?,
                other => bail!("invalid fixed-width encoding {other:?}"),
            },
        }
        // Numerous tiny pages can cost more in cloned headers than in
        // encoded data. Still validate all values, even after this limit.
        if self.pages.len() >= if self.smallest { 65536 } else { 8192 } {
            self.page_limit = true;
            return Ok(());
        }
        self.pages.push(Page {
            header: header.clone(),
            levels: if v1.is_empty() { levels } else { v1 }.to_vec(),
            start,
            count,
        });
        Ok(())
    }
}

fn plain(data: &[u8], count: usize, width: usize, out: &mut Vec<i64>) -> Result<()> {
    ensure!(
        count.checked_mul(width) == Some(data.len()),
        "incorrect fixed-width PLAIN page length"
    );
    if width == 4 {
        out.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| i64::from(i32::from_le_bytes(*b))),
        );
    } else {
        out.extend(
            data.as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b)),
        );
    }
    Ok(())
}

fn encode_plain(values: &[i64], width: usize, body: &mut Vec<u8>) {
    body.reserve(values.len() * width);
    for value in values {
        body.extend_from_slice(&value.to_le_bytes()[..width]);
    }
}

fn unsplit(data: &[u8], count: usize, width: usize, out: &mut Vec<i64>) -> Result<()> {
    ensure!(
        count.checked_mul(width) == Some(data.len()),
        "incorrect BYTE_STREAM_SPLIT page length"
    );
    for i in 0..count {
        let mut bytes = [0; 8];
        for j in 0..width {
            bytes[j] = data[j * count + i];
        }
        let value = i64::from_le_bytes(bytes);
        out.push(if width == 4 {
            i64::from(value as i32)
        } else {
            value
        });
    }
    Ok(())
}

enum Values {
    // Store IEEE 754 bits in the same words as integers. Sign extension
    // of a 32-bit word is discarded when writing its four low bytes.
    Fixed {
        width: usize,
        integer: bool,
        data: Vec<i64>,
        dictionary: Option<Vec<i64>>,
    },
    Bytes(byte_array::ByteArrays),
}

impl Values {
    fn len(&self) -> usize {
        match self {
            Self::Fixed { data, .. } => data.len(),
            Self::Bytes(values) => values.ranges.len(),
        }
    }

    fn slice(&self, range: Range<usize>) -> Slice<'_> {
        match self {
            Self::Fixed { data, width, .. } => Slice::Fixed(*width, Cow::Borrowed(&data[range])),
            Self::Bytes(values) => Slice::Bytes(&values.data, Cow::Borrowed(&values.ranges[range])),
        }
    }
}

// A whole chunk or a page borrows its values. Sampling copies only offsets
// for BYTE_ARRAY, regardless of the lengths of the selected values.
enum Slice<'a> {
    Fixed(usize, Cow<'a, [i64]>),
    Bytes(&'a [u8], Cow<'a, [Range<u32>]>),
}

impl Slice<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Fixed(_, values) => values.len(),
            Self::Bytes(_, ranges) => ranges.len(),
        }
    }

    fn dictionary(&self) -> Option<dictionary::Dictionary> {
        const MAX: usize = 1 << 20;
        match self {
            Self::Fixed(width, values) => {
                dictionary::Dictionary::build(values.iter().copied(), |value, entries| {
                    if entries.len() + width > MAX {
                        return None;
                    }
                    entries.extend_from_slice(&value.to_le_bytes()[..*width]);
                    Some(())
                })
            }
            Self::Bytes(data, ranges) => {
                dictionary::Dictionary::build(byte_array::slices(data, ranges), |value, entries| {
                    if entries.len() + 4 + value.len() > MAX {
                        return None;
                    }
                    byte_array::put_plain(value, entries);
                    Some(())
                })
            }
        }
    }

    fn encode(&self, encoding: Encoding, block: usize, minis: usize, body: &mut Vec<u8>) {
        match self {
            Self::Fixed(width, values) if encoding == Encoding::DELTA_BINARY_PACKED => {
                delta::encode(values, *width, block, minis, body)
            }
            Self::Fixed(width, values) if encoding == Encoding::BYTE_STREAM_SPLIT => {
                body.reserve(values.len() * width);
                for lane in 0..*width {
                    body.extend(values.iter().map(|v| v.to_le_bytes()[lane]));
                }
            }
            Self::Fixed(width, values) => encode_plain(values, *width, body),
            Self::Bytes(data, ranges) => byte_array::encode(data, ranges, encoding, body),
        }
    }
}

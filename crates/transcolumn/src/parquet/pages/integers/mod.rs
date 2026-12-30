mod bits;
mod delta;
mod dictionary;
mod trial;

use anyhow::{Context, Result, bail, ensure};
use polars_parquet_format::{Encoding, PageType, Type};

use crate::parquet::{
    format::{ColumnChunk, PageHeader},
    optimization::{Decision, Request},
};
pub(in crate::parquet) use trial::choose;

struct Page {
    header: PageHeader,
    levels: Vec<u8>,
    start: usize,
    count: usize,
}

pub(in crate::parquet) struct IntegerPages {
    optional: bool,
    smallest: bool,
    allow_dictionary: bool,
    width: usize,
    remaining: usize,
    dictionary: Option<Vec<i64>>,
    checksum: bool,
    pages: Vec<Page>,
    values: Vec<i64>,
}

impl IntegerPages {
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
            allow_dictionary: request.allow_dictionary,
            width: if meta.type_ == Type::INT32 { 4 } else { 8 },
            remaining: meta.num_values.try_into()?,
            dictionary: None,
            checksum: false,
            pages: Vec::new(),
            values: Vec::new(),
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
                "invalid integer dictionary"
            );
            let mut values = Vec::new();
            plain(
                payload,
                dict.num_values.try_into()?,
                self.width,
                &mut values,
            )?;
            self.dictionary = Some(values);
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
        match *encoding {
            Encoding::PLAIN => plain(data, count, self.width, &mut self.values)?,
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                let dict = self
                    .dictionary
                    .as_deref()
                    .context("missing integer dictionary")?;
                dictionary::decode(data, count, dict, &mut self.values)?;
            }
            Encoding::DELTA_BINARY_PACKED => {
                delta::decode(data, count, self.width, &mut self.values)?
            }
            Encoding::BYTE_STREAM_SPLIT => unsplit(data, count, self.width, &mut self.values)?,
            other => bail!("invalid integer encoding {other:?}"),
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
        "incorrect PLAIN integer page length"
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

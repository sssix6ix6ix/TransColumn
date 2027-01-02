use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow_array::{ArrayRef, BinaryArray, StringArray};
use arrow_buffer::{Buffer, NullBufferBuilder, OffsetBuffer};
use parquet::column::page::Page;

use super::{
    integers::visit_stream,
    split::{Levels, visit_levels},
};

// Only flat pages reach here. Required fields have no definition levels,
// optional ones use the one-bit hybrid encoding (V1 with a length prefix).
pub(crate) fn delta_length_array(page: &Page, optional: bool, utf8: bool) -> Result<ArrayRef> {
    let rows = page.num_values() as usize;
    let mut data = page.buffer().as_ref();
    let mut validity = NullBufferBuilder::new(rows);
    if optional {
        let len = match page {
            Page::DataPageV2 {
                def_levels_byte_len,
                ..
            } => *def_levels_byte_len as usize,
            _ => u32::from_le_bytes(
                data.split_off(..4)
                    .context("missing definition level length")?
                    .try_into()?,
            ) as usize,
        };
        let levels = data
            .split_off(..len)
            .context("truncated definition levels")?;
        visit_levels(levels, rows, |levels, n| match levels {
            Levels::Run(true) => validity.append_n_non_nulls(n),
            Levels::Run(false) => validity.append_n_nulls(n),
            Levels::Literal(byte) => validity.append_word(u64::from(byte), n),
        })?;
    }
    let nulls = validity.finish();
    let null_count = nulls.as_ref().map_or(0, |n| n.null_count());
    if let Page::DataPageV2 { num_nulls, .. } = page {
        ensure!(*num_nulls as usize == null_count, "incorrect V2 null count");
    }
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut end = 0_i32;
    offsets.push(end);
    visit_stream(&mut data, rows - null_count, 4, |length| {
        ensure!(length >= 0, "negative byte array length");
        if let Some(mask) = &nulls {
            while mask.is_null(offsets.len() - 1) {
                offsets.push(end);
            }
        }
        end = end
            .checked_add(i32::try_from(length)?)
            .context("byte array offset overflow")?;
        offsets.push(end);
        Ok(())
    })?;
    offsets.resize(rows + 1, end);
    ensure!(
        end as usize == data.len(),
        "incorrect byte array payload length"
    );

    // Bytes::slice keeps the decoded page alive even after advancing the reader.
    // StringArray::try_new checks both UTF-8 and every value boundary.
    let values = Buffer::from(page.buffer().slice(page.buffer().len() - data.len()..));
    let offsets = OffsetBuffer::new(offsets.into());
    if utf8 {
        Ok(Arc::new(StringArray::try_new(offsets, values, nulls)?))
    } else {
        Ok(Arc::new(BinaryArray::try_new(offsets, values, nulls)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Array;
    use parquet::basic::Encoding;

    fn v1(body: Vec<u8>, rows: u32) -> Page {
        Page::DataPage {
            buf: body.into(),
            num_values: rows,
            encoding: Encoding::DELTA_LENGTH_BYTE_ARRAY,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        }
    }

    #[test]
    fn shares_page_bytes_across_nulls_empty_values_and_batch_slices() -> Result<()> {
        // Hybrid literal [null, "", null, "Ж", null] and lengths [0, 2].
        for v2 in [false, true] {
            let mut body = if v2 { vec![] } else { vec![2, 0, 0, 0] };
            body.extend([3, 0b1010, 128, 1, 4, 2, 0, 4, 0, 0, 0, 0]);
            let start = body.len();
            body.extend("Ж".as_bytes());
            let page = if v2 {
                Page::DataPageV2 {
                    buf: body.into(),
                    num_values: 5,
                    encoding: Encoding::DELTA_LENGTH_BYTE_ARRAY,
                    num_nulls: 3,
                    num_rows: 5,
                    def_levels_byte_len: 2,
                    rep_levels_byte_len: 0,
                    is_compressed: false,
                    statistics: None,
                }
            } else {
                v1(body, 5)
            };
            let payload = page.buffer()[start..].as_ptr();
            let strings = delta_length_array(&page, true, true)?;
            let binary = delta_length_array(&page, true, false)?.slice(2, 2);
            drop(page);
            let strings = strings.as_any().downcast_ref::<StringArray>().unwrap();
            let binary = binary.as_any().downcast_ref::<BinaryArray>().unwrap();
            assert_eq!(strings.value_data().as_ptr(), payload);
            assert_eq!(binary.value_data().as_ptr(), payload);
            assert_eq!(strings.value_offsets(), [0, 0, 0, 0, 2, 2]);
            assert_eq!(
                strings.iter().collect::<Vec<_>>(),
                [None, Some(""), None, Some("Ж"), None]
            );
            assert!(binary.is_null(0));
            assert_eq!(binary.value(1), "Ж".as_bytes());
        }
        Ok(())
    }

    #[test]
    fn rejects_inconsistent_lengths_and_invalid_value_boundaries() {
        for (count, data, expected) in [
            (1, vec![1], "negative"),
            (1, vec![4, 1], "payload length"),
            (1, vec![0, 1], "payload length"),
            (2, vec![254, 255, 255, 255, 15, 0, 0, 0, 0, 0], "overflow"),
            (2, vec![2, 0, 0], "truncated"),
        ] {
            let mut body = vec![128, 1, 4, count];
            body.extend(data);
            let err = delta_length_array(&v1(body, count.into()), false, false).unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }
        // Concatenation is valid UTF-8 but the two individual values are not.
        let page = v1(vec![128, 1, 4, 2, 2, 0, 0, 0, 0, 0, 0xd0, 0x96], 2);
        assert!(delta_length_array(&page, false, false).is_ok());
        assert!(delta_length_array(&page, false, true).is_err());
        assert!(delta_length_array(&v1(vec![128, 1, 4, 1, 0], 2), false, true).is_err());
        assert!(delta_length_array(&v1(vec![2, 0, 0, 0, 2], 1), true, true).is_err());
    }
}

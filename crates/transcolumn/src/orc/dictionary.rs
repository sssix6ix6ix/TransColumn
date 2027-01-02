//! Keep ORC dictionary values separate from nullable row keys. The parquet-rs
//! byte array writer interns referenced entries in first-occurrence order and
//! remaps keys when writing RLE_DICTIONARY, without expanding strings per row.
use super::rle::Integers;
use anyhow::{Context, Result, ensure};
use arrow_array::{Array, ArrayRef, DictionaryArray, StringArray, UInt32Array, types::UInt32Type};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field};
use parquet::arrow::arrow_writer::{ArrowColumnChunk, ArrowColumnWriter, compute_leaves};
use std::sync::Arc;

pub(super) struct Dictionary {
    pub entries: StringArray,
    pub data: Vec<u8>,
    pub valid: Option<NullBuffer>,
    pub v2: bool,
}

impl Dictionary {
    #[cfg(feature = "vortex")]
    pub(super) fn into_array(self, rows: usize) -> Result<ArrayRef> {
        let entries: ArrayRef = Arc::new(self.entries);
        let mut indices = Integers::new(&self.data, self.v2);
        let array = chunk(&entries, &mut indices, self.valid.as_ref(), 0, rows)?;
        ensure!(indices.exhausted(), "excess ORC dictionary DATA indices");
        Ok(array)
    }

    pub(super) fn encode(
        self,
        mut writer: ArrowColumnWriter,
        name: &str,
        rows: usize,
    ) -> Result<ArrowColumnChunk> {
        const BATCH: usize = 8192;
        let entries: ArrayRef = Arc::new(self.entries);
        let field = Field::new(name, DataType::Utf8, true);
        let mut indices = Integers::new(&self.data, self.v2);
        for start in (0..rows).step_by(BATCH) {
            let count = BATCH.min(rows - start);
            let array = chunk(&entries, &mut indices, self.valid.as_ref(), start, count)?;
            for leaf in compute_leaves(&field, &array)? {
                writer.write(&leaf)?;
            }
        }
        ensure!(indices.exhausted(), "excess ORC dictionary DATA indices");
        Ok(writer.close()?)
    }
}

// ORC skips NULLs in DATA, but both writers expect one key slot per row.
fn chunk(
    entries: &ArrayRef,
    indices: &mut Integers<'_>,
    valid: Option<&NullBuffer>,
    start: usize,
    count: usize,
) -> Result<ArrayRef> {
    let valid = valid.map(|v| v.slice(start, count));
    let mut keys = vec![0; count];
    for (i, key) in keys.iter_mut().enumerate() {
        if valid.as_ref().is_none_or(|map| map.is_valid(i)) {
            let id = indices.read().context("invalid ORC dictionary DATA")?;
            ensure!(
                id < entries.len() as u64,
                "ORC dictionary index {id} out of range at row {}",
                start + i
            );
            *key = id as u32;
        }
    }
    Ok(Arc::new(DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::new(keys.into(), valid),
        entries.clone(),
    )?))
}

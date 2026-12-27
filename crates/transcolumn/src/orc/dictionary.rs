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
            let valid = self.valid.as_ref().map(|v| v.slice(start, count));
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
            let array: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::try_new(
                UInt32Array::new(keys.into(), valid),
                entries.clone(),
            )?);
            for leaf in compute_leaves(&field, &array)? {
                writer.write(&leaf)?;
            }
        }
        ensure!(indices.exhausted(), "excess ORC dictionary DATA indices");
        Ok(writer.close()?)
    }
}

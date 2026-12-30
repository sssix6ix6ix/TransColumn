use std::borrow::Cow;

use anyhow::{Context, Result};
use polars_parquet_format::Encoding;

use super::{IntegerPages, delta, dictionary::Dictionary};
use crate::parquet::{
    Compression,
    format::ColumnMetaData,
    optimization::{IntegerChoice, IntegerEstimate},
};

// Preserve local differences and runs. Taking a prefix or a regular stride
// would miss changes of distribution or alias with a periodic column.
fn sample(values: &[i64], mut seed: u64) -> Cow<'_, [i64]> {
    const WINDOWS: usize = 8;
    const LEN: usize = 512;
    if values.len() <= WINDOWS * LEN {
        return Cow::Borrowed(values);
    }
    let mut result = Vec::with_capacity(WINDOWS * LEN);
    for i in 0..WINDOWS {
        let stratum = &values[i * values.len() / WINDOWS..(i + 1) * values.len() / WINDOWS];
        // SplitMix64, independent of platform RNGs and hash table ordering.
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut n = seed;
        n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
        n ^= n >> 31;
        let start = (n % (stratum.len() - LEN + 1) as u64) as usize;
        result.extend_from_slice(&stratum[start..start + LEN]);
    }
    Cow::Owned(result)
}

fn project(bytes: u64, total: usize, observed: usize) -> Result<u64> {
    Ok(u64::try_from(
        (u128::from(bytes) * total as u128).div_ceil(observed as u128),
    )?)
}

// A trustworthy footer count is more useful than the sample ratio. Without
// it, charge a repetitive sample's dictionary once and scale a mostly
// unique one. Contradictory counts never decide the outcome.
fn dictionary_cost(
    meta: &ColumnMetaData,
    bytes: u64,
    distinct: usize,
    sampled: usize,
    total: usize,
) -> Result<u64> {
    let count = meta
        .statistics
        .as_ref()
        .and_then(|s| s.distinct_count)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| (distinct..=total).contains(&n));
    match count {
        Some(n) => project(bytes, n, distinct),
        None if distinct * 2 <= sampled => Ok(bytes),
        None => project(bytes, total, sampled),
    }
}

impl IntegerPages {
    pub(super) fn shortlist(
        &self,
        meta: &ColumnMetaData,
        encodings: &[Encoding],
        choice: &mut IntegerChoice,
        budget: &mut super::trial::Budget,
    ) -> Result<Vec<Encoding>> {
        let codec = Compression::from_id(meta.codec).context("unsupported target codec")?;
        let values = sample(&self.values, self.budget.seed);
        choice.sampled_values = values.len();
        for &encoding in encodings {
            let mut data = Vec::new();
            let mut dictionary_bytes = 0;
            let mut dictionary_estimate = 0;
            match encoding {
                Encoding::DELTA_BINARY_PACKED => {
                    delta::encode(&values, self.width, 128, 4, &mut data)
                }
                Encoding::RLE_DICTIONARY => {
                    if !self.allow_dictionary {
                        continue;
                    }
                    let Some(dict) = Dictionary::build(&values, self.width) else {
                        continue;
                    };
                    dict.encode(0, values.len(), &mut data);
                    let distinct = dict.entries.len() / self.width;
                    dictionary_bytes = codec.encode(Cow::Owned(dict.entries))?.len() as u64;
                    dictionary_estimate = dictionary_cost(
                        meta,
                        dictionary_bytes,
                        distinct,
                        values.len(),
                        self.values.len(),
                    )?;
                }
                Encoding::PLAIN => super::encode_plain(&values, self.width, &mut data),
                _ => unreachable!(),
            }
            let payload = codec.encode(Cow::Owned(data))?.len() as u64;
            let sample_bytes = dictionary_bytes + payload;
            if !budget.accept(0, sample_bytes) {
                return Ok(Vec::new());
            }
            let estimated_payload_bytes = project(payload, self.values.len(), values.len())?
                .checked_add(dictionary_estimate)
                .context("size estimate overflow")?;
            choice.estimates.push(IntegerEstimate {
                encoding,
                sample_bytes,
                estimated_payload_bytes,
            });
        }
        // Give candidates the benefit of all the baseline page overhead.
        // A false positive still has to win the full compressed comparison.
        choice.estimates.sort_by_key(|e| e.estimated_payload_bytes);
        let baseline = u64::try_from(meta.total_compressed_size)?;
        Ok(choice
            .estimates
            .iter()
            .filter(|e| e.estimated_payload_bytes < baseline)
            .map(|e| e.encoding)
            .collect())
    }
}

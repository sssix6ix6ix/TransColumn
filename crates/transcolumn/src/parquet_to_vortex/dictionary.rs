//! Physical representation of one validated, dictionary-only column chunk.
use anyhow::{Context, Result, ensure};
use arrow_array::{StringViewArray, UInt32Array, UInt64Array};
use vortex::{
    VortexSessionDefault,
    array::{
        ArrayContext, ArrayRef, ExecutionCtx, IntoArray, VortexSessionExecute,
        arrays::{
            Dict, DictArray, Primitive, RunEnd, VarBinViewArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt,
        },
        serde::SerializeOptions,
        session::ArraySessionExt,
    },
    arrow::ExecuteArrowExt,
    buffer::Buffer,
    editions::{ComponentKind, EditionSessionExt},
    encodings::fastlanes::{BitPacked, BitPackedArrayExt, BitWidthsView},
    session::VortexSession,
};

const METADATA_HEADROOM: u64 = 16 << 20;

enum Layout {
    RunEnd(Buffer<u64>),
    BitPacked(u8),
    U32,
}

pub struct Dictionary {
    values: VarBinViewArray,
    codes: Buffer<u32>,
    layout: Layout,
}

// Each string has a 16-byte view. Only non-inline strings need backing
// storage. Allow at least one 8-byte descriptor per buffer and a u32 trailer.
fn remaining_space(values: &[String], indices: u64, buffers: u64, limit: u64) -> Result<u64> {
    let external: u64 = values
        .iter()
        .map(|s| s.len() as u64)
        .filter(|&n| n > 12)
        .sum();
    let views = values.len() as u64 * 16;
    let descriptors = 8 * (buffers + 1 + u64::from(external != 0));
    let payload = views + external + indices;
    ensure!(
        payload <= limit && limit - payload >= descriptors + 4,
        "dictionary segment too large"
    );
    Ok(limit - payload)
}

impl Dictionary {
    pub fn runs(values: Vec<String>, ends: Vec<u64>, codes: Vec<u32>, limit: u64) -> Result<Self> {
        let space = remaining_space(&values, ends.len() as u64 * 12, 2, limit)?;
        let dict = Self {
            values: VarBinViewArray::from_iter_str(values),
            codes: codes.into(),
            layout: Layout::RunEnd(ends.into()),
        };
        if space < METADATA_HEADROOM {
            dict.check_size(limit)?;
        }
        Ok(dict)
    }

    pub fn literals(
        values: Vec<String>,
        rows: u64,
        width: Option<u8>,
        limit: u64,
        expand: impl FnOnce() -> Result<Vec<u32>>,
    ) -> Result<Self> {
        let indices = |n: u64| match width {
            Some(w) => n.div_ceil(1024) * 128 * u64::from(w),
            None => n * 4,
        };
        let space = remaining_space(&values, indices(rows), 1, limit)?;
        let mut dict = Self {
            values: VarBinViewArray::from_iter_str(values),
            codes: Buffer::empty(),
            layout: width.map_or(Layout::U32, Layout::BitPacked),
        };
        if space < METADATA_HEADROOM {
            // Neither code encoding stores the row count in its metadata.
            // Removing whole 1024-row blocks preserves all buffer alignments.
            // Share the final dictionary and serialize at most one block.
            let sample = rows.saturating_sub(1) % 1024 + 1;
            dict.codes = vec![0; sample as usize].into();
            dict.check_size(limit - (indices(rows) - indices(sample)))?;
        }
        dict.codes = expand()?.into();
        Ok(dict)
    }

    fn check_size(&self, limit: u64) -> Result<()> {
        let session = VortexSession::default();
        let array = self.array(&mut session.create_execution_ctx())?;
        ensure!(
            fits_segment(&array, &session, limit)?,
            "dictionary segment too large"
        );
        Ok(())
    }

    pub fn description(&self) -> String {
        match &self.layout {
            Layout::RunEnd(ends) => format!("RunEnd {}", ends.len()),
            Layout::BitPacked(width) => format!("BitPacked {width}"),
            Layout::U32 => "Dict u32".to_string(),
        }
    }

    pub fn array(&self, ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        let values = self.values.clone().into_array();
        let mut codes = self.codes.clone().into_array();
        if let Layout::BitPacked(width) = self.layout {
            codes = BitPacked::encode(&codes, width, ctx)?.into_array();
        }
        let dict = DictArray::try_new(codes, values)?.into_array();
        if let Layout::RunEnd(ends) = &self.layout {
            return Ok(RunEnd::try_new(ends.clone().into_array(), dict, ctx)?.into_array());
        }
        Ok(dict)
    }

    pub fn verify(&self, field: &ArrayRef, ctx: &mut ExecutionCtx) -> Result<()> {
        let array = if let Layout::RunEnd(expected) = &self.layout {
            let rle = field.as_opt::<RunEnd>().context("lost RunEnd")?;
            let ends = rle.ends().clone().execute_arrow(None, ctx)?;
            ensure!(
                ends.as_any()
                    .downcast_ref::<UInt64Array>()
                    .context("expected UInt64")?
                    .values()
                    .as_ref()
                    == expected.as_slice(),
                "run ends changed"
            );
            rle.values()
        } else {
            field
        };
        let dict = array.as_opt::<Dict>().context("lost Dict")?;
        match self.layout {
            Layout::BitPacked(width) => {
                let packed = dict
                    .codes()
                    .as_opt::<BitPacked>()
                    .context("lost BitPacked")?;
                ensure!(
                    matches!(packed.bit_widths(), BitWidthsView::Global(w) if w == width)
                        && packed.patches().is_none(),
                    "unexpected packing"
                );
            }
            Layout::U32 | Layout::RunEnd(_) => ensure!(
                dict.codes().as_opt::<Primitive>().is_some(),
                "lost primitive codes"
            ),
        }
        let values = dict.values().clone().execute_arrow(None, ctx)?;
        let strings = values
            .as_any()
            .downcast_ref::<StringViewArray>()
            .context("expected string views")?;
        let expected = self.values.resolved_views();
        ensure!(
            strings
                .iter()
                .map(|s| s.map(str::as_bytes))
                .eq((0..expected.len()).map(|i| Some(expected.bytes(i)))),
            "dictionary changed"
        );
        let codes = dict.codes().clone().execute_arrow(None, ctx)?;
        ensure!(
            codes
                .as_any()
                .downcast_ref::<UInt32Array>()
                .context("expected UInt32")?
                .values()
                .as_ref()
                == self.codes.as_slice(),
            "dictionary codes changed"
        );
        Ok(())
    }
}

// A flat Vortex column occupies a single segment, including all child buffers.
pub fn fits_segment(array: &ArrayRef, session: &VortexSession, limit: u64) -> Result<bool> {
    let payload = array.nbytes();
    if payload > limit {
        return Ok(false);
    }
    // Only borderline arrays need an exact count of metadata and alignment.
    if limit - payload >= METADATA_HEADROOM {
        return Ok(true);
    }
    Ok(serialized_size(array, session)? <= limit)
}

fn serialized_size(array: &ArrayRef, session: &VortexSession) -> Result<u64> {
    // Match vortex-file's sorted table of enabled, registered encodings.
    // An empty context gives the root index zero, which FlatBuffers omits.
    let enabled = session.enabled_component_ids(ComponentKind::Array);
    let mut ids = session.arrays().registry().read(|registry| {
        registry
            .keys()
            .filter(|id| enabled.contains(id))
            .copied()
            .collect::<Vec<_>>()
    });
    ids.sort_unstable();
    let context = ArrayContext::new(ids.clone()).with_allowed_ids(ids.into_iter().collect());
    let buffers = array.serialize_with_fallback(
        &context,
        session,
        &SerializeOptions {
            offset: 0,
            include_padding: true,
        },
    )?;
    Ok(buffers.iter().map(|b| b.len() as u64).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_counts_the_writers_nonzero_encoding_index() {
        let result = Dictionary::literals(vec!["x".repeat(16)], 976, None, 4095, || {
            panic!("expanded codes before accounting for the writer's encoding table")
        });
        assert!(result.is_err());
    }

    #[test]
    fn preflight_matches_full_segments_at_the_last_byte() -> Result<()> {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        // Include multiple backing buffers, alignment padding, and a partial block.
        let values = || vec!["a".into(), "x".repeat(4095), "y".repeat(17)];
        for width in [None, Some(2)] {
            for rows in [2048, 2051] {
                let expand = || Ok(vec![2; rows as usize]);
                let dict = Dictionary::literals(values(), rows, width, u32::MAX.into(), expand)?;
                let size = serialized_size(&dict.array(&mut ctx)?, &session)?;
                Dictionary::literals(values(), rows, width, size, expand)?;
                let result = Dictionary::literals(values(), rows, width, size - 1, || {
                    panic!("expanded an oversized segment")
                });
                assert!(result.is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn segment_includes_values_codes_and_metadata() -> Result<()> {
        let session = VortexSession::default();
        let dict = Dictionary::literals(vec!["a".into(), "b".into()], 8, None, 8192, || {
            Ok(vec![0, 1, 0, 1, 0, 1, 0, 1])
        })?;
        let array = dict.array(&mut session.create_execution_ctx())?;
        assert!(!fits_segment(&array, &session, 63)?);
        assert!(!fits_segment(&array, &session, array.nbytes())?);
        Ok(())
    }

    #[test]
    fn compact_runs_fit_even_without_the_estimated_headroom() -> Result<()> {
        let session = VortexSession::default();
        let runs = |limit| Dictionary::runs(vec!["a".into()], vec![8192], vec![0], limit);
        let dict = runs(8192)?;
        let array = dict.array(&mut session.create_execution_ctx())?;
        let size = serialized_size(&array, &session)?;
        runs(size)?;
        assert!(runs(size - 1).is_err());
        Ok(())
    }
}

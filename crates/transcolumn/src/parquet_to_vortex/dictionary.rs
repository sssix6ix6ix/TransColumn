//! Physical representation of one validated, dictionary-only column chunk.
use anyhow::{Context, Result, ensure};
use arrow_array::{StringViewArray, UInt32Array, UInt64Array};
use vortex::{
    array::{
        ArrayContext, ArrayRef, ExecutionCtx, IntoArray,
        arrays::{
            Dict, DictArray, Primitive, RunEnd, VarBinViewArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt,
        },
        serde::SerializeOptions,
    },
    arrow::ExecuteArrowExt,
    buffer::Buffer,
    encodings::fastlanes::{BitPacked, BitPackedArrayExt, BitWidthsView},
    session::VortexSession,
};

enum Layout {
    RunEnd(Buffer<u64>),
    BitPacked(u8),
    U32,
}

pub struct Dictionary {
    values: Vec<String>,
    codes: Buffer<u32>,
    layout: Layout,
    mixed: bool,
}

impl Dictionary {
    pub fn runs(values: Vec<String>, ends: Vec<u64>, codes: Vec<u32>) -> Self {
        Self {
            values,
            codes: codes.into(),
            layout: Layout::RunEnd(ends.into()),
            mixed: false,
        }
    }

    pub fn literals(values: Vec<String>, codes: Vec<u32>, pack: bool, mixed: bool) -> Result<Self> {
        let max = codes.iter().copied().max().context("empty packed column")?;
        let width = (u32::BITS - max.leading_zeros()).max(1) as u8;
        let layout = if pack {
            Layout::BitPacked(width)
        } else {
            Layout::U32
        };
        Ok(Self {
            values,
            codes: codes.into(),
            layout,
            mixed,
        })
    }

    pub fn description(&self) -> String {
        let mut description = match &self.layout {
            Layout::RunEnd(ends) => format!("RunEnd {}", ends.len()),
            Layout::BitPacked(width) => format!("BitPacked {width}"),
            Layout::U32 => "Dict u32".to_string(),
        };
        if self.mixed {
            description.push_str(" mixed RLE/bit-packed");
        }
        description
    }

    pub fn array(&self, ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        let values = VarBinViewArray::from_iter_str(&self.values).into_array();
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
        ensure!(
            strings
                .iter()
                .eq(self.values.iter().map(|s| Some(s.as_str()))),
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
    if limit - payload >= 16 << 20 {
        return Ok(true);
    }
    let buffers = array.serialize_with_fallback(
        &ArrayContext::empty(),
        session,
        &SerializeOptions {
            offset: 0,
            include_padding: true,
        },
    )?;
    Ok(buffers.iter().map(|b| b.len() as u64).sum::<u64>() <= limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::{VortexSessionDefault, array::VortexSessionExecute};

    #[test]
    fn segment_includes_values_codes_and_metadata() -> Result<()> {
        let session = VortexSession::default();
        let dict = Dictionary::literals(
            vec!["a".into(), "b".into()],
            vec![0, 1, 0, 1, 0, 1, 0, 1],
            false,
            false,
        )?;
        let array = dict.array(&mut session.create_execution_ctx())?;
        assert!(!fits_segment(&array, &session, 63)?);
        assert!(!fits_segment(&array, &session, array.nbytes())?);
        Ok(())
    }

    #[test]
    fn compact_runs_fit_even_without_the_estimated_headroom() -> Result<()> {
        let session = VortexSession::default();
        let dict = Dictionary::runs(vec!["a".into()], vec![8192], vec![0]);
        let array = dict.array(&mut session.create_execution_ctx())?;
        assert!(fits_segment(&array, &session, 8192)?);
        Ok(())
    }
}

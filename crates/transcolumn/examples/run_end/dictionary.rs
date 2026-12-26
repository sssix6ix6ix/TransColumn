//! Physical representation of one validated, dictionary-only column chunk.
use anyhow::{Context, Result, ensure};
use arrow_array::{StringViewArray, UInt32Array, UInt64Array};
use vortex::{
    array::{
        ArrayRef, ExecutionCtx, IntoArray,
        arrays::{
            Dict, DictArray, Primitive, RunEnd, VarBinViewArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt,
        },
    },
    arrow::ExecuteArrowExt,
    buffer::Buffer,
    encodings::fastlanes::{BitPacked, BitPackedArrayExt, BitWidthsView},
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
}

impl Dictionary {
    pub fn runs(values: Vec<String>, ends: Vec<u64>, codes: Vec<u32>) -> Self {
        Self {
            values,
            codes: codes.into(),
            layout: Layout::RunEnd(ends.into()),
        }
    }

    pub fn literals(values: Vec<String>, codes: Vec<u32>, pack: bool) -> Result<Self> {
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
        })
    }

    pub fn description(&self) -> String {
        match &self.layout {
            Layout::RunEnd(ends) => format!("RunEnd {}", ends.len()),
            Layout::BitPacked(width) => format!("BitPacked {width}"),
            Layout::U32 => "Dict u32".to_string(),
        }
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

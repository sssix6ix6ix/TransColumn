//! Keep the creation properties of the selected array with its Arrow field.
//! Only recognized built-in filters can be restored from external metadata.
use anyhow::{Context, Result, bail, ensure};
use arrow_schema::Field;
use bytemuck::Pod;
use hdf5::{
    Dataset, File, H5Type,
    dataset::{FillTime, FillValue, Layout},
    filters::Filter,
    types::OwnedDynValue,
};
use serde::{Deserialize, Serialize};

use super::{LIMIT, check_path};
use crate::matrix;

pub(super) const KEY: &str = "transcolumn.hdf5";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Storage {
    dataset: String,
    dtype: String,
    chunks: Option<[usize; 2]>,
    shuffle: bool,
    gzip: Option<u8>,
    fletcher32: bool,
    // Store the exact little-endian bits, including floating-point NaNs.
    fill: Option<Vec<u8>>,
}

impl Storage {
    pub(super) fn read<T: H5Type + Pod>(
        data: &Dataset,
        dataset: &str,
        layout: &matrix::Layout,
    ) -> Result<Self> {
        let props = data.create_plist()?;
        ensure!(
            matches!(props.get_layout()?, Layout::Contiguous | Layout::Chunked)
                && props.get_external()?.is_empty(),
            "expected a local contiguous or chunked HDF5 dataset"
        );
        ensure!(
            props.get_fill_time()? != FillTime::Never,
            "HDF5 dataset has undefined unwritten values"
        );
        let fill = match props.get_fill_value_defined()? {
            FillValue::Undefined => bail!("undefined HDF5 fill value"),
            FillValue::Default => None,
            FillValue::UserDefined => {
                let value = props
                    .get_fill_value_as::<T>()?
                    .context("missing HDF5 fill")?;
                Some(bytemuck::bytes_of(&value).to_vec())
            }
        };
        let chunks = props
            .get_chunk()?
            .map(|v| {
                v.try_into()
                    .map_err(|_| anyhow::anyhow!("expected two HDF5 chunk dimensions"))
            })
            .transpose()?;
        let mut storage = Self::new(dataset, layout, chunks);
        storage.fill = fill;
        let filters = props.get_filters()?;
        for filter in &filters {
            match filter {
                Filter::Shuffle => storage.shuffle = true,
                Filter::Deflate(level) => storage.gzip = Some(*level),
                Filter::Fletcher32 => storage.fletcher32 = true,
                other => bail!("unsupported HDF5 filter {other:?}"),
            }
        }
        ensure!(
            filters == storage.filters()?,
            "unsupported HDF5 filter order"
        );
        storage.validate(layout)?;
        Ok(storage)
    }

    fn new(dataset: &str, layout: &matrix::Layout, chunks: Option<[usize; 2]>) -> Self {
        Self {
            dataset: dataset.to_owned(),
            dtype: layout.element().to_string(),
            chunks,
            shuffle: false,
            gzip: None,
            fletcher32: false,
            fill: None,
        }
    }

    pub(super) fn from_field(
        field: &Field,
        layout: &matrix::Layout,
        dataset: &str,
        chunks: Option<[usize; 2]>,
    ) -> Result<Self> {
        let mut storage = match field.metadata().get(KEY) {
            Some(json) => serde_json::from_str(json).context("invalid HDF5 field metadata")?,
            None => Self::new(dataset, layout, chunks),
        };
        storage.chunks = chunks.or(storage.chunks);
        storage.validate(layout)?;
        Ok(storage)
    }

    fn validate(&self, layout: &matrix::Layout) -> Result<()> {
        check_path(&self.dataset)?;
        ensure!(
            self.dtype == layout.element().to_string(),
            "HDF5 dtype changed"
        );
        if let Some([height, width]) = self.chunks {
            let [rows, cols] = layout.shape();
            ensure!(
                (1..=rows).contains(&height) && (1..=cols).contains(&width),
                "invalid HDF5 chunk dimensions {height}x{width} for {rows}x{cols}"
            );
            let bytes = layout
                .element()
                .primitive_width()
                .context("unknown element size")?;
            ensure!(
                height
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(bytes))
                    .is_some_and(|n| n <= LIMIT),
                "HDF5 chunk exceeds 64 MiB"
            );
        }
        Ok(())
    }

    fn filters(&self) -> Result<Vec<Filter>> {
        let mut filters = Vec::new();
        if self.shuffle {
            filters.push(Filter::Shuffle);
        }
        if let Some(level) = self.gzip {
            ensure!(level <= 9, "invalid HDF5 gzip level");
            filters.push(Filter::Deflate(level));
        }
        if self.fletcher32 {
            filters.push(Filter::Fletcher32);
        }
        ensure!(
            self.chunks.is_some() || filters.is_empty(),
            "HDF5 filters require chunks"
        );
        Ok(filters)
    }

    pub(super) fn create<T: H5Type + Pod>(
        &self,
        file: &File,
        path: &str,
        shape: [usize; 2],
    ) -> Result<Dataset> {
        let mut builder = file
            .new_dataset::<T>()
            .shape(shape)
            .create_intermediate_group(true);
        builder = match self.chunks {
            Some(chunks) => builder.chunk(chunks),
            None => builder.no_chunk(),
        };
        if let Some(fill) = &self.fill {
            let value = bytemuck::try_pod_read_unaligned::<T>(fill)
                .map_err(|_| anyhow::anyhow!("invalid HDF5 fill value width"))?;
            builder = builder.fill_value(OwnedDynValue::new(value));
        }
        Ok(builder.set_filters(&self.filters()?).create(path)?)
    }
}

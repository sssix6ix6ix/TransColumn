//! Stream one explicitly named SafeTensors matrix as a FixedSizeList column.
//! Exports create a new, single-tensor file. Other tensors, container metadata
//! and unselected columns are not part of the result.
//!
//! ```no_run
//! use transcolumn::{safetensors, write_ipc};
//!
//! let source = || safetensors::open("weights.safetensors", "layer.W", "values", 8192);
//! write_ipc(source()?, "weights.arrow")?;
//! source()?.write_parquet("weights.parquet")?;
//! safetensors::from_ipc("weights.arrow", "one.safetensors", "layer.W", "values")?;
//! safetensors::from_parquet("weights.parquet", "two.safetensors", "layer.W", "values", 8192)?;
//! # Ok::<_, anyhow::Error>(())
//! ```

use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::File,
    io::{Read, Seek, SeekFrom, Take, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::RecordBatchReader;
use arrow_schema::DataType;
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use serde::{
    Deserialize, Deserializer,
    de::{Error, MapAccess, Visitor},
};

use crate::{
    arrow_stream, ipc,
    matrix::{self, ByteOrder, Layout, Order},
};

const MAX_HEADER: u64 = 100_000_000;
const METADATA: &str = "__metadata__";
const NUMERIC: &[(&str, DataType)] = &[
    ("I8", DataType::Int8),
    ("I16", DataType::Int16),
    ("I32", DataType::Int32),
    ("I64", DataType::Int64),
    ("U8", DataType::UInt8),
    ("U16", DataType::UInt16),
    ("U32", DataType::UInt32),
    ("U64", DataType::UInt64),
    ("F16", DataType::Float16),
    ("F32", DataType::Float32),
    ("F64", DataType::Float64),
];

fn check_names(tensor: &str, column: &str) -> Result<()> {
    ensure!(!tensor.is_empty(), "empty SafeTensors tensor name");
    ensure!(tensor != METADATA, "reserved SafeTensors name {METADATA}");
    ensure!(!column.is_empty(), "empty matrix column name");
    Ok(())
}

/// Validate the whole container index, then read only the requested matrix.
/// SafeTensors offsets are relative to the end of the padded JSON header.
/// Batches contain at most `batch_rows` complete rows in C order.
pub fn open(
    input: impl AsRef<Path>,
    tensor: &str,
    column: &str,
    batch_rows: usize,
) -> Result<matrix::Reader<Take<File>>> {
    check_names(tensor, column)?;
    let mut file = File::open(input)?;
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)
        .context("reading SafeTensors header length")?;
    let len = u64::from_le_bytes(prefix);
    ensure!(
        (1..=MAX_HEADER).contains(&len),
        "invalid SafeTensors header length"
    );
    let base = 8 + len;
    let data_len = file
        .metadata()?
        .len()
        .checked_sub(base)
        .context("truncated SafeTensors header")?;
    let mut header = vec![0; usize::try_from(len)?];
    file.read_exact(&mut header)?;
    ensure!(header[0] == b'{', "expected SafeTensors JSON object");
    let mut json = serde_json::Deserializer::from_slice(&header);
    let (layout, [start, end]) = (&mut json)
        .deserialize_map(Header { tensor, data_len })
        .context("invalid SafeTensors header")?;
    json.end().context("trailing bytes in SafeTensors header")?;
    // All offsets have been checked against the size after the header.
    file.seek(SeekFrom::Start(base + start))?;
    matrix::Reader::try_new(file.take(end - start), column, layout, batch_rows)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl Tensor {
    // Unselected tensors need not be matrices, but every byte in the data
    // section must be accounted for, including packed sub-byte formats.
    fn validate(&self) -> Result<Option<&'static DataType>> {
        let element = NUMERIC
            .iter()
            .find(|(name, _)| *name == self.dtype)
            .map(|(_, ty)| ty);
        let bits = match self.dtype.as_str() {
            "F4" => 4,
            "F6_E2M3" | "F6_E3M2" => 6,
            "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F8_E4M3FNUZ" | "F8_E5M2FNUZ" => 8,
            "BF16" => 16,
            "C64" => 64,
            name => match element.and_then(DataType::primitive_width) {
                Some(width) => width * 8,
                None => bail!("unknown SafeTensors dtype {name}"),
            },
        };
        let size = self
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .and_then(|n| n.checked_mul(bits))
            .context("SafeTensors size overflow")?;
        let [start, end] = self.data_offsets;
        ensure!(
            size.is_multiple_of(8) && end.checked_sub(start) == Some((size / 8) as u64),
            "SafeTensors size disagrees with data_offsets"
        );
        Ok(element)
    }

    fn layout(&self, element: Option<&DataType>) -> Result<Layout> {
        let element =
            element.with_context(|| format!("unsupported SafeTensors dtype {}", self.dtype))?;
        let shape = self
            .shape
            .as_slice()
            .try_into()
            .context("expected a two-dimensional SafeTensors matrix")?;
        Layout::try_new(element.clone(), shape, Order::RowMajor, ByteOrder::Little)
    }
}

// A JSON map loaded as a Value would silently replace duplicate names.
// Keep just the names, ranges and one layout, not every tensor's shape.
struct Header<'a> {
    tensor: &'a str,
    data_len: u64,
}

impl<'de> Visitor<'de> for Header<'_> {
    type Value = (Layout, [u64; 2]);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a SafeTensors header")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut names = HashSet::new();
        let mut ranges = Vec::new();
        let mut selected = None;
        while let Some(name) = map.next_key::<String>()? {
            if name.is_empty() || names.contains(&name) {
                return Err(M::Error::custom(format!(
                    "empty or duplicate SafeTensors name {name:?}"
                )));
            }
            if name == METADATA {
                map.next_value::<HashMap<String, String>>()?;
            } else {
                let tensor = map.next_value::<Tensor>()?;
                let element = tensor.validate().map_err(M::Error::custom)?;
                if name == self.tensor {
                    let layout = tensor.layout(element).map_err(M::Error::custom)?;
                    selected = Some((layout, tensor.data_offsets));
                }
                ranges.push(tensor.data_offsets);
            }
            names.insert(name);
        }
        // Ordering by both endpoints places empty tensors first at a boundary.
        ranges.sort_unstable();
        let mut next = 0;
        for [start, end] in ranges {
            if start != next || end > self.data_len {
                return Err(M::Error::custom(
                    "overlap, gap or out-of-bounds SafeTensors range",
                ));
            }
            next = end;
        }
        if next != self.data_len {
            return Err(M::Error::custom("unindexed bytes in SafeTensors data"));
        }
        selected.ok_or_else(|| {
            M::Error::custom(format!("missing SafeTensors tensor {:?}", self.tensor))
        })
    }
}

/// Write one uniquely named FixedSizeList column to a new SafeTensors file.
/// Supply `rows` if the field has no `transcolumn.matrix.rows` metadata.
/// The final row count is checked before publication, even for zero width.
pub fn write(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    tensor: &str,
    column: &str,
    rows: Option<usize>,
) -> Result<()> {
    check_names(tensor, column)?;
    arrow_stream::write_file(source, output, |mut file, schema| {
        matrix::Writer::try_open(schema, column, rows, |layout| {
            let (dtype, _) = NUMERIC
                .iter()
                .find(|(_, ty)| ty == layout.element())
                .context("unsupported SafeTensors element type")?;
            let shape = layout.shape();
            let len = layout.byte_range(0, shape[0])?.len();
            let mut header = serde_json::to_vec(&serde_json::json!({
                (tensor): { "dtype": dtype, "shape": shape, "data_offsets": [0, len] }
            }))?;
            header.resize(header.len().next_multiple_of(8), b' ');
            ensure!(
                header.len() as u64 <= MAX_HEADER,
                "SafeTensors header too large"
            );
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            Ok(file)
        })
    })
}

/// Export an Arrow IPC file. Read the row count from indexed batch headers
/// so that IPC files without matrix metadata require no extra parameter.
pub fn from_ipc(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    tensor: &str,
    column: &str,
) -> Result<()> {
    let mut rows = 0;
    let source = ipc::open_ipc_file(input.as_ref(), Some(&mut rows))?;
    write(source, output, tensor, column, Some(rows))
}

/// Export a Parquet LIST with FixedSizeList width in its embedded Arrow
/// schema. Only the selected column is decoded. The footer supplies the row count.
pub fn from_parquet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    tensor: &str,
    column: &str,
    batch_rows: usize,
) -> Result<()> {
    ensure!(batch_rows > 0, "matrix batch size must be positive");
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
    let index = matrix::column_index(builder.schema(), column)?;
    let projection = ProjectionMask::roots(builder.parquet_schema(), [index]);
    let rows = usize::try_from(builder.metadata().file_metadata().num_rows())?;
    let groups = builder
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0usize, |n, group| {
            n.checked_add(usize::try_from(group.num_rows()).ok()?)
        });
    ensure!(groups == Some(rows), "invalid Parquet row count");
    let source = builder
        .with_projection(projection)
        .with_batch_size(batch_rows)
        .build()?;
    write(source, output, tensor, column, Some(rows))
}

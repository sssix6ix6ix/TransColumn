use super::{ChunkGrid, Compression, Input};
use crate::{
    matrix::{ByteOrder, Layout, Order},
    zarr::{Codec, Endian, Named},
};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::types::{ArrowPrimitiveType, Float16Type};
use arrow_schema::DataType;
use serde::{Deserialize, de::IgnoredAny};
use serde_json::{Value, json, value::RawValue};
use std::{collections::HashMap, fs::File, io::BufReader, path::Path};

const NUMERIC: &[(&str, DataType)] = {
    use DataType::*;
    &[
        ("int8", Int8),
        ("uint8", UInt8),
        ("int16", Int16),
        ("uint16", UInt16),
        ("float16", Float16),
        ("int32", Int32),
        ("uint32", UInt32),
        ("float32", Float32),
        ("int64", Int64),
        ("uint64", UInt64),
        ("float64", Float64),
    ]
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    zarr_format: u8,
    node_type: String,
    data_type: String,
    shape: [usize; 2],
    chunk_grid: Named<Regular>,
    chunk_key_encoding: Codec,
    fill_value: Box<RawValue>,
    codecs: Vec<Codec>,
    #[serde(default)]
    storage_transformers: Vec<IgnoredAny>,
    #[serde(default, rename = "attributes")]
    _attributes: HashMap<String, IgnoredAny>,
    #[serde(rename = "dimension_names")]
    _dimension_names: Option<[Option<String>; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Regular {
    chunk_shape: [usize; 2],
}

pub(super) fn read(root: &Path) -> Result<(Layout, Input)> {
    let path = root.join("zarr.json");
    ensure!(
        path.symlink_metadata()?.is_file(),
        "expected regular zarr.json file"
    );
    let meta: Metadata = serde_json::from_reader(BufReader::new(File::open(path)?))
        .context("invalid Zarr array metadata")?;
    ensure!(
        meta.zarr_format == 3
            && meta.node_type == "array"
            && meta.chunk_grid.name == "regular"
            && meta.storage_transformers.is_empty(),
        "expected regular Zarr v3 array without storage transformers"
    );
    let keys = meta.chunk_key_encoding;
    ensure!(
        keys.name == "default"
            && keys
                .configuration
                .iter()
                .all(|(k, v)| k == "separator" && v == "/"),
        "expected default Zarr chunk keys with '/' separator"
    );
    let (_, element) = NUMERIC
        .iter()
        .find(|(name, _)| *name == meta.data_type)
        .with_context(|| format!("unsupported Zarr data type {}", meta.data_type))?;
    let layout = Layout::try_new(
        element.clone(),
        meta.shape,
        Order::RowMajor,
        ByteOrder::Little,
    )?;
    let grid = ChunkGrid::new(&layout, meta.chunk_grid.configuration.chunk_shape)?;
    let fill = fill_bytes(element, &meta.fill_value).context("invalid Zarr fill_value")?;
    let (bytes, rest) = meta
        .codecs
        .split_first()
        .context("missing Zarr bytes codec")?;
    ensure!(
        bytes.byte_order(fill.len() as u64)? != Some(Endian::Big),
        "expected little-endian Zarr bytes"
    );
    let compression = match rest {
        [] => Compression::None,
        [codec] if codec.name == "zstd" => {
            for (key, value) in &codec.configuration {
                match key.as_str() {
                    "checksum" if value.is_boolean() => {}
                    "level"
                        if value
                            .as_i64()
                            .and_then(|n| i32::try_from(n).ok())
                            .is_some_and(|n| zstd::compression_level_range().contains(&n)) => {}
                    _ => bail!("unsupported Zarr zstd configuration"),
                }
            }
            Compression::Zstd {
                checksum: codec.configuration.get("checksum") == Some(&Value::Bool(true)),
            }
        }
        _ => bail!("unsupported Zarr codec chain"),
    };
    Ok((layout, Input::new(root.join("c"), grid, fill, compression)?))
}

// Parse the original JSON token in the declared type, preserving wide integers
// and negative zero. Non-finite floating-point fills use the v3 string spellings.
fn fill_bytes(element: &DataType, value: &RawValue) -> Result<Vec<u8>> {
    let raw = value.get();
    macro_rules! integer {
        ($t:ty) => {
            return Ok(serde_json::from_str::<$t>(raw)?.to_le_bytes().to_vec())
        };
    }
    match element {
        DataType::Int8 => integer!(i8),
        DataType::Int16 => integer!(i16),
        DataType::Int32 => integer!(i32),
        DataType::Int64 => integer!(i64),
        DataType::UInt8 => integer!(u8),
        DataType::UInt16 => integer!(u16),
        DataType::UInt32 => integer!(u32),
        DataType::UInt64 => integer!(u64),
        _ => {}
    }
    let n = if raw.starts_with('"') {
        match serde_json::from_str::<String>(raw)?.as_str() {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            _ => bail!("invalid floating-point fill"),
        }
    } else {
        let n = raw.parse::<f64>()?;
        ensure!(n.is_finite(), "floating-point fill out of range");
        n
    };
    type Half = <Float16Type as ArrowPrimitiveType>::Native;
    let (bytes, finite) = match element {
        DataType::Float16 => {
            let f = Half::from_f64(n);
            (f.to_le_bytes().to_vec(), f.is_finite())
        }
        DataType::Float32 => ((n as f32).to_le_bytes().to_vec(), (n as f32).is_finite()),
        DataType::Float64 => (n.to_le_bytes().to_vec(), n.is_finite()),
        _ => bail!("unsupported Zarr float"),
    };
    ensure!(!n.is_finite() || finite, "floating-point fill out of range");
    Ok(bytes)
}

pub(super) fn encode(layout: &Layout, chunks: [usize; 2]) -> Result<Vec<u8>> {
    let (dtype, _) = NUMERIC
        .iter()
        .find(|(_, ty)| ty == layout.element())
        .context("unsupported Zarr element type")?;
    let bytes: Value = if layout.element().primitive_width() == Some(1) {
        json!({"name": "bytes"})
    } else {
        json!({"name": "bytes", "configuration": {"endian": "little"}})
    };
    Ok(serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": layout.shape(), "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0, "codecs": [bytes], "attributes": {}, "storage_transformers": []
    }))?)
}

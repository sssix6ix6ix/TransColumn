//! Read, write and regroup regular Zarr v3 arrays.
//! Index inspection never reads payloads. Resharding copies them as opaque bytes.

mod reshard;
#[cfg(feature = "ipc")]
pub mod table;
pub use reshard::{ReshardStats, reshard};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::io::{Read, Seek, SeekFrom};
use std::ops::{Range, RangeInclusive};
use std::path::Path;

fn output_parent(output: &Path) -> Result<&Path> {
    let parent = output.parent().context("missing output name")?;
    Ok(if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    })
}

// Even a previously absent key inside an array can be a fill chunk.
fn separate_parent<'a>(input: &Path, output: &'a Path) -> Result<&'a Path> {
    let parent = output_parent(output)?;
    ensure!(
        !parent.canonicalize()?.starts_with(input.canonicalize()?),
        "output inside source array"
    );
    Ok(parent)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexLocation {
    Start,
    #[default]
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

/// A codec in encoding order. Compression parameters are kept as JSON.
#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Codec {
    pub name: String,
    #[serde(default)]
    pub configuration: Map<String, Value>,
}

impl Codec {
    fn byte_order(&self, width: u64) -> Result<Option<Endian>> {
        ensure!(self.name == "bytes", "expected Zarr bytes codec");
        ensure!(
            self.configuration.keys().all(|key| key == "endian"),
            "unsupported bytes configuration"
        );
        match self.configuration.get("endian") {
            Some(Value::String(order)) if order == "little" => Ok(Some(Endian::Little)),
            Some(Value::String(order)) if order == "big" => Ok(Some(Endian::Big)),
            None if width == 1 => Ok(None),
            _ => bail!("invalid or missing bytes endian"),
        }
    }
}

#[derive(Deserialize)]
struct Array {
    zarr_format: u8,
    node_type: String,
    data_type: String,
    shape: Vec<u64>,
    chunk_grid: Named<Grid>,
    codecs: [Named<Sharding>; 1],
    #[serde(default)]
    storage_transformers: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Named<T> {
    name: String,
    configuration: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    chunk_shape: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sharding {
    chunk_shape: Vec<u64>,
    codecs: Vec<Codec>,
    index_codecs: Vec<Codec>,
    #[serde(default)]
    index_location: IndexLocation,
}

/// Parse once per array, then reuse across all of its shards.
pub struct ShardLayout {
    shape: Vec<u64>,
    shard_shape: Vec<u64>,
    grid: Vec<u64>,
    config: Sharding,
    chunk_endian: Option<Endian>,
    chunk_bytes: RangeInclusive<u64>,
    index_endian: Endian,
    index_bytes: usize,
    checksum: bool,
}

impl ShardLayout {
    /// Read the physical layout of a regular array of fixed-width values.
    /// Outer transforms would change shard coordinates or the address space.
    pub fn from_json(metadata: &[u8]) -> Result<Self> {
        let array: Array =
            serde_json::from_slice(metadata).context("reading Zarr array metadata")?;
        let [sharding] = array.codecs;
        ensure!(
            array.zarr_format == 3
                && array.node_type == "array"
                && array.chunk_grid.name == "regular"
                && sharding.name == "sharding_indexed"
                && array.storage_transformers.is_empty(),
            "expected a regular Zarr v3 array with only sharding_indexed"
        );
        let shard_shape = array.chunk_grid.configuration.chunk_shape;
        let config = sharding.configuration;
        ensure!(
            array.shape.len() == shard_shape.len() && shard_shape.len() == config.chunk_shape.len(),
            "Zarr array, shard and inner chunk ranks differ"
        );
        let mut grid = Vec::with_capacity(shard_shape.len());
        let mut index_bytes = 16u64; // One (offset, nbytes) pair per slot, including padding.
        for (&outer, &inner) in shard_shape.iter().zip(&config.chunk_shape) {
            ensure!(
                inner != 0 && outer != 0 && outer % inner == 0,
                "invalid Zarr chunk grid"
            );
            let slots = outer / inner;
            grid.push(slots);
            index_bytes = index_bytes
                .checked_mul(slots)
                .context("Zarr index size overflow")?;
        }

        let (bytes, checksum) = match config.index_codecs.as_slice() {
            [bytes] => (bytes, false),
            [bytes, crc] if crc.name == "crc32c" && crc.configuration.is_empty() => (bytes, true),
            _ => bail!("unsupported Zarr index codecs"),
        };
        let index_endian = bytes.byte_order(8)?.context("missing index endian")?;
        if checksum {
            index_bytes = index_bytes
                .checked_add(4)
                .context("Zarr checksum size overflow")?;
        }
        let (chunk_endian, chunk_bytes) = chunk_encoding(&array.data_type, &config)?;
        Ok(Self {
            shape: array.shape,
            shard_shape,
            grid,
            config,
            chunk_endian,
            chunk_bytes,
            index_endian,
            index_bytes: index_bytes.try_into()?,
            checksum,
        })
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub fn shard_shape(&self) -> &[u64] {
        &self.shard_shape
    }
    pub fn chunk_shape(&self) -> &[u64] {
        &self.config.chunk_shape
    }
    /// Full physical grid, also used on edges.
    pub fn chunks_per_shard(&self) -> &[u64] {
        &self.grid
    }
    pub fn codecs(&self) -> &[Codec] {
        &self.config.codecs
    }
    pub fn chunk_endian(&self) -> Option<Endian> {
        self.chunk_endian
    }
    pub fn index_location(&self) -> IndexLocation {
        self.config.index_location
    }
    pub fn index_endian(&self) -> Endian {
        self.index_endian
    }
    pub fn index_codecs(&self) -> &[Codec] {
        &self.config.index_codecs
    }

    /// Read and validate the entire index before exposing any range.
    /// `shard` is a zero-based coordinate in the outer grid, not an element offset.
    pub fn read_index(
        &self,
        input: &mut (impl Read + Seek),
        shard: &[u64],
    ) -> Result<ShardIndex<'_>> {
        ensure!(shard.len() == self.shape.len(), "invalid shard rank");
        let mut visible = Vec::with_capacity(shard.len());
        for (axis, &coord) in shard.iter().enumerate() {
            let size = self.shard_shape[axis];
            let origin = coord
                .checked_mul(size)
                .filter(|&n| n < self.shape[axis])
                .context("shard outside the array")?;
            let extent = (self.shape[axis] - origin).min(size);
            visible.push(extent.div_ceil(self.config.chunk_shape[axis]));
        }

        let len = input.seek(SeekFrom::End(0))?;
        let payload_len = len
            .checked_sub(self.index_bytes as u64)
            .context("truncated Zarr index")?;
        let (start, payload) = match self.config.index_location {
            IndexLocation::Start => (0, self.index_bytes as u64..len),
            IndexLocation::End => (payload_len, 0..payload_len),
        };
        input.seek(SeekFrom::Start(start))?;
        // Grow with the bytes actually read. A sparse file and a large declared
        // grid must not cause a second index-sized allocation before validation.
        let mut entries = Vec::new();
        let mut block = [0; 8192];
        let mut crc = 0;
        let slots = self.index_bytes / 16;
        while entries.len() < slots {
            let count = (slots - entries.len()).min(block.len() / 16);
            let data = &mut block[..count * 16];
            input.read_exact(data)?;
            if self.checksum {
                crc = crc32c::crc32c_append(crc, data);
            }
            entries.try_reserve(count)?;
            for pair in data.as_chunks::<16>().0 {
                entries.push(
                    self.entry(pair, &payload)
                        .with_context(|| format!("Zarr slot {}", entries.len()))?,
                );
            }
        }
        if self.checksum {
            // CRC32C is always little-endian, independently of the uint64 pairs.
            let mut expected = [0; 4];
            input.read_exact(&mut expected)?;
            ensure!(
                crc == u32::from_le_bytes(expected),
                "invalid Zarr index CRC32C"
            );
        }
        // Physical order is arbitrary and gaps are legal. Keep logical order intact.
        let mut ranges: Vec<_> = entries.iter().flatten().collect();
        ranges.sort_unstable_by_key(|range| range.start);
        ensure!(
            ranges.windows(2).all(|w| w[0].end <= w[1].start),
            "overlapping Zarr chunks"
        );
        Ok(ShardIndex {
            grid: &self.grid,
            visible,
            entries,
        })
    }

    fn entry(&self, pair: &[u8; 16], payload: &Range<u64>) -> Result<Option<Range<u64>>> {
        let word = match self.index_endian {
            Endian::Little => u64::from_le_bytes,
            Endian::Big => u64::from_be_bytes,
        };
        let offset = word(pair[..8].try_into()?);
        let size = word(pair[8..].try_into()?);
        if (offset, size) == (u64::MAX, u64::MAX) {
            return Ok(None);
        }
        ensure!(
            offset != u64::MAX && size != u64::MAX,
            "partial missing marker"
        );
        ensure!(
            self.chunk_bytes.contains(&size),
            "invalid encoded chunk size"
        );
        let end = offset.checked_add(size).context("chunk range overflow")?;
        ensure!(
            offset >= payload.start && end <= payload.end,
            "chunk outside payload"
        );
        Ok(Some(offset..end))
    }
}

fn chunk_encoding(
    data_type: &str,
    config: &Sharding,
) -> Result<(Option<Endian>, RangeInclusive<u64>)> {
    let width = match data_type {
        "bool" | "int8" | "uint8" => 1,
        "int16" | "uint16" | "float16" => 2,
        "int32" | "uint32" | "float32" => 4,
        "int64" | "uint64" | "float64" | "complex64" => 8,
        "complex128" => 16,
        _ => bail!("unsupported Zarr data type {data_type}"),
    };
    let (bytes, codecs) = config
        .codecs
        .split_first()
        .context("empty inner codec chain")?;
    let endian = bytes.byte_order(width)?;
    // Even edge chunks are encoded at the full chunk shape.
    let raw = config
        .chunk_shape
        .iter()
        .try_fold(width, |n, &d| n.checked_mul(d))
        .context("Zarr chunk size overflow")?;
    let mut size = raw..=raw;
    for codec in codecs {
        match codec.name.as_str() {
            // Only require room for framing. The payload needs a separate decoder.
            "zstd" => size = 9..=u64::MAX, // magic, frame header, block header
            "gzip" => size = 20..=u64::MAX, // header, DEFLATE stream, trailer
            "blosc" => size = 16..=u64::MAX, // fixed header
            "crc32c" if codec.configuration.is_empty() => {
                let min = size
                    .start()
                    .checked_add(4)
                    .context("Zarr chunk checksum size overflow")?;
                size = min..=size.end().saturating_add(4);
            }
            _ => bail!("unsupported inner codec {}", codec.name),
        }
    }
    Ok((endian, size))
}

/// Validated, shard-relative ranges. Coordinates are local to this shard.
pub struct ShardIndex<'a> {
    grid: &'a [u64],
    visible: Vec<u64>,
    entries: Vec<Option<Range<u64>>>,
}

impl ShardIndex<'_> {
    /// Number of inner chunks intersecting the array along each axis.
    pub fn visible_chunks(&self) -> &[u64] {
        &self.visible
    }

    /// `None` means fill value. Coordinates in the padding are out of bounds.
    pub fn chunk_range(&self, coord: &[u64]) -> Result<Option<Range<u64>>> {
        ensure!(coord.len() == self.grid.len(), "invalid inner chunk rank");
        let mut slot = 0;
        for (axis, &i) in coord.iter().enumerate() {
            ensure!(i < self.visible[axis], "inner chunk outside the array");
            // C order. The full grid product was checked when sizing the index.
            slot = slot * self.grid[axis] + i;
        }
        Ok(self.entries[slot as usize].clone())
    }
}

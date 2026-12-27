use super::{Endian, IndexLocation, ShardIndex, ShardLayout};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, value::RawValue};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};

/// Work performed on stored, in-bounds chunks. Byte counts exclude indexes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReshardStats {
    pub copied_chunks: u64,
    pub decoded_chunks: u64,
    pub copied_bytes: u64,
    pub written_shards: u64,
}

/// Regroup a local, immutable Zarr v3 array into a new directory.
///
/// Supply the complete target zarr.json. Only the shard shape and index encoding
/// may change. Incompatible inputs fail without publication or a decoding fallback.
/// Missing shards and chunks remain implicit fill. The input uses default keys.
pub fn reshard(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    target_json: &[u8],
) -> Result<ReshardStats> {
    let input = input.as_ref().canonicalize()?;
    let output = output.as_ref();
    let parent = output.parent().context("missing output directory name")?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    ensure!(
        !parent.canonicalize()?.starts_with(&input),
        "output inside source array"
    );

    let source_json = fs::read(input.join("zarr.json"))?;
    let source = ShardLayout::from_json(&source_json)?;
    let target = ShardLayout::from_json(target_json)?;
    ensure!(
        source.chunk_shape() == target.chunk_shape() && source.codecs() == target.codecs(),
        "incompatible inner chunk shape or codec chain"
    );
    let separator = compatible_metadata(&source_json, target_json)?;

    // Visit only objects present on disk. The logical grid can be much larger
    // than the number of stored chunks. Read each source index once.
    let mut plan = BTreeMap::new();
    let files = shard_files(&input, source.shape.len(), separator)?;
    for (coord, path) in &files {
        let mut file = File::open(path)?;
        let index = source
            .read_index(&mut file, coord)
            .with_context(|| format!("reading index of {}", path.display()))?;
        plan_chunks(&mut plan, path, coord, &index, &target.grid)?;
    }

    let stage = tempfile::tempdir_in(parent)?;
    let root = stage.path().join("array");
    fs::create_dir(&root)?;
    fs::write(root.join("zarr.json"), target_json)?;
    let mut stats = ReshardStats::default();
    for (coord, chunks) in plan {
        let path = shard_path(&root, &coord, separator);
        fs::create_dir_all(path.parent().context("missing shard parent")?)?;
        let mut file = File::create_new(&path)?;
        write_shard(&target, &mut file, &chunks, &mut stats)
            .with_context(|| format!("writing shard {coord:?}"))?;
        stats.written_shards += 1;
    }
    renamore::rename_exclusive(&root, output)
        .with_context(|| format!("publishing {}", output.display()))?;
    Ok(stats)
}

type Object<'a> = BTreeMap<String, &'a RawValue>;

// Both documents have already passed ShardLayout validation. Exclude the
// outer grid and index settings, retaining the complete inner codec chain.
fn invariant_fields(json: &[u8]) -> Result<Object<'_>> {
    let mut fields: Object = serde_json::from_slice(json)?;
    ensure!(fields.contains_key("fill_value"), "missing fill_value");
    fields.remove("chunk_grid");
    let codecs = fields.remove("codecs").context("missing codecs")?;
    let [sharding]: [&RawValue; 1] = serde_json::from_str(codecs.get())?;
    let outer: Object = serde_json::from_str(sharding.get())?;
    let config: Object = serde_json::from_str(
        outer
            .get("configuration")
            .context("missing sharding configuration")?
            .get(),
    )?;
    fields.insert(
        "codecs".into(),
        config.get("codecs").context("missing inner codecs")?,
    );
    Ok(fields)
}

// Compare numbers by their original JSON tokens, including the sign of zero.
// Object order, string escapes and whitespace are not part of the value.
fn same_value(a: &RawValue, b: &RawValue) -> Result<bool> {
    let mut pending = vec![(a, b)];
    while let Some((a, b)) = pending.pop() {
        let (a, b) = (a.get(), b.get());
        if a == b {
            continue;
        }
        match (a.as_bytes()[0], b.as_bytes()[0]) {
            (b'{', b'{') => {
                let left: Object = serde_json::from_str(a)?;
                let right: Object = serde_json::from_str(b)?;
                if !left.keys().eq(right.keys()) {
                    return Ok(false);
                }
                pending.extend(left.into_values().zip(right.into_values()));
            }
            (b'[', b'[') => {
                let left: Vec<&RawValue> = serde_json::from_str(a)?;
                let right: Vec<&RawValue> = serde_json::from_str(b)?;
                if left.len() != right.len() {
                    return Ok(false);
                }
                pending.extend(left.into_iter().zip(right));
            }
            (b'"', b'"')
                if serde_json::from_str::<String>(a)? == serde_json::from_str::<String>(b)? => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn compatible_metadata(source: &[u8], target: &[u8]) -> Result<char> {
    let a = invariant_fields(source)?;
    let b = invariant_fields(target)?;
    ensure!(a.keys().eq(b.keys()), "incompatible Zarr array fields");
    for (name, value) in &a {
        ensure!(
            same_value(value, b[name])?,
            "incompatible Zarr field {name}"
        );
    }
    let keys: Value = serde_json::from_str(
        a.get("chunk_key_encoding")
            .context("missing chunk_key_encoding")?
            .get(),
    )?;
    ensure!(
        keys["name"] == "default",
        "unsupported Zarr chunk key encoding"
    );
    let Some(config) = keys.get("configuration") else {
        return Ok('/');
    };
    ensure!(config.is_object(), "invalid chunk key configuration");
    match config.get("separator") {
        None => Ok('/'),
        Some(Value::String(s)) if s == "/" => Ok('/'),
        Some(Value::String(s)) if s == "." => Ok('.'),
        _ => bail!("invalid Zarr key separator"),
    }
}

fn shard_path(root: &Path, coord: &[u64], separator: char) -> PathBuf {
    let mut key = String::from("c");
    for index in coord {
        key.push(separator);
        key.push_str(&index.to_string());
    }
    root.join(key)
}

fn shard_files(root: &Path, rank: usize, separator: char) -> Result<Vec<(Vec<u64>, PathBuf)>> {
    let mut files = Vec::new();
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let relative = path
                .strip_prefix(root)?
                .to_str()
                .context("invalid Zarr key")?;
            if dir == root && relative != "c" && !(separator == '.' && relative.starts_with("c.")) {
                continue;
            }
            let ty = entry.file_type()?;
            if ty.is_dir() && separator == '/' {
                dirs.push(path);
                continue;
            }
            ensure!(
                ty.is_file(),
                "expected a regular shard file at {}",
                path.display()
            );
            let coord = relative
                .split(separator)
                .skip(1)
                .map(str::parse)
                .collect::<Result<Vec<u64>, _>>()?;
            ensure!(
                coord.len() == rank && shard_path(root, &coord, separator) == path,
                "invalid shard key {relative}"
            );
            files.push((coord, path));
        }
    }
    files.sort_unstable();
    Ok(files)
}

struct Chunk<'a> {
    source: &'a Path,
    range: Range<u64>,
    slot: usize,
}

fn plan_chunks<'a>(
    plan: &mut BTreeMap<Vec<u64>, Vec<Chunk<'a>>>,
    source: &'a Path,
    shard: &[u64],
    index: &ShardIndex<'_>,
    grid: &[u64],
) -> Result<()> {
    let mut dest = vec![0; grid.len()];
    'chunk: for (mut ordinal, entry) in index.entries.iter().enumerate() {
        let Some(range) = entry else { continue };
        let mut slot = 0;
        let mut stride = 1;
        // Both indexes use the complete C-order grid, even in edge shards.
        for axis in (0..grid.len()).rev() {
            let width = index.grid[axis] as usize;
            let local = (ordinal % width) as u64;
            if local >= index.visible[axis] {
                continue 'chunk;
            }
            ordinal /= width;
            let global = shard[axis]
                .checked_mul(index.grid[axis])
                .and_then(|base| base.checked_add(local))
                .context("chunk coordinate overflow")?;
            dest[axis] = global / grid[axis];
            slot += (global % grid[axis]) as usize * stride;
            stride *= grid[axis] as usize;
        }
        // Products are bounded by the checked index sizes in ShardLayout.
        let chunk = Chunk {
            source,
            range: range.clone(),
            slot,
        };
        if let Some(chunks) = plan.get_mut(&dest) {
            chunks.push(chunk);
        } else {
            plan.insert(dest.clone(), vec![chunk]);
        }
    }
    Ok(())
}

fn write_shard(
    layout: &ShardLayout,
    output: &mut File,
    chunks: &[Chunk<'_>],
    stats: &mut ReshardStats,
) -> Result<()> {
    let prefix = layout.index_location() == IndexLocation::Start;
    let mut offset = if prefix {
        output.seek(SeekFrom::Start(layout.index_bytes as u64))?
    } else {
        0
    };
    let mut entries = Vec::with_capacity(chunks.len());
    for group in chunks.chunk_by(|a, b| a.source == b.source) {
        let mut source = File::open(group[0].source)?;
        for chunk in group {
            let size = chunk.range.end - chunk.range.start;
            source.seek(SeekFrom::Start(chunk.range.start))?;
            let copied = io::copy(&mut (&mut source).take(size), output)?;
            ensure!(copied == size, "truncated Zarr chunk");
            entries.push((chunk.slot, offset, size));
            offset = offset.checked_add(size).context("shard offset overflow")?;
            stats.copied_bytes = stats
                .copied_bytes
                .checked_add(size)
                .context("byte count overflow")?;
            stats.copied_chunks += 1;
        }
    }
    if prefix {
        output.rewind()?;
    }
    entries.sort_unstable_by_key(|entry| entry.0);
    write_index(layout, output, &entries)
}

fn write_index(
    layout: &ShardLayout,
    output: &mut File,
    entries: &[(usize, u64, u64)],
) -> Result<()> {
    let word = match layout.index_endian {
        Endian::Big => u64::to_be_bytes,
        Endian::Little => u64::to_le_bytes,
    };
    let mut crc = 0;
    let mut next = entries.iter().peekable();
    let mut block = [0; 8192];
    let slots = layout.index_bytes / 16;
    for first in (0..slots).step_by(block.len() / 16) {
        let count = (slots - first).min(block.len() / 16);
        let bytes = &mut block[..count * 16];
        bytes.fill(0xff); // both missing markers, including every padding slot
        while let Some(&(slot, offset, size)) = next.next_if(|e| e.0 < first + count) {
            let pos = (slot - first) * 16;
            bytes[pos..pos + 8].copy_from_slice(&word(offset));
            bytes[pos + 8..pos + 16].copy_from_slice(&word(size));
        }
        if layout.checksum {
            crc = crc32c::crc32c_append(crc, bytes);
        }
        output.write_all(bytes)?;
    }
    if layout.checksum {
        output.write_all(&crc.to_le_bytes())?;
    }
    Ok(())
}

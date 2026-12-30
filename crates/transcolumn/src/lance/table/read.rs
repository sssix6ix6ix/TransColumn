use super::{
    ALL_VALID, MAX_BLOCKS, MAX_CHUNK, MAX_COLUMNS, MAX_METADATA, NULLABLE, PAGE_TYPE, ROWS, TYPES,
    decode, descriptor, file, flat, mini, proto, values,
};
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::{ArrowError, Field, Schema};
use prost::Message;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::Arc,
};

pub(super) enum Chunk {
    Constant(Option<Vec<u8>>),
    Mini {
        span: Range<usize>,
        levels: Levels,
        packed: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Levels {
    None,
    Flat,
    Inline,
    Packed,
    Runs,
}

struct Column {
    chunks: std::vec::IntoIter<(usize, Chunk)>,
    current: Option<ArrayRef>,
}

fn load(file: &mut File, span: Range<usize>) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(span.start as u64))?;
    let mut bytes = vec![0; span.len()];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn schema(bytes: &[u8], count: usize) -> Result<(Schema, u64)> {
    let desc = proto::Descriptor::decode(bytes)?;
    let schema = desc.schema.context("missing Lance schema")?;
    ensure!(
        schema.metadata.is_empty() && schema.fields.len() == count,
        "expected flat Lance schema without metadata"
    );
    let mut fields = Vec::new();
    for (id, f) in schema.fields.into_iter().enumerate() {
        ensure!(
            f.id == id as i32 && f.parent == -1 && !f.annotated() && f.dictionary.is_none(),
            "unsupported Lance field {}",
            f.name
        );
        let ty = TYPES
            .iter()
            .find(|(name, _)| *name == f.logical_type)
            .with_context(|| format!("unsupported Lance type {} for {}", f.logical_type, f.name))?
            .1
            .clone();
        fields.push(Field::new(f.name, ty, f.nullable));
    }
    let schema = Schema::new(fields);
    descriptor(&schema)?;
    Ok((schema, desc.rows))
}

fn levels(layout: &proto::Mini, nullable: bool) -> Result<Levels> {
    // Only canonical encodings of a flat leaf's u16 levels. These two
    // compound encodings have a fixed child codec for each component.
    const ONE_BIT: &[u8] = &[0x22, 8, 8, 16, 0x1a, 4, 10, 2, 8, 1];
    const RUNS_U8: &[u8] = &[0x42, 12, 10, 4, 10, 2, 8, 16, 18, 4, 10, 2, 8, 8];
    match (layout.layers.as_slice(), layout.definition.as_deref()) {
        ([ALL_VALID], None) => Ok(Levels::None),
        ([NULLABLE], Some(codec)) if nullable => match codec {
            [0x2a, 2, 8, 16] => Ok(Levels::Inline),
            ONE_BIT => Ok(Levels::Packed),
            RUNS_U8 => Ok(Levels::Runs),
            _ if codec == flat(16).encode_to_vec() => Ok(Levels::Flat),
            _ => bail!("unsupported Lance definition codec"),
        },
        _ => bail!("invalid Lance definition levels"),
    }
}

struct Index<'a> {
    file: &'a mut File,
    end: usize,
    remaining: usize,
    spans: Vec<Range<usize>>,
}

impl Index<'_> {
    fn column(&mut self, field: &Field, rows: u64, metadata: &[u8]) -> Result<Column> {
        let column = file::values_column(metadata)?;
        let mut chunks = Vec::new();
        let mut next = 0u64;
        for page in column.pages {
            ensure!(
                page.rows > 0 && page.priority == next && page.rows <= rows - next,
                "invalid Lance page order or row count"
            );
            next += page.rows;
            let bytes = file::direct(page.encoding, PAGE_TYPE)?;
            let layout = proto::PageLayout::decode(bytes.as_slice())?
                .layout
                .context("missing Lance layout")?;
            let ty = field.data_type();
            match layout {
                proto::Layout::Constant(c) => {
                    ensure!(
                        page.offsets.is_empty()
                            && page.sizes.is_empty()
                            && c.repetition.is_none()
                            && c.definition.is_none()
                            && c.repetitions == 0
                            && c.definitions == 0,
                        "unsupported Lance constant levels"
                    );
                    match (c.layers.as_slice(), &c.inline) {
                        ([NULLABLE], None) if field.is_nullable() => (),
                        ([ALL_VALID], Some(v)) if ty.primitive_width() == Some(v.len()) => (),
                        _ => bail!("invalid Lance constant"),
                    }
                    let mut left = usize::try_from(page.rows)?;
                    ensure!(
                        left.div_ceil(ROWS) <= self.remaining,
                        "too many Lance blocks"
                    );
                    while left > 0 {
                        chunks.push((left.min(ROWS), Chunk::Constant(c.inline.clone())));
                        left = left.saturating_sub(ROWS);
                        self.remaining -= 1;
                    }
                }
                proto::Layout::Mini(layout) => {
                    ensure!(
                        layout.large
                            && layout.items == page.rows
                            && layout.repetition.is_none()
                            && layout.repetition_depth == 0
                            && layout.buffers == 1
                            && layout.dictionary.is_none()
                            && layout.dictionary_size == 0,
                        "unsupported Lance mini-block layout"
                    );
                    let levels = levels(&layout, field.is_nullable())?;
                    let codec = layout.values.context("missing Lance values")?;
                    let packed = match &codec.codec {
                        Some(proto::Codec::InlineBitpacking(w))
                            if w.compression.is_none()
                                && Some(w.bits) == ty.primitive_width().map(|n| n as u64 * 8) =>
                        {
                            true
                        }
                        _ if codec.encode_to_vec() == values(ty).encode_to_vec() => false,
                        _ => bail!("unsupported Lance encoding for {ty}"),
                    };
                    ensure!(
                        page.offsets.len() == 2 && page.sizes.len() == 2,
                        "expected two Lance buffers"
                    );
                    let index = file::range(page.offsets[0], page.sizes[0], self.end)?;
                    let data = file::range(page.offsets[1], page.sizes[1], self.end)?;
                    ensure!(
                        index.len() <= self.remaining * 4 && index.end <= data.start,
                        "invalid Lance index range"
                    );
                    let entries = load(self.file, index.clone())?;
                    self.spans.extend([index, data.clone()]);
                    mini::walk(
                        &entries,
                        4,
                        0..page.rows,
                        data,
                        self.remaining,
                        |rows, span| {
                            let count = rows.end - rows.start;
                            ensure!(
                                count <= 4096
                                    && (!packed || count <= ROWS as u64)
                                    && span.len() <= MAX_CHUNK,
                                "oversized Lance mini-block"
                            );
                            chunks.push((
                                count as usize,
                                Chunk::Mini {
                                    span,
                                    levels,
                                    packed,
                                },
                            ));
                            self.remaining -= 1;
                            Ok(())
                        },
                    )?;
                }
                _ => bail!("unsupported Lance page layout"),
            }
        }
        ensure!(next == rows, "incomplete Lance column");
        Ok(Column {
            chunks: chunks.into_iter(),
            current: None,
        })
    }
}

pub(super) fn open(path: &Path) -> Result<Box<dyn RecordBatchReader>> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "expected a standalone Lance file");
    let end = usize::try_from(meta.len())?
        .checked_sub(40)
        .context("short Lance file")?;
    let footer = load(&mut file, end..end + 40)?;
    ensure!(&footer[32..] == b"\x02\0\x02\0LANC", "expected Lance 2.2");
    let count = u32::from_le_bytes(footer[28..32].try_into()?) as usize;
    ensure!(
        (1..=MAX_COLUMNS).contains(&count) && footer[24..28] == 1u32.to_le_bytes(),
        "expected Lance value columns and one descriptor"
    );
    let table = end
        .checked_sub(16 * (count + 1))
        .context("short Lance tables")?;
    let mut start = usize::try_from(file::offset(&footer))?;
    ensure!(
        file::offset(&footer[8..]) == table as u64
            && file::offset(&footer[16..]) == (end - 16) as u64
            && start <= table
            && table - start <= MAX_METADATA,
        "invalid Lance offset tables"
    );
    let entries = load(&mut file, table..end)?;
    let global = file::entry(&entries[count * 16..], start)?;
    ensure!(global.end == start, "invalid Lance schema position");
    let (schema, rows) = schema(&load(&mut file, global.clone())?, count)?;
    let schema = Arc::new(schema);
    let mut columns = Vec::new();
    let mut index = Index {
        file: &mut file,
        end: global.start,
        remaining: MAX_BLOCKS,
        spans: vec![],
    };
    for (field, entry) in schema.fields.iter().zip(entries.as_chunks::<16>().0) {
        let span = file::entry(entry, table)?;
        ensure!(span.start == start, "invalid Lance metadata position");
        start = span.end;
        let metadata = load(index.file, span)?;
        columns.push(
            index
                .column(field, rows, &metadata)
                .with_context(|| format!("Lance column {}", field.name()))?,
        );
    }
    ensure!(start == table, "incomplete Lance metadata");
    index.spans.sort_unstable_by_key(|s| s.start);
    ensure!(
        index.spans.windows(2).all(|p| p[0].end <= p[1].start),
        "overlapping Lance buffers"
    );

    let mut remaining = rows;
    let output = schema.clone();
    let batches = std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let result = batch(&mut file, &schema, &mut columns);
        match &result {
            Ok(batch) => remaining -= batch.num_rows() as u64,
            Err(_) => remaining = 0,
        }
        Some(result.map_err(|e| ArrowError::ParseError(format!("Lance: {e:#}"))))
    });
    Ok(Box::new(RecordBatchIterator::new(batches, output)))
}

// Columns have independent page and mini-block boundaries. Decode the next
// block only once and retain its unused suffix for the next batch.
fn batch(file: &mut File, schema: &Arc<Schema>, columns: &mut [Column]) -> Result<RecordBatch> {
    let mut len = ROWS;
    for (column, field) in columns.iter_mut().zip(&schema.fields) {
        let array = match &column.current {
            Some(array) => array,
            None => {
                let (count, chunk) = column.chunks.next().context("missing Lance block")?;
                let array = decode::array(field.data_type(), count, chunk, |span| load(file, span))
                    .with_context(|| format!("column {}", field.name()))?;
                column.current.insert(array)
            }
        };
        len = len.min(array.len());
    }
    let arrays = columns
        .iter_mut()
        .map(|column| {
            let array = column.current.take().unwrap();
            if len == array.len() {
                array
            } else {
                column.current = Some(array.slice(len, array.len() - len));
                array.slice(0, len)
            }
        })
        .collect();
    Ok(RecordBatch::try_new(schema.clone(), arrays)?)
}

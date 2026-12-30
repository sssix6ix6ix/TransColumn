use super::{
    ALL_VALID, MAX_BLOCKS, MAX_CHUNK, MAX_METADATA, NULLABLE, PAGE_TYPE, ROWS, descriptor, file,
    flat, proto, values,
};
use anyhow::{Context, Result, ensure};
use arrow_array::{Array, RecordBatchReader, cast::AsArray};
use arrow_schema::DataType;
use prost::Message;
use std::{fs::File, io::Write};

fn direct(name: &str, value: Vec<u8>) -> proto::Encoding {
    proto::Encoding {
        location: Some(proto::Location::Direct(proto::Direct {
            encoding: Some(proto::Any {
                type_url: format!("/{name}"),
                value,
            }),
        })),
    }
}

struct Output<'a> {
    file: &'a mut File,
    position: u64,
}

impl Output<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        self.file.write_all(bytes)?;
        self.position = self
            .position
            .checked_add(bytes.len() as u64)
            .context("Lance file too large")?;
        Ok(())
    }

    fn buffer(&mut self, page: &mut proto::Page, bytes: &[u8]) -> Result<()> {
        page.offsets.push(self.position);
        page.sizes.push(bytes.len() as u64);
        self.append(bytes)?;
        self.append(&[0; 64][..(64 - bytes.len() % 64) % 64])
    }

    fn metadata(&mut self, bytes: &[u8], entries: &mut Vec<u8>) -> Result<()> {
        entries.extend(self.position.to_le_bytes());
        entries.extend((bytes.len() as u64).to_le_bytes());
        self.append(bytes)
    }

    fn finish(mut self, schema: proto::Descriptor, columns: Vec<Vec<u8>>) -> Result<()> {
        let mut global = Vec::new();
        self.metadata(&schema.encode_to_vec(), &mut global)?;
        let start = self.position;
        let mut entries = Vec::new();
        for column in &columns {
            self.metadata(column, &mut entries)?;
        }
        let table = self.position;
        self.append(&entries)?;
        let descriptor = self.position;
        self.append(&global)?;
        for pos in [start, table, descriptor] {
            self.append(&pos.to_le_bytes())?;
        }
        self.append(&1u32.to_le_bytes())?;
        self.append(&(columns.len() as u32).to_le_bytes())?;
        self.append(b"\x02\0\x02\0LANC")
    }
}

pub(super) fn table(source: Box<dyn RecordBatchReader>, file: &mut File) -> Result<()> {
    let schema = source.schema();
    let mut desc = descriptor(&schema)?;
    let encoding = proto::Column {
        encoding: Some(direct("lance.encodings.ColumnEncoding", vec![10, 0])),
        ..Default::default()
    }
    .encode_to_vec();
    let mut metadata = schema.fields.len() * encoding.len();
    let mut columns = vec![encoding; schema.fields.len()];
    let mut out = Output { file, position: 0 };
    let mut chunks = 0;
    let mut data = Vec::new();
    for batch in source {
        let batch = batch?;
        ensure!(batch.schema_ref() == &schema, "Lance batch schema changed");
        for start in (0..batch.num_rows()).step_by(ROWS) {
            let rows = ROWS.min(batch.num_rows() - start);
            chunks += columns.len();
            ensure!(chunks <= MAX_BLOCKS, "too many Lance blocks");
            for (id, column) in columns.iter_mut().enumerate() {
                let array = batch.column(id).slice(start, rows);
                let nullable = array.null_count() > 0;
                ensure!(
                    !nullable || schema.field(id).is_nullable(),
                    "NULL in required Lance column"
                );
                data.clear();
                chunk(&mut data, array.as_ref(), nullable)?;
                let layout = proto::PageLayout {
                    layout: Some(proto::Layout::Mini(proto::Mini {
                        definition: nullable.then(|| flat(16).encode_to_vec()),
                        values: Some(values(array.data_type())),
                        layers: vec![if nullable { NULLABLE } else { ALL_VALID }],
                        buffers: 1,
                        items: rows as u64,
                        large: true,
                        ..Default::default()
                    })),
                };
                let mut page = proto::Page {
                    rows: rows as u64,
                    priority: desc.rows,
                    encoding: Some(direct(PAGE_TYPE, layout.encode_to_vec())),
                    ..Default::default()
                };
                // A single final mini-block. The low four bits (row count
                // exponent) are zero, so the page provides the exact count.
                let index = ((data.len() as u32 / 8) - 1) << 4;
                out.buffer(&mut page, &index.to_le_bytes())?;
                out.buffer(&mut page, &data)?;
                // Protobuf repeated fields can be appended as each page
                // finishes. Keep only the encoded footer, not the page objects.
                let before = column.len();
                proto::Column {
                    pages: vec![page],
                    ..Default::default()
                }
                .encode(column)?;
                metadata += column.len() - before;
                ensure!(
                    column.len() <= file::METADATA_LIMIT && metadata <= MAX_METADATA,
                    "Lance metadata too large"
                );
            }
            desc.rows += rows as u64;
        }
    }
    out.finish(desc, columns)
}

fn chunk(out: &mut Vec<u8>, array: &dyn Array, nullable: bool) -> Result<()> {
    let rows = array.len();
    out.resize(8, 0);
    if nullable {
        out[..2].copy_from_slice(&(rows as u16).to_le_bytes());
        out[2..4].copy_from_slice(&(2 * rows as u16).to_le_bytes());
        for i in 0..rows {
            out.extend(u16::from(array.is_null(i)).to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(8), 0);
    }
    let base = out.len();
    if let Some(width) = array.data_type().primitive_width() {
        fixed(out, array, width);
    } else {
        variable(out, array)?;
    }
    let size = (out.len() - base) as u32;
    let pos = if nullable { 4 } else { 2 };
    out[pos..pos + 4].copy_from_slice(&size.to_le_bytes());
    out.resize(out.len().next_multiple_of(8), 0);
    Ok(())
}

fn fixed(out: &mut Vec<u8>, array: &dyn Array, width: usize) {
    let base = out.len();
    let data = array.to_data();
    let start = data.offset() * width;
    out.extend_from_slice(&data.buffers()[0][start..start + array.len() * width]);
    // Never persist bytes hidden behind a NULL bitmap.
    if array.null_count() > 0 {
        for i in 0..array.len() {
            if array.is_null(i) {
                out[base + i * width..base + (i + 1) * width].fill(0);
            }
        }
    }
}

fn variable(out: &mut Vec<u8>, array: &dyn Array) -> Result<()> {
    let rows = array.len();
    let base = out.len();
    let (offsets, bytes) = match array.data_type() {
        DataType::Utf8 => {
            let a = array.as_string::<i32>();
            (a.value_offsets(), a.value_data())
        }
        _ => {
            let a = array.as_binary::<i32>();
            (a.value_offsets(), a.value_data())
        }
    };
    // Lance offsets start at the beginning of the offsets themselves.
    out.resize(base + (rows + 1) * 4, 0);
    for i in 0..=rows {
        let offset = (out.len() - base) as u32;
        out[base + i * 4..base + i * 4 + 4].copy_from_slice(&offset.to_le_bytes());
        if i < rows && array.is_valid(i) {
            let value = &bytes[offsets[i] as usize..offsets[i + 1] as usize];
            ensure!(
                value.len() <= MAX_CHUNK - out.len(),
                "Lance mini-block too large"
            );
            out.extend_from_slice(value);
        }
    }
    out.resize(out.len().next_multiple_of(8), 0);
    Ok(())
}

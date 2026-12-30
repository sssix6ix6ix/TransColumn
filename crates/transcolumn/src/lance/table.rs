use super::{ALL_VALID, MAX_BLOCKS, NULLABLE, file, mini, proto};
use crate::routing::{Adapter, Format, Writer};
use anyhow::{Context, Result, ensure};
use arrow_schema::{DataType, Schema};
use prost::Message;
use std::collections::HashSet;

mod decode;
mod read;
mod write;

/// A standalone Lance 2.2 file, opened via [`Format::to`]. This endpoint
/// handles flat numeric, Utf8 and Binary fields. It neither opens datasets
/// nor interprets manifests, deletion vectors or external buffers.
pub const FILE: Format = Format::Adapter(Adapter {
    name: "Lance 2.2",
    reader: Some(read::open),
    writer: Some(Writer::Adapter {
        check_schema: |schema| descriptor(schema).map(|_| ()),
        write: write::table,
    }),
});

const TYPES: &[(&str, DataType)] = &[
    ("int8", DataType::Int8),
    ("int16", DataType::Int16),
    ("int32", DataType::Int32),
    ("int64", DataType::Int64),
    ("uint8", DataType::UInt8),
    ("uint16", DataType::UInt16),
    ("uint32", DataType::UInt32),
    ("uint64", DataType::UInt64),
    ("float", DataType::Float32),
    ("double", DataType::Float64),
    ("string", DataType::Utf8),
    ("binary", DataType::Binary),
];

const MAX_COLUMNS: usize = 1024;
const MAX_METADATA: usize = 16 << 20;
const MAX_CHUNK: usize = 8 << 20;
const ROWS: usize = 1024;
const PAGE_TYPE: &str = "lance.encodings21.PageLayout";

fn descriptor(schema: &Schema) -> Result<proto::Descriptor> {
    ensure!(
        cfg!(target_endian = "little"),
        "Lance requires little endian"
    );
    ensure!(
        (1..=MAX_COLUMNS).contains(&schema.fields.len()),
        "unsupported Lance column count"
    );
    ensure!(
        schema.metadata.is_empty(),
        "cannot preserve Lance schema metadata"
    );
    let mut names = HashSet::new();
    let mut fields = Vec::new();
    for (id, field) in schema.fields.iter().enumerate() {
        let name = field.name();
        ensure!(
            !name.is_empty() && names.insert(name),
            "empty or duplicate Lance name {name:?}"
        );
        ensure!(
            field.metadata().is_empty(),
            "cannot preserve Lance field metadata for {name}"
        );
        let ty = field.data_type();
        let logical = TYPES
            .iter()
            .find(|(_, t)| t == ty)
            .with_context(|| format!("unsupported Lance field {name}: {ty}"))?
            .0;
        fields.push(proto::Field {
            name: name.clone(),
            id: id as i32,
            parent: -1,
            logical_type: logical.into(),
            nullable: field.is_nullable(),
            encoding: if ty.primitive_width().is_some() { 1 } else { 2 },
            ..Default::default()
        });
    }
    let mut descriptor = proto::Descriptor {
        schema: Some(proto::Schema {
            fields,
            metadata: vec![],
        }),
        rows: u64::MAX,
    };
    ensure!(
        descriptor.encoded_len() <= file::METADATA_LIMIT,
        "Lance schema too large"
    );
    descriptor.rows = 0;
    Ok(descriptor)
}

fn flat(bits: u64) -> proto::Values {
    proto::Values {
        codec: Some(proto::Codec::Flat(proto::Width {
            bits,
            compression: None,
        })),
    }
}

fn values(ty: &DataType) -> proto::Values {
    if let Some(width) = ty.primitive_width() {
        flat(width as u64 * 8)
    } else {
        proto::Values {
            codec: Some(proto::Codec::Variable(proto::Variable {
                offsets: Some(flat(32).encode_to_vec()),
                compression: None,
            })),
        }
    }
}

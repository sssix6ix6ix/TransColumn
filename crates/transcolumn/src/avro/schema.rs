use std::collections::HashSet;

use anyhow::{Context, Result, bail, ensure};
use arrow_schema::{DataType, Field, Schema};
use serde::Deserialize;
use serde_json::json;

use super::SCHEMA_LIMIT;

// Embed the original record in Arrow to keep its name, defaults and union
// ordering. A plain Arrow schema generates a deterministic record instead.
const KEY: &str = "avro.schema";
pub(super) type NullBranches = Vec<Option<i64>>;

#[derive(Deserialize)]
struct Record {
    name: String,
    namespace: Option<String>,
    r#type: String,
    #[serde(rename = "logicalType")]
    logical: Option<String>,
    fields: Vec<Column>,
}

#[derive(Deserialize)]
struct Column {
    name: String,
    r#type: Type,
    #[serde(rename = "logicalType")]
    logical: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Type {
    Union(Vec<Primitive>),
    Single(Primitive),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Primitive {
    Name(String),
    Object {
        r#type: String,
        #[serde(rename = "logicalType")]
        logical: Option<String>,
    },
}

impl Primitive {
    fn name(&self) -> Result<&str> {
        match self {
            Self::Name(name)
            | Self::Object {
                r#type: name,
                logical: None,
            } => Ok(name),
            Self::Object {
                logical: Some(ty), ..
            } => bail!("unsupported Avro logical type {ty}"),
        }
    }
}

impl Column {
    fn parse(&self) -> Result<(Field, Option<i64>)> {
        if let Some(ty) = &self.logical {
            bail!("unsupported Avro logical type {ty}");
        }
        let (name, null) = match &self.r#type {
            Type::Single(ty) => (ty.name()?, None),
            Type::Union(types) => {
                let [a, b] = types.as_slice() else {
                    bail!("expected a two-branch Avro union with null");
                };
                match (a.name()?, b.name()?) {
                    ("null", ty) => (ty, Some(0)),
                    (ty, "null") => (ty, Some(1)),
                    _ => bail!("Avro union must contain null"),
                }
            }
        };
        let ty = match name {
            "int" => DataType::Int32,
            "long" => DataType::Int64,
            "float" => DataType::Float32,
            "double" => DataType::Float64,
            "boolean" => DataType::Boolean,
            "string" => DataType::Utf8,
            "bytes" => DataType::Binary,
            _ => bail!("unsupported Avro type {name}"),
        };
        Ok((Field::new(&self.name, ty, null.is_some()), null))
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .enumerate()
            .all(|(i, c)| c == b'_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit()))
}

fn parse(text: &str) -> Result<(Schema, NullBranches)> {
    ensure!(text.len() <= SCHEMA_LIMIT, "Avro schema exceeds 1 MiB");
    let record: Record = serde_json::from_str(text).context("invalid Avro record schema")?;
    ensure!(record.r#type == "record", "expected an Avro record");
    if let Some(ty) = record.logical {
        bail!("unsupported Avro logical type {ty}");
    }
    ensure!(
        record.name.split('.').all(valid_name),
        "invalid Avro record name"
    );
    if let Some(ns) = &record.namespace {
        ensure!(
            ns.is_empty() || ns.split('.').all(valid_name),
            "invalid Avro namespace"
        );
    }
    let mut fields = Vec::new();
    let mut nulls = Vec::new();
    for column in record.fields {
        let (field, null) = column
            .parse()
            .with_context(|| format!("Avro field {:?}", column.name))?;
        fields.push(field);
        nulls.push(null);
    }
    Ok((Schema::new(fields), nulls))
}

fn generate(schema: &Schema) -> Result<String> {
    ensure!(
        !schema.fields().is_empty(),
        "Avro requires at least one field"
    );
    let mut names = HashSet::new();
    let mut fields = Vec::new();
    for field in schema.fields() {
        let name = field.name();
        ensure!(valid_name(name), "invalid Avro field name {name:?}");
        ensure!(names.insert(name), "duplicate Avro field {name:?}");
        ensure!(
            field.metadata().is_empty(),
            "Avro cannot preserve metadata of field {name:?}"
        );
        let primitive = match field.data_type() {
            DataType::Int32 => "int",
            DataType::Int64 => "long",
            DataType::Float32 => "float",
            DataType::Float64 => "double",
            DataType::Boolean => "boolean",
            DataType::Utf8 => "string",
            DataType::Binary => "bytes",
            ty => bail!("unsupported Arrow type {ty} for Avro field {name:?}"),
        };
        let ty = if field.is_nullable() {
            json!(["null", primitive])
        } else {
            json!(primitive)
        };
        fields.push(json!({"name": name, "type": ty}));
    }
    let text = json!({"type": "record", "name": "Row", "fields": fields}).to_string();
    ensure!(text.len() <= SCHEMA_LIMIT, "Avro schema exceeds 1 MiB");
    Ok(text)
}

pub(super) fn for_input(text: String) -> Result<(Schema, NullBranches)> {
    let (mut schema, nulls) = parse(&text)?;
    if generate(&schema)? != text {
        schema.metadata.insert(KEY, text);
    }
    Ok((schema, nulls))
}

pub(super) fn for_output(schema: &Schema) -> Result<(String, NullBranches)> {
    let generated = generate(schema)?;
    ensure!(
        schema.metadata().keys().all(|key| key == KEY),
        "Avro cannot preserve Arrow schema metadata"
    );
    if let Some(text) = schema.metadata().get(KEY) {
        let (original, nulls) = parse(text)?;
        ensure!(
            original.fields() == schema.fields(),
            "embedded avro.schema differs from Arrow fields"
        );
        return Ok((text.clone(), nulls));
    }
    let nulls = schema
        .fields()
        .iter()
        .map(|field| field.is_nullable().then_some(0))
        .collect();
    Ok((generated, nulls))
}

//! Arrow batches to direct-encoded, uncompressed ORC stripes.
mod encode;

#[cfg(test)]
mod tests;

use std::{collections::HashSet, io::Write, path::Path};

use anyhow::{Context, Result, anyhow, bail, ensure};
use arrow_array::{
    RecordBatch, RecordBatchReader, RecordBatchWriter,
    types::{Decimal128Type, validate_decimal_precision_and_scale},
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use prost::Message;

use super::{
    MAX_METADATA, MAX_ROWS,
    proto::{Column, Footer, PostScript, Stream, Stripe, StripeFooter, Type},
};
use crate::{Compression, arrow_stream};
use encode::ColumnBuffers;

/// Options checked before opening the destination or reading any batches.
#[derive(Debug, Clone, Copy)]
pub struct OrcWriteOptions {
    /// Rows per stripe (1 through 67,108,864), independent of batch boundaries.
    /// The final stripe may be shorter. Defaults to 65,536.
    pub stripe_rows: usize,
    /// Only [`Compression::Uncompressed`] is currently supported.
    pub compression: Compression,
}

impl Default for OrcWriteOptions {
    fn default() -> Self {
        Self {
            stripe_rows: 65_536,
            compression: Compression::Uncompressed,
        }
    }
}

impl OrcWriteOptions {
    fn validate(self) -> Result<()> {
        ensure!(
            matches!(self.compression, Compression::Uncompressed),
            "unsupported ORC compression {:?}, expected Uncompressed",
            self.compression
        );
        ensure!(
            (1..=MAX_ROWS).contains(&self.stripe_rows),
            "ORC stripe_rows must be in 1..={MAX_ROWS}"
        );
        Ok(())
    }
}

fn column_type(field: &Field) -> Result<Type> {
    use DataType::*;
    ensure!(
        field.extension_type_name().is_none(),
        "unsupported Arrow extension"
    );
    let mut ty = Type::default();
    ty.kind = Some(match field.data_type() {
        Boolean => 0,
        Int8 => 1,
        Int16 => 2,
        Int32 => 3,
        Int64 => 4,
        Float32 => 5,
        Float64 => 6,
        Utf8 => 7,
        Binary => 8,
        Timestamp(_, None) => 9,
        Decimal128(precision, scale) => {
            validate_decimal_precision_and_scale::<Decimal128Type>(*precision, *scale)?;
            ty.precision = Some(u32::from(*precision));
            ty.scale = Some(u32::try_from(*scale).context("negative ORC decimal scale")?);
            14
        }
        Date32 => 15,
        Timestamp(_, Some(zone)) if zone.as_ref() == "UTC" => 18,
        Timestamp(..) => bail!("expected a timestamp without a time zone or with UTC"),
        _ => bail!("no supported flat ORC mapping"),
    });
    Ok(ty)
}

fn schema_footer(schema: &Schema) -> Result<Vec<u8>> {
    let count = u32::try_from(schema.fields().len())?;
    ensure!(count > 0, "ORC requires at least one field");
    let mut names = HashSet::new();
    let mut types = vec![Type {
        kind: Some(12),
        subtypes: (1..=count).collect(),
        ..Type::default()
    }];
    for field in schema.fields() {
        let name = field.name();
        ensure!(names.insert(name), "duplicate ORC field {name:?}");
        let ty = column_type(field)
            .map_err(|e| anyhow!("ORC field {name:?} ({}): {e}", field.data_type()))?;
        types[0].names.push(name.clone());
        types.push(ty);
    }
    let footer = Footer {
        header_length: Some(3),
        // Arrow Date32 counts days in the proleptic Gregorian calendar.
        // With no flag Java ORC defaults to a hybrid calendar before 1582.
        calendar: Some(2), // CalendarKind.PROLEPTIC_GREGORIAN
        types,
        ..Footer::default()
    };
    ensure!(footer.encoded_len() <= MAX_METADATA, "ORC schema too large");
    Ok(footer.encode_to_vec())
}

/// Write a flat Arrow stream to a new ORC file using direct encoding.
///
/// Accepts Boolean, signed integers, Float32/64, Utf8, Binary, Date32,
/// Decimal128 (nonnegative scale), and timestamps that fit in nanoseconds.
/// Naive timestamps use ORC TIMESTAMP in a UTC writer. UTC timestamps use
/// TIMESTAMP_INSTANT. ORC fields are nullable and Arrow metadata is omitted.
///
/// Buffers the current stripe and compact stripe descriptors for the footer.
/// Each stream is limited to 512 MiB, each footer to 64 MiB. Only a successful
/// close and file sync publish the result. Existing files are never replaced.
pub fn write_orc(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    options: OrcWriteOptions,
) -> Result<()> {
    options.validate()?;
    let expected = source.schema();
    let footer = schema_footer(&expected)?;
    arrow_stream::write_file(source, output, |file, schema| {
        ensure!(
            schema == expected,
            "ORC source schema changed during preflight"
        );
        Writer::new(file, schema, footer, options.stripe_rows)
    })
}

struct Writer<W> {
    out: W,
    schema: SchemaRef,
    stripe_rows: usize,
    buffered: usize,
    columns: Vec<ColumnBuffers>,
    rows: u64,
    offset: u64,
    footer: Vec<u8>,
}

impl<W: Write> Writer<W> {
    fn new(mut out: W, schema: SchemaRef, footer: Vec<u8>, stripe_rows: usize) -> Result<Self> {
        out.write_all(b"ORC")?;
        Ok(Self {
            out,
            columns: schema
                .fields()
                .iter()
                .map(|_| ColumnBuffers::default())
                .collect(),
            schema,
            stripe_rows,
            buffered: 0,
            rows: 0,
            offset: 3,
            footer,
        })
    }

    fn append(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut start = 0;
        while start < batch.num_rows() {
            let count = (self.stripe_rows - self.buffered).min(batch.num_rows() - start);
            for (i, column) in self.columns.iter_mut().enumerate() {
                let field = self.schema.field(i);
                let slice = batch.column(i).slice(start, count);
                ensure!(
                    field.is_nullable() || slice.null_count() == 0,
                    "NULL in required ORC field {:?}",
                    field.name()
                );
                column
                    .append(&*slice, self.buffered)
                    .with_context(|| format!("ORC field {:?}", field.name()))?;
            }
            self.buffered += count;
            start += count;
            if self.buffered == self.stripe_rows {
                self.flush_stripe()?;
            }
        }
        Ok(())
    }

    fn flush_stripe(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let direct = Column {
            encoding: Some(0),
            dictionary_size: None,
        };
        let mut footer = StripeFooter {
            columns: vec![direct; self.columns.len() + 1],
            writer_timezone: Some("UTC".into()),
            ..StripeFooter::default()
        };
        let mut stripe = Stripe {
            offset: self.offset,
            rows: Some(self.buffered as u64),
            ..Stripe::default()
        };
        for (i, column) in self.columns.iter_mut().enumerate() {
            let ty = self.schema.field(i).data_type();
            for (kind, bytes) in column.streams(ty) {
                let length = bytes.len() as u64;
                self.out
                    .write_all(bytes)
                    .context("writing ORC stripe stream")?;
                footer.streams.push(Stream {
                    kind: Some(kind),
                    column: u32::try_from(i + 1)?,
                    length: Some(length),
                });
                stripe.data_length = stripe
                    .data_length
                    .checked_add(length)
                    .context("ORC stripe size overflow")?;
            }
            *column = ColumnBuffers::default();
        }
        ensure!(
            footer.encoded_len() <= MAX_METADATA,
            "ORC stripe footer too large"
        );
        let bytes = footer.encode_to_vec();
        self.out
            .write_all(&bytes)
            .context("writing ORC stripe footer")?;
        stripe.footer_length = bytes.len() as u64;
        self.offset = self
            .offset
            .checked_add(stripe.data_length)
            .and_then(|v| v.checked_add(stripe.footer_length))
            .context("ORC offset overflow")?;
        self.rows = self
            .rows
            .checked_add(self.buffered as u64)
            .context("ORC row count overflow")?;
        self.buffered = 0;
        // Protobuf repeated fields concatenate. Retain only the serialized
        // stripe directory, never batches or streams from earlier stripes.
        Footer {
            stripes: vec![stripe],
            ..Footer::default()
        }
        .encode(&mut self.footer)?;
        ensure!(self.footer.len() <= MAX_METADATA, "ORC footer too large");
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.flush_stripe()?;
        Footer {
            content_length: Some(self.offset - 3),
            rows: Some(self.rows),
            ..Footer::default()
        }
        .encode(&mut self.footer)?;
        ensure!(self.footer.len() <= MAX_METADATA, "ORC footer too large");
        self.out.write_all(&self.footer)?;
        let ps = PostScript {
            footer_length: Some(self.footer.len() as u64),
            version: vec![0, 12],
            magic: Some("ORC".into()),
            ..PostScript::default()
        }
        .encode_to_vec();
        self.out.write_all(&ps)?;
        self.out.write_all(&[u8::try_from(ps.len())?])?;
        self.out.flush().context("flushing ORC file")
    }
}

impl<W: Write> RecordBatchWriter for Writer<W> {
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.append(batch)
            .map_err(|e| ArrowError::ExternalError(e.into()))
    }

    fn close(self) -> Result<(), ArrowError> {
        self.finish()
            .map_err(|e| ArrowError::ExternalError(e.into()))
    }
}

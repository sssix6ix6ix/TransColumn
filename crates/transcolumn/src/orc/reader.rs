//! Read a single stripe at a time. Stream offsets and row counts are also
//! checked here for the specialized STRING -> Parquet writer.
mod values;

use std::{fs::File, path::Path, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchReader,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, validate_decimal_precision_and_scale},
};
use arrow_schema::{ArrowError, DataType, SchemaRef, TimeUnit};
use prost::Message;

use super::{
    Column, MAX_METADATA, MAX_ROWS, MAX_STREAM, OrcStats, Streams, StripeFooter, Values, columns,
    dictionary::Dictionary,
    footer,
    proto::{Stripe, Type},
    schema, stripe_range,
};

pub(super) fn data_type(field: &Type, calendar: Option<i32>) -> Result<DataType> {
    use DataType::*;
    let kind = field.kind.context("missing ORC type")?;
    if matches!(kind, 9 | 15 | 18) {
        ensure!(
            matches!(calendar, None | Some(2)),
            "unsupported ORC calendar {calendar:?}"
        );
    }
    Ok(match kind {
        0 => Boolean,
        1 => Int8,
        2 => Int16,
        3 => Int32,
        4 => Int64,
        5 => Float32,
        6 => Float64,
        7 => Utf8,
        8 => Binary,
        9 => Timestamp(TimeUnit::Nanosecond, None),
        14 => {
            let p = u8::try_from(field.precision.context("missing ORC decimal precision")?)?;
            let s = i8::try_from(field.scale.context("missing ORC decimal scale")?)?;
            validate_decimal_precision_and_scale::<Decimal128Type>(p, s)?;
            Decimal128(p, s)
        }
        15 => Date32,
        18 => Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        _ => bail!("unsupported ORC type {kind}"),
    })
}

/// A flat ORC file exposed as one Arrow batch per nonempty stripe.
pub struct OrcReader {
    file: File,
    pub(super) streams: Streams,
    pub(super) schema: SchemaRef,
    pub(super) index: usize,
    stripes: std::vec::IntoIter<Stripe>,
    previous: u64,
    limit: u64,
    remaining: u64,
    local_time: bool,
    proleptic_dates: bool,
    failed: bool,
}

/// Open a flat ORC 0.11/0.12 table. Local TIMESTAMP requires a UTC writer.
/// Dates before 1582-10-15 require an explicit proleptic Gregorian calendar
/// or an ORC C++ writer. Stripe contents and counts are checked during iteration.
pub fn open_orc(input: impl AsRef<Path>) -> Result<OrcReader> {
    OrcReader::open(input.as_ref())
}

impl OrcReader {
    fn open(input: &Path) -> Result<Self> {
        let mut file = File::open(input)?;
        let (footer, streams, limit) = footer(&mut file)?;
        let schema = Arc::new(schema(&footer)?);
        let local_time = schema
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Timestamp(_, None)));
        Ok(Self {
            file,
            streams,
            schema,
            limit,
            local_time,
            // ORC C++ (writer ID 1, including PyArrow) uses proleptic days.
            // Legacy Java writers may omit both fields and use a hybrid calendar.
            proleptic_dates: matches!(
                (footer.calendar, footer.writer),
                (Some(2), _) | (None, Some(1))
            ),
            stripes: footer.stripes.into_iter(),
            index: 0,
            previous: 3,
            remaining: footer.rows.context("missing ORC row count")?,
            failed: false,
        })
    }

    pub(crate) fn has_strings(&self) -> bool {
        self.schema
            .fields()
            .iter()
            .any(|f| f.data_type() == &DataType::Utf8)
    }

    pub(super) fn next_stripe(&mut self) -> Result<Option<(usize, Vec<Column>)>> {
        for stripe in self.stripes.by_ref() {
            let range = stripe_range(&stripe, self.previous, self.limit)?;
            self.previous = range.end;
            self.index += 1;
            let metadata = self
                .streams
                .load(&mut self.file, range.clone(), MAX_METADATA)?;
            let footer = StripeFooter::decode(&*metadata).context("invalid ORC stripe footer")?;
            if self.local_time {
                ensure!(
                    matches!(
                        footer.writer_timezone.as_deref(),
                        Some("UTC" | "Etc/UTC" | "GMT" | "Etc/GMT")
                    ),
                    "ambiguous ORC TIMESTAMP writer timezone {:?}",
                    footer.writer_timezone
                );
            }
            let rows = stripe.rows.context("missing ORC stripe row count")?;
            ensure!(
                rows <= MAX_ROWS as u64,
                "ORC stripe exceeds {MAX_ROWS} rows"
            );
            self.remaining = self
                .remaining
                .checked_sub(rows)
                .context("inconsistent ORC row count")?;
            let fields = columns(&stripe, footer, &self.schema, range.start)?;
            if rows != 0 {
                return Ok(Some((rows as usize, fields)));
            }
        }
        ensure!(self.remaining == 0, "inconsistent ORC row count");
        Ok(None)
    }

    // Keep STRING physical until the destination decides whether to expand
    // dictionary keys. All destinations share the scalar and calendar checks.
    pub(super) fn read_column(
        &mut self,
        column: Column,
        rows: usize,
        index: usize,
        stats: &mut OrcStats,
    ) -> Result<Values> {
        let field = self.schema.field(index);
        if field.data_type() == &DataType::Utf8 {
            return column.read(&mut self.file, &mut self.streams, rows, stats);
        }
        let values = column.array(&mut self.file, &mut self.streams, rows, field.data_type())?;
        if !self.proleptic_dates && field.data_type() == &DataType::Date32 {
            const GREGORIAN_START: i32 = -141_427; // 1582-10-15, days since 1970-01-01
            let days = values.as_primitive::<Date32Type>();
            ensure!(
                days.iter().flatten().all(|day| day >= GREGORIAN_START),
                "ambiguous ORC DATE before 1582-10-15 in column {:?} without calendar metadata",
                field.name()
            );
        }
        Ok(Values::Arrow(values))
    }

    fn arrays(
        &mut self,
        dictionary: fn(Dictionary, usize) -> Result<ArrayRef>,
    ) -> Result<Option<Vec<ArrayRef>>> {
        let Some((rows, columns)) = self.next_stripe()? else {
            return Ok(None);
        };
        let mut arrays = Vec::with_capacity(columns.len());
        let mut remaining_bytes = MAX_STREAM;
        let mut stats = OrcStats::default();
        for (i, column) in columns.into_iter().enumerate() {
            let values = self
                .read_column(column, rows, i, &mut stats)
                .and_then(|values| match values {
                    Values::Direct(strings) => Ok(Arc::new(strings) as ArrayRef),
                    Values::Dictionary(dict) => dictionary(dict, rows),
                    Values::Arrow(array) => Ok(array),
                })
                .with_context(|| format!("ORC column {:?}", self.schema.field(i).name()))?;
            remaining_bytes = remaining_bytes
                .checked_sub(values.get_buffer_memory_size())
                .context("decoded ORC stripe exceeds 512 MiB")?;
            arrays.push(values);
        }
        Ok(Some(arrays))
    }

    fn batch(&mut self) -> Result<Option<RecordBatch>> {
        self.arrays(values::expand)?
            .map(|arrays| Ok(RecordBatch::try_new(self.schema(), arrays)?))
            .transpose()
    }

    // Physical types can vary by stripe, so this is deliberately not the
    // public RecordBatchReader with its fixed, logical Utf8 schema.
    #[cfg(feature = "vortex")]
    pub(crate) fn encoded_stripe(&mut self) -> Result<Option<RecordBatch>> {
        let index = self.index;
        let Some(arrays) = self
            .arrays(Dictionary::into_array)
            .with_context(|| format!("ORC stripe {index}"))?
        else {
            return Ok(None);
        };
        let fields = self
            .schema
            .fields()
            .iter()
            .zip(arrays)
            .map(|(field, array)| (field.name(), array, field.is_nullable()));
        Ok(Some(RecordBatch::try_from_iter_with_nullable(fields)?))
    }
}

impl Iterator for OrcReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let index = self.index;
        self.batch().transpose().map(|result| {
            result.map_err(|err| {
                self.failed = true;
                ArrowError::ParseError(format!("ORC stripe {index}: {err:#}"))
            })
        })
    }
}

impl RecordBatchReader for OrcReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

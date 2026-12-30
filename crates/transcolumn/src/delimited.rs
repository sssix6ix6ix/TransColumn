//! Streaming CSV and TSV with an external Arrow schema. Text is always UTF-8.
//!
//! Records end in LF or CRLF. The final terminator is optional. A doubled
//! quote escapes a quote inside a quoted field. Only an unquoted null marker
//! denotes NULL. A header, if enabled and present, must match the schema in
//! order. Errors count logical records (including the header) and columns
//! from one. An empty file yields zero rows even with headers enabled.
//!
//! Supported types are Utf8, LargeUtf8, Boolean, integers, Decimal128 with
//! nonnegative scale, Date32 (epoch days) and Timestamp (epoch ticks in the
//! declared unit). The time zone and metadata stay in the external schema.
//! Decimals use canonical fixed-point notation with exactly the declared
//! scale. There is no numeric inference or floating-point conversion.
//!
//! # Example
//!
//! ```no_run
//! # use std::{fs::File, io::BufReader, path::Path};
//! # fn convert(schema: arrow_schema::SchemaRef) -> anyhow::Result<()> {
//! use transcolumn::{
//!     arrow_stream::{Target, write_file},
//!     delimited::{Reader, Writer, TSV},
//!     routing::Format,
//! };
//!
//! let input = BufReader::new(File::open("rows.tsv")?);
//! let rows = Reader::try_new(input, schema, TSV, 8192)?;
//! Target::Parquet.write_file(rows, "rows.parquet", |file, schema| {
//!     Ok(parquet::arrow::ArrowWriter::try_new(file, schema, None)?)
//! })?;
//! let source = Format::Parquet.reader().unwrap()(Path::new("rows.parquet"))?;
//! write_file(source, "copy.tsv", |file, schema| Writer::try_new(file, schema, TSV))?;
//! # Ok(())
//! # }
//! ```

mod reader;
mod writer;

pub use reader::Reader;
pub use writer::Writer;

use anyhow::{Result, ensure};
use arrow_schema::Schema;

/// CSV with a header, double quotes and the unquoted NULL marker `\N`.
pub const CSV: Dialect<'static> = Dialect {
    delimiter: b',',
    quote: b'"',
    header: true,
    null: r"\N",
};

/// Same quoting and NULL rules as CSV, with a tab as the delimiter.
pub const TSV: Dialect<'static> = Dialect {
    delimiter: b'\t',
    ..CSV
};

/// Use the same dialect for reading and writing. No whitespace is trimmed.
#[derive(Debug, Clone, Copy)]
pub struct Dialect<'a> {
    /// One printable ASCII byte or tab, distinct from the quote.
    pub delimiter: u8,
    /// One printable ASCII byte, doubled to escape it inside a quoted field.
    pub quote: u8,
    /// Read or write column names in the first record.
    pub header: bool,
    /// Nonempty UTF-8 text without delimiters, quotes, CR or LF.
    pub null: &'a str,
}

impl Dialect<'_> {
    fn special(self, byte: u8) -> bool {
        byte == self.delimiter || byte == self.quote || matches!(byte, b'\r' | b'\n')
    }

    fn validate(self, schema: &Schema) -> Result<()> {
        ensure!(
            matches!(self.delimiter, b'\t' | b' '..=b'~')
                && matches!(self.quote, b' '..=b'~')
                && self.delimiter != self.quote,
            "expected distinct ASCII delimiter and quote"
        );
        ensure!(
            !self.null.is_empty() && !self.null.bytes().any(|b| self.special(b)),
            "NULL marker must be nonempty and representable without quoting"
        );
        ensure!(!schema.fields().is_empty(), "expected at least one column");
        for (index, field) in schema.fields().iter().enumerate() {
            let ty = field.data_type();
            ensure!(
                crate::arrow_stream::text::supported(field),
                "unsupported column {} {:?} ({ty} or Arrow extension)",
                index + 1,
                field.name()
            );
        }
        // Reuse the Arrow checks for duplicate names, decimal parameters and time zones.
        crate::arrow_stream::Target::IpcFile.check_schema(schema)
    }
}

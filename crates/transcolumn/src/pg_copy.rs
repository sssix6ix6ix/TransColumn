//! Stream PostgreSQL binary COPY data without a database connection.
//! Column types are supplied by the caller. Field bytes stay in PostgreSQL's wire format.

use anyhow::{Context, Result, ensure};
use std::io::{self, BufReader, Read};

#[cfg(feature = "pg-copy-arrow")]
mod batches;
#[cfg(feature = "pg-copy-arrow")]
pub use batches::{binary_copy_reader, read_binary_copy_batches};

#[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
mod export;
#[cfg(all(feature = "pg-copy-arrow", feature = "ipc"))]
pub use export::{CopyType, write_binary_copy};

#[cfg(feature = "pg-copy-arrow")]
mod network;
#[cfg(feature = "pg-copy-arrow")]
pub use network::{inet_field, macaddr_field};

#[cfg(feature = "pg-copy-parquet")]
mod writer;
#[cfg(feature = "pg-copy-parquet")]
pub use writer::copy_to_parquet;

/// Maximum input request and field chunk size, in bytes.
pub const CHUNK_SIZE: usize = 8192;
pub(crate) const SIGNATURE: &[u8; 11] = b"PGCOPY\n\xff\r\n\0";
const WITH_OIDS: u32 = 1 << 16;

/// A borrowed piece of the export, valid during the callback.
#[derive(Debug)]
pub enum CopyEvent<'a, T> {
    /// Chunks of one field arrive consecutively, in schema order.
    Field {
        /// Zero-based ordinal in the external schema.
        index: usize,
        column: &'a T,
        /// None for NULL, Some(&[]) for an empty value. Both emit exactly once.
        data: Option<&'a [u8]>,
        /// Bytes still to come in this field. Zero ends the field.
        remaining: usize,
    },
    /// All fields of a row were read, including the zero-column case.
    /// Legacy OIDs are outside the declared column count.
    RowEnd { oid: Option<u32> },
}

/// Parse one finite binary COPY export and return its row count.
///
/// The input must end immediately after the -1 trailer. The schema determines the
/// expected field count and carries caller-defined column descriptors. The parser
/// uses fixed input and scratch buffers, regardless of the declared lengths.
/// Events are streamed before the entire input has been validated. Only publish
/// the result after success. Reader and callback failures stop parsing.
pub fn read_binary_copy<T>(
    input: impl Read,
    schema: &[T],
    mut emit: impl FnMut(CopyEvent<'_, T>) -> Result<()>,
) -> Result<u64> {
    let mut rows = CopyRows::new(input, schema.len())?;
    while rows.read_row(schema, &mut emit)? {}
    Ok(rows.count)
}

// Keep the framing state between calls so a batch reader can stop exactly
// at a row boundary, without a producer thread or a queue of decoded batches.
struct CopyRows<R> {
    input: BufReader<R>,
    scratch: Box<[u8; CHUNK_SIZE]>,
    width: i16,
    count: u64,
    with_oids: bool,
}

impl<R: Read> CopyRows<R> {
    fn new(input: R, columns: usize) -> Result<Self> {
        let width = i16::try_from(columns).context("too many columns for binary COPY")?;
        Ok(Self {
            input: BufReader::with_capacity(CHUNK_SIZE, input),
            scratch: Box::new([0; CHUNK_SIZE]),
            width,
            count: 0,
            with_oids: false,
        })
    }

    // Return false only after validating both the trailer and EOF.
    fn read_row<T>(
        &mut self,
        schema: &[T],
        mut emit: impl FnMut(CopyEvent<'_, T>) -> Result<()>,
    ) -> Result<bool> {
        let input = &mut self.input;
        let scratch = self.scratch.as_mut_slice();
        if self.count == 0 {
            self.with_oids = read_header(input, scratch)?;
        }
        let fields =
            i16::from_be_bytes(read_word(input).context("reading COPY field count or trailer")?);
        if fields == -1 {
            ensure!(
                input.bytes().next().transpose()?.is_none(),
                "data after COPY trailer"
            );
            return Ok(false);
        }
        self.count = self
            .count
            .checked_add(1)
            .context("COPY row count overflow")?;
        let row = self.count;
        ensure!(
            fields == self.width,
            "COPY row {row}: expected {} fields, got {fields}",
            self.width
        );
        let oid = if self.with_oids {
            Some(read_oid(input).with_context(|| format!("COPY row {row} OID"))?)
        } else {
            None
        };
        for (index, column) in schema.iter().enumerate() {
            read_field(input, scratch, index, column, &mut emit)
                .with_context(|| format!("COPY row {row}, column {}", index + 1))?;
        }
        emit(CopyEvent::RowEnd { oid })?;
        Ok(true)
    }
}

fn read_word<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut word = [0; N];
    input.read_exact(&mut word)?;
    Ok(word)
}

fn read_header(input: &mut impl Read, scratch: &mut [u8]) -> Result<bool> {
    let signature = read_word(input).context("reading COPY signature")?;
    ensure!(&signature == SIGNATURE, "invalid binary COPY signature");
    let flags = u32::from_be_bytes(read_word(input).context("reading COPY flags")?);
    // Bits 0..15 are backwards-compatible. Bit 16 is the only known critical bit.
    let unknown = flags & 0xffff_0000 & !WITH_OIDS;
    ensure!(unknown == 0, "unknown critical COPY flags: {unknown:#010x}");
    let size = i32::from_be_bytes(read_word(input).context("reading COPY extension length")?);
    let mut remaining = usize::try_from(size).context("negative COPY extension length")?;
    while remaining > 0 {
        let n = remaining.min(scratch.len());
        input
            .read_exact(&mut scratch[..n])
            .context("reading COPY header extension")?;
        remaining -= n;
    }
    Ok(flags & WITH_OIDS != 0)
}

fn read_oid(input: &mut impl Read) -> Result<u32> {
    let size = i32::from_be_bytes(read_word(input)?);
    ensure!(size == 4, "expected four-byte OID, got length {size}");
    Ok(u32::from_be_bytes(read_word(input)?))
}

fn read_field<T>(
    input: &mut impl Read,
    scratch: &mut [u8],
    index: usize,
    column: &T,
    emit: &mut impl FnMut(CopyEvent<'_, T>) -> Result<()>,
) -> Result<()> {
    let size = i32::from_be_bytes(read_word(input).context("reading field length")?);
    if size == -1 {
        return emit(CopyEvent::Field {
            index,
            column,
            data: None,
            remaining: 0,
        });
    }
    let mut remaining = usize::try_from(size).context("invalid negative COPY field length")?;
    // Emit one empty slice even when size is zero, so empty values remain distinct from NULL.
    loop {
        let n = remaining.min(scratch.len());
        input
            .read_exact(&mut scratch[..n])
            .context("reading field value")?;
        remaining -= n;
        emit(CopyEvent::Field {
            index,
            column,
            data: Some(&scratch[..n]),
            remaining,
        })?;
        if remaining == 0 {
            return Ok(());
        }
    }
}

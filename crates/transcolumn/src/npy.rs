//! One uncompressed NumPy matrix per file. Read NPY 1.0, 2.0 or 3.0
//! with a plain numeric descriptor, and write NPY 1.0. Object arrays,
//! structured dtypes, Fortran order and byte swapping are not supported.

use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use arrow_array::RecordBatchReader;
use arrow_schema::DataType;

use crate::{
    arrow_stream, ipc,
    matrix::{self, ByteOrder, Layout, Order},
};

pub(crate) const MAGIC: &[u8] = b"\x93NUMPY";
const TYPES: &[(&str, DataType)] = &[
    ("|i1", DataType::Int8),
    ("|u1", DataType::UInt8),
    ("<i2", DataType::Int16),
    ("<u2", DataType::UInt16),
    ("<i4", DataType::Int32),
    ("<u4", DataType::UInt32),
    ("<i8", DataType::Int64),
    ("<u8", DataType::UInt64),
    ("<f2", DataType::Float16),
    ("<f4", DataType::Float32),
    ("<f8", DataType::Float64),
];

/// Validate the header and exact payload length before reading batches of
/// complete rows. All elements retain their original little-endian bits.
pub fn open(
    input: impl AsRef<Path>,
    column: &str,
    batch_rows: usize,
) -> Result<matrix::Reader<File>> {
    ensure!(!column.is_empty(), "empty matrix column name");
    let mut file = File::open(input)?;
    let (prefix, length) = header_length(&mut file)?;
    // NumPy's default max_header_size. Even old files align to 16 bytes.
    ensure!((1..=10_000).contains(&length), "invalid NPY header length");
    let data = prefix + length;
    ensure!(data.is_multiple_of(16), "misaligned NPY header");
    let mut bytes = vec![0; length];
    file.read_exact(&mut bytes)
        .context("truncated NPY header")?;
    let layout = parse(&bytes).context("invalid NPY header")?;
    let size = layout.byte_range(0, layout.shape()[0])?.len();
    ensure!(
        file.metadata()?.len().checked_sub(data as u64) == Some(size as u64),
        "NPY payload size does not match shape and dtype"
    );
    matrix::Reader::try_new(file, column, layout, batch_rows)
}

fn header_length(file: &mut File) -> Result<(usize, usize)> {
    let mut start = [0; 8];
    file.read_exact(&mut start)
        .context("truncated NPY prefix")?;
    ensure!(start.starts_with(MAGIC), "expected NPY signature");
    match (start[6], start[7]) {
        (1, 0) => {
            let mut field = [0; 2];
            file.read_exact(&mut field)?;
            Ok((10, u16::from_le_bytes(field).into()))
        }
        (2 | 3, 0) => {
            let mut field = [0; 4];
            file.read_exact(&mut field)?;
            Ok((12, usize::try_from(u32::from_le_bytes(field))?))
        }
        (major, minor) => bail!("unsupported NPY version {major}.{minor}"),
    }
}

// Accept only the three NPY dictionary entries, in any order. No Python
// expressions, string escapes, nested descriptors or pickle are evaluated.
fn parse(bytes: &[u8]) -> Result<Layout> {
    let bytes = bytes.strip_suffix(b"\n").context("missing final newline")?;
    ensure!(bytes.is_ascii(), "expected ASCII NPY header");
    let mut header = Header(std::str::from_utf8(bytes)?);
    header.expect('{')?;
    let mut dtype = None;
    let mut order = None;
    let mut shape = None;
    for _ in 0..3 {
        let key = header.quoted()?;
        header.expect(':')?;
        match key {
            "descr" => dtype = Some(header.quoted()?),
            "shape" => shape = Some(header.shape()?),
            "fortran_order" => {
                ensure!(
                    header.take("False"),
                    "NPY requires C order (fortran_order=False)"
                );
                order = Some(Order::RowMajor);
            }
            _ => bail!("unknown NPY field {key:?}"),
        }
        if !header.take(",") {
            break;
        }
    }
    header.expect('}')?;
    ensure!(
        header.0.trim_matches(' ').is_empty(),
        "trailing NPY header data"
    );
    let dtype = dtype.context("missing NPY descr")?;
    let (_, element) = TYPES
        .iter()
        .find(|(name, _)| *name == dtype)
        .with_context(|| {
            format!("unsupported NPY dtype {dtype:?}, expected little-endian numbers")
        })?;
    Layout::try_new(
        element.clone(),
        shape.context("missing NPY shape")?,
        order.context("missing NPY fortran_order")?,
        ByteOrder::Little,
    )
}

struct Header<'a>(&'a str);

impl<'a> Header<'a> {
    fn skip_space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t']);
    }

    fn take(&mut self, token: &str) -> bool {
        self.skip_space();
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            return true;
        }
        false
    }

    fn expect(&mut self, token: char) -> Result<()> {
        self.skip_space();
        self.0 = self
            .0
            .strip_prefix(token)
            .with_context(|| format!("expected {token:?}"))?;
        Ok(())
    }

    fn quoted(&mut self) -> Result<&'a str> {
        self.skip_space();
        let quote = self.0.chars().next().context("missing NPY string")?;
        ensure!(matches!(quote, '\'' | '"'), "expected quoted NPY string");
        let (text, rest) = self.0[1..]
            .split_once(quote)
            .context("unterminated NPY string")?;
        self.0 = rest;
        Ok(text)
    }

    fn dimension(&mut self) -> Result<usize> {
        self.skip_space();
        let rest = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        let digits = &self.0[..self.0.len() - rest.len()];
        ensure!(
            digits == "0" || !digits.starts_with('0'),
            "invalid NPY dimension"
        );
        self.0 = rest;
        digits.parse().context("invalid NPY dimension")
    }

    fn shape(&mut self) -> Result<[usize; 2]> {
        self.expect('(')?;
        let rows = self.dimension()?;
        self.expect(',')?;
        let width = self.dimension()?;
        self.take(",");
        self.expect(')')?;
        Ok([rows, width])
    }
}

/// Stage a single selected FixedSizeList column, rejecting NULL rows and
/// elements. Supply the expected row count if not available in field metadata.
pub fn write(
    source: impl RecordBatchReader,
    output: impl AsRef<Path>,
    column: &str,
    rows: Option<usize>,
) -> Result<()> {
    ensure!(!column.is_empty(), "empty matrix column name");
    arrow_stream::write_file(source, output, |mut file, schema| {
        matrix::Writer::try_open(schema, column, rows, |layout| {
            let (dtype, _) = TYPES
                .iter()
                .find(|(_, ty)| ty == layout.element())
                .context("unsupported NPY element type")?;
            let [n, w] = layout.shape();
            let fields =
                format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({n}, {w}), }}");
            let len = (10 + fields.len() + 1).next_multiple_of(64) - 10;
            file.write_all(MAGIC)?;
            file.write_all(&[1, 0])?;
            file.write_all(&u16::try_from(len)?.to_le_bytes())?;
            writeln!(file, "{fields:<width$}", width = len - 1)?;
            Ok(file)
        })
    })
}

/// Recover the row count from the indexed IPC batches.
pub fn from_ipc(input: impl AsRef<Path>, output: impl AsRef<Path>, column: &str) -> Result<()> {
    let mut rows = 0;
    let source = ipc::open_ipc_file(input.as_ref(), Some(&mut rows))?;
    write(source, output, column, Some(rows))
}

/// A Parquet LIST needs the fixed width from the embedded Arrow schema.
pub fn from_parquet(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    column: &str,
    batch_rows: usize,
) -> Result<()> {
    let (source, rows) = matrix::open_parquet(input.as_ref(), column, batch_rows)?;
    write(source, output, column, Some(rows))
}

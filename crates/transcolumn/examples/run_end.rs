//! Single required UTF-8 column, one dictionary, one group, pure RLE pages.
use anyhow::{Context, Result, bail, ensure};
use arrow_array::UInt32Array;
use parquet::{
    arrow::arrow_reader::ParquetRecordBatchReaderBuilder,
    basic::{ConvertedType, Encoding},
    column::page::Page,
    file::reader::{FileReader, SerializedFileReader},
};
use std::{
    fs::File,
    io::{Read, Write},
    sync::Arc,
};
use vortex::{
    VortexSessionDefault,
    array::{
        IntoArray, VortexSessionExecute,
        arrays::{
            Dict, DictArray, RunEnd, VarBinViewArray, dict::DictArraySlotsExt,
            runend::RunEndArraySlotsExt,
        },
        stream::ArrayStreamExt,
    },
    arrow::ExecuteArrowExt,
    buffer::{Buffer, ByteBufferMut},
    file::{OpenOptionsSessionExt, WriteOptionsSessionExt},
    layout::layouts::flat::writer::FlatLayoutStrategy,
    session::VortexSession,
};

#[derive(Default)]
struct Runs {
    dictionary: Vec<String>,
    ends: Vec<u32>,
    codes: Vec<u32>,
}

fn header(bytes: &mut &[u8]) -> Result<u32> {
    let mut value = 0;
    for shift in (0..32).step_by(7) {
        let byte = *bytes.split_off_first().context("missing byte")?;
        ensure!(shift < 28 || byte < 16, "overflowing RLE header");
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    bail!("unterminated RLE header")
}

impl Runs {
    fn dictionary(&mut self, mut bytes: &[u8], count: u32) -> Result<()> {
        ensure!(
            self.dictionary.is_empty() && count > 0,
            "expected one dictionary"
        );
        for _ in 0..count {
            let len =
                u32::from_le_bytes(bytes.split_off(..4).context("missing length")?.try_into()?)
                    as usize;
            let value = bytes.split_off(..len).context("short dictionary")?;
            self.dictionary.push(std::str::from_utf8(value)?.to_owned());
        }
        ensure!(bytes.is_empty(), "trailing dictionary bytes");
        Ok(())
    }

    fn page(&mut self, mut bytes: &[u8], count: u32) -> Result<()> {
        let width = *bytes.split_off_first().context("missing byte")?;
        ensure!(width <= 32, "invalid bit width");
        let mut position = self.ends.last().copied().unwrap_or(0);
        let end = position.checked_add(count).context("too many rows")?;
        while !bytes.is_empty() {
            let tag = header(&mut bytes)?;
            ensure!(tag & 1 == 0, "bit-packed block requires Arrow fallback");
            let length = tag >> 1;
            ensure!(length > 0 && length <= end - position, "invalid run length");
            let mut word = [0; 4];
            bytes.read_exact(&mut word[..usize::from(width.div_ceil(8))])?;
            let code = u32::from_le_bytes(word);
            ensure!(
                (code as usize) < self.dictionary.len() && u64::from(code) < (1u64 << width),
                "invalid dictionary code"
            );
            position += length;
            self.ends.push(position);
            self.codes.push(code);
        }
        ensure!(position == end, "short page");
        Ok(())
    }
}

fn read_runs(path: &str) -> Result<Runs> {
    let reader = SerializedFileReader::new(File::open(path)?)?;
    let schema = reader.metadata().file_metadata().schema_descr();
    ensure!(
        reader.num_row_groups() == 1 && schema.num_columns() == 1,
        "expected one group and one column"
    );
    let col = schema.column(0);
    ensure!(
        col.max_def_level() == 0
            && col.max_rep_level() == 0
            && col.path().parts().len() == 1
            && col.converted_type() == ConvertedType::UTF8,
        "expected flat required UTF-8"
    );
    let mut runs = Runs::default();
    let mut pages = reader.get_row_group(0)?.get_column_page_reader(0)?;
    while let Some(page) = pages.get_next_page()? {
        match page {
            Page::DictionaryPage {
                buf,
                num_values,
                encoding: Encoding::PLAIN,
                ..
            } => runs.dictionary(&buf, num_values)?,
            Page::DataPage {
                buf,
                num_values,
                encoding: Encoding::RLE_DICTIONARY,
                ..
            }
            | Page::DataPageV2 {
                buf,
                num_values,
                encoding: Encoding::RLE_DICTIONARY,
                def_levels_byte_len: 0,
                rep_levels_byte_len: 0,
                num_nulls: 0,
                ..
            } => runs.page(&buf, num_values)?,
            _ => bail!("unsupported page requires Arrow fallback"),
        }
    }
    ensure!(
        runs.ends.last().copied().map(i64::from)
            == Some(reader.metadata().file_metadata().num_rows()),
        "row count mismatch"
    );
    Ok(runs)
}

fn main() -> Result<()> {
    let [input, output]: [String; 2] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .context("expected INPUT.parquet OUTPUT.vortex")?;
    let runs = read_runs(&input)?;
    use vortex::io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    };
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let mut ctx = session.create_execution_ctx();
    let values = VarBinViewArray::from_iter_str(&runs.dictionary).into_array();
    let dict = DictArray::try_new(Buffer::from(runs.codes.clone()).into_array(), values)?;
    let array = RunEnd::try_new(
        Buffer::from(runs.ends.clone()).into_array(),
        dict.into_array(),
        &mut ctx,
    )?
    .into_array();
    let mut bytes = ByteBufferMut::empty();
    let writer = session
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()));
    runtime.block_on(writer.write(&mut bytes, array.to_array_stream()))?;
    let file = session.open_options().open_buffer(bytes.clone())?;
    // Read one physical block so scan batching cannot wrap it in a ChunkedArray.
    let restored = runtime.block_on(
        file.scan()?
            .with_natural_splits(Arc::from([0, array.len() as u64]))
            .into_array_stream()?
            .read_all(),
    )?;
    let rle = restored.as_opt::<RunEnd>().context("lost RunEnd")?;
    let dict = rle.values().as_opt::<Dict>().context("lost Dict")?;
    for (child, expected) in [(rle.ends(), &runs.ends), (dict.codes(), &runs.codes)] {
        let actual = child.clone().execute_arrow(None, &mut ctx)?;
        ensure!(
            actual
                .as_any()
                .downcast_ref::<UInt32Array>()
                .context("expected UInt32")?
                .values()
                .as_ref()
                == expected,
            "physical runs changed"
        );
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
    let actual = restored.execute_arrow(Some(builder.schema().field(0)), &mut ctx)?;
    let mut offset = 0;
    for batch in builder.build()? {
        let batch = batch?;
        ensure!(
            actual.slice(offset, batch.num_rows()).as_ref() == batch.column(0).as_ref(),
            "Arrow mismatch at batch {offset}"
        );
        offset += batch.num_rows();
    }
    ensure!(offset == actual.len(), "length mismatch");
    File::create_new(output)?.write_all(&bytes)?;
    println!(
        "{offset} rows, {} runs, {} bytes, RunEnd<Dict> and Arrow values verified",
        runs.ends.len(),
        bytes.len()
    );
    Ok(())
}

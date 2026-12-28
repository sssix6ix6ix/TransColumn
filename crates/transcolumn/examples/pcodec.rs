//! Linux benchmark on deterministic, non-null i64 and f64 columns.
mod measure;

use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{Compression, Encoding, PageType, ZstdLevel},
    data_type::{DataType, DoubleType, Int64Type},
    file::{
        properties::{EnabledStatistics, WriterProperties},
        reader::{FileReader, SerializedFileReader},
        writer::SerializedFileWriter,
    },
    schema::parser::parse_message_type,
};
use pco::{ChunkConfig, DeltaSpec, ModeSpec, PagingSpec, data_types::Number, standalone};
use std::{fs, path::Path};

const PAGE: usize = 65_536;
const ROWS: usize = 2 * PAGE;

fn integers() -> Vec<i64> {
    let mut data: Vec<_> = (0..ROWS as i64).map(|i| 1000 * i + i % 11).collect();
    for block in data.as_chunks_mut::<PAGE>().0 {
        block[..5].copy_from_slice(&[i64::MIN, i64::MAX, -1, 0, 1]);
    }
    data
}

fn floats() -> Vec<f64> {
    let mut data: Vec<_> = (0..ROWS as i64)
        .map(|i| (i % 10_007 - 5003) as f64 / 100.0)
        .collect();
    for block in data.as_chunks_mut::<PAGE>().0 {
        block[..9].copy_from_slice(&[
            -0.0,
            0.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from_bits(1),
            f64::MIN,
            f64::MAX,
            f64::from_bits(0x7ff8_0000_0000_0042),
            f64::from_bits(0xfff8_0000_0000_1234),
        ]);
    }
    data
}

fn config(mode: &str) -> Result<ChunkConfig> {
    let cfg = ChunkConfig::default().with_paging_spec(PagingSpec::EqualPagesUpTo(PAGE));
    Ok(match mode {
        "auto8" => cfg.with_compression_level(8),
        "classic3" | "classic8" => cfg
            .with_mode_spec(ModeSpec::Classic)
            .with_delta_spec(DeltaSpec::NoOp)
            .with_compression_level(if mode == "classic3" { 3 } else { 8 }),
        _ => bail!("unknown Pco configuration {mode}"),
    })
}

fn zstd() -> Compression {
    Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
}

fn write_parquet<T: DataType>(
    path: &Path,
    values: &[T::T],
    encoding: Encoding,
    compression: Compression,
) -> Result<()> {
    let physical = T::get_physical_type();
    let schema = parse_message_type(&format!("message bench {{ REQUIRED {physical} x; }}"))?;
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_data_page_row_count_limit(PAGE)
        .set_encoding(encoding)
        .set_compression(compression)
        .build();
    let mut file =
        SerializedFileWriter::new(fs::File::create_new(path)?, schema.into(), props.into())?;
    let mut group = file.next_row_group()?;
    let mut col = group.next_column()?.context("missing column")?;
    ensure!(col.typed::<T>().write_batch(values, None, None)? == values.len());
    col.close()?;
    group.close()?;
    file.close()?;
    Ok(())
}

fn read_parquet<T: DataType>(path: &Path) -> Result<Vec<T::T>> {
    let file = SerializedFileReader::try_from(path)?;
    ensure!(file.num_row_groups() == 1);
    let group = file.get_row_group(0)?;
    let mut col =
        T::get_column_reader(group.get_column_reader(0)?).context("wrong physical type")?;
    let mut values = Vec::with_capacity(ROWS);
    let (rows, _, _) = col.read_records(ROWS + 1, None, None, &mut values)?;
    ensure!(rows == ROWS);
    Ok(values)
}

fn check_recompression(input: &Path, output: &Path, encoding: Encoding) -> Result<()> {
    let pages = |path: &Path| -> Result<_> {
        let file = SerializedFileReader::try_from(path)?;
        Ok(file.get_row_group(0)?.get_column_page_reader(0)?)
    };
    let (mut before, mut after) = (pages(input)?, pages(output)?);
    for _ in 0..ROWS / PAGE {
        let src = before.get_next_page()?.context("missing input page")?;
        let dst = after.get_next_page()?.context("missing output page")?;
        for page in [&src, &dst] {
            ensure!(page.page_type() == PageType::DATA_PAGE);
            ensure!(page.num_values() as usize == PAGE && page.encoding() == encoding);
        }
        ensure!(src.buffer() == dst.buffer(), "encoded page body changed");
    }
    ensure!(before.get_next_page()?.is_none() && after.get_next_page()?.is_none());
    Ok(())
}

// Inspect the actual mode and delta choice for each auto8 chunk after copying it.
fn read_copy<T: Number>(bytes: &[u8]) -> Result<Vec<T>> {
    let (file, mut rest) = standalone::FileDecompressor::new(bytes)?;
    let mut values = vec![T::default(); ROWS];
    for block in values.as_chunks_mut::<PAGE>().0 {
        let standalone::DecompressorItem::Chunk(mut chunk) = file.chunk_decompressor(rest)? else {
            bail!("missing Pco chunk");
        };
        let meta = chunk.meta();
        println!("auto8 mode={:?} delta={:?}", meta.mode, meta.delta_encoding);
        ensure!(chunk.n() == PAGE && chunk.read(block)?.n_processed == PAGE);
        rest = chunk.into_src();
    }
    ensure!(file.peek_number_type_or_termination(rest)?.is_none());
    Ok(values)
}

fn run<T: DataType>(
    values: Vec<T::T>,
    bits: fn(T::T) -> u64,
    tuned: Encoding,
    mode: &str,
    output: &Path,
) -> Result<()>
where
    T::T: Number,
{
    let work = tempfile::tempdir_in(output.parent().context("missing output name")?)?;
    let input = work.path().join("source");
    // Prepare the transfer inputs once. Round trips start from the numbers.
    match mode {
        "pco-copy" | "pco-to-parquet" => {
            fs::write(
                &input,
                standalone::simple_compress(&values, &config("auto8")?)?,
            )?;
        }
        "recompress" => write_parquet::<T>(&input, &values, tuned, Compression::UNCOMPRESSED)?,
        "parquet-copy" => write_parquet::<T>(&input, &values, tuned, zstd())?,
        _ => {}
    }
    let convert = || -> Result<_> {
        let stage = tempfile::tempdir_in(work.path())?;
        let out = stage.path().join("result");
        let decoded = match mode {
            "classic3" | "classic8" | "auto8" => {
                fs::write(&out, standalone::simple_compress(&values, &config(mode)?)?)?;
                Some(standalone::simple_decompress::<T::T>(&fs::read(&out)?)?)
            }
            "plain" | "plain-zstd" | "tuned" | "tuned-zstd" => {
                let enc = if mode.starts_with("plain") {
                    Encoding::PLAIN
                } else {
                    tuned
                };
                let codec = if mode.ends_with("-zstd") {
                    zstd()
                } else {
                    Compression::UNCOMPRESSED
                };
                write_parquet::<T>(&out, &values, enc, codec)?;
                Some(read_parquet::<T>(&out)?)
            }
            "pco-copy" => {
                fs::copy(&input, &out)?;
                None
            }
            "pco-to-parquet" => {
                let raw = standalone::simple_decompress::<T::T>(&fs::read(&input)?)?;
                write_parquet::<T>(&out, &raw, tuned, zstd())?;
                None
            }
            "recompress" | "parquet-copy" => {
                transcolumn::convert(&input, &out, transcolumn::Compression::Zstd)?;
                None
            }
            _ => bail!("unknown case {mode}"),
        };
        Ok((stage, decoded))
    };
    // Accumulate enough scheduler ticks even for the two very short copies.
    let repeats = match mode {
        "pco-copy" | "parquet-copy" | "recompress" => 1000,
        _ => 50,
    };
    let ((stage, decoded), stats) = measure::run(repeats, convert)?;
    let path = stage.path().join("result");
    // A transfer ends at the destination file. Only read it back outside the timer.
    let actual = match decoded {
        Some(data) => data,
        None if mode == "pco-copy" => {
            let bytes = fs::read(&path)?;
            ensure!(bytes == fs::read(input)?, "copy changed Pco bytes");
            read_copy(&bytes)?
        }
        None if mode == "recompress" => {
            check_recompression(&input, &path, tuned)?;
            read_parquet::<T>(&path)?
        }
        None => read_parquet::<T>(&path)?,
    };
    ensure!(
        actual
            .into_iter()
            .map(bits)
            .eq(values.into_iter().map(bits)),
        "bit mismatch"
    );
    let size = path.metadata()?.len();
    renamore::rename_exclusive(path, output)?;
    println!("{} {mode} bytes={size} {stats}", T::get_physical_type());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [kind, mode, output] = args.as_slice() else {
        bail!("expected i64|f64 CASE NEW_OUTPUT");
    };
    match kind.as_str() {
        "i64" => run::<Int64Type>(
            integers(),
            |v| v as u64,
            Encoding::DELTA_BINARY_PACKED,
            mode,
            Path::new(output),
        ),
        "f64" => run::<DoubleType>(
            floats(),
            f64::to_bits,
            Encoding::BYTE_STREAM_SPLIT,
            mode,
            Path::new(output),
        ),
        _ => bail!("expected i64 or f64"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_roundtrips_extremes_and_exact_float_bits() -> Result<()> {
        for mode in ["classic3", "classic8", "auto8"] {
            let cfg = config(mode)?;
            let ints = integers();
            let encoded = standalone::simple_compress(&ints, &cfg)?;
            assert!(encoded.starts_with(b"pco!"));
            assert_eq!(standalone::simple_decompress::<i64>(&encoded)?, ints);
            assert!(standalone::simple_decompress::<f64>(&encoded).is_err());
            assert!(standalone::simple_decompress::<i64>(&encoded[..encoded.len() - 1]).is_err());
            let values = floats();
            let encoded = standalone::simple_compress(&values, &cfg)?;
            let actual = standalone::simple_decompress::<f64>(&encoded)?;
            assert!(
                actual
                    .into_iter()
                    .map(f64::to_bits)
                    .eq(values.into_iter().map(f64::to_bits))
            );
        }
        Ok(())
    }

    #[test]
    fn standalone_is_not_a_parquet_page_codec() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.pco");
        let output = dir.path().join("output.parquet");
        let values = floats();
        fs::write(
            &input,
            standalone::simple_compress(&values, &config("auto8")?)?,
        )?;
        assert!(transcolumn::convert(&input, &output, transcolumn::Compression::Zstd).is_err());
        assert!(!output.exists());
        let decoded = standalone::simple_decompress::<f64>(&fs::read(input)?)?;
        write_parquet::<DoubleType>(&output, &decoded, Encoding::BYTE_STREAM_SPLIT, zstd())?;
        let actual = read_parquet::<DoubleType>(&output)?;
        assert!(
            actual
                .into_iter()
                .map(f64::to_bits)
                .eq(values.into_iter().map(f64::to_bits))
        );
        Ok(())
    }
}

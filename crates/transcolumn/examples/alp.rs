//! Linux, single-threaded. Compare two routes to the same Vortex array boundaries.
mod measure;

use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::Encoding,
    column::page::Page,
    data_type::DoubleType,
    decoding::get_decoder,
    encoding::get_encoder,
    schema::{
        parser::parse_message_type,
        types::{ColumnDescPtr, SchemaDescriptor},
    },
};
use transcolumn::parquet_to_vortex::alp::double_page;
use vortex::{
    VortexSessionDefault,
    array::{ExecutionCtx, IntoArray, VortexSessionExecute, arrays::PrimitiveArray},
    encodings::alp::{ALPArray, ALPArrayExt, alp_encode},
    session::VortexSession,
};

const ROWS: usize = 131072;
const REPEATS: usize = 500;

fn reencode(column: &ColumnDescPtr, page: &Page, ctx: &mut ExecutionCtx) -> Result<Vec<ALPArray>> {
    let mut decoder = get_decoder::<DoubleType>(column.clone(), Encoding::ALP)?;
    decoder.set_data(page.buffer().clone(), ROWS)?;
    let size = 1usize << page.buffer()[2];
    let mut values = vec![0.0; size];
    let mut arrays = Vec::new();
    while decoder.values_left() > 0 {
        let n = decoder.get(&mut values)?;
        ensure!(n > 0);
        let floats = PrimitiveArray::from_iter(values[..n].iter().copied());
        arrays.push(alp_encode(floats.as_view(), None, ctx)?);
    }
    Ok(arrays)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().context("expected direct or full")?;
    let case = args.next().context("expected integers or quarters")?;
    let step = match case.as_str() {
        "integers" => 1.0,
        "quarters" => 0.25,
        _ => bail!("expected integers or quarters"),
    };
    let values: Vec<_> = (0..ROWS)
        .map(|i| {
            if i % 257 == 0 {
                f64::from_bits(0x7ff8_0000_0000_0000 | i as u64)
            } else {
                ((i % 4096) as f64 - 2048.0) * step
            }
        })
        .collect();
    let schema = parse_message_type("message test { REQUIRED DOUBLE x; }")?;
    let column = SchemaDescriptor::new(schema.into()).column(0);
    let mut encoder = get_encoder::<DoubleType>(Encoding::ALP, &column)?;
    encoder.put(&values)?;
    let page = Page::DataPageV2 {
        buf: encoder.flush_buffer()?,
        num_values: ROWS as u32,
        encoding: Encoding::ALP,
        num_nulls: 0,
        num_rows: ROWS as u32,
        def_levels_byte_len: 0,
        rep_levels_byte_len: 0,
        is_compressed: false,
        statistics: None,
    };
    drop(encoder);
    let mut ctx = VortexSession::default().create_execution_ctx();
    let convert = || match mode.as_str() {
        "direct" => double_page(&column, &page, &mut ctx),
        "full" => reencode(&column, &page, &mut ctx),
        _ => bail!("expected direct or full"),
    };
    let (arrays, stats) = measure::run(REPEATS, convert)?;
    let size = 1usize << page.buffer()[2];
    ensure!(arrays.len() == ROWS.div_ceil(size));
    let patches: usize = arrays
        .iter()
        .filter_map(|a| a.patches())
        .map(|p| p.indices().len())
        .sum();
    for (array, expected) in arrays.into_iter().zip(values.chunks(size)) {
        let decoded = array.into_array().execute::<PrimitiveArray>(&mut ctx)?;
        let bits = decoded.as_slice::<f64>().iter().map(|x| x.to_bits());
        ensure!(
            bits.eq(expected.iter().map(|x| x.to_bits())),
            "bit mismatch"
        );
    }
    println!(
        "{case} {mode} bytes={} patches={patches} {stats}",
        page.buffer().len()
    );
    Ok(())
}

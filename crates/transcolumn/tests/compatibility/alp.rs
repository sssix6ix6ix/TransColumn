use super::*;
use parquet::{
    column::page::Page,
    decoding::get_decoder,
    schema::types::{ColumnDescPtr, SchemaDescriptor},
};
use transcolumn::parquet_to_vortex::alp::double_page;
use vortex::{
    VortexSessionDefault,
    array::{
        ExecutionCtx, IntoArray, VortexSessionExecute,
        arrays::{Primitive, PrimitiveArray},
    },
    encodings::alp::{ALPArray, ALPArrayExt, ALPArraySlotsExt, Exponents},
    session::VortexSession,
};

fn check_bits(arrays: Vec<ALPArray>, expected: &[f64], ctx: &mut ExecutionCtx) -> Result<()> {
    let mut seen = 0;
    for array in arrays {
        let values = array.into_array().execute::<PrimitiveArray>(ctx)?;
        for value in values.as_slice::<f64>() {
            assert_eq!(value.to_bits(), expected[seen].to_bits(), "row {seen}");
            seen += 1;
        }
    }
    assert_eq!(seen, expected.len());
    Ok(())
}

#[test]
fn parquet_vectors_keep_scales_and_local_exceptions() -> Result<()> {
    let mut ctx = VortexSession::default().create_execution_ctx();
    let mut values: Vec<_> = (0..2049)
        .map(|i| {
            if i < 1024 {
                (i - 512) as f64 / 4.0
            } else {
                (i - 1536) as f64
            }
        })
        .collect();
    values[0] = f64::from_bits(0x7ff8_0000_0000_0042);
    values[1] = -0.0;
    values[1023] = f64::NEG_INFINITY;
    values[1024] = f64::INFINITY;
    values[1025] = f64::from_bits(1);
    values[2048] = f64::from_bits(0xfff8_0000_0000_0055);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("alp.parquet");
    for (version, kind) in [
        (WriterVersion::PARQUET_1_0, PageType::DATA_PAGE),
        (WriterVersion::PARQUET_2_0, PageType::DATA_PAGE_V2),
    ] {
        let schema = parse_message_type("message test { REQUIRED DOUBLE x; }")?;
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::ALP)
            .set_compression(Codec::SNAPPY)
            .set_data_page_row_count_limit(4096)
            .build();
        let mut writer =
            SerializedFileWriter::new(File::create(&path)?, schema.into(), props.into())?;
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        column
            .typed::<DoubleType>()
            .write_batch(&values, None, None)?;
        column.close()?;
        group.close()?;
        writer.close()?;

        let reader = open(&path)?;
        let group = reader.get_row_group(0)?;
        let column = group.metadata().column(0).column_descr();
        let page = group.get_column_page_reader(0)?.get_next_page()?.unwrap();
        let data = page.buffer();
        assert_eq!(
            pages(&path)?,
            [EncodedPage(kind, Encoding::ALP, 2049, data.to_vec())]
        );
        let arrays = double_page(column, &page, &mut ctx)?;
        assert_eq!(
            arrays.iter().map(|a| a.len()).collect::<Vec<_>>(),
            [1024, 1024, 1]
        );
        let offsets: Vec<_> = data[7..19]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| 7 + u32::from_le_bytes(b) as usize)
            .chain([data.len()])
            .collect();
        for (i, special) in [&[0, 1, 1023][..], &[0, 1], &[0]].into_iter().enumerate() {
            let (start, end) = (offsets[i], offsets[i + 1]);
            assert_eq!(
                arrays[i].exponents(),
                Exponents {
                    e: data[start],
                    f: data[start + 1]
                }
            );
            // The writer may also patch finite decimals depending on its sampled scale.
            let count = u16::from_le_bytes(data[start + 2..start + 4].try_into()?) as usize;
            let positions: Vec<_> = data[end - 10 * count..end - 8 * count]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            assert!(special.iter().all(|p| positions.contains(p)));
            let patches = arrays[i].patches().unwrap();
            assert_eq!(
                patches.indices().as_::<Primitive>().as_slice::<u16>(),
                positions
            );
        }
        let decoded = rows(&path)?;
        assert_eq!(decoded.len(), values.len());
        for (i, row) in decoded.iter().enumerate() {
            assert_eq!(row.get_double(0)?.to_bits(), values[i].to_bits(), "row {i}");
        }
        check_bits(arrays, &values, &mut ctx)?;
    }
    Ok(())
}

fn descriptor(field: &str) -> Result<ColumnDescPtr> {
    let schema = parse_message_type(&format!("message test {{ {field} x; }}"))?;
    Ok(SchemaDescriptor::new(schema.into()).column(0))
}

fn page(buf: Vec<u8>, rows: u32) -> Page {
    Page::DataPageV2 {
        buf: buf.into(),
        encoding: Encoding::ALP,
        num_values: rows,
        num_rows: rows,
        num_nulls: 0,
        def_levels_byte_len: 0,
        rep_levels_byte_len: 0,
        is_compressed: false,
        statistics: None,
    }
}

#[test]
fn full_width_for_and_distinct_scales_match_parquet() -> Result<()> {
    let column = descriptor("REQUIRED DOUBLE")?;
    let mut ctx = VortexSession::default().create_execution_ctx();
    // Eight constants (3 * 10 * 0.01 differs from 3 * 0.1), then a short
    // vector spanning the entire signed range with a negative FOR base.
    let mut data = vec![0, 0, 3, 10, 0, 0, 0, 8, 0, 0, 0, 21, 0, 0, 0, 2, 1, 0, 0];
    data.extend(3i64.to_le_bytes());
    data.extend([0, 18, 0, 0, 0]);
    data.extend(i64::MIN.to_le_bytes());
    data.push(64);
    data.extend(0u64.to_le_bytes());
    data.extend(u64::MAX.to_le_bytes());
    let input = page(data, 10);
    let mut decoder = get_decoder::<DoubleType>(column.clone(), Encoding::ALP)?;
    decoder.set_data(input.buffer().clone(), 10)?;
    let mut expected = [0.0; 10];
    assert_eq!(decoder.get(&mut expected)?, 10);
    assert_ne!(expected[0], 3.0 * 0.1);
    let arrays = double_page(&column, &input, &mut ctx)?;
    assert_eq!(arrays[0].exponents(), Exponents { e: 2, f: 1 });
    assert!(arrays[0].patches().is_none());
    assert_eq!(
        arrays[1].encoded().as_::<Primitive>().as_slice::<i64>(),
        &[i64::MIN, i64::MAX]
    );
    check_bits(arrays, &expected, &mut ctx)
}

#[test]
fn large_vector_keeps_indices_across_vortex_execution_chunks() -> Result<()> {
    let mut ctx = VortexSession::default().create_execution_ctx();
    let column = descriptor("REQUIRED DOUBLE")?;
    let mut data = vec![0, 0, 15, 0, 128, 0, 0, 4, 0, 0, 0, 0, 0, 3, 0];
    data.extend((-5i64).to_le_bytes());
    data.push(0);
    let indices = [1023u16, 1024, 32767];
    for index in indices {
        data.extend(index.to_le_bytes());
    }
    let mut expected = vec![-5.0; 32768];
    for (index, patch) in indices.into_iter().zip([-0.0f64, f64::NAN, f64::INFINITY]) {
        data.extend(patch.to_le_bytes());
        expected[index as usize] = patch;
    }
    let arrays = double_page(&column, &page(data, 32768), &mut ctx)?;
    assert_eq!(arrays.len(), 1);
    check_bits(arrays, &expected, &mut ctx)
}

#[test]
fn all_exceptions_preserve_pairs_and_invalid_pages_fail() -> Result<()> {
    let mut ctx = VortexSession::default().create_execution_ctx();
    let column = descriptor("REQUIRED DOUBLE")?;
    let mut data = vec![0, 0, 10, 2, 0, 0, 0, 4, 0, 0, 0, 0, 0, 2, 0];
    data.extend(0u64.to_le_bytes());
    data.extend([0, 1, 0, 0, 0]);
    data.extend((-0.0f64).to_le_bytes());
    data.extend(f64::INFINITY.to_le_bytes());
    let input = page(data.clone(), 2);
    let arrays = double_page(&column, &input, &mut ctx)?;
    check_bits(arrays, &[f64::INFINITY, -0.0], &mut ctx)?;
    let empty = page(vec![0, 0, 10, 0, 0, 0, 0], 0);
    assert!(double_page(&column, &empty, &mut ctx)?.is_empty());
    for field in ["OPTIONAL DOUBLE", "REQUIRED FLOAT", "REPEATED DOUBLE"] {
        assert!(double_page(descriptor(field)?.as_ref(), &input, &mut ctx).is_err());
    }
    for (codec, nulls, levels) in [
        (Encoding::PLAIN, 0, 0),
        (Encoding::ALP, 1, 0),
        (Encoding::ALP, 0, 1),
    ] {
        let mut invalid = input.clone();
        let Page::DataPageV2 {
            encoding,
            num_nulls,
            def_levels_byte_len,
            ..
        } = &mut invalid
        else {
            unreachable!()
        };
        *encoding = codec;
        *num_nulls = nulls;
        *def_levels_byte_len = levels;
        assert!(double_page(&column, &invalid, &mut ctx).is_err());
    }
    for end in 0..data.len() {
        assert!(double_page(&column, &page(data[..end].to_vec(), 2), &mut ctx).is_err());
    }
    for (index, byte) in [
        (0, 1),
        (1, 1),
        (2, 16),
        (3, 3),
        (7, 3),
        (11, 19),
        (12, 1),
        (13, 3),
        (23, 65),
        (24, 2),
        (26, 1),
    ] {
        let mut invalid = data.clone();
        invalid[index] = byte;
        assert!(
            double_page(&column, &page(invalid, 2), &mut ctx).is_err(),
            "byte {index}"
        );
    }
    Ok(())
}

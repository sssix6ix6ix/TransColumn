use std::fs;

use parquet::{
    arrow::arrow_reader::ParquetRecordBatchReaderBuilder,
    basic::{Encoding, PageType},
    encodings::rle::RleDecoder,
    file::reader::{FileReader, SerializedFileReader},
};

use super::{
    proto::{Column, Stream, Type},
    *,
};
use crate::routing::{Format, Options, Route};

// Both STRING columns change encoding. Key 1 then changes meaning from
// "b" to "c" in adjacent dictionaries. No indexes or padding, so each byte
// of the stripe region must be read exactly once, including the empty footer.
fn fixture(last_key: u8, last_length: u8) -> (Vec<u8>, u64) {
    let mut file = b"ORC".to_vec();
    let mut types = vec![Type {
        kind: Some(12),
        subtypes: vec![1, 2, 3, 4],
        names: ["left", "id", "right", "price"].map(String::from).into(),
        ..Default::default()
    }];
    types.extend([7, 3, 7, 14].map(|kind| Type {
        kind: Some(kind),
        ..Default::default()
    }));
    types[4].precision = Some(12);
    types[4].scale = Some(2);
    let mut footer = Footer {
        header_length: Some(3),
        types,
        rows: Some(12),
        ..Default::default()
    };
    let direct = Column {
        encoding: Some(0),
        dictionary_size: None,
    };
    for (rows, dict, label) in [(4, 3, b'a'), (0, 1, 0), (4, 1, b'b'), (4, 1, b'c')] {
        let offset = file.len() as u64;
        let mut meta = StripeFooter {
            columns: vec![direct.clone(); 5],
            ..Default::default()
        };
        if rows > 0 {
            meta.columns[dict] = Column {
                encoding: Some(1),
                dictionary_size: Some(2),
            };
            let mut stream = |column, kind, data: &[u8]| {
                meta.streams.push(Stream {
                    column,
                    kind: Some(kind),
                    length: Some(data.len() as u64),
                });
                file.extend(data);
            };
            let (key, length) = if label == b'c' {
                (last_key, last_length)
            } else {
                (1, 1)
            };
            for column in [1, 3] {
                stream(column, 0, &[255, 0xb0]);
                if column as usize == dict {
                    stream(column, 1, &[253, 1, 0, key]);
                    stream(column, 2, &[254, 0, 1]);
                    stream(column, 3, &[label]);
                } else {
                    stream(column, 1, b"xy");
                    stream(column, 2, &[253, 1, 0, length]);
                }
            }
            let base = (label - b'a') * 8;
            stream(2, 0, &[255, 0xd0]);
            stream(2, 1, &[253, base + 2, base + 4, base + 8]);
            stream(4, 0, &[255, 0x70]);
            stream(4, 1, &[1, 0, 2]); // -0.01, 0, +0.01
            stream(4, 5, &[0, 0, 4]); // scale 2 three times
        }
        footer.stripes.push(Stripe {
            offset,
            rows: Some(rows),
            data_length: file.len() as u64 - offset,
            footer_length: meta.encoded_len() as u64,
            ..Default::default()
        });
        file.extend(meta.encode_to_vec());
    }
    let content = file.len() as u64 - 3;
    footer.content_length = Some(content);
    file.extend(footer.encode_to_vec());
    let postscript = PostScript {
        footer_length: Some(footer.encoded_len() as u64),
        version: vec![0, 11],
        magic: Some("ORC".into()),
        ..Default::default()
    };
    file.extend(postscript.encode_to_vec());
    file.push(postscript.encoded_len() as u8);
    (file, content)
}

fn check_pages(output: &Path) -> Result<()> {
    let reader = SerializedFileReader::new(File::open(output)?)?;
    assert_eq!(reader.num_row_groups(), 3);
    for (i, (dict, label)) in [(2, b'a'), (0, b'b'), (0, b'c')].into_iter().enumerate() {
        let group = reader.get_row_group(i)?;
        assert_eq!(group.metadata().num_rows(), 4);
        let mut direct = group.get_column_page_reader(2 - dict)?;
        let page = direct.get_next_page()?.unwrap();
        assert_eq!(page.encoding(), Encoding::DELTA_LENGTH_BYTE_ARRAY);
        assert_eq!(page.num_values(), 4);
        assert!(page.buffer().ends_with(b"xy"));
        assert!(direct.get_next_page()?.is_none());

        let mut dictionary = group.get_column_page_reader(dict)?;
        let entries = dictionary.get_next_page()?.unwrap();
        assert_eq!(entries.page_type(), PageType::DICTIONARY_PAGE);
        assert_eq!(entries.encoding(), Encoding::PLAIN);
        assert_eq!(entries.num_values(), 2);
        assert_eq!(entries.buffer().as_ref(), [1, 0, 0, 0, label, 0, 0, 0, 0]);
        let page = dictionary.get_next_page()?.unwrap();
        assert_eq!(page.page_type(), PageType::DATA_PAGE);
        assert_eq!(page.encoding(), Encoding::RLE_DICTIONARY);
        assert_eq!(page.num_values(), 4);
        let data = page.buffer();
        let start = 4 + u32::from_le_bytes(data[..4].try_into()?) as usize;
        let mut decoder = RleDecoder::new(data[start]);
        decoder.set_data(data.slice(start + 1..))?;
        let mut keys = [0u32; 3];
        assert_eq!(decoder.get_batch(&mut keys)?, 3);
        assert_eq!(keys, [0, 1, 0]); // ORC [1, NULL, 0, 1]
        assert!(dictionary.get_next_page()?.is_none());
    }
    Ok(())
}

#[test]
fn mixed_stripes_keep_local_keys_and_scalar_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("mixed.orc");
    let output = dir.path().join("mixed.parquet");
    let (source, content) = fixture(1, 1);
    fs::write(&input, source)?;
    let stats = orc_to_parquet(&input, &output)?;
    assert_eq!(stats.stripes_read, 4);
    assert_eq!(stats.stripe_bytes_read, content);
    assert_eq!(stats.reused_bytes, 6);
    assert_eq!(stats.dictionary_bytes, 3);
    check_pages(&output)?;

    let plan = Format::Orc
        .to(Format::Parquet)?
        .plan(&input, Options::default())?;
    assert_eq!(plan.route(), Route::OrcStrings);
    let routed = dir.path().join("routed.parquet");
    plan.execute(&routed)?;
    check_pages(&routed)?;
    let expected = open_orc(input)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(expected.len(), 3);
    for (i, stripe) in expected.iter().enumerate() {
        for size in [1, 3, 8192] {
            let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&routed)?)?
                .with_row_groups(vec![i])
                .with_batch_size(size)
                .build()?;
            let mut start = 0;
            for batch in reader {
                let batch = batch?;
                assert_eq!(batch, stripe.slice(start, batch.num_rows()));
                start += batch.num_rows();
            }
            assert_eq!(start, 4);
        }
    }
    Ok(())
}

#[test]
fn corrupt_last_stripe_never_publishes_or_replaces() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("mixed.orc");
    let output = dir.path().join("mixed.parquet");
    let existing = dir.path().join("existing.parquet");
    fs::write(&existing, b"keep")?;
    for (key, length, message) in [
        (2, 1, "ORC dictionary index"),
        (1, 2, "ORC LENGTH sum differs"),
    ] {
        let (bytes, _) = fixture(key, length);
        fs::write(&input, &bytes)?;
        let plan = Format::Orc
            .to(Format::Parquet)?
            .plan(&input, Options::default())?;
        for error in [
            plan.execute(&output).unwrap_err(),
            orc_to_parquet(&input, &existing).unwrap_err(),
        ] {
            let reason = format!("{error:#}");
            assert!(
                reason.contains("ORC stripe 3") && reason.contains(message),
                "{reason}"
            );
        }
        assert!(!output.exists());
        assert_eq!(fs::read(&existing)?, b"keep");
        assert_eq!(fs::read(&input)?, bytes);
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    }
    Ok(())
}

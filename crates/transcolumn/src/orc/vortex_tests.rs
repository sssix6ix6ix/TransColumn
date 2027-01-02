//! A writer normally sorts all dictionaries alike. Build the stripes directly
//! to force different meanings of the same key in adjacent dictionary blocks.
use std::fs;

use arrow_array::{Array, cast::AsArray, types::UInt32Type};
use vortex::{
    VortexSessionDefault,
    array::{
        VortexSessionExecute,
        arrays::{Dict, Struct, dict::DictArraySlotsExt, struct_::StructArrayExt},
    },
    arrow::ExecuteArrowExt,
    file::OpenOptionsSessionExt,
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::scan::split_by::SplitBy,
    session::VortexSession,
};

use super::{
    proto::{Column, Stream, Type},
    *,
};
use crate::routing::{Format, Options, Route};

fn fixture(last_keys: &[u8], last_entry: &[u8]) -> Vec<u8> {
    let mut file = b"ORC".to_vec();
    let mut footer = Footer {
        header_length: Some(3),
        types: vec![
            Type {
                kind: Some(12),
                subtypes: vec![1, 2],
                names: vec!["s".into(), "id".into()],
                ..Default::default()
            },
            Type {
                kind: Some(7),
                ..Default::default()
            },
            Type {
                kind: Some(3),
                ..Default::default()
            },
        ],
        rows: Some(20),
        ..Default::default()
    };
    let mut stripe =
        |encoding, dictionary_size, present, data: &[u8], lengths: &[u8], entries: &[u8]| {
            let offset = file.len() as u64;
            let direct = Column {
                encoding: Some(0),
                dictionary_size: None,
            };
            let mut meta = StripeFooter {
                columns: vec![
                    direct.clone(),
                    Column {
                        encoding: Some(encoding),
                        dictionary_size,
                    },
                    direct,
                ],
                ..Default::default()
            };
            let mut stream = |column, kind, bytes: &[u8]| {
                meta.streams.push(Stream {
                    column,
                    kind: Some(kind),
                    length: Some(bytes.len() as u64),
                });
                file.extend_from_slice(bytes);
            };
            stream(1, 0, &[255, present]);
            stream(1, 1, data);
            stream(1, 2, lengths);
            if dictionary_size.is_some() {
                stream(1, 3, entries);
            }
            stream(2, 1, &[252, 2, 4, 6, 8]); // signed RLEv1, 1..=4
            footer.stripes.push(Stripe {
                offset,
                data_length: file.len() as u64 - offset,
                footer_length: meta.encoded_len() as u64,
                rows: Some(4),
                ..Default::default()
            });
            file.extend(meta.encode_to_vec());
        };
    // Both DATA runs encode [1, NULL, 0, 1]. LENGTH reverses ["", "x"].
    stripe(1, Some(2), 0xb0, &[253, 1, 0, 1], &[254, 0, 1], b"x");
    stripe(3, Some(2), 0xb0, &[0x40, 2, 0xa0], &[0x40, 1, 0x80], b"x");
    stripe(0, None, 0xb0, b"yz", &[253, 1, 1, 0], b"");
    stripe(1, Some(0), 0, &[], &[], b"");
    stripe(1, Some(2), 0xb0, last_keys, &[254, 0, 1], last_entry);
    footer.content_length = Some(file.len() as u64 - 3);
    file.extend(footer.encode_to_vec());
    let ps = PostScript {
        footer_length: Some(footer.encoded_len() as u64),
        version: vec![0, 12],
        magic: Some("ORC".into()),
        ..Default::default()
    };
    file.extend(ps.encode_to_vec());
    file.push(ps.encoded_len() as u8);
    file
}

#[test]
fn stripe_keys_borrow_the_original_string_buffer() -> Result<()> {
    let entries = StringArray::from(vec!["foo", "bar"]);
    let ptr = entries.value(1).as_ptr();
    let array = dictionary::Dictionary {
        entries,
        data: vec![253, 1, 0, 1],
        valid: Some(rle::present(&[255, 0xb0], 4)?),
        v2: false,
    }
    .into_array(4)?;
    let dictionary = array.as_dictionary::<UInt32Type>();
    assert_eq!(
        dictionary.values().as_string::<i32>().value(1).as_ptr(),
        ptr
    );
    Ok(())
}

#[test]
fn keeps_the_stripe_dictionary_and_only_its_own_keys() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("input.orc");
    let dst = dir.path().join("out.vortex");
    fs::write(&src, fixture(&[253, 1, 0, 1], b"x"))?;
    let plan = Format::Orc
        .to(Format::Vortex)?
        .plan(&src, Options::default())?;
    assert_eq!(plan.route(), Route::OrcStrings);
    plan.execute(&dst)?;
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().open_path(&dst))?;
    let mut groups = file
        .scan()?
        .with_split_by(SplitBy::Layout)
        .into_array_iter(&runtime)?;
    let mut ctx = session.create_execution_ctx();
    let mut reader = open_orc(&src)?;
    for index in 0..5 {
        let stripe = reader.encoded_stripe()?.unwrap();
        let group = groups.next().unwrap()?;
        let rows = group.as_opt::<Struct>().unwrap();
        let column = rows.unmasked_field(0);
        assert_eq!(column.len(), 4);
        if index == 2 {
            assert_eq!(stripe.column(0).data_type(), &DataType::Utf8);
            continue;
        }
        let dict = column.as_opt::<Dict>().unwrap();
        let restored = column
            .clone()
            .execute_arrow(Some(stripe.schema_ref().field(0)), &mut ctx)?;
        let array = restored.as_dictionary::<UInt32Type>();
        let original = stripe.column(0).as_dictionary::<UInt32Type>();
        assert_eq!(array.keys(), original.keys());
        assert_eq!(array.values(), original.values());
        if index == 3 {
            assert_eq!(array.null_count(), 4);
            assert_eq!(dict.values().len(), 0);
        } else {
            let entries = if index == 1 { ["x", ""] } else { ["", "x"] };
            assert_eq!(
                array
                    .values()
                    .as_string::<i32>()
                    .iter()
                    .flatten()
                    .collect::<Vec<_>>(),
                entries
            );
            assert_eq!(
                array.keys().iter().collect::<Vec<_>>(),
                [Some(1), None, Some(0), Some(1)]
            );
        }
    }
    assert!(groups.next().is_none());
    let expected = open_orc(src)?.collect::<Result<Vec<_>, _>>()?;
    let actual = crate::open_vortex(dst)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn rejects_corrupt_final_stripe_without_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("input.orc");
    let dst = dir.path().join("out.vortex");
    for (input, fragment) in [
        (
            fixture(&[253, 1, 0, 1], b"\xff"),
            "invalid ORC DICTIONARY_DATA",
        ),
        (fixture(&[253, 1, 0, 2], b"x"), "ORC dictionary index"),
        (fixture(&[253, 1], b"x"), "ORC dictionary DATA"),
        (
            fixture(&[252, 1, 0, 1, 1], b"x"),
            "excess ORC dictionary DATA",
        ),
    ] {
        fs::write(&src, input)?;
        let plan = Format::Orc
            .to(Format::Vortex)?
            .plan(&src, Options::default())?;
        let error = plan.execute(&dst).unwrap_err();
        assert!(format!("{error:#}").contains(fragment), "{error:#}");
        assert!(!dst.exists());
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

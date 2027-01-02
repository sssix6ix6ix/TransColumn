#![cfg(feature = "ipc")]

use std::{fs::File, io::Cursor};

use anyhow::Result;
use arrow_array::{
    Array, RecordBatch,
    cast::AsArray,
    types::{Int8Type, Int32Type},
};
use arrow_ipc::{
    reader::{FileReader, StreamReader},
    writer::FileWriter,
};
use arrow_schema::{DataType, UnionMode};
use transcolumn::ipc_to_parquet;

fn colors() -> Result<Vec<RecordBatch>> {
    let input = Cursor::new(include_bytes!("fixtures/enum.arrows"));
    Ok(StreamReader::try_new(input, None)?.collect::<Result<_, _>>()?)
}

fn nested() -> Result<Vec<RecordBatch>> {
    let input = Cursor::new(include_bytes!("fixtures/nested.arrow"));
    Ok(FileReader::try_new(input, None)?.collect::<Result<_, _>>()?)
}

#[test]
fn enum_keys_are_local_to_the_current_dictionary() -> Result<()> {
    let batches = colors()?;
    assert_eq!(batches.len(), 2);
    let expected = [
        [Some("red"), None, Some(""), Some("blue")],
        [Some("blue"), None, Some("red"), Some("green")],
    ];
    // Inspect both batches after reading the replacement dictionary.
    for (batch, labels) in batches.iter().zip(expected) {
        let colors = batch["color"].as_dictionary::<Int8Type>();
        let values = colors.values().as_string::<i32>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.len(), 3);
        assert!(colors.keys_iter().eq([Some(0), None, Some(2), Some(1)]));
        let decoded = colors.keys_iter().map(|key| key.map(|k| values.value(k)));
        assert!(decoded.eq(labels));
    }
    Ok(())
}

#[test]
fn container_validity_is_independent_of_lengths_and_child_nulls() -> Result<()> {
    let batches = nested()?;
    assert_eq!(batches.len(), 2);
    for (i, batch) in batches.iter().enumerate() {
        assert_eq!((batch.num_columns(), batch.num_rows()), (6, 4));
        let list = batch["items"].as_list::<i32>();
        let map = batch["attrs"].as_map();
        for container in [list as &dyn Array, map as &dyn Array] {
            assert_eq!(container.null_count(), 1);
            assert!(container.is_null([0, 3][i]));
        }
        assert_eq!(list.value_offsets(), [[0, 0, 0, 3, 4], [0, 0, 1, 3, 3]][i]);
        let items = list.values().as_primitive::<Int32Type>();
        let expected: &[Option<i32>] = match i {
            0 => &[Some(5), None, Some(-2), None],
            _ => &[Some(0), None, Some(2)],
        };
        assert_eq!(items.iter().collect::<Vec<_>>(), expected);

        assert_eq!(map.value_offsets(), [[0, 0, 0, 2, 3], [0, 0, 1, 2, 2]][i]);
        assert!(!map.entries_field().is_nullable());
        assert!(!map.entries_fields().0.is_nullable());
        let keys = map.keys().as_string::<i32>();
        let values = map.values().as_primitive::<Int32Type>();
        assert_eq!(keys.null_count(), 0);
        let entries = values.iter().enumerate().map(|(j, v)| (keys.value(j), v));
        let expected: &[(&str, Option<i32>)] = match i {
            0 => &[("z", Some(2)), ("a", None), ("k", None)],
            _ => &[("", Some(0)), ("k", Some(-3))],
        };
        assert_eq!(entries.collect::<Vec<_>>(), expected);

        let pair = batch["pair"].as_struct();
        assert_eq!(pair.column_names(), ["n", "s"]);
        assert!(pair.is_null(0));
        assert_eq!(pair.null_count(), 1);
        let numbers = pair.column(0).as_primitive::<Int32Type>();
        let strings = pair.column(1).as_string::<i32>();
        if i == 0 {
            // These children exist but are masked by the parent.
            assert_eq!(numbers.iter().next(), Some(Some(99)));
            assert_eq!(strings.iter().next(), Some(Some("hidden")));
        }
        let visible = numbers.iter().zip(strings.iter()).skip(1);
        let expected = [
            [(None, None), (Some(0), Some("")), (Some(1), None)],
            [(None, Some("x")), (Some(-1), Some("")), (None, None)],
        ];
        assert_eq!(visible.collect::<Vec<_>>(), expected[i]);

        let empty = batch["empty"].as_struct();
        assert_eq!(empty.num_columns(), 0);
        let valid = [[true, false, true, true], [false, true, true, false]];
        assert!((0..4).map(|r| empty.is_valid(r)).eq(valid[i]));
    }
    Ok(())
}

#[test]
fn dense_and_sparse_union_keep_the_tag_even_for_null_payloads() -> Result<()> {
    let batches = nested()?;
    assert_eq!(batches.len(), 2);
    for (i, batch) in batches.iter().enumerate() {
        for (name, mode) in [("dense", UnionMode::Dense), ("sparse", UnionMode::Sparse)] {
            let union = batch[name].as_union();
            assert!(matches!(union.data_type(), DataType::Union(_, m) if *m == mode));
            let names = union
                .fields()
                .iter()
                .map(|(tag, f)| (tag, f.name().as_str()));
            assert!(names.eq([(3, "number"), (7, "text")]));
            let tags = [[3, 7, 3, 7], [3, 7, 7, 3]];
            assert_eq!(union.type_ids().as_ref(), tags[i]);
            let offsets = if mode == UnionMode::Dense {
                [0, 0, 1, 1]
            } else {
                [0, 1, 2, 3]
            };
            assert!((0..4).map(|r| union.value_offset(r)).eq(offsets));
            let numbers = union.child(3).as_primitive::<Int32Type>();
            let strings = union.child(7).as_string::<i32>();
            let chosen = |tag| {
                (0..4)
                    .filter(move |&r| union.type_id(r) == tag)
                    .map(|r| union.value_offset(r))
            };
            let ints = chosen(3).map(|j| numbers.is_valid(j).then(|| numbers.value(j)));
            let texts = chosen(7).map(|j| strings.is_valid(j).then(|| strings.value(j)));
            assert!(ints.eq([[Some(-1), Some(0)], [None, Some(7)]][i]));
            assert!(texts.eq([[Some(""), None], [Some("x"), Some("")]][i]));
        }
    }
    Ok(())
}

#[test]
fn flat_converter_rejects_each_field_before_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("single.arrow");
    let output = dir.path().join("out.parquet");
    // A stream would fail the file signature check, hiding the schema error.
    for batch in nested()? {
        for (i, field) in batch.schema().fields().iter().enumerate() {
            let single = batch.project(&[i])?;
            let mut writer = FileWriter::try_new(File::create(&input)?, &single.schema())?;
            writer.write(&single)?;
            writer.finish()?;
            let error = ipc_to_parquet(&input, &output).unwrap_err().to_string();
            assert!(
                error.contains("unsupported IPC field") && error.contains(field.name()),
                "{error}"
            );
            assert!(!output.exists());
        }
    }
    Ok(())
}

#[test]
fn enum_batches_convert_separately_but_cannot_replace_the_dictionary() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("single.arrow");
    let batches = colors()?;
    for (i, batch) in batches.iter().enumerate() {
        let output = dir.path().join(format!("{i}.parquet"));
        let mut writer = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
        writer.write(batch)?;
        writer.finish()?;
        ipc_to_parquet(&input, &output)?;
        assert_eq!(&transcolumn::open_parquet(output)?.next().unwrap()?, batch);
    }
    let combined = dir.path().join("combined.parquet");
    let reader =
        arrow_array::RecordBatchIterator::new(batches.iter().cloned().map(Ok), batches[0].schema());
    let err = transcolumn::write_parquet(reader, &combined).unwrap_err();
    assert!(err.to_string().contains("replacement dictionary"), "{err}");
    assert!(!combined.exists());
    Ok(())
}

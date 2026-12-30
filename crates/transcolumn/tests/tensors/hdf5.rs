use std::fs;

use anyhow::Result;
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use hdf5::{File, filters::Filter};
use transcolumn::{
    hdf5::{from_ipc, from_parquet, open, write},
    routing::files::FileFormat,
    write_ipc,
};

#[test]
fn named_dataset_survives_both_tables_with_partial_slices_and_chunk_edges() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("without_suffix");
    let source = File::create_excl(&input)?;
    source.new_dataset::<u8>().shape([1, 2]).create("other")?;
    let expected: Vec<_> = (0..8193 * 3).map(|n| n - 500).collect();
    let data = source
        .new_dataset::<i32>()
        .shape([8193, 3])
        .chunk([128, 2])
        .shuffle()
        .deflate(5)
        .fletcher32()
        .fill_value(-9999_i32)
        .create("run/samples")?;
    data.write_raw(&expected)?;
    drop(data);
    source.close()?;
    let before = fs::read(&input)?;
    assert_eq!(FileFormat::input(&input, None)?, FileFormat::Hdf5);
    let read = || open(&input, "/run/samples", "features", 8192);
    let mut stream = read()?;
    let schema = stream.schema();
    let metadata: serde_json::Value =
        serde_json::from_str(&schema.field(0).metadata()["transcolumn.hdf5"])?;
    assert_eq!(metadata["dataset"], "/run/samples");
    assert_eq!(stream.next().unwrap()?.num_rows(), 8192);
    assert_eq!(stream.next().unwrap()?.num_rows(), 1);
    assert!(stream.next().is_none());
    let ipc = dir.path().join("table.ipc");
    let pq = dir.path().join("table.parquet");
    write_ipc(read()?, &ipc)?;
    read()?.write_parquet(&pq)?;
    let a = dir.path().join("from-ipc.h5");
    let b = dir.path().join("from-parquet.hdf5");
    from_ipc(&ipc, &a, "/archive/data", "features", None)?;
    from_parquet(&pq, &b, "/archive/data", "features", None, 117)?;
    for path in [&a, &b] {
        let file = File::open(path)?;
        assert_eq!(file.member_names()?, ["archive"]);
        let restored = file.dataset("/archive/data")?;
        assert_eq!(restored.shape(), [8193, 3]);
        assert!(restored.dtype()?.is::<i32>());
        assert_eq!(restored.chunk().unwrap(), [128, 2]);
        assert_eq!(
            restored.filters(),
            [Filter::Shuffle, Filter::Deflate(5), Filter::Fletcher32]
        );
        assert_eq!(
            restored.create_plist()?.get_fill_value_as::<i32>()?,
            Some(-9999)
        );
        assert_eq!(restored.read_raw::<i32>()?, expected);
    }
    let published = fs::read(&a)?;
    assert!(from_ipc(&ipc, &a, "/archive/data", "features", None).is_err());
    assert_eq!(fs::read(a)?, published);
    assert_eq!(fs::read(input)?, before);
    Ok(())
}

#[test]
fn require_local_fixed_numeric_dataset_before_streaming() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("arrays.h5");
    let source = File::create_excl(&input)?;
    source
        .new_dataset::<i64>()
        .shape([2, 2])
        .create("group/data")?;
    source.link_soft("/group", "alias")?;
    source.link_external("unavailable.h5", "/data", "external")?;
    source.new_dataset::<f32>().shape([4]).create("vector")?;
    source
        .new_dataset::<i32>()
        .shape((1.., 3))
        .create("growing")?;
    source
        .new_dataset::<bool>()
        .shape([2, 2])
        .create("boolean")?;
    source
        .new_dataset::<i32>()
        .shape([2, 2])
        .create("units")?
        .new_attr::<u8>()
        .create("scale")?;
    source.close()?;
    for path in [
        "",
        "/",
        "group/data",
        "/group/",
        "/group//data",
        "/group/./data",
        "/../data",
        "/missing",
        "/group",
        "/alias/data",
        "/external",
        "/vector",
        "/boolean",
        "/growing",
        "/units",
    ] {
        assert!(open(&input, path, "values", 1).is_err(), "accepted {path}");
    }
    assert!(open(&input, "/group/data", "values", 0).is_err());
    Ok(())
}

#[test]
fn failed_write_drops_staging_and_invalid_properties_are_never_published() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("bad.h5");
    let read = || {
        transcolumn::matrix::Reader::try_new(
            &b"abcd"[..],
            "v",
            transcolumn::matrix::Layout::try_new(
                arrow_schema::DataType::UInt8,
                [2, 2],
                transcolumn::matrix::Order::RowMajor,
                transcolumn::matrix::ByteOrder::Little,
            )?,
            1,
        )
    };
    for shape in [[0, 1], [1, 3], [3, 1], [usize::MAX, usize::MAX]] {
        assert!(write(read()?, &output, "/data", "v", Some(shape), None).is_err());
    }
    let mut source = read()?;
    let schema = source.schema();
    let short = RecordBatchIterator::new([source.next().unwrap()].into_iter(), schema.clone());
    assert!(write(short, &output, "/data", "v", None, None).is_err());
    let mut field = schema.field(0).clone();
    field
        .metadata_mut()
        .insert("transcolumn.hdf5".to_owned(), "{}".to_owned());
    let altered = std::sync::Arc::new(arrow_schema::Schema::new(vec![field]));
    let batch = RecordBatch::try_new(altered.clone(), source.next().unwrap()?.columns().to_vec())?;
    let broken = RecordBatchIterator::new([Ok(batch)].into_iter(), altered);
    let err = write(broken, &output, "/data", "v", None, None).unwrap_err();
    assert!(format!("{err:#}").contains("invalid HDF5 field metadata"));
    assert_eq!(dir.path().read_dir()?.count(), 0);
    Ok(())
}

#[test]
fn contiguous_empty_axes_retain_shape_and_scalar_type() -> Result<()> {
    for shape in [[0, 3], [4, 0], [0, 0]] {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("empty.h5");
        let file = File::create_excl(&input)?;
        file.new_dataset::<u16>()
            .shape(shape)
            .no_chunk()
            .create("a")?;
        file.close()?;
        let read = || open(&input, "/a", "v", 2);
        let ipc = dir.path().join("empty.ipc");
        let pq = dir.path().join("empty.parquet");
        write_ipc(read()?, &ipc)?;
        read()?.write_parquet(&pq)?;
        let a = dir.path().join("ipc.h5");
        let b = dir.path().join("pq.h5");
        from_ipc(&ipc, &a, "/a", "v", None)?;
        from_parquet(&pq, &b, "/a", "v", None, 2)?;
        for path in [a, b] {
            let data = File::open(path)?.dataset("a")?;
            assert_eq!(data.shape(), shape);
            assert_eq!(data.chunk(), None);
            assert!(data.dtype()?.is::<u16>());
        }
    }
    Ok(())
}

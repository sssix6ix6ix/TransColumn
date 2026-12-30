use transcolumn::routing::Capabilities;

fn cell<'a>(text: &'a str, input: &str, output: &str) -> &'a str {
    let mut grid = text.lines();
    let column = grid
        .next()
        .unwrap()
        .split('|')
        .position(|s| s.trim() == output)
        .unwrap();
    let row = grid
        .find(|line| {
            line.split('|')
                .nth(1)
                .is_some_and(|name| name.trim() == input)
        })
        .unwrap();
    row.split('|').nth(column).unwrap().trim()
}

#[cfg(not(feature = "ipc"))]
#[test]
fn reduced_build_omits_ipc_routes() {
    let table = Capabilities.to_string();
    assert_eq!(cell(&table, "Parquet", "Parquet"), "П");
    assert_eq!(cell(&table, "IpcFile", "Parquet"), "—");
    assert_eq!(cell(&table, "Parquet", "IpcFile"), "—");
    assert_eq!(
        cell(&table, "Parquet", "Vortex") != "—",
        cfg!(feature = "vortex")
    );
    assert!(!table.contains("write_ipc"));
}

#[cfg(feature = "ipc")]
#[test]
fn file_grid_distinguishes_readers_writers_and_features() {
    let table = Capabilities.to_string();
    assert_eq!(cell(&table, "parquet", "parquet"), "П");
    assert_eq!(cell(&table, "ipc", "parquet"), "Ч");
    assert_eq!(cell(&table, "parquet", "ipc"), "А");
    assert_eq!(cell(&table, "ipc", "jsonl"), "А");
    assert_eq!(cell(&table, "ipc", "npy"), "А");
    assert_eq!(cell(&table, "npy", "parquet"), "А");
    assert_eq!(cell(&table, "jsonl", "ipc"), "—");
    assert!(table.contains("json_lines::Reader::try_new"));
    for (name, enabled) in [
        ("orc", cfg!(feature = "orc")),
        ("pg-copy", cfg!(feature = "pg-copy-parquet")),
        ("hdf5", cfg!(feature = "hdf5")),
        ("zarr", cfg!(feature = "zarr")),
        ("lance", cfg!(feature = "lance")),
        ("clickhouse-native", cfg!(feature = "clickhouse-native")),
        ("vortex", cfg!(feature = "vortex")),
    ] {
        assert_eq!(cell(&table, name, "parquet") != "—", enabled, "{name}");
    }
    if cfg!(feature = "clickhouse-native") {
        assert_eq!(cell(&table, "clickhouse-native", "parquet"), "А");
    }
    if cfg!(feature = "vortex") {
        assert_eq!(cell(&table, "avro", "vortex"), "А");
        assert_eq!(cell(&table, "ipc", "vortex"), "Ч");
    }
    assert_eq!(cell(&table, "parquet", "pg-copy"), "—");
    assert_eq!(cell(&table, "parquet", "orc"), "—");
    assert_eq!(
        cell(&table, "pg-copy", "ipc") != "—",
        cfg!(feature = "pg-copy-arrow")
    );
}

#[cfg(feature = "ipc")]
#[test]
fn array_routes_agree_with_plans_without_opening_files() {
    use FileFormat::{Hdf5, Npy, SafeTensors, Zarr};
    use std::path::Path;
    use transcolumn::routing::files::{FileFormat, FileOptions};
    for &(_, from) in FileFormat::NAMES {
        for &(_, to) in FileFormat::NAMES {
            if ![from, to]
                .iter()
                .any(|f| matches!(f, Hdf5 | Npy | SafeTensors | Zarr))
            {
                continue;
            }
            let options = FileOptions {
                dataset: [from, to].contains(&Hdf5).then(|| "/values".into()),
                tensor: [from, to].contains(&SafeTensors).then(|| "values".into()),
                chunks: (to == Zarr).then_some([1, 1]),
                ..Default::default()
            };
            let plan = options.plan(Path::new("unused"), from, to);
            assert_eq!(
                from.preferred_route(to),
                plan.ok().map(|p| p.route()),
                "{from:?} → {to:?}"
            );
        }
    }
}

//! Resolve built-in file formats from short signatures or a filename.
//! The selected reader remains responsible for validating the whole file.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

use super::{Format, Options, Plan, Route};

/// Named file endpoints, including adapters and single-matrix containers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FileFormat {
    Parquet,
    Ipc,
    Orc,
    Vortex,
    PostgresCopy,
    Avro,
    ClickHouseNative,
    Lance,
    JsonLines,
    Hdf5,
    Npy,
    SafeTensors,
    Zarr,
}

impl FileFormat {
    /// Names for explicit format selection, independent of path suffixes.
    pub const NAMES: &[(&str, Self)] = &[
        ("parquet", Self::Parquet),
        ("ipc", Self::Ipc),
        ("orc", Self::Orc),
        ("vortex", Self::Vortex),
        ("pg-copy", Self::PostgresCopy),
        ("avro", Self::Avro),
        ("clickhouse-native", Self::ClickHouseNative),
        ("lance", Self::Lance),
        ("jsonl", Self::JsonLines),
        ("hdf5", Self::Hdf5),
        ("npy", Self::Npy),
        ("safetensors", Self::SafeTensors),
        ("zarr", Self::Zarr),
    ];

    fn extension(path: &Path) -> Option<Self> {
        let suffix = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match suffix.as_str() {
            "parquet" | "pq" => Self::Parquet,
            "arrow" | "ipc" | "feather" => Self::Ipc,
            "orc" => Self::Orc,
            "vortex" | "vtx" => Self::Vortex,
            "copy" | "pgcopy" => Self::PostgresCopy,
            "avro" => Self::Avro,
            "native" => Self::ClickHouseNative,
            "lance" => Self::Lance,
            "jsonl" | "ndjson" => Self::JsonLines,
            "h5" | "hdf5" => Self::Hdf5,
            "npy" => Self::Npy,
            "safetensors" => Self::SafeTensors,
            "zarr" => Self::Zarr,
            _ => return None,
        })
    }

    /// A signature takes priority over a suffix. For Native and SafeTensors
    /// there is no magic to verify. An explicit request must let that reader
    /// validate its data, even when payload bytes resemble another signature.
    pub fn input(path: &Path, explicit: Option<Self>) -> Result<Self> {
        if let Some(format @ (Self::ClickHouseNative | Self::SafeTensors)) = explicit {
            return Ok(format);
        }
        let hint = explicit.or_else(|| Self::extension(path));
        let detected = signature(path, hint)
            .with_context(|| format!("checking input signature of {}", path.display()))?;
        if let Some(actual) = detected {
            if let Some(expected) = explicit {
                ensure!(
                    actual == expected,
                    "input signature identifies {actual:?}, expected {expected:?}"
                );
            }
            return Ok(actual);
        }
        let format = hint.with_context(|| {
            format!(
                "cannot infer input format of {}: no known signature or extension",
                path.display()
            )
        })?;
        ensure!(
            matches!(
                format,
                Self::ClickHouseNative | Self::SafeTensors | Self::JsonLines
            ),
            "missing {format:?} signature in {}",
            path.display()
        );
        Ok(format)
    }

    /// Resolve the destination without opening or creating it.
    pub fn output(path: &Path, explicit: Option<Self>) -> Result<Self> {
        explicit.or_else(|| Self::extension(path)).with_context(|| {
            format!(
                "cannot infer output format of {}: missing or unknown extension",
                path.display()
            )
        })
    }

    fn table(self) -> Result<Format> {
        Ok(match self {
            Self::Ipc => Format::IpcFile,
            Self::Parquet => Format::Parquet,
            Self::Orc => Format::Orc,
            Self::Vortex => Format::Vortex,
            Self::PostgresCopy => Format::PostgresCopy,
            Self::ClickHouseNative => Format::ClickHouseNative,
            Self::Avro => crate::avro::FORMAT,
            Self::JsonLines => crate::json_lines::OUTPUT,
            #[cfg(feature = "lance")]
            Self::Lance => crate::lance::FILE,
            _ => bail!("{self:?} is not a table format in this build"),
        })
    }

    fn table_conversion(self, target: Self) -> Result<super::Conversion> {
        self.table()?.to(target.table()?)
    }

    /// Best available file route before opening the input. Matrix containers
    /// project one array to a FixedSizeList column, outside flat table routing.
    pub fn preferred_route(self, target: Self) -> Option<Route> {
        use FileFormat::*;
        match (self, target) {
            (Npy | SafeTensors, Ipc | Parquet) | (Ipc | Parquet, Npy | SafeTensors) => {
                Some(Route::Arrow)
            }
            #[cfg(feature = "hdf5")]
            (Hdf5, Ipc | Parquet) | (Ipc | Parquet, Hdf5) => Some(Route::Arrow),
            #[cfg(feature = "zarr")]
            (Zarr, Ipc | Parquet) | (Ipc | Parquet, Zarr) => Some(Route::Arrow),
            _ => {
                // A generic writer can reuse encodings that a particular reader
                // never emits. Native strings are Binary, not Utf8.
                let route = self.table_conversion(target).ok()?.preferred_route();
                Some(match (self, route) {
                    (ClickHouseNative, Route::Utf8Buffers)
                    | (ClickHouseNative | Avro | Lance | Orc, Route::VortexEncodings) => {
                        Route::Arrow
                    }
                    _ => route,
                })
            }
        }
    }

    /// Check codec applicability using the same routes as explicit table plans.
    pub fn accepts_compression(self, target: Self) -> bool {
        self.table_conversion(target)
            .is_ok_and(super::Conversion::accepts_compression)
    }
}

fn signature(path: &Path, hint: Option<FileFormat>) -> Result<Option<FileFormat>> {
    use FileFormat::*;
    let info = path.metadata()?;
    if info.is_dir() {
        return Ok(path.join("zarr.json").is_file().then_some(Zarr));
    }
    ensure!(info.is_file(), "expected a regular file");
    let mut file = File::open(path)?;
    let mut prefix = [0; crate::pg_copy::SIGNATURE.len()];
    let n = info.len().min(prefix.len() as u64) as usize;
    file.read_exact(&mut prefix[..n])?;
    let header = [
        (b"PAR1".as_slice(), Parquet),
        (b"ARROW1", Ipc),
        (b"VTXF", Vortex),
        (b"ORC", Orc),
        (crate::pg_copy::SIGNATURE, PostgresCopy),
        (crate::avro::MAGIC, Avro),
        (b"\x89HDF\r\n\x1a\n", Hdf5),
        (crate::npy::MAGIC, Npy),
    ]
    .into_iter()
    .find_map(|(magic, format)| prefix[..n].starts_with(magic).then_some(format));
    // A Lance file may start with arbitrary column data. Conversely, a Native
    // block or a tensor's payload can end in bytes resembling a Lance footer.
    if info.len() >= 40
        && (hint == Some(Lance)
            || (header.is_none() && !matches!(hint, Some(SafeTensors | ClickHouseNative))))
    {
        let mut trailer = [0; 8];
        file.seek(SeekFrom::End(-8))?;
        file.read_exact(&mut trailer)?;
        if &trailer == b"\x02\0\x02\0LANC" {
            return Ok(Some(Lance));
        }
    }
    Ok(header)
}

/// Options for tables and for selecting one matrix in an array container.
#[derive(Default)]
pub struct FileOptions {
    pub table: Options,
    /// Absolute path of the selected HDF5 dataset.
    pub dataset: Option<String>,
    pub tensor: Option<String>,
    pub column: Option<String>,
    pub chunks: Option<[usize; 2]>,
}

impl FileOptions {
    /// Keep matrix projection separate from flat table schema validation.
    pub fn plan(self, input: &Path, from: FileFormat, to: FileFormat) -> Result<Plan> {
        use FileFormat::*;
        ensure!(
            self.dataset.is_none() || from == Hdf5 || to == Hdf5,
            "dataset requires HDF5"
        );
        if !matches!(from, Hdf5 | Npy | SafeTensors | Zarr)
            && !matches!(to, Hdf5 | Npy | SafeTensors | Zarr)
        {
            ensure!(self.tensor.is_none(), "tensor requires SafeTensors");
            ensure!(
                self.column.is_none(),
                "column requires HDF5, NPY, Zarr or SafeTensors"
            );
            ensure!(self.chunks.is_none(), "chunks require HDF5 or Zarr output");
            return from.table_conversion(to)?.plan(input, self.table);
        }
        ensure!(
            self.table.compression.is_none(),
            "matrix conversion does not accept compression"
        );
        #[cfg(feature = "clickhouse-native")]
        ensure!(
            self.table.native_revision.is_none(),
            "matrix conversion does not accept a Native revision"
        );
        #[cfg(feature = "pg-copy-arrow")]
        ensure!(
            self.table.copy.is_none(),
            "matrix conversion does not accept a COPY schema"
        );
        ensure!(
            self.chunks.is_none() || matches!(to, Hdf5 | Zarr),
            "chunks require HDF5 or Zarr output"
        );

        self.plan_matrix(input, from, to)
    }

    fn plan_matrix(self, input: &Path, from: FileFormat, to: FileFormat) -> Result<Plan> {
        use FileFormat::*;
        const ROWS: usize = 8192;
        let input = input.to_owned();
        if from == SafeTensors || to == SafeTensors {
            use crate::safetensors;
            let tensor = self
                .tensor
                .context("a tensor name is required for SafeTensors")?;
            let column = self.column.unwrap_or_else(|| tensor.clone());
            return Ok(match (from, to) {
                (SafeTensors, Ipc) => Plan::new(Route::Arrow, move |out| {
                    crate::write_ipc(safetensors::open(input, &tensor, &column, ROWS)?, out)
                }),
                (SafeTensors, Parquet) => Plan::new(Route::Arrow, move |out| {
                    safetensors::open(input, &tensor, &column, ROWS)?.write_parquet(out)
                }),
                (Ipc, SafeTensors) => Plan::new(Route::Arrow, move |out| {
                    safetensors::from_ipc(input, out, &tensor, &column)
                }),
                (Parquet, SafeTensors) => Plan::new(Route::Arrow, move |out| {
                    safetensors::from_parquet(input, out, &tensor, &column, ROWS)
                }),
                _ => bail!("SafeTensors requires IPC or Parquet"),
            });
        }
        ensure!(self.tensor.is_none(), "tensor requires SafeTensors");
        if from == Hdf5 || to == Hdf5 {
            #[cfg(not(feature = "hdf5"))]
            bail!("HDF5 support is disabled");
            #[cfg(feature = "hdf5")]
            return self.plan_hdf5(input, from, to, ROWS);
        }
        let column = self.column.unwrap_or_else(|| "values".to_owned());
        if from == Npy || to == Npy {
            use crate::npy;
            return Ok(match (from, to) {
                (Npy, Ipc) => Plan::new(Route::Arrow, move |out| {
                    crate::write_ipc(npy::open(input, &column, ROWS)?, out)
                }),
                (Npy, Parquet) => Plan::new(Route::Arrow, move |out| {
                    npy::open(input, &column, ROWS)?.write_parquet(out)
                }),
                (Ipc, Npy) => {
                    Plan::new(Route::Arrow, move |out| npy::from_ipc(input, out, &column))
                }
                (Parquet, Npy) => Plan::new(Route::Arrow, move |out| {
                    npy::from_parquet(input, out, &column, ROWS)
                }),
                _ => bail!("NPY requires IPC or Parquet"),
            });
        }
        #[cfg(feature = "zarr")]
        {
            use crate::zarr::table;
            Ok(match (from, to, self.chunks) {
                (Zarr, Ipc, _) => Plan::new(Route::Arrow, move |out| {
                    table::to_ipc(input, out, &column, ROWS)
                }),
                (Zarr, Parquet, _) => Plan::new(Route::Arrow, move |out| {
                    table::to_parquet(input, out, &column, ROWS)
                }),
                (Ipc, Zarr, Some(shape)) => Plan::new(Route::Arrow, move |out| {
                    table::from_ipc(input, out, &column, shape)
                }),
                (Parquet, Zarr, Some(shape)) => Plan::new(Route::Arrow, move |out| {
                    table::from_parquet(input, out, &column, shape, ROWS)
                }),
                (_, Zarr, None) => bail!("Zarr output requires chunk dimensions"),
                _ => bail!("Zarr requires IPC or Parquet"),
            })
        }
        #[cfg(not(feature = "zarr"))]
        bail!("Zarr support is disabled")
    }

    #[cfg(feature = "hdf5")]
    fn plan_hdf5(
        self,
        input: std::path::PathBuf,
        from: FileFormat,
        to: FileFormat,
        rows: usize,
    ) -> Result<Plan> {
        use crate::hdf5;
        use FileFormat::*;
        let column = self.column.unwrap_or_else(|| "values".to_owned());
        let path = self
            .dataset
            .context("an absolute dataset path is required for HDF5")?;
        hdf5::check_path(&path)?;
        let chunks = self.chunks;
        Ok(match (from, to) {
            (Hdf5, Ipc) => Plan::new(Route::Arrow, move |out| {
                crate::write_ipc(hdf5::open(input, &path, &column, rows)?, out)
            }),
            (Hdf5, Parquet) => Plan::new(Route::Arrow, move |out| {
                hdf5::open(input, &path, &column, rows)?.write_parquet(out)
            }),
            (Ipc, Hdf5) => Plan::new(Route::Arrow, move |out| {
                hdf5::from_ipc(input, out, &path, &column, chunks)
            }),
            (Parquet, Hdf5) => Plan::new(Route::Arrow, move |out| {
                hdf5::from_parquet(input, out, &path, &column, chunks, rows)
            }),
            _ => bail!("HDF5 requires IPC or Parquet"),
        })
    }
}

use std::{fs::File, path::Path};

use anyhow::Result;
use arrow_array::RecordBatchReader;
use arrow_schema::{DataType, Schema};

use super::{Format, Plan, Route};
use crate::{arrow_stream::Target, ipc};

/// Open a file and expose its schema without reading the entire table.
pub type Reader = fn(&Path) -> Result<Box<dyn RecordBatchReader>>;

/// Endpoints for one extra file format. A reader connects to every compatible
/// writer, and a writer to every compatible reader, with no pair registration.
#[derive(Clone, Copy, Debug)]
pub struct Adapter {
    pub name: &'static str,
    pub reader: Option<Reader>,
    pub writer: Option<Writer>,
}

/// An independent destination. An adapter must check that its schema mapping
/// is lossless, consume the entire stream and propagate errors. The callback
/// must finish writing the borrowed staged file before returning success.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Writer {
    Parquet,
    IpcFile,
    #[cfg(feature = "vortex")]
    Vortex,
    Adapter {
        check_schema: fn(&Schema) -> Result<()>,
        write: fn(Box<dyn RecordBatchReader>, &mut File) -> Result<()>,
    },
}

impl Format {
    /// Reader for a self-describing file. Use [`Format::to`] with [`super::Options`]
    /// for inputs requiring an external schema, such as PostgreSQL COPY.
    pub fn reader(self) -> Option<Reader> {
        match self {
            #[cfg(feature = "orc")]
            Self::Orc => Some(|path| Ok(Box::new(crate::open_orc(path)?))),
            Self::IpcFile => Some(|path| Ok(Box::new(ipc::open_ipc(path)?))),
            Self::Parquet => Some(|path| Ok(Box::new(ipc::open_parquet(path)?))),
            #[cfg(feature = "vortex")]
            Self::Vortex => Some(|path| Ok(Box::new(crate::open_vortex(path)?))),
            #[cfg(feature = "clickhouse-native")]
            Self::ClickHouseNative => Some(crate::clickhouse_native::open),
            Self::Adapter(adapter) => adapter.reader,
            _ => None,
        }
    }

    pub fn writer(self) -> Option<Writer> {
        match self {
            Self::IpcFile => Some(Writer::IpcFile),
            Self::Parquet => Some(Writer::Parquet),
            #[cfg(feature = "vortex")]
            Self::Vortex => Some(Writer::Vortex),
            #[cfg(feature = "clickhouse-native")]
            Self::ClickHouseNative => Some(Writer::Adapter {
                check_schema: crate::clickhouse_native::check_schema,
                write: crate::clickhouse_native::write,
            }),
            Self::Adapter(adapter) => adapter.writer,
            _ => None,
        }
    }
}

impl Writer {
    pub(super) fn plan(self, reader: Box<dyn RecordBatchReader>, checked: bool) -> Result<Plan> {
        let schema = reader.schema();
        Ok(match self {
            Self::Parquet => {
                Target::Parquet.check_schema(&schema)?;
                let reuse = schema
                    .fields()
                    .iter()
                    .any(|f| f.data_type() == &DataType::Utf8);
                let route = if schema
                    .fields()
                    .iter()
                    .any(|f| matches!(f.data_type(), DataType::Dictionary(..)))
                {
                    Route::ParquetDictionary
                } else if reuse {
                    Route::Utf8Buffers
                } else {
                    Route::Arrow
                };
                Plan::new(route, move |out| ipc::write_parquet(reader, out))
            }
            Self::IpcFile => {
                Target::IpcFile.check_schema(&schema)?;
                Plan::new(Route::Arrow, move |out| {
                    if checked {
                        return ipc::write_checked_ipc(reader, out);
                    }
                    ipc::write_ipc(reader, out)
                })
            }
            #[cfg(feature = "vortex")]
            Self::Vortex => {
                Target::Vortex.check_schema(&schema)?;
                let encoded = schema.fields().iter().any(|field| {
                    matches!(
                        field.data_type(),
                        DataType::Dictionary(..) | DataType::RunEndEncoded(..)
                    )
                });
                let route = if encoded {
                    Route::VortexEncodings
                } else {
                    Route::Arrow
                };
                Plan::new(route, move |out| {
                    crate::ipc_vortex::write_vortex(reader, out)
                })
            }
            Self::Adapter {
                check_schema,
                write,
            } => {
                check_schema(&schema)?;
                Plan::new(Route::Arrow, move |out| {
                    ipc::staged(out, |file| {
                        write(reader, file)?;
                        Ok(file.sync_all()?)
                    })
                })
            }
        })
    }
}

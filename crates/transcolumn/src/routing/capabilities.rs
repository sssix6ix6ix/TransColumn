//! Build-specific file routes and complementary in-memory Arrow endpoints.

use std::fmt::{self, Display, Formatter};

use super::Route;

/// A Markdown summary of available conversions. Does not inspect any files.
/// Use `cargo run -p transcolumn --example formats --features ipc` to see
/// a reduced build without the extra features enabled by the CLI.
pub struct Capabilities;

fn symbol(route: Option<Route>) -> &'static str {
    match route {
        Some(Route::ParquetPages) => "П",
        Some(
            Route::OrcStrings
            | Route::VortexColumns
            | Route::VortexEncodings
            | Route::Utf8Buffers
            | Route::ParquetDictionary,
        ) => "Ч",
        Some(Route::Arrow) => "А",
        None => "—",
    }
}

fn grid<T: Copy>(
    f: &mut Formatter<'_>,
    formats: &[T],
    name: impl Fn(T) -> String,
    route: impl Fn(T, T) -> Option<Route>,
) -> fmt::Result {
    let labels: Vec<_> = formats.iter().copied().map(name).collect();
    let width = labels
        .iter()
        .map(String::len)
        .max()
        .unwrap_or_default()
        .max(16);
    writeln!(
        f,
        "| {:width$} | {} |",
        "Вход ↓ / Выход →",
        labels.join(" | ")
    )?;
    write!(f, "|-{:-<width$}-", "")?;
    for label in &labels {
        write!(f, "|{:-<width$}", "", width = label.len() + 2)?;
    }
    writeln!(f, "|")?;
    for (&from, label) in formats.iter().zip(&labels) {
        write!(f, "| {label:width$} |")?;
        for (&to, column) in formats.iter().zip(&labels) {
            write!(
                f,
                " {:^width$} |",
                symbol(route(from, to)),
                width = column.len()
            )?;
        }
        writeln!(f)?;
    }
    Ok(())
}

impl Display for Capabilities {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "ipc")]
        {
            use super::files::FileFormat;
            grid(
                f,
                FileFormat::NAMES,
                |(name, _)| name.to_owned(),
                |(_, from), (_, to)| from.preferred_route(to),
            )?;
            writeln!(
                f,
                "\nВ Rust передайте пару в `routing::files::FileOptions::plan`, затем вызовите `Plan::execute`."
            )?;
        }
        #[cfg(not(feature = "ipc"))]
        {
            use super::Format;
            grid(
                f,
                Format::ALL,
                |format| format.to_string(),
                |from, to| from.to(to).ok().map(super::Conversion::preferred_route),
            )?;
            writeln!(
                f,
                "\nВ Rust используйте `routing::Format::to`, затем `Conversion::plan` и `Plan::execute`."
            )?;
        }
        writeln!(f, "
- **П** — прямой перенос закодированных страниц Parquet с возможностью сменить сжатие.
- **Ч** — частичная оптимизация. По возможности используются буферы UTF-8, словари или серии. Решение зависит от конкретных колонок.
- **А** — перекодирование через пакеты Arrow в памяти.
- **—** — нет маршрута для этой пары в общем файловом API. Отдельные операции перечислены ниже.

Схема должна подходить и читателю, и писателю.
")?;
        #[cfg(feature = "ipc")]
        writeln!(f, "- `ipc` означает файл Arrow IPC. При записи словарь каждой колонки фиксирован. Обычный обмен IPC ↔ Parquet требует плоской схемы без расширений Arrow. При чтении Parquet массивы Utf8 и Binary используют байты распакованных страниц DELTA_LENGTH_BYTE_ARRAY V1/V2 без копирования значений, если в колонке группы нет словаря, на странице до 1 048 576 строк и уровни отсутствуют или закодированы RLE. Для остальных страниц используется обычный читатель.
- `avro` принимает плоскую запись OCF без сжатия с примитивами и полями, допускающими NULL, без логических типов.
- В файловой матрице `jsonl` доступен только для записи. Поддержаны целые, строки, Boolean, Decimal128, Date32 и Timestamp.
- `npy` переносит двумерную числовую матрицу в порядке C с младшим байтом вперёд. Требуется FixedSizeList без NULL.
- `safetensors` переносит одну именованную двумерную числовую матрицу через колонку FixedSizeList без NULL.")?;
        #[cfg(feature = "hdf5")]
        writeln!(
            f,
            "- `hdf5` переносит один двумерный числовой массив. Укажите абсолютный путь к dataset. В таблице нужна колонка FixedSizeList без NULL."
        )?;
        #[cfg(all(feature = "ipc", feature = "zarr"))]
        writeln!(
            f,
            "- `zarr` работает с одним локальным числовым массивом v3 в порядке C, без шардов. В таблице нужна одна колонка FixedSizeList без NULL."
        )?;
        #[cfg(all(feature = "ipc", feature = "lance"))]
        writeln!(
            f,
            "- `lance` поддерживает отдельный файл 2.2 с плоскими числами, Utf8 и Binary, без векторов и метаданных схемы."
        )?;
        #[cfg(feature = "orc")]
        writeln!(
            f,
            "- `orc` читает плоские таблицы. При записи Parquet каждая колонка STRING использует буфер Direct или словарь своей полосы. Остальные колонки проходят через Arrow."
        )?;
        #[cfg(all(feature = "orc", feature = "vortex"))]
        writeln!(
            f,
            "- Для ORC → Vortex нужны возможности `orc` и `vortex`. В каждой полосе STRING с DICTIONARY или DICTIONARY_V2 сохраняет локальный словарь и коды. Direct, целые, вещественные, Boolean и Binary проходят через Arrow. Даты, временные метки и Decimal не поддерживаются."
        )?;
        #[cfg(feature = "vortex")]
        writeln!(
            f,
            "- Vortex требует плоской схемы. При записи через Arrow допускаются числа, Boolean, строки, байты, их словари и серии. Для Parquet → Vortex нужны непустые группы строк. Пример `cargo run -p transcolumn --features vortex --example run_end -- INPUT OUTPUT` показывает решения по колонкам."
        )?;
        #[cfg(all(feature = "ipc", feature = "pg-copy-arrow"))]
        writeln!(
            f,
            "- `pg-copy` требует внешней схемы PostgreSQL Binary COPY в порядке выгрузки. Для обмена с IPC доступны, например, INTEGER, TEXT, UUID и BYTEA."
        )?;
        #[cfg(all(feature = "ipc", feature = "clickhouse-native"))]
        writeln!(
            f,
            "- `clickhouse-native` поддерживает ревизию 0 без сжатия, числа, String как Binary и Nullable."
        )?;
        memory(f)
    }
}

fn memory(f: &mut Formatter<'_>) -> fmt::Result {
    if !cfg!(any(
        feature = "ipc",
        feature = "clickhouse-native",
        feature = "pg-copy-arrow"
    )) {
        return Ok(());
    }
    writeln!(f, "\n**Отдельные операции Rust**. Пакет Arrow (`RecordBatch`) находится в памяти. Промежуточный файл IPC не требуется.

| Формат ↔ пакеты Arrow | Чтение | Запись |
|---|---|---|")?;
    #[cfg(feature = "ipc")]
    writeln!(f, "| Файл IPC | `open_ipc` | `write_ipc` |
| Parquet | `open_parquet` | `write_parquet` |
| CSV и TSV, плоская схема без вещественных чисел | `delimited::Reader::try_new` со схемой и диалектом | `delimited::Writer::try_new` |
| JSON Lines | `json_lines::Reader::try_new` со схемой | `json_lines::Writer::try_new` |
| Avro OCF | `avro::Reader::try_new` | `avro::Writer::try_new` |
| NumPy NPY | `npy::open` | `npy::write` |
| SafeTensors | `safetensors::open` | `safetensors::write` |")?;
    #[cfg(all(feature = "ipc", feature = "vortex"))]
    writeln!(f, "| Vortex | `open_vortex` | `write_vortex` |")?;
    #[cfg(feature = "hdf5")]
    writeln!(f, "| HDF5 | `hdf5::open` | `hdf5::write` |")?;
    #[cfg(all(feature = "ipc", feature = "lance"))]
    writeln!(
        f,
        "| Lance | `lance::FILE.reader()` | `lance::FILE.writer()` |"
    )?;
    #[cfg(all(feature = "ipc", feature = "zarr"))]
    writeln!(
        f,
        "| Zarr v3 | `zarr::table::open` | `zarr::table::write` |"
    )?;
    #[cfg(feature = "orc")]
    writeln!(
        f,
        "| ORC, плоская схема | `open_orc` | `write_orc` без сжатия |"
    )?;
    #[cfg(feature = "clickhouse-native")]
    writeln!(
        f,
        "| ClickHouse Native, ревизия 0 | `clickhouse_native::read_block` | `clickhouse_native::write_block` |"
    )?;
    #[cfg(feature = "pg-copy-arrow")]
    writeln!(
        f,
        "| Binary COPY | `pg_copy::binary_copy_reader` со схемой | {} |",
        if cfg!(feature = "ipc") {
            "`pg_copy::write_binary_copy` с типами полей"
        } else {
            "—"
        }
    )?;
    #[cfg(feature = "orc")]
    writeln!(
        f,
        "\nДля записи ORC из Parquet или IPC запустите `cargo run -p transcolumn --features orc --example write_orc -- parquet INPUT OUTPUT 65536`. Для IPC замените `parquet` на `ipc`."
    )?;
    #[cfg(all(feature = "ipc", feature = "pg-copy-arrow"))]
    writeln!(
        f,
        "\nПример `cargo run -p transcolumn --features ipc,pg-copy-arrow --example pg_copy_export -- ipc INPUT OUTPUT` принимает IPC или `parquet` с фиксированной схемой из шести полей."
    )?;
    Ok(())
}

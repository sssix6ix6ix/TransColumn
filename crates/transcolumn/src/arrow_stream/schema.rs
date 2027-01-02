use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, RecordBatch,
    cast::AsArray,
    types::{
        ArrowDictionaryKeyType, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
        validate_decimal_precision_and_scale,
    },
};
use arrow_buffer::{ArrowNativeType, OffsetBuffer};
use arrow_schema::{DataType, Field, FieldRef, Schema, TimeUnit};

/// Exact Arrow mappings supported by the respective file writers.
///
/// All profiles preserve the declared field order, names, nullability, schema
/// and field metadata. They never cast values or infer types from a sample.
/// Use [`Target::write_file`] for the additional checks that depend on data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Target {
    /// Arrow IPC file with a single dictionary per encoded column.
    IpcFile,
    /// Flat Parquet with its embedded Arrow schema enabled.
    Parquet,
    /// Flat Vortex with TransColumn's Arrow schema metadata segment.
    #[cfg(feature = "vortex")]
    Vortex,
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::IpcFile => "Arrow IPC file",
            Self::Parquet => "Parquet",
            #[cfg(feature = "vortex")]
            Self::Vortex => "Vortex",
        })
    }
}

impl Target {
    /// Verify that the writer can use this schema unchanged, even for an empty
    /// table. The first incompatible field is identified by name and type.
    pub fn check_schema(self, schema: &Schema) -> Result<()> {
        ensure!(
            self == Self::IpcFile || !schema.fields().is_empty(),
            "{self} requires at least one column"
        );
        self.check_fields(schema.fields(), false)
    }

    fn check_fields<'a>(
        self,
        fields: impl IntoIterator<Item = &'a FieldRef>,
        nested: bool,
    ) -> Result<()> {
        let mut names = HashSet::new();
        for (index, field) in fields.into_iter().enumerate() {
            let position = index + 1;
            let name = field.name();
            let ty = field.data_type();
            ensure!(
                names.insert(name),
                "duplicate column {name:?} ({ty}) for {self} at column {position}"
            );
            self.check_field(field, nested).map_err(|e| {
                anyhow!("field {name:?} ({ty}) for {self} at column {position}: {e}")
            })?;
        }
        Ok(())
    }

    fn check_field(self, field: &Field, nested: bool) -> Result<()> {
        ensure!(
            self == Self::IpcFile || field.extension_type_name().is_none(),
            "unsupported Arrow extension"
        );
        match self {
            Self::IpcFile => check_ipc(field, nested),
            Self::Parquet => check_parquet(field),
            #[cfg(feature = "vortex")]
            Self::Vortex => check_vortex(field),
        }
    }

    // RecordBatch accepts some physically compatible arrays with different
    // nested names. Field::eq also ignores the dictionary ordering flag.
    pub(crate) fn check_batch(
        self,
        schema: &Schema,
        batch: &RecordBatch,
        dictionaries: &mut HashMap<usize, ArrayRef>,
    ) -> Result<()> {
        let actual = batch.schema_ref();
        ensure!(
            schema.metadata() == actual.metadata(),
            "schema metadata changed"
        );
        let count = schema.fields().len().min(actual.fields().len());
        if let Some(field) = schema.fields().get(count) {
            bail!("missing schema field {field}");
        }
        if let Some(field) = actual.fields().get(count) {
            bail!("unexpected schema field {field}");
        }
        for (i, (field, incoming)) in schema.fields().iter().zip(actual.fields()).enumerate() {
            ensure!(
                field == incoming,
                "schema field {i} changed from {field} to {incoming}"
            );
            ensure!(
                field.dict_is_ordered() == incoming.dict_is_ordered(),
                "dictionary ordering changed for {field}"
            );
            let column = batch.column(i);
            ensure!(
                field.data_type() == column.data_type(),
                "schema field {field} disagrees with array type {}",
                column.data_type()
            );
            if matches!(self, Self::IpcFile | Self::Parquet)
                && matches!(field.data_type(), DataType::Dictionary(..))
            {
                let dict = column.as_any_dictionary();
                if self == Self::Parquet && !dictionaries.contains_key(&i) {
                    let array = column.as_ref();
                    arrow_array::downcast_dictionary_array! {
                        array => { check_dictionary(array) }
                        _ => unreachable!("checked by Target::Parquet"),
                    }
                    .map_err(|e| anyhow!("invalid dictionary for {field}: {e}"))?;
                }
                let first = dictionaries
                    .entry(i)
                    .or_insert_with(|| dict.values().clone());
                ensure!(
                    Arc::ptr_eq(first, dict.values()) || first.as_ref() == dict.values().as_ref(),
                    "replacement dictionary for {field} would reinterpret earlier codes"
                );
            }
        }
        self.check_values(batch)
    }

    pub(crate) fn check_values(self, batch: &RecordBatch) -> Result<()> {
        for (field, column) in batch.schema_ref().fields().iter().zip(batch.columns()) {
            let ty = field.data_type();
            // In particular, importing nullable dictionary values into a
            // required Vortex field would silently fill them with zero.
            let valid = match ty {
                DataType::Dictionary(..) => {
                    field.is_nullable()
                        || (column.null_count() == 0
                            && column.as_any_dictionary().values().logical_null_count() == 0)
                }
                DataType::RunEndEncoded(_, values) => {
                    (field.is_nullable() && values.is_nullable())
                        || run_values_slice(column).logical_null_count() == 0
                }
                _ => field.is_nullable() || column.null_count() == 0,
            };
            ensure!(
                valid,
                "NULL in non-nullable field {} ({ty}) for {self}",
                field.name()
            );
            check_decimals(column)
                .map_err(|e| anyhow!("invalid decimal precision in {field} for {self}: {e}"))?;
        }
        Ok(())
    }
}

// A Parquet dictionary page cannot represent NULL entries. Duplicate
// entries are unsafe too: some readers deduplicate without remapping codes.
fn check_dictionary<K: ArrowDictionaryKeyType>(dict: &DictionaryArray<K>) -> Result<()> {
    let values = dict.values();
    // parquet-rs checks the entry count itself against the embedded key
    // type, even if the highest used index would fit.
    ensure!(
        K::Native::from_usize(values.len()).is_some(),
        "dictionary too large for index type {}",
        dict.keys().data_type()
    );
    ensure!(values.null_count() == 0, "NULL dictionary entry");
    let mut seen = HashSet::new();
    let unique = match values.data_type() {
        DataType::Utf8 => values
            .as_string::<i32>()
            .iter()
            .flatten()
            .all(|s| seen.insert(s.as_bytes())),
        DataType::Binary => values
            .as_binary::<i32>()
            .iter()
            .flatten()
            .all(|b| seen.insert(b)),
        _ => unreachable!("checked by Target::Parquet"),
    };
    ensure!(unique, "duplicate dictionary entry");
    Ok(())
}

fn check_parquet(field: &Field) -> Result<()> {
    use DataType::*;
    let ty = field.data_type();
    if let Dictionary(key, value) = ty {
        ensure!(
            key.is_dictionary_key_type()
                && matches!(value.as_ref(), Utf8 | Binary)
                && field.dict_is_ordered() != Some(true),
            "expected an unordered Utf8 or Binary dictionary with integer keys"
        );
        return Ok(());
    }
    check_scalar(ty)?;
    if ty.is_integer() || ty.is_floating() {
        return Ok(());
    }
    match ty {
        Boolean
        | Utf8
        | LargeUtf8
        | Binary
        | LargeBinary
        | FixedSizeBinary(_)
        | Date32
        | Timestamp(TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond, _)
        | Decimal128(_, 0..) => Ok(()),
        Timestamp(..) => bail!("the writer requires milliseconds, microseconds or nanoseconds"),
        _ if ty.is_decimal() => bail!("the writer requires Decimal128 with nonnegative scale"),
        _ => bail!("type outside the flat Parquet writer's supported subset"),
    }
}

#[cfg(feature = "vortex")]
fn check_vortex(field: &Field) -> Result<()> {
    use DataType::*;
    let value = match field.data_type() {
        Dictionary(key, value) => {
            ensure!(
                key.is_dictionary_key_type() && field.dict_is_ordered() != Some(true),
                "expected an unordered dictionary with integer keys"
            );
            value.as_ref()
        }
        RunEndEncoded(ends, values) => {
            ensure!(
                ends.data_type().is_run_ends_type()
                    && !ends.is_nullable()
                    && ends.name() == Field::REE_RUN_ENDS_FIELD_DEFAULT_NAME
                    && ends.metadata().is_empty()
                    && values.extension_type_name().is_none(),
                "unsupported run-end index or extension metadata"
            );
            values.data_type()
        }
        ty => ty,
    };
    ensure!(
        value.is_integer()
            || value.is_floating()
            || value.is_string()
            || matches!(value, Boolean | Binary | LargeBinary | BinaryView),
        "expected flat integer, floating point, boolean, string or binary values"
    );
    Ok(())
}

fn check_ipc(field: &Field, nested: bool) -> Result<()> {
    use DataType::*;
    let target = Target::IpcFile;
    match field.data_type() {
        Struct(fields) => target.check_fields(fields, true),
        Union(fields, _) => target.check_fields(fields.iter().map(|(_, field)| field), true),
        Map(entries, _) => {
            let Struct(fields) = entries.data_type() else {
                bail!("expected a map entry struct");
            };
            ensure!(
                !entries.is_nullable() && fields.len() == 2 && !fields[0].is_nullable(),
                "map entries and keys must be required"
            );
            target.check_fields([entries], true)
        }
        FixedSizeList(_, size) if *size < 0 => bail!("negative list size"),
        List(child) | LargeList(child) | FixedSizeList(child, _) => {
            target.check_fields([child], true)
        }
        Dictionary(key, value) if !nested => {
            ensure!(
                key.is_dictionary_key_type(),
                "expected integer dictionary keys"
            );
            check_scalar(value)
        }
        RunEndEncoded(ends, values) if !nested => {
            ensure!(
                ends.data_type().is_run_ends_type() && !ends.is_nullable(),
                "expected required signed run ends"
            );
            check_scalar(values.data_type())
        }
        Null if !field.is_nullable() => bail!("Null requires a nullable field"),
        ty => check_scalar(ty),
    }
}

fn check_scalar(ty: &DataType) -> Result<()> {
    use DataType::*;
    match ty {
        Decimal32(p, s) => validate_decimal_precision_and_scale::<Decimal32Type>(*p, *s),
        Decimal64(p, s) => validate_decimal_precision_and_scale::<Decimal64Type>(*p, *s),
        Decimal128(p, s) => validate_decimal_precision_and_scale::<Decimal128Type>(*p, *s),
        Decimal256(p, s) => validate_decimal_precision_and_scale::<Decimal256Type>(*p, *s),
        Timestamp(_, Some(zone)) if zone.is_empty() => bail!("empty time zone would be removed"),
        Time32(TimeUnit::Microsecond | TimeUnit::Nanosecond)
        | Time64(TimeUnit::Second | TimeUnit::Millisecond) => {
            bail!("incompatible time unit and width")
        }
        FixedSizeBinary(n) if *n <= 0 => bail!("expected positive binary width"),
        Boolean | Null => return Ok(()),
        _ if ty.is_primitive() || ty.is_binary() || ty.is_string() => return Ok(()),
        _ => bail!("unsupported nesting or encoded type"),
    }
    .map_err(|e| anyhow!("invalid decimal parameters: {e}"))
}

// Arrow arrays may contain coefficients outside their declared precision.
// Check exactly the existing type, reusing the array buffers in cast_exact.
fn check_decimals(array: &ArrayRef) -> Result<()> {
    use DataType::*;
    match array.data_type() {
        ty if ty.is_decimal() => {
            crate::cast_exact(array, ty)?;
        }
        List(_) => {
            let list = array.as_list::<i32>();
            check_slice(list.values(), list.offsets())?;
        }
        LargeList(_) => {
            let list = array.as_list::<i64>();
            check_slice(list.values(), list.offsets())?;
        }
        FixedSizeList(..) => check_decimals(array.as_fixed_size_list().values())?,
        Map(..) => {
            let map = array.as_map();
            check_slice(map.keys(), map.offsets())?;
            check_slice(map.values(), map.offsets())?;
        }
        Struct(_) => {
            for child in array.as_struct().columns() {
                check_decimals(child)?;
            }
        }
        Union(fields, _) => {
            for (tag, _) in fields.iter() {
                check_decimals(array.as_union().child(tag))?;
            }
        }
        Dictionary(..) => check_decimals(array.as_any_dictionary().values())?,
        RunEndEncoded(_, values) if values.data_type().is_decimal() => {
            check_decimals(&run_values_slice(array))?;
        }
        _ => {}
    }
    Ok(())
}

// Run arrays retain runs outside the logical slice, including their NULLs.
fn run_values_slice(array: &ArrayRef) -> ArrayRef {
    arrow_array::downcast_run_array! {
        array => { array.values_slice() }
        _ => unreachable!(),
    }
}

// List and Map retain the entire backing array when sliced. Only the range
// between the first and last offsets is part of this IPC batch.
fn check_slice<T: ArrowNativeType>(values: &ArrayRef, offsets: &OffsetBuffer<T>) -> Result<()> {
    let ty = values.data_type();
    if !ty.is_decimal() && !ty.is_nested() {
        return Ok(());
    }
    let start = offsets
        .first()
        .to_usize()
        .context("invalid initial offset")?;
    let end = offsets.last().to_usize().context("invalid final offset")?;
    ensure!(start <= end && end <= values.len(), "invalid child range");
    if start == 0 && end == values.len() {
        check_decimals(values)
    } else {
        check_decimals(&values.slice(start, end - start))
    }
}

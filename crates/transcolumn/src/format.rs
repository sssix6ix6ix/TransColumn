//! Parquet Thrift structures containing column orders or statistics with NaN counts.

use polars_parquet_format::{
    ColumnCryptoMetaData, CompressionCodec, DictionaryPageHeader, Encoding, EncryptionAlgorithm,
    IndexPageHeader, KeyValue, PageEncodingStats, PageType, SchemaElement, SizeStatistics,
    SortingColumn, Type, TypeDefinedOrder,
    thrift::{
        Error, ProtocolError, ProtocolErrorKind, Result,
        protocol::{
            ReadThrift, TFieldIdentifier, TInputProtocol, TListIdentifier, TOutputProtocol,
            TStructIdentifier, TType, field_id,
        },
    },
};

pub(super) trait ThriftValue: Sized {
    const TYPE: TType;

    fn read(input: &mut impl TInputProtocol) -> Result<Self>;
    fn write(&self, output: &mut impl TOutputProtocol) -> Result<()>;

    fn read_field(input: &mut impl TInputProtocol, field_type: TType) -> Result<Self> {
        check_type(Self::TYPE, field_type)?;
        Self::read(input)
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(ProtocolError::new(ProtocolErrorKind::InvalidData, message))
}

fn check_type(expected: TType, actual: TType) -> Result<()> {
    if expected != actual {
        return Err(invalid(format!("expected {expected:?}, found {actual:?}")));
    }
    Ok(())
}

macro_rules! scalar {
    ($rust:ty, $wire:ident, $read:ident, $write:ident, $value:expr) => {
        impl ThriftValue for $rust {
            const TYPE: TType = TType::$wire;

            fn read(input: &mut impl TInputProtocol) -> Result<Self> {
                input.$read()
            }

            fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
                output.$write($value(self))?;
                Ok(())
            }
        }
    };
}

scalar!(bool, Bool, read_bool, write_bool, |value: &bool| *value);
scalar!(i16, I16, read_i16, write_i16, |value: &i16| *value);
scalar!(i32, I32, read_i32, write_i32, |value: &i32| *value);
scalar!(i64, I64, read_i64, write_i64, |value: &i64| *value);
scalar!(String, String, read_string, write_string, String::as_str);
scalar!(Vec<u8>, String, read_bytes, write_bytes, Vec::as_slice);

impl<T: ThriftValue> ThriftValue for Vec<T> {
    const TYPE: TType = TType::List;

    fn read(input: &mut impl TInputProtocol) -> Result<Self> {
        let list = input.read_list_begin()?;
        if list.size != 0 {
            check_type(T::TYPE, list.element_type)?;
        }
        let values = (0..list.size)
            .map(|_| T::read(input))
            .collect::<Result<_>>()?;
        input.read_list_end()?;
        Ok(values)
    }

    fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
        output.write_list_begin(&TListIdentifier::new(T::TYPE, self.len().try_into()?))?;
        for value in self {
            value.write(output)?;
        }
        output.write_list_end()?;
        Ok(())
    }
}

macro_rules! generated {
    ($wire:ident: $($rust:ty),+ $(,)?) => {
        $(
            impl ThriftValue for $rust {
                const TYPE: TType = TType::$wire;

                fn read(input: &mut impl TInputProtocol) -> Result<Self> {
                    Self::read_from_in_protocol(input)
                }

                fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
                    self.write_to_out_protocol(output)?;
                    Ok(())
                }
            }
        )+
    };
}

generated!(I32: Type, CompressionCodec, Encoding, PageType);
generated!(Struct: ColumnCryptoMetaData, DictionaryPageHeader, EncryptionAlgorithm,
    IndexPageHeader, KeyValue, PageEncodingStats, SchemaElement, SizeStatistics, SortingColumn);

// Reuse the generated bindings for types that do not contain ColumnOrder or Statistics.
macro_rules! parquet_struct {
    ($name:ident { $($id:literal : $presence:ident $field:ident : $ty:ty),+ $(,)? }) => {
        #[derive(Clone, Debug, PartialEq)]
        pub(super) struct $name {
            $(pub(super) $field: parquet_struct!(@type $presence $ty)),+
        }

        impl ThriftValue for $name {
            const TYPE: TType = TType::Struct;

            fn read(input: &mut impl TInputProtocol) -> Result<Self> {
                $(let mut $field = None;)+
                input.read_struct_begin()?;
                loop {
                    let field = input.read_field_begin()?;
                    if field.field_type == TType::Stop {
                        break;
                    }
                    match field_id(&field)? {
                        $($id => {
                            if $field.is_some() {
                                return Err(invalid(concat!("duplicate ", stringify!($name), ".", stringify!($field))));
                            }
                            $field = Some(<$ty>::read_field(input, field.field_type)?);
                        })+
                        _ => input.skip(field.field_type)?,
                    }
                    input.read_field_end()?;
                }
                input.read_struct_end()?;
                Ok(Self { $($field: parquet_struct!(@read $presence $field)),+ })
            }

            fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
                output.write_struct_begin(&TStructIdentifier::new(stringify!($name)))?;
                $(if let Some(value) = parquet_struct!(@write $presence (&self.$field)) {
                    output.write_field_begin(&TFieldIdentifier::new(stringify!($field), <$ty>::TYPE, $id))?;
                    value.write(output)?;
                    output.write_field_end()?;
                })+
                output.write_field_stop()?;
                output.write_struct_end()?;
                Ok(())
            }
        }
    };
    (@type required $ty:ty) => { $ty };
    (@type optional $ty:ty) => { Option<$ty> };
    (@read required $field:ident) => {
        $field.ok_or_else(|| invalid(concat!("missing ", stringify!($field))))?
    };
    (@read optional $field:ident) => { $field };
    (@write required $field:expr) => { Some($field) };
    (@write optional $field:expr) => { $field.as_ref() };
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum ColumnOrder {
    TypeDefined,
    Ieee754Total,
}

impl ThriftValue for ColumnOrder {
    const TYPE: TType = TType::Struct;

    fn read(input: &mut impl TInputProtocol) -> Result<Self> {
        input.read_struct_begin()?;
        let field = input.read_field_begin()?;
        check_type(TType::Struct, field.field_type)?;
        let order = match field_id(&field)? {
            1 => Self::TypeDefined,
            2 => Self::Ieee754Total,
            id => return Err(invalid(format!("unsupported column order {id}"))),
        };
        // Both variants have an empty struct as their payload.
        TypeDefinedOrder::read_from_in_protocol(input)?;
        input.read_field_end()?;
        check_type(TType::Stop, input.read_field_begin()?.field_type)?;
        input.read_struct_end()?;
        Ok(order)
    }

    fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
        let (name, id) = match self {
            Self::TypeDefined => ("TYPE_ORDER", 1),
            Self::Ieee754Total => ("IEEE_754_TOTAL_ORDER", 2),
        };
        output.write_struct_begin(&TStructIdentifier::new("ColumnOrder"))?;
        output.write_field_begin(&TFieldIdentifier::new(name, TType::Struct, id))?;
        TypeDefinedOrder {}.write_to_out_protocol(output)?;
        output.write_field_end()?;
        output.write_field_stop()?;
        output.write_struct_end()?;
        Ok(())
    }
}

parquet_struct!(FileMetaData {
    1: required version: i32,
    2: required schema: Vec<SchemaElement>,
    3: required num_rows: i64,
    4: required row_groups: Vec<RowGroup>,
    5: optional key_value_metadata: Vec<KeyValue>,
    6: optional created_by: String,
    7: optional column_orders: Vec<ColumnOrder>,
    8: optional encryption_algorithm: EncryptionAlgorithm,
    9: optional footer_signing_key_metadata: Vec<u8>,
});

parquet_struct!(RowGroup {
    1: required columns: Vec<ColumnChunk>,
    2: required total_byte_size: i64,
    3: required num_rows: i64,
    4: optional sorting_columns: Vec<SortingColumn>,
    5: optional file_offset: i64,
    6: optional total_compressed_size: i64,
    7: optional ordinal: i16,
});

parquet_struct!(ColumnChunk {
    1: optional file_path: String,
    2: required file_offset: i64,
    3: optional meta_data: ColumnMetaData,
    4: optional offset_index_offset: i64,
    5: optional offset_index_length: i32,
    6: optional column_index_offset: i64,
    7: optional column_index_length: i32,
    8: optional crypto_metadata: ColumnCryptoMetaData,
    9: optional encrypted_column_metadata: Vec<u8>,
});

parquet_struct!(ColumnMetaData {
    1: required type_: Type,
    2: required encodings: Vec<Encoding>,
    3: required path_in_schema: Vec<String>,
    4: required codec: CompressionCodec,
    5: required num_values: i64,
    6: required total_uncompressed_size: i64,
    7: required total_compressed_size: i64,
    8: optional key_value_metadata: Vec<KeyValue>,
    9: required data_page_offset: i64,
    10: optional index_page_offset: i64,
    11: optional dictionary_page_offset: i64,
    12: optional statistics: Statistics,
    13: optional encoding_stats: Vec<PageEncodingStats>,
    14: optional bloom_filter_offset: i64,
    15: optional bloom_filter_length: i32,
    16: optional size_statistics: SizeStatistics,
});

parquet_struct!(PageHeader {
    1: required type_: PageType,
    2: required uncompressed_page_size: i32,
    3: required compressed_page_size: i32,
    4: optional crc: i32,
    5: optional data_page_header: DataPageHeader,
    6: optional index_page_header: IndexPageHeader,
    7: optional dictionary_page_header: DictionaryPageHeader,
    8: optional data_page_header_v2: DataPageHeaderV2,
});

parquet_struct!(DataPageHeader {
    1: required num_values: i32,
    2: required encoding: Encoding,
    3: required definition_level_encoding: Encoding,
    4: required repetition_level_encoding: Encoding,
    5: optional statistics: Statistics,
});

parquet_struct!(DataPageHeaderV2 {
    1: required num_values: i32,
    2: required num_nulls: i32,
    3: required num_rows: i32,
    4: required encoding: Encoding,
    5: required definition_levels_byte_length: i32,
    6: required repetition_levels_byte_length: i32,
    7: optional is_compressed: bool,
    8: optional statistics: Statistics,
});

parquet_struct!(Statistics {
    1: optional max: Vec<u8>,
    2: optional min: Vec<u8>,
    3: optional null_count: i64,
    4: optional distinct_count: i64,
    5: optional max_value: Vec<u8>,
    6: optional min_value: Vec<u8>,
    7: optional is_max_value_exact: bool,
    8: optional is_min_value_exact: bool,
    9: optional nan_count: i64,
});

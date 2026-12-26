//! Parquet Thrift definitions for annotations, column orders and statistics
//! newer than the generated polars-parquet-format bindings.

mod thrift;

pub(super) use thrift::{RecordingReader, ThriftValue};
use thrift::{check_type, generated, invalid, parquet_struct, parquet_union};

use polars_parquet_format::{
    ColumnCryptoMetaData, CompressionCodec, ConvertedType, DecimalType, DictionaryPageHeader,
    Encoding, EncryptionAlgorithm, FieldRepetitionType, IndexPageHeader, IntType,
    PageEncodingStats, PageType, SizeStatistics, SortingColumn, TimeType, TimestampType, Type,
    thrift::{
        Result,
        protocol::{
            ReadThrift, TFieldIdentifier, TInputProtocol, TOutputProtocol, TStructIdentifier,
            TType, field_id,
        },
    },
};

// Check the per-page arrays while forwarding their original bytes. Decoding
// all bounds into a second copy of the index can be expensive for long strings.
pub(super) fn check_column_index(
    input: &mut impl TInputProtocol,
    pages: usize,
) -> anyhow::Result<()> {
    let mut required = [false; 4];
    input.read_struct_begin()?;
    loop {
        let field = input.read_field_begin()?;
        if field.field_type == TType::Stop {
            break;
        }
        let id = field_id(&field)?;
        if (1..=4).contains(&id) {
            required[id as usize - 1] = true;
        }
        match id {
            1 => {
                check_type(TType::List, field.field_type)?;
                check_null_pages(input, pages)?;
            }
            2 | 3 | 5 | 8 => {
                check_type(TType::List, field.field_type)?;
                check_page_array(input, id, pages)?;
            }
            4 => {
                check_type(TType::I32, field.field_type)?;
                input.read_i32()?;
            }
            _ => input.skip(field.field_type)?,
        }
        input.read_field_end()?;
    }
    input.read_struct_end()?;
    anyhow::ensure!(
        required.into_iter().all(|found| found),
        "incomplete column index"
    );
    Ok(())
}

fn check_page_array(input: &mut impl TInputProtocol, id: i16, pages: usize) -> anyhow::Result<()> {
    let list = input.read_list_begin()?;
    anyhow::ensure!(
        list.size as usize == pages,
        "incorrect column index page count"
    );
    check_type(
        if id <= 3 { TType::String } else { TType::I64 },
        list.element_type,
    )?;
    for _ in 0..pages {
        if list.element_type == TType::String {
            // Bounds contain raw physical values, including non-UTF8 bytes.
            input.read_bytes()?;
        } else {
            input.read_i64()?;
        }
    }
    input.read_list_end()?;
    Ok(())
}

fn check_null_pages(input: &mut impl TInputProtocol, pages: usize) -> anyhow::Result<()> {
    // Both 1 (PyArrow) and 2 (Arrow Rust) identify compact boolean lists.
    // The generated reader only accepts 1. Sizes >= 15 use a following varint.
    let header = input.read_byte()?;
    anyhow::ensure!(matches!(header & 15, 1 | 2), "expected boolean list");
    let mut count = usize::from(header >> 4);
    if count == 15 {
        count = 0;
        for shift in (0..32).step_by(7) {
            let byte = input.read_byte()?;
            anyhow::ensure!(shift < 28 || byte < 16, "invalid null page count");
            count |= usize::from(byte & 127) << shift;
            if byte < 128 {
                break;
            }
        }
    }
    anyhow::ensure!(count == pages, "incorrect null page count");
    for _ in 0..pages {
        input.read_bool()?;
    }
    Ok(())
}

generated!(I32: Type, CompressionCodec, Encoding, PageType, FieldRepetitionType, ConvertedType);
generated!(Struct: ColumnCryptoMetaData, DecimalType, DictionaryPageHeader, EncryptionAlgorithm,
    IndexPageHeader, IntType, PageEncodingStats, SizeStatistics, SortingColumn,
    TimeType, TimestampType);

// Marker annotations share the same empty Thrift payload.
type Marker = polars_parquet_format::TypeDefinedOrder;
generated!(Struct: Marker);

parquet_union!(ColumnOrder {
    1: TypeDefined(Marker),
    2: Ieee754Total(Marker),
    3: Int96Timestamp(Marker),
});

parquet_struct!(SchemaElement {
    1: optional type_: Type,
    2: optional type_length: i32,
    3: optional repetition_type: FieldRepetitionType,
    4: required name: String,
    5: optional num_children: i32,
    6: optional converted_type: ConvertedType,
    7: optional scale: i32,
    8: optional precision: i32,
    9: optional field_id: i32,
    10: optional logical_type: LogicalType,
});

parquet_union!(LogicalType {
    1: String(Marker),
    2: Map(Marker),
    3: List(Marker),
    4: Enum(Marker),
    5: Decimal(DecimalType),
    6: Date(Marker),
    7: Time(TimeType),
    8: Timestamp(TimestampType),
    10: Integer(IntType),
    11: Unknown(Marker),
    12: Json(Marker),
    13: Bson(Marker),
    14: Uuid(Marker),
    15: Float16(Marker),
    16: Variant(VariantType),
    17: Geometry(GeometryType),
    18: Geography(GeographyType),
    19: File(Marker),
});

parquet_struct!(VariantType {
    1: optional specification_version: i8,
});

parquet_struct!(GeometryType {
    1: optional crs: String,
});

parquet_struct!(GeographyType {
    1: optional crs: String,
    2: optional algorithm: i32,
});

// Arrow permits arbitrary bytes in both keys and values. The Thrift wire
// representation is identical for strings and binary data.
parquet_struct!(KeyValue {
    1: required key: Vec<u8>,
    2: optional value: Vec<u8>,
});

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
    17: optional geospatial_statistics: GeospatialStatistics,
});

parquet_struct!(GeospatialStatistics {
    1: optional bbox: BoundingBox,
    2: optional geospatial_types: Vec<i32>,
});

parquet_struct!(BoundingBox {
    1: required xmin: f64,
    2: required xmax: f64,
    3: required ymin: f64,
    4: required ymax: f64,
    5: optional zmin: f64,
    6: optional zmax: f64,
    7: optional mmin: f64,
    8: optional mmax: f64,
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

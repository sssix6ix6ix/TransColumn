//! Projection of the ORC v0.11/0.12 protobuf messages. Ignore statistics,
//! indexes and writer-specific metadata, but detect encrypted files.
use prost::Message;

#[derive(Message, Clone)]
pub(super) struct PostScript {
    #[prost(uint64, optional, tag = "1")]
    pub footer_length: Option<u64>,
    // C++ readers require an explicit NONE even though its wire value is zero.
    #[prost(int32, required, tag = "2")]
    pub compression: i32,
    #[prost(uint64, optional, tag = "3")]
    pub block_size: Option<u64>,
    #[prost(uint32, repeated, tag = "4")]
    pub version: Vec<u32>,
    #[prost(uint64, tag = "5")]
    pub metadata_length: u64,
    #[prost(string, optional, tag = "8000")]
    pub magic: Option<String>,
}

#[derive(Message, Clone)]
pub(super) struct Footer {
    #[prost(uint64, optional, tag = "1")]
    pub header_length: Option<u64>,
    #[prost(uint64, optional, tag = "2")]
    pub content_length: Option<u64>,
    #[prost(message, repeated, tag = "3")]
    pub stripes: Vec<Stripe>,
    #[prost(message, repeated, tag = "4")]
    pub types: Vec<Type>,
    #[prost(uint64, optional, tag = "6")]
    pub rows: Option<u64>,
    #[prost(uint32, optional, tag = "9")]
    pub writer: Option<u32>,
    #[prost(bytes, optional, tag = "10")]
    pub encryption: Option<Vec<u8>>,
    #[prost(int32, optional, tag = "11")]
    pub calendar: Option<i32>,
}

#[derive(Message, Clone)]
pub(super) struct Type {
    #[prost(int32, optional, tag = "1")]
    pub kind: Option<i32>,
    #[prost(uint32, repeated, tag = "2")]
    pub subtypes: Vec<u32>,
    #[prost(string, repeated, tag = "3")]
    pub names: Vec<String>,
    #[prost(uint32, optional, tag = "5")]
    pub precision: Option<u32>,
    #[prost(uint32, optional, tag = "6")]
    pub scale: Option<u32>,
}

#[derive(Message, Clone)]
pub(super) struct Stripe {
    #[prost(uint64, tag = "1")]
    pub offset: u64,
    #[prost(uint64, tag = "2")]
    pub index_length: u64,
    #[prost(uint64, tag = "3")]
    pub data_length: u64,
    #[prost(uint64, tag = "4")]
    pub footer_length: u64,
    #[prost(uint64, optional, tag = "5")]
    pub rows: Option<u64>,
}

#[derive(Message, Clone)]
pub(super) struct StripeFooter {
    #[prost(message, repeated, tag = "1")]
    pub streams: Vec<Stream>,
    #[prost(message, repeated, tag = "2")]
    pub columns: Vec<Column>,
    #[prost(string, optional, tag = "3")]
    pub writer_timezone: Option<String>,
    #[prost(bytes, repeated, tag = "4")]
    pub encryption: Vec<Vec<u8>>,
}

#[derive(Message, Clone)]
pub(super) struct Column {
    #[prost(int32, optional, tag = "1")]
    pub encoding: Option<i32>,
    #[prost(uint32, optional, tag = "2")]
    pub dictionary_size: Option<u32>,
}

#[derive(Message, Clone)]
pub(super) struct Stream {
    #[prost(int32, optional, tag = "1")]
    pub kind: Option<i32>,
    #[prost(uint32, tag = "2")]
    pub column: u32,
    #[prost(uint64, optional, tag = "3")]
    pub length: Option<u64>,
}

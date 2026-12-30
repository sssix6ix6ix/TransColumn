//! Projection of Lance's file.proto, file2.proto and encodings-v2-1.proto.
//! Keep the direct encoding's protobuf Any type URL so unrelated layouts
//! with the same numeric field tags cannot be mistaken for an Int32 page.
use prost::{Message, Oneof};

#[derive(Message)]
pub(super) struct Descriptor {
    #[prost(message, optional, tag = "1")]
    pub schema: Option<Schema>,
    #[prost(uint64, tag = "2")]
    pub rows: u64,
}

#[derive(Message)]
pub(super) struct Schema {
    #[prost(message, repeated, tag = "1")]
    pub fields: Vec<Field>,
    // Only presence matters for the direct path. Keep map entries opaque.
    #[prost(bytes, repeated, tag = "5")]
    pub metadata: Vec<Vec<u8>>,
}

#[derive(Message)]
pub(super) struct Field {
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(int32, tag = "3")]
    pub id: i32,
    #[prost(int32, tag = "4")]
    pub parent: i32,
    #[prost(string, tag = "5")]
    pub logical_type: String,
    #[prost(bool, tag = "6")]
    pub nullable: bool,
    #[prost(int32, tag = "7")]
    pub encoding: i32,
    #[prost(bytes, optional, tag = "8")]
    pub dictionary: Option<Vec<u8>>,
    #[prost(string, tag = "9")]
    pub extension: String,
    #[prost(bytes, repeated, tag = "10")]
    pub metadata: Vec<Vec<u8>>,
    #[prost(bool, tag = "12")]
    pub primary_key: bool,
    #[prost(uint32, tag = "13")]
    pub primary_position: u32,
    #[prost(bool, tag = "14")]
    pub clustering_key: bool,
    #[prost(uint32, tag = "15")]
    pub clustering_position: u32,
}

#[cfg(feature = "ipc")]
impl Field {
    pub fn annotated(&self) -> bool {
        !self.metadata.is_empty()
            || !self.extension.is_empty()
            || self.primary_key
            || self.primary_position != 0
            || self.clustering_key
            || self.clustering_position != 0
    }
}

#[derive(Message)]
pub(super) struct Column {
    #[prost(message, optional, tag = "1")]
    pub encoding: Option<Encoding>,
    #[prost(message, repeated, tag = "2")]
    pub pages: Vec<Page>,
    #[prost(uint64, repeated, tag = "3")]
    pub offsets: Vec<u64>,
    #[prost(uint64, repeated, tag = "4")]
    pub sizes: Vec<u64>,
}

#[derive(Message)]
pub(super) struct Page {
    #[prost(uint64, repeated, tag = "1")]
    pub offsets: Vec<u64>,
    #[prost(uint64, repeated, tag = "2")]
    pub sizes: Vec<u64>,
    #[prost(uint64, tag = "3")]
    pub rows: u64,
    #[prost(message, optional, tag = "4")]
    pub encoding: Option<Encoding>,
    #[prost(uint64, tag = "5")]
    pub priority: u64,
}

#[derive(Message)]
pub(super) struct Encoding {
    #[prost(oneof = "Location", tags = "1, 2, 3")]
    pub location: Option<Location>,
}

#[derive(Oneof)]
pub(super) enum Location {
    #[prost(bytes, tag = "1")]
    Indirect(Vec<u8>),
    #[prost(message, tag = "2")]
    Direct(Direct),
    #[prost(message, tag = "3")]
    None(()),
}

#[derive(Message)]
pub(super) struct Direct {
    #[prost(message, optional, tag = "1")]
    pub encoding: Option<Any>,
}

#[derive(Message)]
pub(super) struct Any {
    #[prost(string, tag = "1")]
    pub type_url: String,
    #[prost(bytes, tag = "2")]
    pub value: Vec<u8>,
}

#[derive(Message)]
pub(super) struct PageLayout {
    #[prost(oneof = "Layout", tags = "1, 2, 3, 4")]
    pub layout: Option<Layout>,
}

#[derive(Oneof)]
pub(super) enum Layout {
    #[prost(message, tag = "1")]
    Mini(Mini),
    #[prost(message, tag = "2")]
    Constant(Constant),
    #[prost(bytes, tag = "3")]
    FullZip(Vec<u8>),
    #[prost(bytes, tag = "4")]
    Blob(Vec<u8>),
}

#[derive(Message)]
pub(super) struct Constant {
    #[prost(int32, repeated, tag = "5")]
    pub layers: Vec<i32>,
    #[prost(bytes, optional, tag = "6")]
    pub inline: Option<Vec<u8>>,
    #[prost(bytes, optional, tag = "7")]
    pub repetition: Option<Vec<u8>>,
    #[prost(bytes, optional, tag = "8")]
    pub definition: Option<Vec<u8>>,
    #[prost(uint64, tag = "9")]
    pub repetitions: u64,
    #[prost(uint64, tag = "10")]
    pub definitions: u64,
}

#[derive(Message)]
pub(super) struct Mini {
    #[prost(bytes, optional, tag = "1")]
    pub repetition: Option<Vec<u8>>,
    #[prost(bytes, optional, tag = "2")]
    pub definition: Option<Vec<u8>>,
    #[prost(message, optional, tag = "3")]
    pub values: Option<Values>,
    #[prost(bytes, optional, tag = "4")]
    pub dictionary: Option<Vec<u8>>,
    #[prost(uint64, tag = "5")]
    pub dictionary_size: u64,
    #[prost(int32, repeated, tag = "6")]
    pub layers: Vec<i32>,
    #[prost(uint64, tag = "7")]
    pub buffers: u64,
    #[prost(uint32, tag = "8")]
    pub repetition_depth: u32,
    #[prost(uint64, tag = "9")]
    pub items: u64,
    #[prost(bool, tag = "10")]
    pub large: bool,
}

#[derive(Message)]
pub(super) struct Values {
    #[prost(oneof = "Codec", tags = "1, 2, 5, 8")]
    pub codec: Option<Codec>,
}

#[derive(Oneof)]
pub(super) enum Codec {
    #[prost(message, tag = "1")]
    Flat(Width),
    #[prost(message, tag = "2")]
    Variable(Variable),
    #[prost(message, tag = "5")]
    InlineBitpacking(Width),
    #[prost(bytes, tag = "8")]
    Rle(Vec<u8>),
}

#[derive(Message)]
pub(super) struct Variable {
    #[prost(bytes, optional, tag = "1")]
    pub offsets: Option<Vec<u8>>,
    #[prost(bytes, optional, tag = "2")]
    pub compression: Option<Vec<u8>>,
}

// Flat and InlineBitpacking share these two fields for a fixed-width leaf.
#[derive(Message)]
pub(super) struct Width {
    #[prost(uint64, tag = "1")]
    pub bits: u64,
    #[prost(bytes, optional, tag = "2")]
    pub compression: Option<Vec<u8>>,
}

use anyhow::{Context, Result, bail, ensure};
use arrow_array::builder::{BinaryBuilder, StructBuilder, UInt8Builder};
use arrow_schema::{DataType, Field, Fields, extension::EXTENSION_TYPE_NAME_KEY};

pub(super) const INET: &str = "transcolumn.postgresql.inet";
pub(super) const MACADDR: &str = "transcolumn.postgresql.macaddr";

fn inet_fields() -> Fields {
    Fields::from(vec![
        Field::new("family", DataType::UInt8, false),
        Field::new("prefix", DataType::UInt8, false),
        Field::new("address", DataType::Binary, false),
    ])
}

/// PostgreSQL INET. Each valid struct holds family 4 or 6, a prefix length in
/// bits, and the original 4 or 16 address octets, including any host bits.
pub fn inet_field(name: impl Into<String>, nullable: bool) -> Field {
    Field::new(name, DataType::Struct(inet_fields()), nullable)
        .with_metadata([(EXTENSION_TYPE_NAME_KEY, INET)])
}

/// PostgreSQL MACADDR. The six octets retain their original order.
pub fn macaddr_field(name: impl Into<String>, nullable: bool) -> Field {
    Field::new(name, DataType::FixedSizeBinary(6), nullable)
        .with_metadata([(EXTENSION_TYPE_NAME_KEY, MACADDR)])
}

pub(super) fn inet_builder(field: &Field) -> Result<StructBuilder> {
    let fields = inet_fields();
    ensure!(
        matches!(field.data_type(), DataType::Struct(children) if children == &fields),
        "invalid INET storage type"
    );
    Ok(StructBuilder::from_fields(fields, 0))
}

pub(super) fn append_inet(builder: &mut StructBuilder, data: Option<&[u8]>) -> Result<()> {
    let (family, prefix, address) = if let Some(bytes) = data {
        // PostgreSQL network_send: wire family, bits, is_cidr, address length.
        let (&[tag, bits, cidr, len], address) = bytes
            .split_first_chunk::<4>()
            .context("invalid INET header length")?;
        let (family, width) = match tag {
            2 => (4, 4),
            3 => (6, 16),
            _ => bail!("unknown INET family {tag}"),
        };
        ensure!(cidr == 0, "expected INET, got CIDR flag {cidr}");
        ensure!(bits <= width * 8, "invalid IPv{family} prefix {bits}");
        ensure!(
            len == width && address.len() == usize::from(width),
            "invalid IPv{family} address length: expected {width}, declared {len}, got {}",
            address.len()
        );
        (family, bits, address)
    } else {
        // Child fields are required. Only the parent owns the validity bit.
        (0, 0, &[][..])
    };
    let addresses = builder.field_builder::<BinaryBuilder>(2).unwrap();
    ensure!(
        address.len() <= i32::MAX as usize - addresses.values_slice().len(),
        "INET exceeds Arrow's i32 offset limit, reduce the batch size"
    );
    addresses.append_value(address);
    builder
        .field_builder::<UInt8Builder>(0)
        .unwrap()
        .append_value(family);
    builder
        .field_builder::<UInt8Builder>(1)
        .unwrap()
        .append_value(prefix);
    builder.append(data.is_some());
    Ok(())
}

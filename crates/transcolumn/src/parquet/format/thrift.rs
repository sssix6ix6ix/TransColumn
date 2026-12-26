use polars_parquet_format::thrift::{
    Error, ProtocolError, ProtocolErrorKind, Result,
    protocol::{TInputProtocol, TListIdentifier, TOutputProtocol, TType},
};
use std::io::{self, Read, Write};

// Capture the original compact Thrift bytes during validation, including
// unknown fields that reserializing the decoded object would lose.
pub(in crate::parquet) struct RecordingReader<'a, R, W> {
    pub(in crate::parquet) input: &'a mut R,
    pub(in crate::parquet) bytes: &'a mut W,
}

impl<R: Read, W: Write> Read for RecordingReader<'_, R, W> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.input.read(buf)?;
        self.bytes.write_all(&buf[..n])?;
        Ok(n)
    }
}

pub(in crate::parquet) trait ThriftValue: Sized {
    const TYPE: TType;

    fn read(input: &mut impl TInputProtocol) -> Result<Self>;
    fn write(&self, output: &mut impl TOutputProtocol) -> Result<()>;

    fn read_field(input: &mut impl TInputProtocol, field_type: TType) -> Result<Self> {
        check_type(Self::TYPE, field_type)?;
        Self::read(input)
    }
}

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(ProtocolError::new(ProtocolErrorKind::InvalidData, message))
}

pub(super) fn check_type(expected: TType, actual: TType) -> Result<()> {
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
scalar!(i8, I08, read_i8, write_i8, |value: &i8| *value);
scalar!(i16, I16, read_i16, write_i16, |value: &i16| *value);
scalar!(i32, I32, read_i32, write_i32, |value: &i32| *value);
scalar!(i64, I64, read_i64, write_i64, |value: &i64| *value);
scalar!(f64, Double, read_double, write_double, |value: &f64| *value);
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

// All Parquet union variants below have a struct payload. Require exactly one
// known field so unsupported annotations cannot disappear during a rewrite.
macro_rules! parquet_union {
    ($name:ident { $($id:literal : $variant:ident($ty:ty)),+ $(,)? }) => {
        #[derive(Clone, Debug, PartialEq)]
        pub(super) enum $name {
            $($variant($ty)),+
        }

        impl ThriftValue for $name {
            const TYPE: TType = TType::Struct;

            fn read(input: &mut impl TInputProtocol) -> Result<Self> {
                input.read_struct_begin()?;
                let field = input.read_field_begin()?;
                check_type(TType::Struct, field.field_type)?;
                let value = match field_id(&field)? {
                    $($id => Self::$variant(<$ty>::read(input)?),)+
                    id => return Err(invalid(format!("unsupported {} field {id}", stringify!($name)))),
                };
                input.read_field_end()?;
                check_type(TType::Stop, input.read_field_begin()?.field_type)?;
                input.read_struct_end()?;
                Ok(value)
            }

            fn write(&self, output: &mut impl TOutputProtocol) -> Result<()> {
                output.write_struct_begin(&TStructIdentifier::new(stringify!($name)))?;
                match self {
                    $(Self::$variant(value) => {
                        output.write_field_begin(&TFieldIdentifier::new(
                            stringify!($variant), TType::Struct, $id,
                        ))?;
                        value.write(output)?;
                    })+
                }
                output.write_field_end()?;
                output.write_field_stop()?;
                output.write_struct_end()?;
                Ok(())
            }
        }
    };
}

pub(super) use {generated, parquet_struct, parquet_union};

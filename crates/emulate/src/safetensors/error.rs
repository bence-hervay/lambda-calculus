//! What can be wrong with a safetensors file, and where.

use std::fmt;

use super::dtype::Dtype;
use crate::json::{JsonErrorKind, Kind, LengthLimit};

/// A file that is not a safetensors file, or not one the reader takes:
/// what is wrong and the offset in the file, in bytes, where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SafetensorsError {
    /// Where in the file: for a fault of the header, the offset of the
    /// value that is wrong; for a byte no tensor covers, that byte.
    pub offset: u64,
    /// What is wrong.
    pub kind: SafetensorsErrorKind,
}

/// The fields of a tensor's entry in the header.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TensorField {
    /// `dtype`: the type of the elements.
    Dtype,
    /// `shape`: the length of each dimension.
    Shape,
    /// `data_offsets`: where the bytes begin and end.
    DataOffsets,
}

lambda_term::option::named_option! {
    TensorField: "field of a tensor" {
        Dtype => "dtype",
        Shape => "shape",
        DataOffsets => "data_offsets",
    }
}

/// What can be wrong with a safetensors file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SafetensorsErrorKind {
    /// The file is shorter than the eight bytes that give the header's
    /// length.
    ShortFile {
        /// The bytes the file has.
        length: u64,
    },
    /// The header is longer than the limit; it was not read.
    HeaderTooLong {
        /// The bytes the header has, by the file's first eight.
        length: u64,
        /// The most it may have.
        limit: LengthLimit,
    },
    /// The header goes past the end of the file.
    HeaderPastEnd {
        /// The bytes the header has, by the file's first eight.
        length: u64,
        /// The bytes the file has after the first eight.
        available: u64,
    },
    /// The header does not begin with `{`.
    HeaderStart {
        /// The byte it begins with, if it is not empty.
        found: Option<u8>,
    },
    /// The header is padded after its object with a byte other than a
    /// space.
    Padding {
        /// The byte.
        found: u8,
    },
    /// The header is not JSON.
    Json(JsonErrorKind),
    /// A value of the header is of the wrong kind: the metadata and each
    /// tensor's entry must be objects, a field of the metadata a string.
    WrongKind {
        /// What the value is, as its place in the header names it.
        what: Place,
        /// The kind it must be.
        expected: Kind,
        /// The kind it is.
        found: Kind,
    },
    /// A tensor's entry lacks a field.
    MissingField {
        /// The tensor.
        tensor: String,
        /// The field.
        field: TensorField,
    },
    /// A tensor's entry has a field the format does not define.
    UnknownField {
        /// The tensor.
        tensor: String,
        /// The field's name.
        field: String,
    },
    /// A tensor's `dtype` names no type the reader knows.
    UnknownDtype {
        /// The tensor.
        tensor: String,
        /// The name.
        name: String,
    },
    /// An entry of a tensor's `shape` or `data_offsets` is not a whole
    /// number of the range the reader can address.
    NotACount {
        /// The tensor.
        tensor: String,
        /// The field.
        field: TensorField,
        /// The entry's position in the field.
        index: usize,
    },
    /// A tensor's `data_offsets` does not hold two numbers.
    OffsetCount {
        /// The tensor.
        tensor: String,
        /// The numbers it holds.
        count: usize,
    },
    /// A tensor's data ends before it begins.
    ReversedOffsets {
        /// The tensor.
        tensor: String,
        /// Where its bytes begin, from the end of the header.
        begin: u64,
        /// Where they end.
        end: u64,
    },
    /// A tensor has more elements than the reader can count.
    TooManyElements {
        /// The tensor.
        tensor: String,
    },
    /// A tensor's bytes are not as many as its shape and type need.
    WrongLength {
        /// The tensor.
        tensor: String,
        /// The type of its elements.
        dtype: Dtype,
        /// The elements its shape has.
        elements: u64,
        /// The bytes they need.
        expected: u64,
        /// The bytes its offsets give it.
        found: u64,
    },
    /// A tensor's bytes go past the end of the file.
    OutOfRange {
        /// The tensor.
        tensor: String,
        /// Where its bytes end, from the end of the header.
        end: u64,
        /// The bytes the file has after the header.
        available: u64,
    },
    /// Two tensors share bytes.
    Overlap {
        /// The tensor whose bytes begin first.
        first: String,
        /// The one that begins inside them.
        second: String,
        /// Where the second begins, from the end of the header.
        begin: u64,
        /// Where the first ends.
        end: u64,
    },
    /// Bytes after the header belong to no tensor.
    Unclaimed {
        /// Where they begin, from the end of the header.
        begin: u64,
        /// Where they end.
        end: u64,
    },
}

/// A place in the header, for saying which value is wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Place {
    /// The object of `__metadata__`.
    Metadata,
    /// A field of the metadata.
    MetadataField(String),
    /// A tensor's entry.
    Tensor(String),
    /// A field of a tensor's entry.
    Field {
        /// The tensor.
        tensor: String,
        /// The field.
        field: TensorField,
    },
}

impl fmt::Display for Place {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metadata => formatter.write_str("the metadata"),
            Self::MetadataField(key) => write!(formatter, "the metadata's field {key:?}"),
            Self::Tensor(tensor) => write!(formatter, "the entry of tensor {tensor:?}"),
            Self::Field { tensor, field } => {
                write!(formatter, "the field {field} of tensor {tensor:?}")
            }
        }
    }
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "at byte {}, ", self.offset)?;
        match &self.kind {
            SafetensorsErrorKind::ShortFile { length } => write!(
                formatter,
                "the file ends: it has {length} bytes, fewer than the 8 that give the header's \
                 length"
            ),
            SafetensorsErrorKind::HeaderTooLong { length, limit } => write!(
                formatter,
                "the header is said to have {length} bytes, more than the limit of {limit}"
            ),
            SafetensorsErrorKind::HeaderPastEnd { length, available } => write!(
                formatter,
                "the header is said to have {length} bytes, but only {available} follow"
            ),
            SafetensorsErrorKind::HeaderStart { found: Some(byte) } => {
                write!(formatter, "the header begins with {byte:#04x}, not '{{'")
            }
            SafetensorsErrorKind::HeaderStart { found: None } => {
                formatter.write_str("the header is empty, not an object")
            }
            SafetensorsErrorKind::Padding { found } => write!(
                formatter,
                "the header is padded with {found:#04x}, where only spaces may pad it"
            ),
            SafetensorsErrorKind::Json(kind) => {
                write!(formatter, "the header is not JSON the reader takes: {kind}")
            }
            SafetensorsErrorKind::WrongKind { what, expected, found } => {
                write!(formatter, "{what} is a {found}, where it must be a {expected}")
            }
            SafetensorsErrorKind::MissingField { tensor, field } => {
                write!(formatter, "tensor {tensor:?} has no field {field}")
            }
            SafetensorsErrorKind::UnknownField { tensor, field } => {
                write!(formatter, "tensor {tensor:?} has a field {field:?}, which no tensor has")
            }
            SafetensorsErrorKind::UnknownDtype { tensor, name } => {
                write!(
                    formatter,
                    "tensor {tensor:?} has elements of type {name:?}, which is unknown"
                )
            }
            SafetensorsErrorKind::NotACount { tensor, field, index } => write!(
                formatter,
                "entry {index} of the field {field} of tensor {tensor:?} is not a whole number \
                 the reader can address"
            ),
            SafetensorsErrorKind::OffsetCount { tensor, count } => write!(
                formatter,
                "the field data_offsets of tensor {tensor:?} holds {count} numbers, not 2"
            ),
            SafetensorsErrorKind::ReversedOffsets { tensor, begin, end } => write!(
                formatter,
                "the data of tensor {tensor:?} ends at {end}, before it begins at {begin}"
            ),
            SafetensorsErrorKind::TooManyElements { tensor } => {
                write!(formatter, "tensor {tensor:?} has more elements than the reader can count")
            }
            SafetensorsErrorKind::WrongLength { tensor, dtype, elements, expected, found } => {
                write!(
                    formatter,
                    "tensor {tensor:?} has {found} bytes, but its {elements} elements of type \
                     {dtype} need {expected}"
                )
            }
            SafetensorsErrorKind::OutOfRange { tensor, end, available } => write!(
                formatter,
                "the data of tensor {tensor:?} ends at {end}, past the {available} bytes after \
                 the header"
            ),
            SafetensorsErrorKind::Overlap { first, second, begin, end } => write!(
                formatter,
                "tensor {second:?} begins at {begin}, inside tensor {first:?}, which ends at {end}"
            ),
            SafetensorsErrorKind::Unclaimed { begin, end } => write!(
                formatter,
                "the bytes from {begin} to {end} after the header belong to no tensor"
            ),
        }
    }
}

impl std::error::Error for SafetensorsError {}

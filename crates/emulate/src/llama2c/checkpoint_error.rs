//! What can be wrong with a checkpoint file.

use std::fmt;

use crate::model::{ShapeError, Size, Tensor};

/// A file that is not a checkpoint in llama2.c's legacy format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CheckpointError {
    /// The file is shorter than the header of seven numbers.
    ShortHeader {
        /// The bytes the file has.
        length: u64,
    },
    /// The file starts with the mark of llama2.c's versioned formats, which
    /// are not read yet.
    Versioned {
        /// The version that follows the mark, if the file is long enough to
        /// have one.
        version: Option<i32>,
    },
    /// A size in the header is zero or negative (the vocabulary may be
    /// negative, which says the classifier is a matrix of its own, but not
    /// zero).
    NotPositive {
        /// Which size.
        size: Size,
        /// What the header says.
        value: i32,
    },
    /// The sizes in the header do not make a model.
    Shape(ShapeError),
    /// The sizes in the header ask for more bytes than a `u64` counts.
    TooLarge,
    /// The file is not as long as the header says it must be.
    WrongLength {
        /// The bytes the header asks for.
        expected: u64,
        /// The bytes the file has.
        found: u64,
    },
    /// A weight is not a finite number.
    NotFinite {
        /// The tensor it belongs to.
        tensor: Tensor,
        /// The layer, for a tensor every layer has.
        layer: Option<usize>,
        /// Its place in the tensor (of the layer), counted from zero.
        entry: u64,
        /// Its offset in the file, in bytes.
        offset: u64,
        /// Its bits.
        bits: u32,
    },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ShortHeader { length } => write!(
                formatter,
                "a checkpoint starts with a header of {} bytes, and the file has {length}",
                super::HEADER_BYTES
            ),
            Self::Versioned { version: Some(version) } => write!(
                formatter,
                "the file is in llama2.c's versioned format, version {version}, which is not \
                 read; only the legacy format is"
            ),
            Self::Versioned { version: None } => write!(
                formatter,
                "the file starts with the mark of llama2.c's versioned formats, which are not \
                 read; only the legacy format is"
            ),
            Self::NotPositive { size, value } => {
                write!(formatter, "the header gives the {size} as {value}, which is not positive")
            }
            Self::Shape(error) => write!(formatter, "the header's sizes do not fit: {error}"),
            Self::TooLarge => {
                write!(formatter, "the header's sizes ask for more bytes than can be counted")
            }
            Self::WrongLength { expected, found } => write!(
                formatter,
                "the header's sizes ask for a file of {expected} bytes, and the file has {found}"
            ),
            Self::NotFinite { tensor, layer, entry, offset, bits } => {
                write!(formatter, "entry {entry} of the {tensor}")?;
                if let Some(layer) = layer {
                    write!(formatter, " of layer {layer}")?;
                }
                write!(
                    formatter,
                    ", at byte {offset}, is {} (bits {bits:#010x}), not a finite number",
                    f32::from_bits(bits)
                )
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<ShapeError> for CheckpointError {
    fn from(error: ShapeError) -> Self {
        Self::Shape(error)
    }
}

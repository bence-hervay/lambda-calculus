//! What can be wrong with the tensors of a model's file, against what its
//! configuration asks for.

use std::fmt;

use crate::model::WeightsDoNotFit;
use crate::safetensors::Dtype;

/// The tensors of a file that do not make the model its configuration
/// describes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TensorsError {
    /// A tensor the model needs is not in the checkpoint.
    Missing {
        /// Its name.
        name: String,
    },
    /// A tensor of the checkpoint is no part of the model: every tensor
    /// must be read.
    Unread {
        /// Its name.
        name: String,
    },
    /// A tensor's shape is not the one the configuration asks for.
    WrongShape {
        /// Its name.
        name: String,
        /// The shape asked for.
        expected: Vec<usize>,
        /// The shape it has.
        found: Vec<usize>,
    },
    /// A tensor's elements are not floats an `f32` holds exactly.
    NotFloat {
        /// Its name.
        name: String,
        /// Their type.
        dtype: Dtype,
    },
    /// An element is infinite or not a number.
    NotFinite {
        /// The tensor's name.
        name: String,
        /// The element's row in the file.
        row: usize,
        /// Its column.
        column: usize,
        /// The file of the checkpoint it is in.
        file: String,
        /// Where its bytes begin in that file.
        offset: u64,
    },
    /// The weights do not fit the shape: a contract of the reader broken.
    Weights(WeightsDoNotFit),
}

impl fmt::Display for TensorsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { name } => write!(formatter, "the checkpoint has no tensor {name:?}"),
            Self::Unread { name } => write!(
                formatter,
                "the checkpoint's tensor {name:?} is no part of the model, and every tensor must \
                 be read"
            ),
            Self::WrongShape { name, expected, found } => write!(
                formatter,
                "the tensor {name:?} has shape {found:?}, where the configuration asks for \
                 {expected:?}"
            ),
            Self::NotFloat { name, dtype } => write!(
                formatter,
                "the tensor {name:?} has elements of type {dtype}, which are not floats an f32 \
                 holds exactly"
            ),
            Self::NotFinite { name, row, column, file, offset } => write!(
                formatter,
                "at byte {offset} of {file}, the element of row {row} and column {column} of the \
                 tensor {name:?} is not finite"
            ),
            Self::Weights(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for TensorsError {}

impl From<WeightsDoNotFit> for TensorsError {
    fn from(error: WeightsDoNotFit) -> Self {
        Self::Weights(error)
    }
}

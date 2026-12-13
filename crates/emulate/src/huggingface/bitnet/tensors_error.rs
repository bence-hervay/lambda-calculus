//! What can be wrong with the tensors of a `BitNet` checkpoint, against what
//! its configuration asks for.

use std::fmt;

use crate::safetensors::Dtype;

/// The tensors of a checkpoint that do not make the `BitNet` its
/// configuration describes, each error with the tensor it is about and,
/// where it is one element, the file and byte it stands at.
#[derive(Clone, PartialEq, Debug)]
pub enum BitNetTensorsError {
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
    /// A packed matrix has the columns of its matrix but not a quarter of
    /// its rows.
    NotAQuarter {
        /// Its name.
        name: String,
        /// The rows of the matrix it stands for.
        matrix_rows: usize,
        /// The rows it has.
        found: usize,
    },
    /// A packed matrix's elements are not bytes.
    NotPacked {
        /// Its name.
        name: String,
        /// Their type.
        dtype: Dtype,
    },
    /// A tensor that must hold floats (the embedding, a gain, a scale)
    /// holds elements of a type an `f32` does not hold exactly.
    NotFloat {
        /// Its name.
        name: String,
        /// Their type.
        dtype: Dtype,
    },
    /// A byte of a packed matrix holds the code 3, which stands for no
    /// weight.
    NotTernary {
        /// The packed matrix.
        name: String,
        /// The weight's row in the matrix.
        row: usize,
        /// Its column.
        column: usize,
        /// The file of the checkpoint the byte is in.
        file: String,
        /// Where the byte stands in that file.
        offset: u64,
    },
    /// A scale is infinite, not a number, or negative: a scale is a mean
    /// magnitude.
    InvalidScale {
        /// The scale's tensor.
        name: String,
        /// Its value.
        value: f32,
        /// The file of the checkpoint it is in.
        file: String,
        /// Where its bytes begin in that file.
        offset: u64,
    },
    /// An element of the embedding or of a gain is infinite or not a
    /// number.
    NotFinite {
        /// The tensor's name.
        name: String,
        /// The element's row.
        row: usize,
        /// Its column.
        column: usize,
        /// The file of the checkpoint it is in.
        file: String,
        /// Where its bytes begin in that file.
        offset: u64,
    },
}

impl fmt::Display for BitNetTensorsError {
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
            Self::NotAQuarter { name, matrix_rows, found } => write!(
                formatter,
                "the packed matrix {name:?} has {found} rows, where four weights to a byte make \
                 a quarter of the matrix's {matrix_rows}"
            ),
            Self::NotPacked { name, dtype } => write!(
                formatter,
                "the packed matrix {name:?} has elements of type {dtype}, where four weights \
                 pack into a byte of type U8"
            ),
            Self::NotFloat { name, dtype } => write!(
                formatter,
                "the tensor {name:?} has elements of type {dtype}, which are not floats an f32 \
                 holds exactly"
            ),
            Self::NotTernary { name, row, column, file, offset } => write!(
                formatter,
                "at byte {offset} of {file}, the weight of row {row} and column {column} of the \
                 packed matrix {name:?} has the code 3, which stands for no weight"
            ),
            Self::InvalidScale { name, value, file, offset } => write!(
                formatter,
                "at byte {offset} of {file}, the scale {name:?} is {value}, where a scale is a \
                 finite mean magnitude"
            ),
            Self::NotFinite { name, row, column, file, offset } => write!(
                formatter,
                "at byte {offset} of {file}, the element of row {row} and column {column} of the \
                 tensor {name:?} is not finite"
            ),
        }
    }
}

impl std::error::Error for BitNetTensorsError {}

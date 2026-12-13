//! What can be wrong with the index of a sharded checkpoint.

use std::fmt;

use super::field_error::FieldError;
use crate::json::JsonError;

/// A `model.safetensors.index.json` that is not one the reader takes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IndexError {
    /// The file is not JSON.
    Json(JsonError),
    /// A field is missing, unknown, or not what the reader takes.
    Field(FieldError),
    /// A file the index names is not a plain name of a `.safetensors` file
    /// beside the index: a path, a hidden file, or another kind of file.
    FileName {
        /// Where the name stands in the index.
        offset: u64,
        /// The name.
        name: String,
    },
}

impl fmt::Display for IndexError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "the index is not JSON: {error}"),
            Self::Field(error) => write!(formatter, "the index: {error}"),
            Self::FileName { offset, name } => write!(
                formatter,
                "the index, at byte {offset}: {name:?} is not the name of a .safetensors file \
                 beside it"
            ),
        }
    }
}

impl std::error::Error for IndexError {}

impl From<JsonError> for IndexError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<FieldError> for IndexError {
    fn from(error: FieldError) -> Self {
        Self::Field(error)
    }
}

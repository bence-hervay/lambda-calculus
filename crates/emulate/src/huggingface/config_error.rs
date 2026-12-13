//! What can be wrong with a model's `config.json`.

use std::fmt;

use super::field_error::FieldError;
use crate::json::JsonError;
use crate::model::ShapeError;

/// A `config.json` that is not one the reader takes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ConfigError {
    /// The file is not JSON.
    Json(JsonError),
    /// A field is missing, unknown, or not what the reader takes.
    Field(FieldError),
    /// The sizes make no model the forward pass can run.
    Shape(ShapeError),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "config.json is not JSON: {error}"),
            Self::Field(error) => write!(formatter, "config.json: {error}"),
            Self::Shape(error) => write!(formatter, "config.json: {error}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<JsonError> for ConfigError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<FieldError> for ConfigError {
    fn from(error: FieldError) -> Self {
        Self::Field(error)
    }
}

impl From<ShapeError> for ConfigError {
    fn from(error: ShapeError) -> Self {
        Self::Shape(error)
    }
}

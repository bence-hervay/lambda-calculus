//! The error of any stage of the crate.

use std::fmt;

use crate::float::ForwardError;
use crate::integer::IntegerError;
use crate::llama2c::{CheckpointError, TokenizerError};
use crate::tokenizer::{EncodeError, TokenOutOfRange};
use crate::validation::{DifferentVocabularies, LogitsFileError};

/// The error of any stage: reading a file, encoding a text, running a
/// model, comparing runs. It displays as the error it holds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// A checkpoint is malformed.
    Checkpoint(CheckpointError),
    /// A tokenizer file is malformed.
    Tokenizer(TokenizerError),
    /// A text cannot be spelled in a vocabulary.
    Encode(EncodeError),
    /// A token is not in a vocabulary.
    Decode(TokenOutOfRange),
    /// A forward pass cannot take a step.
    Forward(ForwardError),
    /// An integer forward pass cannot take a step.
    Integer(IntegerError),
    /// A file of logits is malformed.
    LogitsFile(LogitsFileError),
    /// Two files of logits cannot be compared.
    DifferentVocabularies(DifferentVocabularies),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(error) => error.fmt(formatter),
            Self::Tokenizer(error) => error.fmt(formatter),
            Self::Encode(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::Forward(error) => error.fmt(formatter),
            Self::Integer(error) => error.fmt(formatter),
            Self::LogitsFile(error) => error.fmt(formatter),
            Self::DifferentVocabularies(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {}

/// `From` for every stage's error.
macro_rules! from_stage {
    ($($variant:ident($error:ty)),* $(,)?) => {
        $(
            impl From<$error> for Error {
                fn from(error: $error) -> Self {
                    Self::$variant(error)
                }
            }
        )*
    };
}

from_stage! {
    Checkpoint(CheckpointError),
    Tokenizer(TokenizerError),
    Encode(EncodeError),
    Decode(TokenOutOfRange),
    Forward(ForwardError),
    Integer(IntegerError),
    LogitsFile(LogitsFileError),
    DifferentVocabularies(DifferentVocabularies),
}

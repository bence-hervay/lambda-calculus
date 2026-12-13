//! The error of any stage of the crate.

use std::fmt;

use crate::float::ForwardError;
use crate::huggingface::bitnet::BitNetTensorsError;
use crate::huggingface::tokenizer::TokenizerFileError;
use crate::huggingface::{
    ConfigError, IndexError, ShardError, TensorsError, TokenizerConversionError,
};
use crate::integer::IntegerError;
use crate::json::JsonError;
use crate::safetensors::SafetensorsError;
use lambda_library::components::text::token::specification::DecodeError;

use crate::llama2c::{CheckpointError, ConversionError, TokenizerError};
use crate::run::RunError;
use crate::validation::{DifferentVocabularies, LogitsFileError};

/// The error of any stage: reading a file, decoding tokens, running a
/// model, comparing runs. It displays as the error it holds.
#[derive(Clone, PartialEq, Debug)]
pub enum Error {
    /// A checkpoint is malformed.
    Checkpoint(CheckpointError),
    /// A tokenizer file is malformed.
    Tokenizer(TokenizerError),
    /// A tokenizer file that llama2.c reads otherwise than the library's
    /// vocabulary made from it would encode.
    Conversion(ConversionError),
    /// A token is not in a vocabulary.
    Decode(DecodeError),
    /// A forward pass cannot take a step.
    Forward(ForwardError),
    /// An integer forward pass cannot take a step.
    Integer(IntegerError),
    /// A run of the library's components stopped.
    Run(RunError),
    /// A file of logits is malformed.
    LogitsFile(LogitsFileError),
    /// Two files of logits cannot be compared.
    DifferentVocabularies(DifferentVocabularies),
    /// A JSON file is malformed.
    Json(JsonError),
    /// A safetensors file is malformed.
    Safetensors(SafetensorsError),
    /// A `config.json` is malformed or asks for what the reader does not do.
    Config(ConfigError),
    /// A `model.safetensors.index.json` is malformed.
    Index(IndexError),
    /// The files of a sharded checkpoint do not hold what its index says.
    Shards(ShardError),
    /// The tensors of a checkpoint do not make the model of its configuration.
    Tensors(TensorsError),
    /// The tensors of a checkpoint do not make the `BitNet` of its configuration.
    BitNetTensors(BitNetTensorsError),
    /// A `tokenizer.json` is malformed or asks for what the reader does not do.
    TokenizerFile(TokenizerFileError),
    /// A described tokenizer asks for what the library's tokenizer does not do.
    TokenizerConversion(TokenizerConversionError),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(error) => error.fmt(formatter),
            Self::Tokenizer(error) => error.fmt(formatter),
            Self::Conversion(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::Forward(error) => error.fmt(formatter),
            Self::Integer(error) => error.fmt(formatter),
            Self::Run(error) => error.fmt(formatter),
            Self::LogitsFile(error) => error.fmt(formatter),
            Self::DifferentVocabularies(error) => error.fmt(formatter),
            Self::Json(error) => error.fmt(formatter),
            Self::Safetensors(error) => error.fmt(formatter),
            Self::Config(error) => error.fmt(formatter),
            Self::Index(error) => error.fmt(formatter),
            Self::Shards(error) => error.fmt(formatter),
            Self::Tensors(error) => error.fmt(formatter),
            Self::BitNetTensors(error) => error.fmt(formatter),
            Self::TokenizerFile(error) => error.fmt(formatter),
            Self::TokenizerConversion(error) => error.fmt(formatter),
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
    Conversion(ConversionError),
    Decode(DecodeError),
    Forward(ForwardError),
    Integer(IntegerError),
    Run(RunError),
    LogitsFile(LogitsFileError),
    DifferentVocabularies(DifferentVocabularies),
    Json(JsonError),
    Safetensors(SafetensorsError),
    Config(ConfigError),
    Index(IndexError),
    Shards(ShardError),
    Tensors(TensorsError),
    BitNetTensors(BitNetTensorsError),
    TokenizerFile(TokenizerFileError),
    TokenizerConversion(TokenizerConversionError),
}

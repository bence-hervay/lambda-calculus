//! What can be wrong with the parts of a tokenizer.

use std::fmt;

use crate::components::text::split::SpecialTokensError;
use crate::components::text::token::{TokenId, VocabularyError};

/// Parts that do not make a [`Pipeline`](super::Pipeline).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PipelineError {
    /// The tokens and merges do not make a vocabulary.
    Vocabulary(VocabularyError),
    /// A special token is not one of the tokens.
    SpecialOutOfRange {
        /// The special token.
        token: TokenId,
        /// How many tokens there are.
        count: usize,
    },
    /// The special tokens cannot be found in text.
    Special(SpecialTokensError),
    /// The token of the beginning is not one of the tokens.
    BeginOutOfRange {
        /// The token of the beginning.
        token: TokenId,
        /// How many tokens there are.
        count: usize,
    },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vocabulary(error) => write!(formatter, "{error}"),
            Self::SpecialOutOfRange { token, count } => write!(
                formatter,
                "special token {token} is not one of the {count} tokens of the vocabulary"
            ),
            Self::Special(error) => write!(formatter, "{error}"),
            Self::BeginOutOfRange { token, count } => write!(
                formatter,
                "the token of the beginning {token} is not one of the {count} tokens of the \
                 vocabulary"
            ),
        }
    }
}

impl std::error::Error for PipelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vocabulary(error) => Some(error),
            Self::Special(error) => Some(error),
            Self::SpecialOutOfRange { .. } | Self::BeginOutOfRange { .. } => None,
        }
    }
}

impl From<VocabularyError> for PipelineError {
    fn from(error: VocabularyError) -> Self {
        Self::Vocabulary(error)
    }
}

impl From<SpecialTokensError> for PipelineError {
    fn from(error: SpecialTokensError) -> Self {
        Self::Special(error)
    }
}

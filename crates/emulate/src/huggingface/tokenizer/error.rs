//! What can be wrong with a `tokenizer.json`.

use std::fmt;

use super::super::field_error::FieldError;
use crate::json::JsonError;

/// A `tokenizer.json` that is not one the reader takes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TokenizerFileError {
    /// The file is not JSON.
    Json(JsonError),
    /// A field is missing, unknown, or not what the reader takes.
    Field(FieldError),
    /// The vocabulary, merges or added tokens disagree with each other.
    Vocabulary {
        /// Where in the file.
        offset: u64,
        /// What disagrees.
        kind: VocabularyErrorKind,
    },
}

/// How the vocabulary, merges or added tokens disagree.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VocabularyErrorKind {
    /// A token's number is not below the number of tokens: the numbers
    /// must run from zero without a gap.
    IdBeyondVocabulary {
        /// The token.
        token: String,
        /// Its number.
        id: u64,
        /// The number of tokens.
        count: usize,
    },
    /// Two tokens have one number.
    IdTwice {
        /// The number.
        id: u32,
        /// The token that had it first.
        first: String,
        /// The one that has it too.
        second: String,
    },
    /// A merge is not two tokens with a space between them.
    MergeNotAPair {
        /// The merge's position in the list.
        index: usize,
    },
    /// A merge names a token that is not in the vocabulary.
    MergeOfUnknownToken {
        /// The merge's position in the list.
        index: usize,
        /// The token.
        token: String,
    },
    /// The two tokens of a merge make a string that is no token.
    MergeMakesNoToken {
        /// The merge's position in the list.
        index: usize,
        /// The string.
        merged: String,
    },
    /// An added token's number is a token of the vocabulary with another
    /// string.
    AddedTokenDiffers {
        /// The number.
        id: u32,
        /// The added token's string.
        content: String,
        /// The vocabulary's.
        vocabulary: String,
    },
    /// The unknown token is not in the vocabulary.
    UnknownTokenNotInVocabulary {
        /// Its string.
        token: String,
    },
}

impl fmt::Display for TokenizerFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "tokenizer.json is not JSON: {error}"),
            Self::Field(error) => write!(formatter, "tokenizer.json: {error}"),
            Self::Vocabulary { offset, kind } => {
                write!(formatter, "tokenizer.json: at byte {offset}, ")?;
                match kind {
                    VocabularyErrorKind::IdBeyondVocabulary { token, id, count } => write!(
                        formatter,
                        "the token {token:?} has number {id}, not below the {count} tokens"
                    ),
                    VocabularyErrorKind::IdTwice { id, first, second } => write!(
                        formatter,
                        "the tokens {first:?} and {second:?} both have number {id}"
                    ),
                    VocabularyErrorKind::MergeNotAPair { index } => write!(
                        formatter,
                        "merge {index} is not two tokens with a space between them"
                    ),
                    VocabularyErrorKind::MergeOfUnknownToken { index, token } => {
                        write!(formatter, "merge {index} names {token:?}, which is no token")
                    }
                    VocabularyErrorKind::MergeMakesNoToken { index, merged } => {
                        write!(formatter, "merge {index} makes {merged:?}, which is no token")
                    }
                    VocabularyErrorKind::AddedTokenDiffers { id, content, vocabulary } => write!(
                        formatter,
                        "the added token {content:?} has number {id}, which the vocabulary gives \
                         to {vocabulary:?}"
                    ),
                    VocabularyErrorKind::UnknownTokenNotInVocabulary { token } => {
                        write!(formatter, "the unknown token {token:?} is no token")
                    }
                }
            }
        }
    }
}

impl std::error::Error for TokenizerFileError {}

impl From<JsonError> for TokenizerFileError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<FieldError> for TokenizerFileError {
    fn from(error: FieldError) -> Self {
        Self::Field(error)
    }
}

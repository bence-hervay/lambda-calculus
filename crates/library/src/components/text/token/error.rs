//! What can be wrong with the entries of a vocabulary.

use std::fmt;

use super::{Start, TokenId};

/// Entries that do not make a [vocabulary](super::Vocabulary).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VocabularyError {
    /// More entries than there are token numbers.
    TooManyTokens {
        /// How many entries there were.
        count: usize,
    },
    /// A text without bytes, which encoding could never make.
    EmptyText {
        /// The token of the text.
        token: TokenId,
    },
    /// Two texts with the same bytes, so that encoding could not choose.
    RepeatedText {
        /// The later token.
        token: TokenId,
        /// The earlier token with the same bytes.
        first: TokenId,
    },
    /// Two tokens that the same byte falls back to.
    RepeatedByte {
        /// The byte.
        byte: u8,
        /// The later token.
        token: TokenId,
        /// The earlier token.
        first: TokenId,
    },
    /// Byte strings start as [bytes](Start::Bytes), and this byte has no
    /// text of its own.
    MissingByte {
        /// The least such byte.
        byte: u8,
    },
    /// Byte strings start as [characters](Start::Characters), and this
    /// byte has no token to fall back to.
    MissingFallback {
        /// The least such byte.
        byte: u8,
    },
}

impl fmt::Display for VocabularyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyTokens { count } => write!(
                formatter,
                "{count} entries are more than there are token numbers, {}",
                u64::from(u32::MAX) + 1
            ),
            Self::EmptyText { token } => {
                write!(formatter, "the text of token {token} has no bytes")
            }
            Self::RepeatedText { token, first } => {
                write!(formatter, "token {token} has the same text as token {first}")
            }
            Self::RepeatedByte { byte, token, first } => write!(
                formatter,
                "byte 0x{byte:02X} falls back to both token {first} and token {token}"
            ),
            Self::MissingByte { byte } => write!(
                formatter,
                "byte 0x{byte:02X} has no text of its own, which a vocabulary that starts as {} needs",
                Start::Bytes
            ),
            Self::MissingFallback { byte } => write!(
                formatter,
                "byte 0x{byte:02X} has no token to fall back to, which a vocabulary that starts as \
                 {} needs",
                Start::Characters
            ),
        }
    }
}

impl std::error::Error for VocabularyError {}

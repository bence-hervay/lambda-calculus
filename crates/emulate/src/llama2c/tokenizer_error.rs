//! What can be wrong with a tokenizer file.

use std::fmt;

use crate::model::Token;
use crate::tokenizer::VocabularyError;

/// A part of a tokenizer file.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TokenizerField {
    /// The length of the longest piece, at the start.
    MaximumLength,
    /// A token's score.
    Score,
    /// The length of a token's piece.
    Length,
    /// The bytes of a token's piece.
    Piece,
}

lambda_term::option::named_option! {
    TokenizerField: "field of a tokenizer file" {
        MaximumLength => "maximum-length",
        Score => "score",
        Length => "length",
        Piece => "piece",
    }
}

/// What is wrong, without where.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TokenizerErrorKind {
    /// The file ends inside a field.
    Truncated {
        /// The field.
        field: TokenizerField,
        /// The token it belongs to, for any field but the first.
        token: Option<Token>,
        /// The bytes the field needs.
        needed: u64,
        /// The bytes left.
        remaining: u64,
    },
    /// The longest piece is said to be shorter than nothing.
    NegativeMaximumLength {
        /// What the file says.
        value: i32,
    },
    /// A piece is said to have a length that is not from one byte to the
    /// longest.
    PieceLength {
        /// Its token.
        token: Token,
        /// What the file says.
        length: i32,
        /// The longest the file allows.
        maximum: u32,
    },
    /// A score is not a finite number.
    NotFiniteScore {
        /// Its token.
        token: Token,
        /// Its bits.
        bits: u32,
    },
    /// Bytes follow the last token.
    TrailingBytes {
        /// How many.
        count: u64,
    },
    /// The pieces do not make a vocabulary.
    Vocabulary(VocabularyError),
}

/// A file that is not a tokenizer in llama2.c's format, and where in it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TokenizerError {
    /// The offset of the field at fault, in bytes.
    pub offset: u64,
    /// What is wrong.
    pub kind: TokenizerErrorKind,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "at byte {}: ", self.offset)?;
        match self.kind {
            TokenizerErrorKind::Truncated { field, token, needed, remaining } => {
                write!(formatter, "the file ends inside the {field}")?;
                if let Some(token) = token {
                    write!(formatter, " of token {token}")?;
                }
                write!(formatter, ", which needs {needed} bytes where {remaining} are left")
            }
            TokenizerErrorKind::NegativeMaximumLength { value } => {
                write!(formatter, "the longest piece is said to have {value} bytes")
            }
            TokenizerErrorKind::PieceLength { token, length, maximum } => write!(
                formatter,
                "the piece of token {token} is said to have {length} bytes, not from 1 to the \
                 longest, {maximum}"
            ),
            TokenizerErrorKind::NotFiniteScore { token, bits } => write!(
                formatter,
                "the score of token {token} is {} (bits {bits:#010x}), not a finite number",
                f32::from_bits(bits)
            ),
            TokenizerErrorKind::TrailingBytes { count } => {
                write!(formatter, "{count} bytes follow the last token")
            }
            TokenizerErrorKind::Vocabulary(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for TokenizerError {}

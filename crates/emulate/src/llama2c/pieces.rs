//! What llama2.c's tokenizer file holds: a piece of bytes and a score for
//! every token.

use std::fmt;

use crate::model::TokenId;

/// One token's piece and its score, as llama2.c's file has them.
#[derive(Clone, PartialEq, Debug)]
pub struct Piece {
    /// The bytes: a text with its spaces written as spaces, or `<0xHH>`
    /// for the token of byte `HH`, or what a special token prints as.
    pub bytes: Vec<u8>,
    /// The score: of two pairs that could merge, the one whose merged
    /// piece scores higher merges first.
    pub score: f32,
}

/// Pieces that llama2.c's file cannot hold.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PiecesError {
    /// A piece has no bytes.
    EmptyPiece {
        /// Its token.
        token: TokenId,
    },
    /// A piece is longer than the longest the file allows.
    PieceTooLong {
        /// Its token.
        token: TokenId,
        /// Its length in bytes.
        length: usize,
        /// The longest allowed.
        maximum: usize,
    },
    /// A score is not a finite number.
    NotFiniteScore {
        /// Its token.
        token: TokenId,
    },
    /// There are more pieces than a [`TokenId`] numbers.
    TooManyPieces {
        /// How many there are.
        count: usize,
    },
}

impl fmt::Display for PiecesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyPiece { token } => write!(formatter, "the piece of token {token} is empty"),
            Self::PieceTooLong { token, length, maximum } => write!(
                formatter,
                "the piece of token {token} has {length} bytes, more than the longest allowed, \
                 {maximum}"
            ),
            Self::NotFiniteScore { token } => {
                write!(formatter, "the score of token {token} is not a finite number")
            }
            Self::TooManyPieces { count } => {
                write!(formatter, "{count} pieces are more than tokens can number")
            }
        }
    }
}

impl std::error::Error for PiecesError {}

/// The pieces of every token, in the order of the tokens, each non-empty,
/// no longer than a maximum, with a finite score: what llama2.c's file
/// holds. [`vocabulary`](super::vocabulary()) makes them the library's
/// vocabulary, which encodes and decodes.
#[derive(Clone, PartialEq, Debug)]
pub struct Pieces {
    pieces: Vec<Piece>,
    maximum_length: usize,
}

impl Pieces {
    /// The pieces, the first that of token 0, none longer than
    /// `maximum_length` bytes.
    ///
    /// # Errors
    ///
    /// Fails if a piece is empty or too long, or a score is not finite.
    pub fn new(pieces: Vec<Piece>, maximum_length: usize) -> Result<Self, PiecesError> {
        if u32::try_from(pieces.len()).is_err() {
            return Err(PiecesError::TooManyPieces { count: pieces.len() });
        }
        for (number, piece) in (0_u32..).zip(&pieces) {
            let token = TokenId::new(number);
            let length = piece.bytes.len();
            if length == 0 {
                return Err(PiecesError::EmptyPiece { token });
            }
            if length > maximum_length {
                return Err(PiecesError::PieceTooLong { token, length, maximum: maximum_length });
            }
            if !piece.score.is_finite() {
                return Err(PiecesError::NotFiniteScore { token });
            }
        }
        Ok(Self { pieces, maximum_length })
    }

    /// How many tokens there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The longest a piece may be, in bytes.
    #[must_use]
    pub const fn maximum_length(&self) -> usize {
        self.maximum_length
    }

    /// Every piece, in the order of the tokens.
    #[must_use]
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }
}

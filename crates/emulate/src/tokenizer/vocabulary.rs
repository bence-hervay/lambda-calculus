//! The pieces of a vocabulary and their scores.

use std::collections::HashMap;
use std::fmt;

use crate::model::Token;

/// One token's piece of text and its score.
#[derive(Clone, PartialEq, Debug)]
pub struct Piece {
    /// The bytes the token stands for. A byte token is written
    /// `<0xHH>`, and stands for the byte `HH`.
    pub bytes: Vec<u8>,
    /// Its score: of two pairs that could be merged, the one whose merged
    /// piece scores higher is merged first.
    pub score: f32,
}

/// A piece that cannot be in a vocabulary.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VocabularyError {
    /// A piece has no bytes.
    EmptyPiece {
        /// Its token.
        token: Token,
    },
    /// A piece is longer than the longest the vocabulary allows.
    PieceTooLong {
        /// Its token.
        token: Token,
        /// Its length in bytes.
        length: usize,
        /// The longest allowed.
        maximum: usize,
    },
    /// A score is not a finite number.
    NotFiniteScore {
        /// Its token.
        token: Token,
    },
    /// There are more pieces than a [`Token`] numbers.
    TooManyPieces {
        /// How many there are.
        count: usize,
    },
}

impl fmt::Display for VocabularyError {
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

impl std::error::Error for VocabularyError {}

/// The pieces of every token, in the order of the tokens, each non-empty,
/// no longer than a maximum, with a finite score.
#[derive(Clone, PartialEq, Debug)]
pub struct Vocabulary {
    pieces: Vec<Piece>,
    maximum_length: usize,
    /// The token of every piece; of two tokens with the same piece, the
    /// first.
    tokens: HashMap<Vec<u8>, Token>,
}

impl Vocabulary {
    /// The vocabulary of `pieces`, the first the piece of token 0, none
    /// longer than `maximum_length` bytes.
    ///
    /// # Errors
    ///
    /// Fails if a piece is empty or too long, or a score is not finite.
    pub fn new(pieces: Vec<Piece>, maximum_length: usize) -> Result<Self, VocabularyError> {
        if u32::try_from(pieces.len()).is_err() {
            return Err(VocabularyError::TooManyPieces { count: pieces.len() });
        }
        let mut tokens = HashMap::with_capacity(pieces.len());
        for (number, piece) in (0_u32..).zip(&pieces) {
            let token = Token(number);
            let length = piece.bytes.len();
            if length == 0 {
                return Err(VocabularyError::EmptyPiece { token });
            }
            if length > maximum_length {
                return Err(VocabularyError::PieceTooLong {
                    token,
                    length,
                    maximum: maximum_length,
                });
            }
            if !piece.score.is_finite() {
                return Err(VocabularyError::NotFiniteScore { token });
            }
            tokens.entry(piece.bytes.clone()).or_insert(token);
        }
        Ok(Self { pieces, maximum_length, tokens })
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

    /// The piece of `token`, if there is such a token.
    #[must_use]
    pub fn piece(&self, token: Token) -> Option<&Piece> {
        self.pieces.get(token.index())
    }

    /// The token whose piece is `bytes`; of several, the first.
    #[must_use]
    pub fn token(&self, bytes: &[u8]) -> Option<Token> {
        self.tokens.get(bytes).copied()
    }

    /// Whether two tokens have the same piece.
    #[must_use]
    pub fn has_duplicates(&self) -> bool {
        self.tokens.len() != self.pieces.len()
    }
}

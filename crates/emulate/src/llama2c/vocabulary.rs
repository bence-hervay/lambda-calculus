//! llama2.c's pieces as the library's vocabulary, which encodes and
//! decodes as llama2.c does.
//!
//! Tokens 0, 1 and 2 are special (unknown, [`BEGINNING`](super::BEGINNING)
//! and [`END`](super::END)); token `3 + b` is the byte `b`, its piece
//! `<0xHH>`; every other token is a text, ranked by its score. Encoding
//! starts from characters and never takes a shortcut.
//!
//! Where llama2.c's program would read the same file otherwise than that
//! vocabulary encodes and decodes, the file is refused rather than read
//! another way. llama2.c finds a piece by binary search, so of two equal
//! pieces it finds either; it merges into any piece, a byte's or a special
//! one's too; it never merges into a piece whose score is −10¹⁰ or less;
//! it puts a space token in front of every text; and it decodes any piece
//! that starts with `<0x` and a number as a byte.

use std::collections::HashMap;
use std::fmt;

use lambda_library::components::text::token::{Entry, Rank, Shortcut, Start, Vocabulary};

use super::pieces::Pieces;
use crate::model::TokenId;

/// The first token of a byte: byte `b` is token `FIRST_BYTE + b`.
pub const FIRST_BYTE: u32 = 3;

/// The score below which, and at which, llama2.c merges nothing.
pub const LOWEST_MERGE_SCORE: f32 = -1e10;

/// A file that llama2.c would read otherwise than the library's vocabulary
/// made from it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ConversionError {
    /// Token `3 + byte` is not the piece of `byte`, or there is no such
    /// token, so that llama2.c, which falls back to that token, would
    /// write something else.
    ByteOutOfPlace {
        /// The byte.
        byte: u8,
        /// The token it falls back to.
        token: TokenId,
    },
    /// Two tokens have the same piece, of which llama2.c finds either.
    RepeatedPiece {
        /// The later token.
        token: TokenId,
        /// The earlier one.
        first: TokenId,
    },
    /// No text is a single space, which llama2.c puts in front of every
    /// text.
    NoSpace,
    /// Two texts make the piece of a byte or a special token, which
    /// llama2.c would merge them into.
    MergesIntoNonText {
        /// The byte or special token.
        token: TokenId,
        /// The text on the left.
        left: TokenId,
        /// The text on the right.
        right: TokenId,
    },
    /// Two texts make a text whose score llama2.c never merges at.
    UnmergeableScore {
        /// The text.
        token: TokenId,
        /// Its score.
        score: f32,
    },
    /// A text starts with `<0x`, with or without a space in front, and
    /// llama2.c's decoder may read it as a byte.
    ReadAsByte {
        /// The text.
        token: TokenId,
    },
}

impl fmt::Display for ConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ByteOutOfPlace { byte, token } => {
                write!(formatter, "token {token} is not the piece <0x{byte:02X}> of byte {byte}")
            }
            Self::RepeatedPiece { token, first } => {
                write!(formatter, "token {token} has the same piece as token {first}")
            }
            Self::NoSpace => write!(formatter, "no text is a single space"),
            Self::MergesIntoNonText { token, left, right } => write!(
                formatter,
                "texts {left} and {right} make the piece of token {token}, which is no text"
            ),
            Self::UnmergeableScore { token, score } => write!(
                formatter,
                "text {token} is made of two texts, but its score {score} is too low to merge at"
            ),
            Self::ReadAsByte { token } => {
                write!(formatter, "text {token} starts with <0x, which decodes as a byte")
            }
        }
    }
}

impl std::error::Error for ConversionError {}

/// The byte a piece `<0xHH>` stands for, with two hexadecimal digits of
/// either case; `None` for any other piece.
fn byte_of(piece: &[u8]) -> Option<u8> {
    let [b'<', b'0', b'x', high, low, b'>'] = piece else { return None };
    let digit = |digit: &u8| char::from(*digit).to_digit(16);
    u8::try_from(digit(high)? * 16 + digit(low)?).ok()
}

/// The library's vocabulary of llama2.c's `pieces`, which encodes and
/// decodes as llama2.c's program does with them.
///
/// Tokens 0, 1 and 2 are special (unknown, [`BEGINNING`](super::BEGINNING)
/// and [`END`](super::END)); token `3 + b` is the byte `b`, its piece
/// `<0xHH>`; every other token is a text, ranked by its score. Encoding
/// starts from characters and never takes a shortcut.
///
/// # Errors
///
/// Fails, with the first token at fault, where llama2.c's program would
/// read the file otherwise than that vocabulary encodes and decodes: it
/// finds a piece by binary search, so of two equal pieces it finds either;
/// it merges into any piece, a byte's or a special one's too; it never
/// merges into a piece whose score is −10¹⁰ or less; it puts a space token
/// in front of every text; and it decodes any piece that starts with
/// `<0x` and a number as a byte. [`ConversionError`] names each.
pub fn vocabulary(pieces: &Pieces) -> Result<Vocabulary, ConversionError> {
    let pieces = pieces.pieces();
    let token = |index: usize| TokenId::from_index(index).expect("pieces that tokens number");
    for byte in 0..=u8::MAX {
        let index = FIRST_BYTE as usize + usize::from(byte);
        if pieces.get(index).and_then(|piece| byte_of(&piece.bytes)) != Some(byte) {
            return Err(ConversionError::ByteOutOfPlace { byte, token: token(index) });
        }
    }
    let mut seen = HashMap::with_capacity(pieces.len());
    for (index, piece) in pieces.iter().enumerate() {
        if let Some(&first) = seen.get(piece.bytes.as_slice()) {
            return Err(ConversionError::RepeatedPiece { token: token(index), first });
        }
        seen.insert(piece.bytes.as_slice(), token(index));
    }
    let scores: Vec<f32> = pieces.iter().map(|piece| piece.score).collect();
    let ranks = Rank::dense_from_scores(&scores).expect("the file's scores are finite");
    let texts = FIRST_BYTE as usize + 256;
    let entry = |index: usize, bytes: &[u8], rank| {
        if index < FIRST_BYTE as usize {
            Entry::Special(bytes.to_vec())
        } else if index < texts {
            Entry::Byte(byte_of(bytes).expect("the bytes are in place"))
        } else {
            Entry::Text { bytes: bytes.to_vec(), rank }
        }
    };
    let entries = pieces
        .iter()
        .zip(ranks)
        .enumerate()
        .map(|(index, (piece, rank))| entry(index, &piece.bytes, rank));
    // Pieces are as many as tokens number and none is empty; the bytes are
    // in place and no two pieces are the same, so no text repeats and
    // every byte has one token to fall back to.
    let vocabulary = Vocabulary::new(entries.collect(), Start::Characters, Shortcut::Never)
        .expect("checked pieces make a vocabulary");
    if vocabulary.text(b" ").is_none() {
        return Err(ConversionError::NoSpace);
    }
    for (index, piece) in pieces.iter().enumerate() {
        if index < texts {
            let halves = (1..piece.bytes.len()).find_map(|middle| {
                let (left, right) = piece.bytes.split_at(middle);
                Some((vocabulary.text(left)?, vocabulary.text(right)?))
            });
            if let Some((left, right)) = halves {
                return Err(ConversionError::MergesIntoNonText {
                    token: token(index),
                    left,
                    right,
                });
            }
        } else {
            let unspaced = piece.bytes.strip_prefix(b" ").unwrap_or(&piece.bytes);
            if piece.bytes.starts_with(b"<0x") || unspaced.starts_with(b"<0x") {
                return Err(ConversionError::ReadAsByte { token: token(index) });
            }
        }
    }
    for (_, _, merged) in vocabulary.pairs() {
        let score = pieces[merged.index()].score;
        if score <= LOWEST_MERGE_SCORE {
            return Err(ConversionError::UnmergeableScore { token: merged, score });
        }
    }
    Ok(vocabulary)
}

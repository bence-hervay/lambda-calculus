//! llama2.c's tokenizer file: the length of the longest piece, then every
//! token's score and piece.
//!
//! The file is a little-endian `i32`, the length of the longest piece,
//! then for every token a little-endian `f32` score, an `i32` length and
//! that many bytes of piece. The number of tokens is not in the file: it
//! is the model's vocabulary, and the reader is told it.

use std::io::{self, Write};

use super::cursor::Cursor;
use super::tokenizer_error::{TokenizerError, TokenizerErrorKind, TokenizerField};
use crate::model::Token;
use crate::tokenizer::{Piece, Vocabulary};

/// Reads a tokenizer of `tokens` tokens.
///
/// # Errors
///
/// Fails if the file ends early or goes on after the last token, if a
/// length is out of range, if a score is not finite, or if `tokens` is
/// more than a [`Token`] numbers; each with the offset of the field at
/// fault.
pub fn read_tokenizer(bytes: &[u8], tokens: usize) -> Result<Vocabulary, TokenizerError> {
    let mut cursor = Cursor::new(bytes);
    let at = |cursor: &Cursor<'_>, kind| TokenizerError { offset: cursor.offset(), kind };
    let truncated = |cursor: &Cursor<'_>, field, token, needed: usize| {
        at(
            cursor,
            TokenizerErrorKind::Truncated {
                field,
                token,
                needed: needed as u64,
                remaining: cursor.remaining() as u64,
            },
        )
    };
    let maximum = match cursor.i32() {
        Some(value) => u32::try_from(value).map_err(|_| TokenizerError {
            offset: 0,
            kind: TokenizerErrorKind::NegativeMaximumLength { value },
        })?,
        None => return Err(truncated(&cursor, TokenizerField::MaximumLength, None, 4)),
    };
    let mut pieces = Vec::with_capacity(tokens.min(bytes.len() / 9));
    for number in 0..tokens {
        let token = Token(u32::try_from(number).map_err(|_| {
            at(
                &cursor,
                TokenizerErrorKind::Vocabulary(crate::tokenizer::VocabularyError::TooManyPieces {
                    count: tokens,
                }),
            )
        })?);
        let offset = cursor.offset();
        let score = cursor
            .f32()
            .ok_or_else(|| truncated(&cursor, TokenizerField::Score, Some(token), 4))?;
        if !score.is_finite() {
            let kind = TokenizerErrorKind::NotFiniteScore { token, bits: score.to_bits() };
            return Err(TokenizerError { offset, kind });
        }
        let offset = cursor.offset();
        let length = cursor
            .i32()
            .ok_or_else(|| truncated(&cursor, TokenizerField::Length, Some(token), 4))?;
        let in_range = u32::try_from(length).ok().filter(|&length| (1..=maximum).contains(&length));
        let Some(length) = in_range else {
            let kind = TokenizerErrorKind::PieceLength { token, length, maximum };
            return Err(TokenizerError { offset, kind });
        };
        let length = length as usize;
        let piece = cursor
            .take(length)
            .ok_or_else(|| truncated(&cursor, TokenizerField::Piece, Some(token), length))?;
        pieces.push(Piece { bytes: piece.to_vec(), score });
    }
    if cursor.remaining() != 0 {
        let kind = TokenizerErrorKind::TrailingBytes { count: cursor.remaining() as u64 };
        return Err(at(&cursor, kind));
    }
    Vocabulary::new(pieces, maximum as usize)
        .map_err(|error| at(&cursor, TokenizerErrorKind::Vocabulary(error)))
}

/// The bytes the tokenizer file of `vocabulary` has.
#[must_use]
pub fn tokenizer_length(vocabulary: &Vocabulary) -> u64 {
    let pieces: u64 = vocabulary.pieces().iter().map(|piece| 8 + piece.bytes.len() as u64).sum();
    4 + pieces
}

/// Writes `vocabulary` as a tokenizer file, which [`read_tokenizer`] reads
/// back as it was, of [`tokenizer_length`] bytes.
///
/// # Errors
///
/// Fails if the longest piece's length does not fit in an `i32`
/// ([`io::ErrorKind::InvalidInput`]), or if writing fails.
pub fn write_tokenizer(vocabulary: &Vocabulary, writer: &mut impl Write) -> io::Result<()> {
    let length = |length: usize| {
        i32::try_from(length).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "a piece is longer than an i32 counts")
        })
    };
    writer.write_all(&length(vocabulary.maximum_length())?.to_le_bytes())?;
    for piece in vocabulary.pieces() {
        writer.write_all(&piece.score.to_le_bytes())?;
        writer.write_all(&length(piece.bytes.len())?.to_le_bytes())?;
        writer.write_all(&piece.bytes)?;
    }
    Ok(())
}

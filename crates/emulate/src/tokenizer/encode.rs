//! Text to tokens: pieces merged pair by pair, the best-scoring first.

use std::fmt;

use super::vocabulary::Vocabulary;
use super::{BEGINNING, END, FIRST_BYTE};
use crate::model::Token;

/// Whether the tokens of a text are framed by the special tokens.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct EncodeOptions {
    /// Put [`BEGINNING`] in front.
    pub beginning: bool,
    /// Put [`END`] at the back.
    pub end: bool,
}

impl EncodeOptions {
    /// What a prompt is encoded with: the beginning token in front, no end
    /// token.
    pub const PROMPT: Self = Self { beginning: true, end: false };
}

/// A text that the vocabulary cannot spell.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EncodeError {
    /// The vocabulary has no piece for a single space, which goes in
    /// front of every text that is not empty.
    NoSpace,
    /// A character has no piece and its byte has no byte token.
    NoByteToken {
        /// The byte.
        byte: u8,
        /// Where its character starts in the text, in bytes.
        offset: usize,
        /// The tokens of the vocabulary.
        vocabulary: usize,
    },
}

impl fmt::Display for EncodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoSpace => {
                write!(
                    formatter,
                    "the vocabulary has no piece for a space, which every text starts with"
                )
            }
            Self::NoByteToken { byte, offset, vocabulary } => write!(
                formatter,
                "the character at byte {offset} has no piece, and its byte {byte:#04x} has no \
                 byte token among {vocabulary} tokens"
            ),
        }
    }
}

impl std::error::Error for EncodeError {}

/// A merge is taken only if its piece scores above this, as llama2.c
/// takes it.
const LOWEST_MERGE_SCORE: f32 = -1e10;

/// The tokens of `text`.
///
/// A text that is not empty starts with a space, as sentencepiece's
/// dummy prefix. Every character becomes the token of its piece, or, if
/// it has none, a byte token for each of its bytes (token `3 + byte`).
/// Then, as long as two neighbouring tokens' pieces make a piece together,
/// the pair whose piece scores highest is merged into it, the leftmost of
/// several equal; a piece scoring at or below −10¹⁰ is never merged into.
///
/// # Errors
///
/// Fails if the text is not empty and the vocabulary has no space, or if
/// a character has neither a piece nor byte tokens.
pub fn encode(
    vocabulary: &Vocabulary,
    text: &str,
    options: EncodeOptions,
) -> Result<Vec<Token>, EncodeError> {
    let mut tokens = Vec::with_capacity(text.len() + 3);
    if options.beginning {
        tokens.push(BEGINNING);
    }
    if !text.is_empty() {
        tokens.push(vocabulary.token(b" ").ok_or(EncodeError::NoSpace)?);
    }
    let mut buffer = [0_u8; 4];
    for (offset, character) in text.char_indices() {
        let bytes = character.encode_utf8(&mut buffer).as_bytes();
        if let Some(token) = vocabulary.token(bytes) {
            tokens.push(token);
            continue;
        }
        for &byte in bytes {
            let token = Token(FIRST_BYTE.0 + u32::from(byte));
            if token.index() >= vocabulary.len() {
                return Err(EncodeError::NoByteToken {
                    byte,
                    offset,
                    vocabulary: vocabulary.len(),
                });
            }
            tokens.push(token);
        }
    }
    merge(vocabulary, &mut tokens);
    if options.end {
        tokens.push(END);
    }
    Ok(tokens)
}

/// Merges the best-scoring pair of neighbours until no pair makes a piece.
fn merge(vocabulary: &Vocabulary, tokens: &mut Vec<Token>) {
    let mut joined = Vec::with_capacity(2 * vocabulary.maximum_length());
    let piece =
        |token: Token| vocabulary.piece(token).map_or(&[][..], |piece| piece.bytes.as_slice());
    loop {
        let mut best: Option<(usize, Token)> = None;
        let mut best_score = LOWEST_MERGE_SCORE;
        for (left, pair) in tokens.windows(2).enumerate() {
            joined.clear();
            joined.extend_from_slice(piece(pair[0]));
            joined.extend_from_slice(piece(pair[1]));
            let Some(merged) = vocabulary.token(&joined) else { continue };
            let score = vocabulary.piece(merged).map_or(LOWEST_MERGE_SCORE, |piece| piece.score);
            if score > best_score {
                best_score = score;
                best = Some((left, merged));
            }
        }
        let Some((left, merged)) = best else { return };
        tokens[left] = merged;
        tokens.remove(left + 1);
    }
}

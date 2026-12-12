//! Tokens back to bytes.

use std::fmt;

use super::BEGINNING;
use super::vocabulary::Vocabulary;
use crate::model::Token;

/// A token past the end of the vocabulary.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TokenOutOfRange {
    /// The token.
    pub token: Token,
    /// The tokens of the vocabulary.
    pub vocabulary: usize,
}

impl fmt::Display for TokenOutOfRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "token {} is past the {} tokens of the vocabulary",
            self.token, self.vocabulary
        )
    }
}

impl std::error::Error for TokenOutOfRange {}

/// The byte a piece `<0xHH>` stands for, with two hexadecimal digits of
/// either case; `None` for any other piece.
fn byte_of(piece: &[u8]) -> Option<u8> {
    let [b'<', b'0', b'x', high, low, b'>'] = piece else { return None };
    let digit = |digit: &u8| char::from(*digit).to_digit(16);
    Some(
        u8::try_from(digit(high)? * 16 + digit(low)?)
            .unwrap_or_else(|_| unreachable!("two digits")),
    )
}

/// Appends what `token` stands for, after `previous`, to `output`.
///
/// A byte token `<0xHH>` stands for its byte, and any other token for its
/// piece, without its leading space if it follows [`BEGINNING`].
///
/// # Errors
///
/// Fails if `token` is past the end of the vocabulary.
pub fn decode(
    vocabulary: &Vocabulary,
    previous: Token,
    token: Token,
    output: &mut Vec<u8>,
) -> Result<(), TokenOutOfRange> {
    let piece =
        vocabulary.piece(token).ok_or(TokenOutOfRange { token, vocabulary: vocabulary.len() })?;
    let mut bytes = piece.bytes.as_slice();
    if previous == BEGINNING && bytes.first() == Some(&b' ') {
        bytes = &bytes[1..];
    }
    match byte_of(bytes) {
        Some(byte) => output.push(byte),
        None => output.extend_from_slice(bytes),
    }
    Ok(())
}

/// What a whole sequence of tokens stands for, each decoded after the one
/// before it, and the first after `previous`, or after nothing.
///
/// # Errors
///
/// Fails at the first token past the end of the vocabulary.
pub fn decode_all(
    vocabulary: &Vocabulary,
    previous: Option<Token>,
    tokens: &[Token],
) -> Result<Vec<u8>, TokenOutOfRange> {
    let mut output = Vec::new();
    // No token is `Token(u32::MAX)`'s successor, so the first token follows
    // something that is not the beginning when there is no previous one.
    let mut previous = previous.unwrap_or(Token(u32::MAX));
    for &token in tokens {
        decode(vocabulary, previous, token, &mut output)?;
        previous = token;
    }
    Ok(output)
}

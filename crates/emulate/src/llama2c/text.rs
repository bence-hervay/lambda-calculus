//! What llama2.c does around the library's encoding and decoding: a space
//! in front of a text, the token that begins a sequence, and no space
//! after it when decoding.

use lambda_library::components::text::token::specification::{self, DecodeError};
use lambda_library::components::text::token::{Entry, Vocabulary};

use crate::model::TokenId;

/// The token that begins a sequence, and ends one when a model writes it.
pub const BEGINNING: TokenId = TokenId::new(1);

/// The token that ends a text when it is asked for.
pub const END: TokenId = TokenId::new(2);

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

/// The tokens of `text` as llama2.c makes them: the library's encoding of
/// a space and `text`, or of nothing if `text` is empty, framed as
/// `options` says.
#[must_use]
pub fn encode(vocabulary: &Vocabulary, text: &[u8], options: EncodeOptions) -> Vec<TokenId> {
    let mut tokens = Vec::with_capacity(text.len() + 3);
    if options.beginning {
        tokens.push(BEGINNING);
    }
    if !text.is_empty() {
        let mut spaced = Vec::with_capacity(text.len() + 1);
        spaced.push(b' ');
        spaced.extend_from_slice(text);
        tokens.extend(specification::encode(vocabulary, &spaced));
    }
    if options.end {
        tokens.push(END);
    }
    tokens
}

/// Appends the bytes of `token`, after `previous`, to `output`: the
/// library's decoding of it, without the leading space of a text or a
/// special token that follows [`BEGINNING`].
///
/// # Errors
///
/// Fails if `token` is past the end of the vocabulary, at position 0.
pub fn decode(
    vocabulary: &Vocabulary,
    previous: TokenId,
    token: TokenId,
    output: &mut Vec<u8>,
) -> Result<(), DecodeError> {
    let entry = vocabulary.entry(token).ok_or(DecodeError {
        position: 0,
        token,
        count: vocabulary.token_count(),
    })?;
    let bytes = match entry {
        Entry::Text { bytes, .. } | Entry::Special(bytes) if previous == BEGINNING => {
            bytes.strip_prefix(b" ").unwrap_or(bytes)
        }
        Entry::Text { .. } | Entry::Special(_) | Entry::Byte(_) => entry.bytes(),
    };
    output.extend_from_slice(bytes);
    Ok(())
}

/// The bytes of a whole sequence of tokens, each decoded after the one
/// before it, and the first after `previous`, or after nothing.
///
/// # Errors
///
/// Fails at the first token past the end of the vocabulary, with its
/// position in `tokens`.
pub fn decode_all(
    vocabulary: &Vocabulary,
    previous: Option<TokenId>,
    tokens: &[TokenId],
) -> Result<Vec<u8>, DecodeError> {
    let mut output = Vec::new();
    let mut previous = previous;
    for (position, &token) in tokens.iter().enumerate() {
        // Only a token that follows the beginning token loses its space.
        let after = previous.unwrap_or(END);
        decode(vocabulary, after, token, &mut output)
            .map_err(|error| DecodeError { position, ..error })?;
        previous = Some(token);
    }
    Ok(output)
}

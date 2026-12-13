//! Special tokens, which are cut out of a text before it is split.

use std::fmt;
use std::ops::Range;

use crate::components::text::token::TokenId;

/// The special tokens of a tokenizer, each with the text that stands for
/// it, such as `<|im_start|>`.
///
/// They are found in a text before anything else is done with it: at the
/// first place where one starts, the longest that starts there, as
/// Hugging Face's tokenizers find the tokens they call added and special.
/// The text between them is split and encoded; the special tokens are
/// tokens as they are.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct SpecialTokens {
    /// The tokens, the longest text first.
    tokens: Vec<(String, TokenId)>,
}

/// A part of a text: a special token, or the text up to the next one.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Piece {
    /// A special token, found where its text stood.
    Special(TokenId),
    /// Text with no special token in it, as a range of bytes, never empty.
    Text(Range<usize>),
}

/// Why special tokens cannot be found in text.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SpecialTokensError {
    /// A token stands for no text, which would be found everywhere.
    Empty {
        /// The token.
        token: TokenId,
    },
    /// A token's bytes are no UTF-8, and so no text.
    NotUtf8 {
        /// The token.
        token: TokenId,
    },
    /// Two tokens stand for the same text.
    Repeated {
        /// The later token.
        token: TokenId,
        /// The token that stands for the text first.
        first: TokenId,
    },
}

impl fmt::Display for SpecialTokensError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { token } => write!(formatter, "special token {token} has no text"),
            Self::NotUtf8 { token } => {
                write!(formatter, "the bytes of special token {token} are not UTF-8")
            }
            Self::Repeated { token, first } => write!(
                formatter,
                "special token {token} stands for the same text as special token {first}"
            ),
        }
    }
}

impl std::error::Error for SpecialTokensError {}

impl SpecialTokens {
    /// The special tokens that stand for these bytes.
    ///
    /// # Errors
    ///
    /// Fails with the first token whose bytes are empty, are no UTF-8, or
    /// are those of a token before it.
    pub fn new(tokens: Vec<(Vec<u8>, TokenId)>) -> Result<Self, SpecialTokensError> {
        let mut texts: Vec<(String, TokenId)> = Vec::with_capacity(tokens.len());
        for (bytes, token) in tokens {
            if bytes.is_empty() {
                return Err(SpecialTokensError::Empty { token });
            }
            let text =
                String::from_utf8(bytes).map_err(|_| SpecialTokensError::NotUtf8 { token })?;
            if let Some(&(_, first)) = texts.iter().find(|(earlier, _)| *earlier == text) {
                return Err(SpecialTokensError::Repeated { token, first });
            }
            texts.push((text, token));
        }
        texts.sort_by_key(|(text, _)| std::cmp::Reverse(text.len()));
        Ok(Self { tokens: texts })
    }

    /// The special tokens and their texts, the longest text first.
    pub fn tokens(&self) -> impl Iterator<Item = (&str, TokenId)> {
        self.tokens.iter().map(|(text, token)| (text.as_str(), *token))
    }

    /// Whether there are no special tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The pieces of `text`: every special token where its text stands,
    /// found from the left, the longest of those that start at one place,
    /// and the text between them.
    ///
    /// ```
    /// use lambda_library::components::text::split::{Piece, SpecialTokens};
    /// use lambda_library::components::text::token::TokenId;
    ///
    /// let special = SpecialTokens::new(vec![
    ///     (b"<|im_start|>".to_vec(), TokenId::new(1)),
    ///     (b"<|im_end|>".to_vec(), TokenId::new(2)),
    /// ])?;
    /// let pieces = special.split("<|im_start|>user\nHi<|im_end|>");
    /// assert_eq!(
    ///     pieces,
    ///     [Piece::Special(TokenId::new(1)), Piece::Text(12..19), Piece::Special(TokenId::new(2))]
    /// );
    /// # Ok::<(), lambda_library::components::text::split::SpecialTokensError>(())
    /// ```
    #[must_use]
    pub fn split(&self, text: &str) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut text_start = 0;
        let mut position = 0;
        while position < text.len() {
            let rest = &text.as_bytes()[position..];
            match self.tokens.iter().find(|(special, _)| rest.starts_with(special.as_bytes())) {
                Some((special, token)) => {
                    if text_start < position {
                        pieces.push(Piece::Text(text_start..position));
                    }
                    pieces.push(Piece::Special(*token));
                    position += special.len();
                    text_start = position;
                }
                None => position += 1,
            }
        }
        if text_start < text.len() {
            pieces.push(Piece::Text(text_start..text.len()));
        }
        pieces
    }
}

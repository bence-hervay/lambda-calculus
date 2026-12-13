//! The meaning of encoding and decoding, written plainly: what the terms
//! are checked against, and what a native tokenizer can run.
//!
//! Encoding has three stages, each a function of its own here and a
//! component of its own as a term, so that a disagreement with another
//! tokenizer can be traced to one of them: [`shortcut`], [`start`] and
//! [`merge`].

use std::fmt;

use super::{Shortcut, Start, TokenId, Vocabulary};

/// The tokens of `bytes`: the token the [`shortcut`] finds, or else the
/// tokens they [`start`] as, [merged](merge).
#[must_use]
pub fn encode(vocabulary: &Vocabulary, bytes: &[u8]) -> Vec<TokenId> {
    match shortcut(vocabulary, bytes) {
        Some(token) => vec![token],
        None => merge(vocabulary, start(vocabulary, bytes)),
    }
}

/// The first stage of encoding: the token of `bytes` if the vocabulary
/// takes the [shortcut](Shortcut::WholePiece) and `bytes` are a text, and
/// nothing otherwise.
#[must_use]
pub fn shortcut(vocabulary: &Vocabulary, bytes: &[u8]) -> Option<TokenId> {
    match vocabulary.shortcut() {
        Shortcut::WholePiece => vocabulary.text(bytes),
        Shortcut::Never => None,
    }
}

/// The second stage of encoding: the tokens `bytes` [start](Start) as,
/// before any merge.
#[must_use]
pub fn start(vocabulary: &Vocabulary, bytes: &[u8]) -> Vec<TokenId> {
    match vocabulary.start() {
        Start::Bytes => bytes
            .iter()
            .map(|&byte| vocabulary.text(&[byte]).expect("every byte is a text"))
            .collect(),
        Start::KnownBytes => bytes
            .iter()
            .filter_map(|&byte| vocabulary.text(&[byte]).or_else(|| vocabulary.fallback(byte)))
            .collect(),
        Start::Characters => {
            let mut tokens = Vec::with_capacity(bytes.len());
            let mut first = 0;
            while first < bytes.len() {
                let mut end = first + 1;
                while end < bytes.len() && end - first < 4 && is_continuation(bytes[end]) {
                    end += 1;
                }
                let character = &bytes[first..end];
                match vocabulary.text(character) {
                    Some(token) => tokens.push(token),
                    None => tokens.extend(
                        character
                            .iter()
                            .map(|&byte| vocabulary.fallback(byte).expect("every byte falls back")),
                    ),
                }
                first = end;
            }
            tokens
        }
    }
}

/// The third stage of encoding: `tokens` after merging, as long as two
/// adjacent tokens make a [pair](Vocabulary::pair), the pair that makes
/// the text of least rank into it, the leftmost of equal ones. Every round
/// looks at every adjacent pair, so the work grows with the square of the
/// length: this is the specification, not the fast way. A token the
/// vocabulary does not have merges with nothing.
#[must_use]
pub fn merge(vocabulary: &Vocabulary, tokens: Vec<TokenId>) -> Vec<TokenId> {
    merged(tokens, |left, right| vocabulary.ranked_pair(left, right))
}

/// The bytes of `tokens`, one token's after another's.
///
/// ```
/// use lambda_library::components::text::token::{
///     Entry, Rank, Shortcut, Start, TokenId, Vocabulary, specification,
/// };
///
/// // The 256 bytes, then "ab" and "abc".
/// let mut entries: Vec<Entry> = (0..=u8::MAX)
///     .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
///     .collect();
/// entries.push(Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(256) });
/// entries.push(Entry::Text { bytes: b"abc".to_vec(), rank: Rank::new(257) });
/// let vocabulary = Vocabulary::new(entries, Start::Bytes, Shortcut::Never)?;
/// let tokens = specification::encode(&vocabulary, b"abcab");
/// assert_eq!(tokens, [TokenId::new(257), TokenId::new(256)]);
/// assert_eq!(specification::decode(&vocabulary, &tokens)?, b"abcab");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Fails with a [`DecodeError`] at the first token the vocabulary does not
/// have.
pub fn decode(vocabulary: &Vocabulary, tokens: &[TokenId]) -> Result<Vec<u8>, DecodeError> {
    let mut bytes = Vec::new();
    for (position, &token) in tokens.iter().enumerate() {
        let entry = vocabulary.entry(token).ok_or(DecodeError {
            position,
            token,
            count: vocabulary.token_count(),
        })?;
        bytes.extend_from_slice(entry.bytes());
    }
    Ok(bytes)
}

/// The bytes of `tokens` as [`decode`] gives them, except that a number
/// that is no token of the vocabulary has no bytes, where [`decode`]
/// rejects it: a decoding of every list of numbers, which is what the term
/// `token_decode` does.
#[must_use]
pub fn decode_total(vocabulary: &Vocabulary, tokens: &[TokenId]) -> Vec<u8> {
    tokens
        .iter()
        .filter_map(|&token| vocabulary.entry(token))
        .flat_map(|entry| entry.bytes().iter().copied())
        .collect()
}

/// A token that the vocabulary does not have.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// Where the token stands among the tokens decoded.
    pub position: usize,
    /// The token.
    pub token: TokenId,
    /// How many tokens the vocabulary has.
    pub count: usize,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { position, token, count } = self;
        write!(
            formatter,
            "token {token} at position {position} is not one of the {count} tokens of the vocabulary"
        )
    }
}

impl std::error::Error for DecodeError {}

/// Whether `byte` continues a character in UTF-8.
const fn is_continuation(byte: u8) -> bool {
    byte & 0b1100_0000 == 0b1000_0000
}

/// `tokens` after merging, as long as `pair` says two adjacent tokens
/// merge, the pair of least priority into what `pair` says it makes, the
/// leftmost of equal ones.
pub(super) fn merged<P: Ord>(
    mut tokens: Vec<TokenId>,
    pair: impl Fn(TokenId, TokenId) -> Option<(P, TokenId)>,
) -> Vec<TokenId> {
    loop {
        let mut best: Option<(P, usize, TokenId)> = None;
        for (position, window) in tokens.windows(2).enumerate() {
            if let Some((priority, made)) = pair(window[0], window[1]) {
                if best.as_ref().is_none_or(|(least, _, _)| priority < *least) {
                    best = Some((priority, position, made));
                }
            }
        }
        let Some((_, position, made)) = best else {
            return tokens;
        };
        tokens[position] = made;
        tokens.remove(position + 1);
    }
}

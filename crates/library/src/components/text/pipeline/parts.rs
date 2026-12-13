//! A tokenizer made from its parts, and what it does with text.

use std::collections::HashMap;
use std::rc::Rc;

use super::PipelineError;
use crate::components::text::split::{Piece, SpecialTokens, SplitStep, split};
use crate::components::text::token::specification::{self, DecodeError};
use crate::components::text::token::{Entry, Rank, Shortcut, Start, TokenId, Vocabulary};

/// The parts of a released byte-level BPE tokenizer, as its files give
/// them, for [`Pipeline::new`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PipelineParts {
    /// The bytes of every token, token 0 first. A special token's bytes
    /// are the text that stands for it.
    pub tokens: Vec<Vec<u8>>,
    /// The merges, each a left and a right token, the first to merge
    /// first.
    pub merges: Vec<(TokenId, TokenId)>,
    /// The steps that cut the text between special tokens into pieces.
    pub split: Vec<SplitStep>,
    /// The special tokens, found in text before it is split.
    pub special: Vec<TokenId>,
    /// Whether a piece that is a token is that token before any merge:
    /// Hugging Face's `ignore_merges`.
    pub shortcut: Shortcut,
    /// The token put before the tokens of every text, if any: the template
    /// of Hugging Face's `TemplateProcessing` whose single sequence is that
    /// token and then the text, as a model's beginning of text.
    pub begin: Option<TokenId>,
}

/// A byte-level BPE tokenizer as a whole: its special tokens, its split
/// and its vocabulary, which together take text to tokens and back.
///
/// [`encode`](Self::encode) finds the special tokens first; cuts the text
/// between them into pieces by the steps of the split; and encodes every
/// piece on its own, starting from its bytes and merging the listed pairs,
/// as Hugging Face's tokenizers encode with a `BPE` model behind a
/// `ByteLevel` pre-tokenizer. A byte that is no token is left out, as that
/// model leaves it out when it has no token for unknowns
/// ([`Start::KnownBytes`]). [`decode`](Self::decode) writes the bytes of
/// every token, as its `ByteLevel` decoder does once the byte-level
/// alphabet is undone; it cannot give back a byte that was left out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Pipeline {
    vocabulary: Rc<Vocabulary>,
    split: Vec<SplitStep>,
    special: SpecialTokens,
    begin: Option<TokenId>,
}

impl Pipeline {
    /// The tokenizer made of `parts`.
    ///
    /// Every token that is not special is a text. A text that a merge
    /// makes has the merge's position as its rank, and every other text
    /// the number of merges, so that the ranks order the merges as the
    /// list does; see [`Vocabulary::with_merges`].
    ///
    /// # Errors
    ///
    /// Fails if a special token or the token of the beginning is no token,
    /// if the special tokens cannot be found in text, and if the tokens and
    /// merges do not make a vocabulary: two texts with the same bytes, or a
    /// merge that [`Vocabulary::with_merges`] refuses.
    pub fn new(parts: PipelineParts) -> Result<Self, PipelineError> {
        let PipelineParts { tokens, merges, split, special, shortcut, begin } = parts;
        let count = tokens.len();
        if let Some(token) = begin.filter(|token| token.index() >= count) {
            return Err(PipelineError::BeginOutOfRange { token, count });
        }
        let mut is_special = vec![false; count];
        for &token in &special {
            match is_special.get_mut(token.index()) {
                Some(slot) => *slot = true,
                None => return Err(PipelineError::SpecialOutOfRange { token, count }),
            }
        }
        let special = SpecialTokens::new(
            special.iter().map(|&token| (tokens[token.index()].clone(), token)).collect(),
        )?;
        let ranks = ranks(&tokens, &is_special, &merges);
        let entries = tokens
            .into_iter()
            .zip(is_special)
            .zip(ranks)
            .map(
                |((bytes, is_special), rank)| {
                    if is_special { Entry::Special(bytes) } else { Entry::Text { bytes, rank } }
                },
            )
            .collect();
        let vocabulary = Vocabulary::with_merges(entries, Start::KnownBytes, shortcut, &merges)?;
        Ok(Self { vocabulary: Rc::new(vocabulary), split, special, begin })
    }

    /// The vocabulary, whose pairs are the merges.
    #[must_use]
    pub fn vocabulary(&self) -> &Rc<Vocabulary> {
        &self.vocabulary
    }

    /// The steps of the split.
    #[must_use]
    pub fn split(&self) -> &[SplitStep] {
        &self.split
    }

    /// The special tokens.
    #[must_use]
    pub fn special(&self) -> &SpecialTokens {
        &self.special
    }

    /// The token put before the tokens of every text, if any.
    #[must_use]
    pub const fn begin(&self) -> Option<TokenId> {
        self.begin
    }

    /// The tokens of `text`: the token of the beginning, if there is one;
    /// then its special tokens as they are, and every piece of the text
    /// between them encoded on its own.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut tokens: Vec<TokenId> = self.begin.into_iter().collect();
        for segment in self.segments(text) {
            match segment {
                Segment::Special(token) => tokens.push(token),
                Segment::Piece(bytes) => {
                    tokens.extend(specification::encode(&self.vocabulary, bytes));
                }
            }
        }
        tokens
    }

    /// What `text` is cut into before anything is encoded: its special
    /// tokens, and the pieces of the text between them.
    pub(super) fn segments<'t>(&self, text: &'t str) -> Vec<Segment<'t>> {
        let mut segments = Vec::new();
        for piece in self.special.split(text) {
            match piece {
                Piece::Special(token) => segments.push(Segment::Special(token)),
                Piece::Text(range) => {
                    let between = &text[range];
                    let pieces = split(&self.split, between);
                    segments.extend(pieces.into_iter().map(|part| {
                        let bytes = &between.as_bytes()[part];
                        Segment::Piece(bytes)
                    }));
                }
            }
        }
        segments
    }

    /// The bytes of `tokens`, one token's after another's.
    ///
    /// # Errors
    ///
    /// Fails at the first token the vocabulary does not have.
    pub fn decode(&self, tokens: &[TokenId]) -> Result<Vec<u8>, DecodeError> {
        specification::decode(&self.vocabulary, tokens)
    }
}

/// A part of a text before it is encoded: a special token, or a piece of
/// the text between them, which is encoded on its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Segment<'t> {
    /// A special token, found in the text.
    Special(TokenId),
    /// The bytes of a piece.
    Piece(&'t [u8]),
}

/// The rank of every token: the position of the first merge that makes
/// it, if any does, and otherwise the number of merges. Merges that join
/// or make no text are left for the vocabulary to refuse.
fn ranks(tokens: &[Vec<u8>], is_special: &[bool], merges: &[(TokenId, TokenId)]) -> Vec<Rank> {
    let rank = |position: usize| Rank::new(u32::try_from(position).unwrap_or(u32::MAX));
    let mut ranks = vec![rank(merges.len()); tokens.len()];
    let texts: HashMap<&[u8], usize> = tokens
        .iter()
        .zip(is_special)
        .enumerate()
        .filter(|(_, (_, is_special))| !**is_special)
        .map(|(index, (bytes, _))| (bytes.as_slice(), index))
        .collect();
    let mut made = vec![false; tokens.len()];
    for (position, &(left, right)) in merges.iter().enumerate() {
        let (Some(left), Some(right)) = (tokens.get(left.index()), tokens.get(right.index()))
        else {
            continue;
        };
        if let Some(&index) = texts.get([left.as_slice(), right.as_slice()].concat().as_slice()) {
            if !made[index] {
                made[index] = true;
                ranks[index] = rank(position);
            }
        }
    }
    ranks
}
